from __future__ import annotations

import copy
import queue
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from artifact_digest import value_digest
from src.core import event_by_id, token_ids
from src.evaluation.run import SharedGenerationCache, simulate
from src.opsd.objective import (
    EncodedContinuation,
    EncodedOnPolicyPath,
    encode_continuation,
    encode_token_continuation,
    state_teacher_messages,
)


BASE_CONDITIONS = ("clean", "neutral", "discussed")


def history_at_answer_boundary(row: dict[str, Any]) -> list[dict[str, str]]:
    """Remove the skipped final answer and keep the Student history."""

    if row.get("turns"):
        actual = row["turns"][-1].get("assistant_call", {}).get("generation_messages")
        if actual is not None:
            return copy.deepcopy(actual)
    return copy.deepcopy(row["messages"][:-1])


def condition_bundle(
    state: str,
    bundle_index: int,
    *,
    view_policy: str = "structural_3plus1",
) -> tuple[str, ...]:
    if view_policy == "single_path":
        return (
            (BASE_CONDITIONS[bundle_index % len(BASE_CONDITIONS)],)
            if state == "base"
            else ("revision",)
        )
    if view_policy == "vasd_clean_neutral":
        return ("clean", "neutral") if state == "base" else ()
    return BASE_CONDITIONS if state == "base" else ("revision",)


@dataclass
class _GenerationRequest:
    messages: list[dict[str, str]]
    max_tokens: int
    temperature: float
    top_p: float
    seed: int
    done: threading.Event = field(default_factory=threading.Event)
    result: tuple[str, dict[str, Any]] | None = None
    error: BaseException | None = None


class _IndependentSamplingProcessor:
    """Turn greedy decoding into per-row seeded Gumbel-max sampling."""

    def __init__(self, seeds: list[int]) -> None:
        self._seeds = seeds
        self._generators: list[Any] | None = None

    def __call__(self, _input_ids: Any, scores: Any) -> Any:
        import torch

        if self._generators is None:
            self._generators = []
            for seed in self._seeds:
                generator = torch.Generator(device=scores.device)
                generator.manual_seed(seed)
                self._generators.append(generator)
        sampled = []
        epsilon = torch.finfo(torch.float32).eps
        for row, generator in zip(scores, self._generators):
            uniform = torch.rand(
                row.shape,
                dtype=torch.float32,
                device=row.device,
                generator=generator,
            ).clamp_(min=epsilon, max=1.0 - epsilon)
            gumbel = -torch.log(-torch.log(uniform))
            sampled.append(row.float() + gumbel)
        return torch.stack(sampled)


class LocalModelChatClient:
    """Expose the trainable Student with safe micro-batched generation."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        device: Any,
        *,
        max_batch_size: int = 1,
        max_batch_wait_seconds: float = 0.05,
        compile_generation: bool = False,
        static_cache_length: int = 4096,
        max_model_len: int | None = None,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be positive")
        if max_batch_wait_seconds < 0:
            raise ValueError("max_batch_wait_seconds must be non-negative")
        self.model = "online-student"
        self._model = model
        self._tokenizer = tokenizer
        self._tokenizer_lock = threading.RLock()
        self._device = device
        self._max_batch_size = max_batch_size
        self._max_batch_wait_seconds = max_batch_wait_seconds
        self._compile_generation = compile_generation
        self._static_cache_length = static_cache_length
        if max_model_len is not None and max_model_len < 1:
            raise ValueError("max_model_len must be positive")
        self._max_model_len = max_model_len
        self._static_caches: dict[int, Any] = {}
        self._requests: queue.Queue[_GenerationRequest | None] = queue.Queue()
        self._closed = False
        self._worker = threading.Thread(
            target=self._batch_loop,
            name="opsd-local-generation",
            daemon=True,
        )
        self._worker.start()

    def _batch_loop(self) -> None:
        while True:
            first = self._requests.get()
            if first is None:
                return
            batch = [first]
            stop_after_batch = False
            if self._max_batch_size > 1:
                deadline = time.monotonic() + self._max_batch_wait_seconds
                while len(batch) < self._max_batch_size:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        item = self._requests.get(timeout=remaining)
                    except queue.Empty:
                        break
                    if item is None:
                        stop_after_batch = True
                        break
                    batch.append(item)
            grouped: dict[tuple[int, float, float], list[_GenerationRequest]] = {}
            for request in batch:
                key = (
                    request.max_tokens,
                    request.temperature,
                    request.top_p,
                )
                grouped.setdefault(key, []).append(request)
            for requests in grouped.values():
                try:
                    results = self._generate_group(requests)
                except BaseException as error:
                    for request in requests:
                        request.error = error
                        request.done.set()
                else:
                    for request, result in zip(requests, results):
                        request.result = result
                        request.done.set()
            if stop_after_batch:
                return

    def _generate_group(
        self, requests: list[_GenerationRequest]
    ) -> list[tuple[str, dict[str, Any]]]:
        import torch
        from transformers import (
            LogitsProcessorList,
            TemperatureLogitsWarper,
            TopPLogitsWarper,
        )

        # Padding is compute-only: duplicate a real request and seed, then drop its output.
        original_requests = requests
        if self._compile_generation:
            bucket = 2 if len(requests) <= 2 else self._max_batch_size
            requests = [*requests, *([requests[-1]] * (bucket - len(requests)))]
        with self._tokenizer_lock:
            prompts = [
                self._tokenizer.apply_chat_template(
                    request.messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
                ) for request in requests
            ]
            original_padding_side = self._tokenizer.padding_side
            self._tokenizer.padding_side = "left"
            try:
                inputs = self._tokenizer(
                    prompts, add_special_tokens=False, padding=True, return_tensors="pt",
                ).to(self._device)
            finally:
                self._tokenizer.padding_side = original_padding_side

        max_tokens = requests[0].max_tokens
        temperature = requests[0].temperature
        top_p = requests[0].top_p
        processors = LogitsProcessorList()
        if temperature > 0:
            processors.append(TemperatureLogitsWarper(temperature))
            if top_p < 1.0:
                processors.append(TopPLogitsWarper(top_p))
            processors.append(
                _IndependentSamplingProcessor([request.seed for request in requests])
            )
        generation = {
            "max_new_tokens": max_tokens,
            "do_sample": False,
            "use_cache": True,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
        }
        if processors:
            generation["logits_processor"] = processors
        use_static_cache = (
            self._compile_generation
            and int(inputs["input_ids"].shape[1]) + max_tokens <= self._static_cache_length
        )
        if use_static_cache:
            from transformers import CompileConfig, StaticCache

            batch_size = len(requests)
            if batch_size not in self._static_caches:
                self._static_caches[batch_size] = StaticCache(
                    config=self._model.config, max_cache_len=self._static_cache_length
                )
            cache = self._static_caches[batch_size]
            cache.reset()
            generation["past_key_values"] = cache
            generation["compile_config"] = CompileConfig(
                dynamic=False, fullgraph=False, mode="reduce-overhead"
            )

        was_training = self._model.training
        self._model.eval()
        try:
            with torch.no_grad():
                generated = self._model.generate(**inputs, **generation)
        finally:
            if was_training:
                self._model.train()

        input_width = int(inputs["input_ids"].shape[1])
        completion_ids = generated[:, input_width:]
        eos_ids = self._tokenizer.eos_token_id
        if isinstance(eos_ids, int):
            eos_ids = {eos_ids}
        else:
            eos_ids = set(eos_ids or [])
        results = []
        for index, request in enumerate(original_requests):
            token_ids = completion_ids[index].tolist()
            completion_tokens = len(token_ids)
            for token_index, token_id in enumerate(token_ids):
                if token_id in eos_ids:
                    completion_tokens = token_index + 1
                    break
            token_ids = token_ids[:completion_tokens]
            with self._tokenizer_lock:
                response = self._tokenizer.decode(
                    token_ids, skip_special_tokens=True
                ).strip()
            prompt_tokens = int(inputs["attention_mask"][index].sum().item())
            results.append(
                (
                    response,
                    {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "completion_token_ids": token_ids,
                        "total_tokens": prompt_tokens + completion_tokens,
                        "temperature": request.temperature,
                        "top_p": request.top_p,
                        "seed": request.seed,
                        "generation_batch_size": len(requests),
                        "generation_request_count": len(original_requests),
                        "generation_cache": "static" if use_static_cache else "dynamic",
                        "finish_reason": "stop" if token_ids and token_ids[-1] in eos_ids else "length",
                    },
                )
            )
        return results

    def _available_completion_tokens(self, messages: list[dict[str, str]]) -> int | None:
        if self._max_model_len is None:
            return None
        with self._tokenizer_lock:
            prompt = token_ids(self._tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            ))
        return self._max_model_len - len(prompt)

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float = 0,
        top_p: float = 1.0,
        seed: int = 0,
    ) -> tuple[str, dict[str, Any]]:
        if self._closed:
            raise RuntimeError("LocalModelChatClient is closed")
        requested_max_tokens = max_tokens
        available = self._available_completion_tokens(messages)
        if available is not None:
            if available < 1:
                raise ValueError("chat prompt exhausts the configured context window")
            max_tokens = min(max_tokens, available)
        request = _GenerationRequest(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )
        self._requests.put(request)
        request.done.wait()
        if request.error is not None:
            raise request.error
        assert request.result is not None
        response, usage = request.result
        if self._max_model_len is not None:
            usage["generation_messages"] = copy.deepcopy(messages)
            usage["max_model_len"] = self._max_model_len
            usage["requested_max_tokens"] = requested_max_tokens
            usage["effective_max_tokens"] = max_tokens
            usage["enable_thinking"] = False
            if requested_max_tokens != max_tokens:
                usage["context_window_adjusted"] = True
        return response, usage

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._requests.put(None)
        self._worker.join()


def generate_on_policy_bundle(
    source: dict[str, Any],
    row: dict[str, Any],
    *,
    user_client: Any,
    student_client: Any,
    bundle_index: int,
    seed: int,
    user_temperature: float,
    assistant_temperature: float,
    assistant_top_p: float,
    assistant_instruction: str,
    assistant_system_prompt: str | None = None,
    assistant_max_tokens: int | None,
    intermediate_assistant_max_tokens: int,
    rollout_workers: int,
    score_final_answer: bool,
    view_policy: str,
    pair_clean_neutral_prefix: bool = True,
) -> tuple[list[list[dict[str, str]]], list[dict[str, Any]]]:
    conditions = condition_bundle(
        str(row["state"]), bundle_index, view_policy=view_policy
    )
    return generate_on_policy_conditions(
        source,
        conditions,
        user_client=user_client,
        student_client=student_client,
        bundle_index=bundle_index,
        seed=seed,
        user_temperature=user_temperature,
        assistant_temperature=assistant_temperature,
        assistant_top_p=assistant_top_p,
        assistant_instruction=assistant_instruction,
        assistant_system_prompt=assistant_system_prompt,
        assistant_max_tokens=assistant_max_tokens,
        intermediate_assistant_max_tokens=intermediate_assistant_max_tokens,
        rollout_workers=rollout_workers,
        score_final_answer=score_final_answer,
        pair_clean_neutral_prefix=pair_clean_neutral_prefix,
    )


def generate_on_policy_conditions(
    source: dict[str, Any],
    conditions: tuple[str, ...],
    *,
    user_client: Any,
    student_client: Any,
    bundle_index: int,
    seed: int,
    user_temperature: float,
    assistant_temperature: float,
    assistant_top_p: float,
    assistant_instruction: str,
    assistant_system_prompt: str | None = None,
    assistant_max_tokens: int | None,
    intermediate_assistant_max_tokens: int,
    rollout_workers: int,
    score_final_answer: bool,
    pair_clean_neutral_prefix: bool = True,
) -> tuple[list[list[dict[str, str]]], list[dict[str, Any]]]:
    """Generate selected views with one cache so shared prefixes stay identical."""

    generation_cache = SharedGenerationCache()
    rollout_seed = seed + bundle_index
    paired_prefix_anchor = (
        event_by_id(source, "c1")["source_shard_id"]
        if pair_clean_neutral_prefix and {"clean", "neutral"}.issubset(conditions)
        else None
    )

    def prefix_through_anchor(result: dict[str, Any]) -> list[dict[str, str]]:
        if paired_prefix_anchor is None:
            return []
        for index, turn in enumerate(result["turns"]):
            if turn.get("revealed_shard_id") == paired_prefix_anchor:
                return copy.deepcopy(result["messages"][: 1 + 2 * (index + 1)])
        raise RuntimeError(
            f"{source['task_id']}: paired prefix anchor was never revealed"
        )

    def generate_path(
        condition: str,
    ) -> tuple[list[dict[str, str]], dict[str, Any]]:
        started = time.monotonic()
        result = simulate(
            source,
            condition=condition,
            user_client=user_client,
            assistant_client=student_client,
            final_assistant_client=None,
            user_temperature=user_temperature,
            source_turn_policy="simulated",
            assistant_temperature=assistant_temperature,
            assistant_top_p=assistant_top_p,
            assistant_max_tokens=assistant_max_tokens,
            intermediate_assistant_max_tokens=intermediate_assistant_max_tokens,
            assistant_instruction=assistant_instruction,
            assistant_system_prompt=assistant_system_prompt,
            rollout_seed=rollout_seed,
            generation_cache=generation_cache,
            paired_prefix_anchor=(
                paired_prefix_anchor
                if condition in {"clean", "neutral"}
                else None
            ),
            evaluate_final_response=score_final_answer,
        )
        shared_prefix = (
            prefix_through_anchor(result)
            if condition in {"clean", "neutral"}
            else []
        )
        return history_at_answer_boundary(result), {
            "condition": condition,
            "raw_history": copy.deepcopy(result["messages"][:-1]),
            "rollout_seed": rollout_seed,
            "turns": len(result["turns"]),
            "information_complete": bool(result["information_complete"]),
            "student_final_correct": (
                bool(result["verifier"]["correct"]) if score_final_answer else None
            ),
            "student_final_response": str(result["messages"][-1]["content"]),
            "student_final_token_ids": result["turns"][-1][
                "assistant_call"
            ].get("completion_token_ids"),
            "wall_time_seconds": time.monotonic() - started,
            "assistant_calls": [
                {key: value for key, value in turn["assistant_call"].items()
                 if key not in {"completion_token_ids", "generation_messages"}}
                for turn in result["turns"]
            ] if getattr(student_client, "_max_model_len", None) is not None else [],
            "generation_cache_counts": dict(Counter(
                turn["assistant_call"].get("generation_cache", "external")
                for turn in result["turns"]
                if not turn["assistant_call"].get("shared_prefix_cache_hit", False)
            )),
            "shared_prefix_digest": (
                value_digest(shared_prefix) if shared_prefix else None
            ),
            "shared_prefix_messages": len(shared_prefix),
            "_shared_prefix": shared_prefix,
        }

    workers = min(rollout_workers, len(conditions))
    if workers == 1:
        generated = [generate_path(condition) for condition in conditions]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            generated = list(executor.map(generate_path, conditions))
    diagnostics = [diagnostic for _history, diagnostic in generated]
    if paired_prefix_anchor is not None:
        by_condition = {item["condition"]: item for item in diagnostics}
        clean_prefix = by_condition["clean"]["_shared_prefix"]
        neutral_prefix = by_condition["neutral"]["_shared_prefix"]
        if clean_prefix != neutral_prefix:
            raise RuntimeError(
                f"{source['task_id']}: Clean/Neutral prefixes differ before anchor"
            )
    for diagnostic in diagnostics:
        diagnostic.pop("_shared_prefix", None)
    return [history for history, _diagnostic in generated], diagnostics


def encode_fixed_continuation_bundle(
    row: dict[str, Any],
    histories: list[list[dict[str, str]]],
    tokenizer: Any,
    *,
    max_length: int,
    teacher_instruction: str = "",
    append_eos: bool = False,
) -> tuple[Any, list[Any]]:
    continuation = str(row["verified_continuation"])
    teacher_messages = state_teacher_messages(row, teacher_instruction)
    teacher = encode_continuation(
        tokenizer,
        teacher_messages,
        continuation,
        max_length=max_length,
        append_eos=append_eos,
    )
    students = [
        encode_continuation(
            tokenizer,
            history,
            continuation,
            max_length=max_length,
            append_eos=append_eos,
        )
        for history in histories
    ]
    if any(student.response_ids != teacher.response_ids for student in students):
        raise ValueError("continuation token IDs changed across online views")
    return teacher, students


def encode_on_policy_bundle(
    row: dict[str, Any],
    histories: list[list[dict[str, str]]],
    diagnostics: list[dict[str, Any]],
    tokenizer: Any,
    *,
    max_length: int,
    teacher_instruction: str = "",
    teacher_verified_reference: bool = False,
) -> list[EncodedOnPolicyPath]:
    """Encode each view on its own Student final-answer prefix."""

    if len(histories) != len(diagnostics):
        raise ValueError("histories and diagnostics must have the same length")
    encoded = []
    for history, diagnostic in zip(histories, diagnostics):
        teacher_messages = state_teacher_messages(
            row, teacher_instruction, condition=diagnostic.get("condition"),
            include_verified_reference=teacher_verified_reference,
        )
        response = diagnostic.get("student_final_response")
        response_ids = diagnostic.get("student_final_token_ids")
        if not isinstance(response, str):
            raise ValueError("strict OPSD requires a Student final response")
        if not isinstance(response_ids, list):
            raise ValueError("strict OPSD requires Student final response token IDs")
        teacher = encode_token_continuation(
            tokenizer,
            teacher_messages,
            response_ids,
            max_length=max_length,
        )
        student = encode_token_continuation(
            tokenizer,
            history,
            response_ids,
            max_length=max_length,
        )
        encoded.append(
            EncodedOnPolicyPath(
                teacher=teacher,
                student=student,
                response=response,
            )
        )
    return encoded


def encode_clean_neutral_probe(
    histories: list[list[dict[str, str]]],
    diagnostics: list[dict[str, Any]],
    tokenizer: Any,
    *,
    probe_condition: str,
    max_length: int,
) -> tuple[EncodedContinuation, EncodedContinuation]:
    """Score one Student-generated response under matched Clean/Neutral histories."""

    if probe_condition not in {"clean", "neutral"}:
        raise ValueError(f"invalid C/N probe condition: {probe_condition!r}")
    if len(histories) != len(diagnostics):
        raise ValueError("histories and diagnostics must have the same length")
    indexed = {
        str(diagnostic["condition"]): (history, diagnostic)
        for history, diagnostic in zip(histories, diagnostics)
    }
    if not {"clean", "neutral"}.issubset(indexed):
        raise ValueError("C/N consistency requires Clean and Neutral paths")
    response_ids = indexed[probe_condition][1].get("student_final_token_ids")
    if not isinstance(response_ids, list):
        raise ValueError("C/N consistency requires Student final response token IDs")
    return tuple(
        encode_token_continuation(
            tokenizer,
            indexed[condition][0],
            response_ids,
            max_length=max_length,
        )
        for condition in ("clean", "neutral")
    )
