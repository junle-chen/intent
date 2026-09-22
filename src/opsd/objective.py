from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from src.core import token_ids as _token_ids


@dataclass(frozen=True)
class EncodedContinuation:
    input_ids: list[int]
    response_ids: list[int]


@dataclass(frozen=True)
class EncodedOnPolicyPath:
    """Teacher/Student views scored on one Student-generated continuation."""

    teacher: EncodedContinuation
    student: EncodedContinuation
    response: str


def chunk_on_policy_path(
    path: EncodedOnPolicyPath, *, max_response_tokens: int
) -> list[tuple[EncodedOnPolicyPath, float]]:
    """Split one response loss exactly while retaining its autoregressive prefix."""

    if max_response_tokens < 1:
        raise ValueError("max_response_tokens must be positive")
    response_length = len(path.student.response_ids)
    if response_length != len(path.teacher.response_ids) or response_length < 1:
        raise ValueError("Teacher and Student must share one nonempty response")

    def part(encoded: EncodedContinuation, start: int, stop: int) -> EncodedContinuation:
        prefix_length = len(encoded.input_ids) - response_length
        return EncodedContinuation(
            input_ids=encoded.input_ids[: prefix_length + stop],
            response_ids=encoded.response_ids[start:stop],
        )

    chunks = []
    for start in range(0, response_length, max_response_tokens):
        stop = min(start + max_response_tokens, response_length)
        chunks.append(
            (
                EncodedOnPolicyPath(
                    teacher=part(path.teacher, start, stop),
                    student=part(path.student, start, stop),
                    response=path.response,
                ),
                (stop - start) / response_length,
            )
        )
    return chunks


def response_logits(model: Any, encoded: EncodedContinuation, device: Any) -> Any:
    """Return logits for the appended answer tokens only."""

    import torch

    response_length = len(encoded.response_ids)
    input_ids = torch.tensor([encoded.input_ids[:-1]], dtype=torch.long, device=device)
    return model(
        input_ids=input_ids,
        use_cache=False,
        logits_to_keep=response_length,
    ).logits[0]


def response_logits_batch(
    model: Any,
    encoded_batch: list[EncodedContinuation],
    device: Any,
    *,
    pad_token_id: int,
) -> Any:
    """Return answer-token logits for left-padded Student histories."""

    import torch

    response_length = len(encoded_batch[0].response_ids)
    sequences = [item.input_ids[:-1] for item in encoded_batch]
    width = max(map(len, sequences))
    input_ids = torch.full(
        (len(sequences), width), pad_token_id, dtype=torch.long, device=device
    )
    attention_mask = torch.zeros_like(input_ids)
    for index, sequence in enumerate(sequences):
        input_ids[index, -len(sequence) :] = torch.tensor(sequence, device=device)
        attention_mask[index, -len(sequence) :] = 1
    position_ids = attention_mask.cumsum(dim=-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 0)
    return model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=False,
        logits_to_keep=response_length,
    ).logits


def response_logits_batch_variable(
    model: Any,
    encoded_batch: list[EncodedContinuation],
    device: Any,
    *,
    pad_token_id: int,
) -> list[Any]:
    """Return answer-token logits for left-padded variable-length continuations."""

    import torch

    response_lengths = [len(item.response_ids) for item in encoded_batch]
    sequences = [item.input_ids[:-1] for item in encoded_batch]
    width = max(map(len, sequences))
    input_ids = torch.full(
        (len(sequences), width), pad_token_id, dtype=torch.long, device=device
    )
    attention_mask = torch.zeros_like(input_ids)
    for index, sequence in enumerate(sequences):
        input_ids[index, -len(sequence) :] = torch.tensor(sequence, device=device)
        attention_mask[index, -len(sequence) :] = 1
    position_ids = attention_mask.cumsum(dim=-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 0)
    logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=False,
        logits_to_keep=max(response_lengths),
    ).logits
    return [row[-length:] for row, length in zip(logits, response_lengths)]


def path_batches(
    paths: list[EncodedContinuation], *, max_batch_size: int, token_budget: int
) -> list[list[EncodedContinuation]]:
    batches = []
    start = 0
    while start < len(paths):
        size = min(max_batch_size, len(paths) - start)
        while size > 1:
            candidate = paths[start : start + size]
            if max(len(path.input_ids) for path in candidate) * size <= token_budget:
                break
            size -= 1
        batches.append(paths[start : start + size])
        start += size
    return batches


def on_policy_path_batch_indices(
    paths: list[EncodedOnPolicyPath], *, max_batch_size: int, token_budget: int
) -> list[list[int]]:
    """Pack variable-length Teacher/Student pairs without mixing long padded rows."""

    if max_batch_size < 1:
        raise ValueError("max_batch_size must be positive")
    if token_budget < 1:
        raise ValueError("token_budget must be positive")
    remaining = sorted(
        range(len(paths)),
        key=lambda index: max(
            len(paths[index].teacher.input_ids), len(paths[index].student.input_ids)
        ),
        reverse=True,
    )
    batches = []
    start = 0
    while start < len(remaining):
        size = min(max_batch_size, len(remaining) - start)
        while size > 1:
            candidate = remaining[start : start + size]
            padded_tokens = (
                max(
                    max(
                        len(paths[index].teacher.input_ids),
                        len(paths[index].student.input_ids),
                    )
                    for index in candidate
                )
                * size
            )
            if padded_tokens <= token_budget:
                break
            size -= 1
        batches.append(remaining[start : start + size])
        start += size
    return batches


def encode_continuation(
    tokenizer: Any,
    messages: list[dict[str, str]],
    continuation: str,
    *,
    max_length: int,
    append_eos: bool = False,
) -> EncodedContinuation:
    template_kwargs = {"enable_thinking": False}
    prefix_ids = _token_ids(
        tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            **template_kwargs,
        )
    )
    prefix_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **template_kwargs,
    )
    full_ids = _token_ids(
        tokenizer(prefix_text + continuation, add_special_tokens=False)
    )
    if full_ids[: len(prefix_ids)] != prefix_ids:
        raise ValueError("continuation does not start at the chat-template boundary")
    if append_eos:
        if not isinstance(tokenizer.eos_token_id, int):
            raise ValueError("SFT requires one tokenizer EOS token")
        full_ids.append(tokenizer.eos_token_id)
    if len(full_ids) > max_length:
        raise ValueError(
            f"sequence has {len(full_ids)} tokens; max_length={max_length}"
        )
    return EncodedContinuation(
        input_ids=full_ids,
        response_ids=full_ids[len(prefix_ids) :],
    )


def encode_token_continuation(
    tokenizer: Any,
    messages: list[dict[str, str]],
    response_ids: list[int],
    *,
    max_length: int,
) -> EncodedContinuation:
    """Append exact generated token IDs to a freshly encoded chat prefix."""

    prefix_ids = _token_ids(
        tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    response_ids = [int(token) for token in response_ids]
    if not response_ids:
        raise ValueError("generated continuation has no tokens")
    input_ids = [*prefix_ids, *response_ids]
    if len(input_ids) > max_length:
        raise ValueError(
            f"sequence has {len(input_ids)} tokens; max_length={max_length}"
        )
    return EncodedContinuation(input_ids=input_ids, response_ids=response_ids)


def task_loss(logits: Any, response_ids: list[int]) -> Any:
    """Cross-entropy on the final Reference continuation."""

    import torch

    targets = torch.tensor(response_ids, dtype=torch.long, device=logits.device)
    return torch.nn.functional.cross_entropy(logits.float(), targets)


def tokenwise_js(
    student_logits: Any,
    teacher_logp: Any,
    *,
    chunk: int = 64,
) -> Any:
    """Full-vocabulary Jensen-Shannon divergence for each answer token."""

    import torch

    values = []
    for start in range(0, student_logits.shape[0], chunk):
        stop = start + chunk
        student_logp = torch.log_softmax(student_logits[start:stop].float(), dim=-1)
        reference_logp = teacher_logp[start:stop]
        mixture_logp = torch.logaddexp(student_logp, reference_logp) - math.log(2.0)
        student_kl = (student_logp.exp() * (student_logp - mixture_logp)).sum(dim=-1)
        reference_kl = (reference_logp.exp() * (reference_logp - mixture_logp)).sum(
            dim=-1
        )
        values.append(0.5 * (student_kl + reference_kl))
    return torch.cat(values).mean()


def path_js(student_logits: Any, *, teacher_logp: Any) -> Any:
    return tokenwise_js(student_logits, teacher_logp)


def tokenwise_js_from_logits(
    student_logits: Any,
    teacher_logits: Any,
    *,
    chunk: int = 64,
) -> Any:
    """Equivalent JS loss without retaining a full-vocabulary FP32 Teacher logp."""

    import torch
    from torch.utils.checkpoint import checkpoint

    if student_logits.shape != teacher_logits.shape:
        raise ValueError("Student and Teacher logits must have the same shape")
    values = []
    for start in range(0, student_logits.shape[0], chunk):
        stop = start + chunk
        teacher_source = teacher_logits[start:stop]

        def js_sum(student_chunk: Any, teacher_source: Any = teacher_source) -> Any:
            student_logp = torch.log_softmax(student_chunk.float(), dim=-1)
            teacher_chunk = teacher_source.to(student_chunk.device)
            teacher_logp = torch.log_softmax(teacher_chunk.float(), dim=-1)
            mixture_logp = torch.logaddexp(student_logp, teacher_logp) - math.log(2.0)
            student_kl = (
                student_logp.exp() * (student_logp - mixture_logp)
            ).sum(dim=-1)
            teacher_kl = (
                teacher_logp.exp() * (teacher_logp - mixture_logp)
            ).sum(dim=-1)
            return (0.5 * (student_kl + teacher_kl)).sum()

        student_chunk = student_logits[start:stop]
        values.append(
            checkpoint(js_sum, student_chunk, use_reentrant=False)
            if student_chunk.requires_grad
            else js_sum(student_chunk)
        )
    return torch.stack(values).sum() / student_logits.shape[0]


def path_js_from_logits(student_logits: Any, *, teacher_logits: Any) -> Any:
    return tokenwise_js_from_logits(student_logits, teacher_logits)


def teacher_state_weights(base_logp: Any, revision_logp: Any, *, chunk: int = 64) -> Any:
    """Frozen token importance from two task states on the same answer prefix."""

    import torch

    values = []
    with torch.no_grad():
        for start in range(0, base_logp.shape[0], chunk):
            left = base_logp[start : start + chunk].float()
            right = revision_logp[start : start + chunk].float()
            mixture = torch.logaddexp(left, right) - math.log(2.0)
            values.append(0.5 * (
                (left.exp() * (left - mixture)).sum(-1)
                + (right.exp() * (right - mixture)).sum(-1)
            ))
    return torch.cat(values).clamp_min(0)


def weighted_forward_kl(
    student_logits: Any,
    teacher_logp: Any,
    *,
    weights: Any | None = None,
    chunk: int = 64,
) -> Any:
    """Correct-state KL(T || S), uniform or weighted without length dilution."""

    import torch

    if weights is None:
        weights = torch.ones(student_logits.shape[0], device=student_logits.device)
    weights = weights.detach()
    values = []
    for start in range(0, student_logits.shape[0], chunk):
        target = teacher_logp[start : start + chunk].detach().float()
        student = torch.log_softmax(student_logits[start : start + chunk].float(), -1)
        divergence = (target.exp() * (target - student)).sum(-1)
        values.append((weights[start : start + chunk] * divergence).sum())
    return torch.stack(values).sum() / weights.sum().clamp_min(1.0)


def response_prefix_forward_kl(
    student_logits: Any,
    teacher_logp: Any,
    *,
    max_tokens: int,
) -> Any:
    """Teacher-to-Student KL on the start of one Student-generated response.

    The response tokens still come from the on-policy Student rollout.  Limiting
    the auxiliary to the first few positions prevents long answers from diluting
    the signal that selects the response form and entry point.
    """

    if max_tokens < 1:
        raise ValueError("response-prefix KL requires at least one token")
    if student_logits.shape[0] != teacher_logp.shape[0]:
        raise ValueError("Teacher and Student response lengths must match")
    tokens = min(max_tokens, int(student_logits.shape[0]))
    return weighted_forward_kl(
        student_logits[:tokens],
        teacher_logp[:tokens],
    )


def response_prefix_chunk_weight(
    *,
    response_tokens: int,
    chunk_start: int,
    chunk_tokens: int,
    max_prefix_tokens: int,
) -> tuple[int, float]:
    """Selected token count and path-level mean weight for one response chunk."""

    if min(response_tokens, chunk_tokens, max_prefix_tokens) < 1 or chunk_start < 0:
        raise ValueError("response-prefix chunk sizes must be positive")
    selected = min(
        max(max_prefix_tokens - chunk_start, 0),
        chunk_tokens,
    )
    denominator = min(max_prefix_tokens, response_tokens)
    return selected, selected / denominator


def paired_path_js(left_logits: Any, right_logits: Any) -> Any:
    """Symmetric JS between two trainable views of the same response prefix."""

    import torch

    if left_logits.shape != right_logits.shape:
        raise ValueError(
            f"paired logits must have the same shape: "
            f"{left_logits.shape} != {right_logits.shape}"
        )
    right_logp = torch.log_softmax(right_logits.float(), dim=-1)
    return tokenwise_js(left_logits, right_logp)


def state_teacher_messages(
    row: dict[str, Any], instruction: str = "", *, condition: str | None = None,
    include_verified_reference: bool = False,
) -> list[dict[str, str]]:
    view = row.get("teacher_view_by_condition", {}).get(condition, row["teacher_view"])
    if include_verified_reference:
        reference = row.get("verified_continuation")
        if row.get("task") != "code" or not isinstance(reference, str) or not reference.strip():
            raise ValueError("verified-reference Teacher requires a verified Code response")
        if condition is not None:
            if condition not in {"clean", "neutral", "discussed", "revision"}:
                raise ValueError("unknown condition for verified-reference Teacher")
            expected_state = "revision" if condition == "revision" else "base"
            if row.get("state") != expected_state:
                raise ValueError("verified reference does not match the active condition state")
        view = (
            f"{view}\n\nVerified reference solution for this task:\n{reference}\n\n"
            "Use this verified solution to understand the required interface and algorithm. "
            "Produce a correct solution to the task above, following its current requirements."
        )
    messages = [
        {"role": "system", "content": str(row["teacher_system"])},
        {"role": "user", "content": str(view)},
    ]
    instruction = instruction.strip()
    if instruction:
        messages[0]["content"] = f'{messages[0]["content"].rstrip()}\n\n{instruction}'
    return messages
