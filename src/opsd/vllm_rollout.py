"""Versioned vLLM generation with exact tokens for HF Student-prefix training."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import threading
import time

import httpx

from src.core import token_ids
from src.opsd.rollout import LocalModelChatClient


def file_sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class VLLMChatClient(LocalModelChatClient):
    """Keep the existing context-budget interface; vLLM schedules generation."""

    def __init__(self, tokenizer, *, base_url, base_model, max_model_len, timeout=600, transport=None):
        self._tokenizer = tokenizer
        self._tokenizer_lock = threading.RLock()
        self._max_model_len = int(max_model_len)
        self._closed = False
        self._active = 0
        self._version_lock = threading.Lock()
        self._version = {"model": base_model, "completed_updates": 0, "adapter_sha256": None}
        self.model = base_model
        self.base_model = base_model
        self._http = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout, trust_env=False,
                                  transport=transport, limits=httpx.Limits(max_connections=128, max_keepalive_connections=64))

    def request(self, method, path, payload=None):
        response = self._http.request(method, path, json=payload)
        response.raise_for_status()
        if not response.content:
            return None
        if "application/json" in response.headers.get("content-type", ""):
            return response.json()
        return response.text

    def check_route(self, model, *, adapter_path=None):
        routes = self.request("GET", "/v1/models")["data"]
        route = next((row for row in routes if row["id"] == model), None)
        if route is None:
            raise RuntimeError(f"Missing vLLM route: {model}")
        if adapter_path is None:
            if route["max_model_len"] != self._max_model_len:
                raise RuntimeError(f"Incompatible vLLM context limit: {model}")
        else:
            base_route = next((row for row in routes if row["id"] == self.base_model), None)
            if base_route is None or base_route["max_model_len"] != self._max_model_len or route.get("max_model_len") not in {None, self._max_model_len}:
                raise RuntimeError("LoRA route has no compatible Base context limit")
            if Path(route["root"]).resolve() != Path(adapter_path).resolve() or route["parent"] != self.base_model:
                raise RuntimeError("vLLM route points to a different adapter")
        return route

    def select_version(self, version):
        with self._version_lock:
            if self._active:
                raise RuntimeError("Cannot change Student weights while generation requests are active")
            self._version = dict(version)
            self.model = version["model"]

    def generate(self, messages, *, max_tokens, temperature=0, top_p=1.0, seed=0):
        with self._version_lock:
            if self._closed:
                raise RuntimeError("VLLMChatClient is closed")
            version = dict(self._version)
            self._active += 1
        try:
            messages = deepcopy(messages)
            with self._tokenizer_lock:
                prompt_ids = token_ids(self._tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, enable_thinking=False))
            available = self._max_model_len - len(prompt_ids)
            if available < 1:
                raise ValueError("chat prompt exhausts the configured context window")
            effective = min(max_tokens, available)
            # Submit the already-rendered HF IDs directly.  Besides avoiding
            # duplicate tokenization, this keeps the generated continuation on
            # exactly the same prefix that the training objective consumes.
            payload = {"model": version["model"], "prompt": prompt_ids, "max_tokens": effective,
                       "temperature": temperature, "top_p": top_p, "seed": seed,
                       "return_token_ids": True}
            result = self.request("POST", "/v1/completions", payload)
            if result["model"] != version["model"]:
                raise RuntimeError("vLLM served a different Student weight version")
            if len(result["choices"]) != 1:
                raise RuntimeError("Expected exactly one Student completion")
            choice = result["choices"][0]
            answer_ids = choice.get("token_ids")
            if choice.get("prompt_token_ids") != prompt_ids:
                raise RuntimeError("vLLM and HF prompt token IDs differ")
            if not isinstance(answer_ids, list) or not answer_ids or any(type(token) is not int for token in answer_ids):
                raise RuntimeError("vLLM did not return exact completion token IDs")
            if len(answer_ids) > effective or choice["finish_reason"] not in {"stop", "length"}:
                raise RuntimeError("Invalid vLLM completion length or finish reason")
            response = choice.get("text") or ""
            with self._tokenizer_lock:
                decoded = self._tokenizer.decode(answer_ids, skip_special_tokens=True).strip()
            if decoded != response.strip():
                raise RuntimeError("vLLM response text does not match its returned token IDs")
            if result["usage"]["prompt_tokens"] != len(prompt_ids) or result["usage"]["completion_tokens"] != len(answer_ids):
                raise RuntimeError("vLLM token accounting differs from exact token IDs")
            usage = {"prompt_tokens": len(prompt_ids), "completion_tokens": len(answer_ids),
                     "total_tokens": len(prompt_ids) + len(answer_ids), "completion_token_ids": answer_ids,
                     "generation_messages": messages, "temperature": temperature, "top_p": top_p, "seed": seed,
                     "finish_reason": choice["finish_reason"], "generation_cache": "vllm",
                     "max_model_len": self._max_model_len, "requested_max_tokens": max_tokens,
                     "effective_max_tokens": effective, "enable_thinking": False,
                     "generation_backend": "vllm", "student_weight_version": version,
                     "prompt_token_ids_sha256": hashlib.sha256(json.dumps(prompt_ids).encode()).hexdigest()}
            if effective != max_tokens:
                usage["context_window_adjusted"] = True
            return decoded, usage
        finally:
            with self._version_lock:
                self._active -= 1

    def close(self):
        with self._version_lock:
            if self._active:
                raise RuntimeError("Cannot close vLLM client while requests are active")
            self._closed = True
        self._http.close()


class VLLMAdapterPublisher:
    """Publish immutable adapter files under a fresh route for every update."""

    def __init__(self, client, output, *, keep_last_adapters=None):
        self.client = client
        self.output = Path(output).resolve()
        if keep_last_adapters is not None and (
            type(keep_last_adapters) is not int or keep_last_adapters < 1
        ):
            raise ValueError("keep_last_adapters must be a positive integer or null")
        self.keep_last_adapters = keep_last_adapters
        self.run_id = hashlib.sha256(str(self.output).encode()).hexdigest()[:12]
        self.previous_route = None
        self.published_paths = []

    def publish(self, model, completed_updates, *, trainable_sha256=None):
        started = time.monotonic()
        destination = self.output / "generation_adapters" / f"step-{completed_updates:05d}"
        temporary = destination.with_name(destination.name + ".incomplete")
        if destination.exists() or temporary.exists():
            raise RuntimeError("Adapter step already exists; refusing to overwrite served weights")
        temporary.mkdir(parents=True)
        model.save_pretrained(temporary, selected_adapters=["default"])
        weights_hash = file_sha256(temporary / "adapter_model.safetensors")
        config_hash = file_sha256(temporary / "adapter_config.json")
        temporary.rename(destination)
        name = f"opsd-{self.run_id}-step-{completed_updates:05d}-{weights_hash[:12]}"
        self.client.request("POST", "/v1/load_lora_adapter", {"lora_name": name, "lora_path": str(destination)})
        self.client.check_route(name, adapter_path=destination)
        if self.previous_route is not None:
            self.client.request("POST", "/v1/unload_lora_adapter", {"lora_name": self.previous_route})
        self.previous_route = name
        self.published_paths.append(destination)
        deleted_paths = []
        if self.keep_last_adapters is not None:
            adapter_root = (self.output / "generation_adapters").resolve()
            while len(self.published_paths) > self.keep_last_adapters:
                stale = self.published_paths.pop(0).resolve()
                if stale.parent != adapter_root or not stale.name.startswith("step-"):
                    raise RuntimeError(f"refusing to remove unexpected adapter path: {stale}")
                shutil.rmtree(stale)
                deleted_paths.append(str(stale))
        version = {"model": name, "completed_updates": completed_updates, "adapter_sha256": weights_hash,
                   "adapter_config_sha256": config_hash, "adapter_path": str(destination),
                   "trainable_sha256": trainable_sha256,
                   "keep_last_adapters": self.keep_last_adapters,
                   "deleted_adapter_paths": deleted_paths,
                   "publish_seconds": time.monotonic() - started}
        with (self.output / "vllm_weight_versions.jsonl").open("a") as handle:
            handle.write(json.dumps(version) + "\n")
        return version


def synchronize_vllm_adapter(client, publisher, model, *, completed_updates, rank, world_size, distributed):
    """No rank can start the next rollout before rank 0 publishes its weights."""
    if world_size > 1:
        distributed.barrier()
    import torch

    fingerprint = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            fingerprint.update(name.encode())
            fingerprint.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    fingerprint = fingerprint.hexdigest()
    if world_size > 1:
        fingerprints = [None] * world_size
        distributed.all_gather_object(fingerprints, fingerprint)
        if len(set(fingerprints)) != 1:
            raise RuntimeError("Training ranks have different Student weights")
    packet = [None]
    if rank == 0:
        try:
            packet[0] = {"version": publisher.publish(model, completed_updates, trainable_sha256=fingerprint)}
        except Exception as error:
            packet[0] = {"error": repr(error)}
    if world_size > 1:
        distributed.broadcast_object_list(packet, src=0)
    if "error" in packet[0]:
        raise RuntimeError(f"Student weight publication failed: {packet[0]['error']}")
    client.select_version(packet[0]["version"])
    if world_size > 1:
        distributed.barrier()
    return packet[0]["version"]
