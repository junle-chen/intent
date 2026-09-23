from __future__ import annotations

import json
import os
import re
import time
from typing import Any
from urllib.request import Request, urlopen


_CONTEXT_LENGTH_ERROR_RE = re.compile(
    r"maximum context length is \d+ tokens.*requested \d+ output tokens",
    flags=re.IGNORECASE | re.DOTALL,
)

_OPENAI_REASONING_MODEL_PREFIXES = ("gpt-5.6-", "gemini-3.7-")


class ChatClient:
    """Small OpenAI-compatible chat client shared by construction and evaluation."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        timeout: float = 600,
        max_retries: int = 3,
        trust_env: bool = True,
        api_mode: str | None = None,
    ) -> None:
        from openai import OpenAI

        self.model = model
        requested_api_mode = os.environ.get("DYNAMIC_LIC_API_MODE", "")
        self.api_mode = api_mode if api_mode is not None else (
            requested_api_mode
            if self.model.startswith(_OPENAI_REASONING_MODEL_PREFIXES)
            else ""
        )
        base_url = base_url.rstrip("/")
        if base_url.endswith("/v1"):
            raise ValueError("base_url must be the service root without /v1")
        self.base_url = base_url
        client_kwargs: dict[str, Any] = {}
        if not trust_env:
            import httpx

            client_kwargs["http_client"] = httpx.Client(trust_env=False)
        self.client = OpenAI(
            api_key=api_key,
            base_url=f"{base_url}/v1",
            **client_kwargs,
        )
        self.timeout = timeout
        self.max_retries = max_retries

    def _available_completion_tokens(
        self, messages: list[dict[str, str]]
    ) -> int | None:
        """Return the exact vLLM completion budget for a chat-formatted prompt."""
        payload = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        ).encode("utf-8")
        request = Request(
            f"{self.base_url}/tokenize",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=min(self.timeout, 60)) as response:
            value = json.loads(response.read().decode("utf-8"))
        prompt_tokens = int(value["count"])
        max_model_len = int(value["max_model_len"])
        available = max_model_len - prompt_tokens
        return available if available > 0 else None

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float = 0,
        top_p: float = 1.0,
        seed: int = 0,
        response_format: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        contents, usage = self.generate_many(
            messages,
            max_tokens=max_tokens,
            samples=1,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            response_format=response_format,
        )
        usage["finish_reason"] = usage.pop("finish_reasons")[0]
        return contents[0], usage

    def generate_many(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        samples: int,
        temperature: float,
        top_p: float = 1.0,
        seed: int = 0,
        response_format: dict[str, Any] | None = None,
    ) -> tuple[list[str], dict[str, Any]]:
        if samples < 1:
            raise ValueError("samples must be positive")
        last_error: Exception | None = None
        effective_max_tokens = max_tokens
        format_kwargs = {"response_format": response_format} if response_format is not None else {}
        api_mode = getattr(self, "api_mode", "")
        max_attempts = 8 if api_mode == "openai_reasoning" else self.max_retries
        for attempt in range(max_attempts):
            try:
                if api_mode == "openai_reasoning":
                    request: dict[str, Any] = {
                        "model": self.model,
                        "messages": messages,
                        "max_completion_tokens": effective_max_tokens,
                        "reasoning_effort": os.environ.get(
                            "DYNAMIC_LIC_REASONING_EFFORT", "medium"
                        ),
                        "timeout": self.timeout,
                        **format_kwargs,
                    }
                    if samples != 1:
                        request["n"] = samples
                    response = self.client.chat.completions.create(**request)
                else:
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        temperature=temperature,
                        top_p=top_p,
                        max_tokens=effective_max_tokens,
                        n=samples,
                        seed=seed,
                        timeout=self.timeout,
                        **({} if api_mode == "openai" else {
                            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}
                        }),
                        **format_kwargs,
                    )
                choices = sorted(response.choices, key=lambda choice: choice.index)
                contents = [choice.message.content or "" for choice in choices]
                usage = response.usage
                result = {
                    "prompt_tokens": getattr(usage, "prompt_tokens", None),
                    "completion_tokens": getattr(usage, "completion_tokens", None),
                    "total_tokens": getattr(usage, "total_tokens", None),
                    "finish_reasons": [choice.finish_reason for choice in choices],
                    "samples": len(choices),
                    "temperature": temperature,
                    "top_p": top_p,
                    "seed": seed,
                }
                if api_mode == "openai_reasoning":
                    completion_details = getattr(
                        usage, "completion_tokens_details", None
                    )
                    result.update(
                        {
                            "api_mode": api_mode,
                            "reasoning_effort": os.environ.get(
                                "DYNAMIC_LIC_REASONING_EFFORT", "medium"
                            ),
                            "requested_temperature": temperature,
                            "temperature": None,
                            "top_p": None,
                            "seed": None,
                            "reasoning_tokens": getattr(
                                completion_details, "reasoning_tokens", None
                            ),
                        }
                    )
                elif api_mode == "openai":
                    result["api_mode"] = api_mode
                if effective_max_tokens != max_tokens:
                    result.update(
                        {
                            "context_window_adjusted": True,
                            "requested_max_tokens": max_tokens,
                            "effective_max_tokens": effective_max_tokens,
                        }
                    )
                return contents, result
            except Exception as error:
                last_error = error
                if api_mode != "openai" and _CONTEXT_LENGTH_ERROR_RE.search(str(error)):
                    try:
                        available = self._available_completion_tokens(messages)
                    except Exception:
                        available = None
                    if available is not None and available < effective_max_tokens:
                        effective_max_tokens = available
                        continue
                if attempt + 1 < max_attempts:
                    retry_after = None
                    response_error = getattr(error, "response", None)
                    if response_error is not None:
                        retry_after = response_error.headers.get("retry-after")
                    try:
                        delay = float(retry_after) if retry_after else 2**attempt
                    except (TypeError, ValueError):
                        delay = 2**attempt
                    time.sleep(min(60.0, max(1.0, delay)))
        assert last_error is not None
        raise RuntimeError(f"{type(last_error).__name__}: {last_error}") from last_error
