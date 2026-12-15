"""异步 OpenAI 兼容聊天客户端（改编自 psycheval GPT5ChatClient）。

在原客户端基础上：
- 支持本地 vLLM 与 OpenRouter 双后端（由 ModelSpec 决定 base_url / api_key）；
- 剥离 ``<think>...</think>`` 思考段 + Markdown 代码围栏，保证严格 JSON 可解析；
- 对 vLLM 注入 ``chat_template_kwargs={"enable_thinking": False}`` 从源头关思考，
  对 OpenRouter 注入 ``reasoning={"exclude": True}``；
- 预留音频入参 ``audio_path``（本期不启用，仅留接口）。
"""

from __future__ import annotations

import asyncio
import os
import random
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)
from tenacity import (
    retry,
    retry_if_exception,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from omnieval.config import ModelSpec
from omnieval.modalities.provider_pin import DEFAULT_OPENROUTER_PROVIDERS, pinned_provider  # noqa: F401

def _is_retryable_status(exc: Exception) -> bool:
    return isinstance(exc, APIStatusError) and (exc.status_code == 429 or 500 <= exc.status_code < 600)


_RETRY_COND = retry_if_exception_type(
    (RateLimitError, APIConnectionError, APITimeoutError)
) | retry_if_exception(_is_retryable_status)


class EmptyModelResponseError(RuntimeError):
    """模型调用成功但正文为空。"""


# 空正文的总尝试次数（含首次）。2026-11-10 实测：OpenRouter deepseek-v4-flash（GMICloud 承接）
# 偶发把全部输出花在被排除的推理上、正文为空且 finish_reason=stop，同一请求重放 4 次中 1 次为空；
# 原先 3 次曾连续落空并中止正式疗程。
EMPTY_BODY_ATTEMPTS = 5


from .audio import audio_content_part


def user_message(text: str, audio_path: Optional[str] = None, audio_format: str = "mp3") -> Dict[str, Any]:
    """构造 user 消息；给了 audio_path 则按 OpenAI input_audio content-part 注入音频（预留接口）。"""
    if not audio_path:
        return {"role": "user", "content": text}
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": text},
            audio_content_part(audio_path, audio_format),
        ],
    }


# Provider pinning lives in provider_pin (shared with the run identity).
_pinned_provider = pinned_provider

# Environment lists that change what is sent for a model. Their values are bound into the
# dialogue-generation identity (``omnieval.versioning.dynamic``) whenever they are set.
REQUEST_ENV_LISTS = ("OMNI_THINKING_MODELS", "OMNI_NO_TEMPERATURE_MODELS")


def _env_model_list(name: str) -> frozenset:
    return frozenset(m.strip() for m in os.environ.get(name, "").split(",") if m.strip())


class ChatClient:
    def __init__(
        self,
        spec: ModelSpec,
        *,
        max_concurrency: int = 16,
        rps: Optional[float] = None,
        timeout: float = 300.0,
        enable_thinking: bool = False,
        reasoning_off: bool = True,
        stream: bool = False,
        max_tokens: Optional[int] = None,
        thinking_env_override: bool = True,
    ) -> None:
        if max_concurrency <= 0:
            raise ValueError("max_concurrency 必须 > 0")
        self.spec = spec
        self.model = spec.model
        self.backend = spec.backend
        self.enable_thinking = enable_thinking
        self.reasoning_off = reasoning_off
        # Receive the completion as a stream and join the deltas here. Needed for gateways whose
        # non-streamed body is not the model's text (2026-11-17: the Baidu AI gateway inserts
        # newlines at chunk boundaries of Gemini answers, also inside JSON strings).
        self.stream = stream
        # 2026-11-24: output cap per request. None sends no max_tokens (provider default, unchanged
        # behaviour). The Baidu gateway caps Claude at 8192 output tokens by default, which cut the
        # course ClientProfile JSON (~10k tokens by session 6) and ended the voice warmup in state_error.
        if max_tokens is not None and (type(max_tokens) is not int or max_tokens <= 0):
            raise ValueError("max_tokens must be a positive integer or None")
        self.max_tokens = max_tokens
        self._timeout = timeout
        # Read once: a client sends the same request shape for its whole life, whatever happens
        # to the process environment later.
        # 1120 ：OMNI_THINKING_MODELS 里的千帆模型显式开思考（千帆不传时默认开，reasoning_off 会显式关）。
        # ``thinking_env_override=False`` is for callers whose config states thinking explicitly
        # (aux/supervisor blocks): there the config wins.
        self._force_thinking = (thinking_env_override and spec.backend == "baidu"
                                and spec.model in _env_model_list("OMNI_THINKING_MODELS"))
        # 1118：gpt-6.1-sol 等只接受默认温度（传 0.6 报 400）。名单内的模型不传 temperature，用服务端默认值；
        # 名单用逗号分隔的模型名（不含 bxai/ 前缀）。
        self._omit_temperature = spec.model in _env_model_list("OMNI_NO_TEMPERATURE_MODELS")
        # 2026-11-19 千帆 bce-v3 key 要带 appid 头，否则 401 invalid_appId。Only ``qianfan/`` specs
        # use that key: the Baidu AI gateway and legacy Qianfan routes share the "baidu" backend
        # but authenticate with other keys and must not carry this app's id.
        appid = os.environ.get("QIANFAN_APPID") if spec.raw.startswith("qianfan/") else None
        self._sdk = AsyncOpenAI(
            api_key=spec.api_key or "EMPTY",
            base_url=spec.base_url,
            timeout=timeout,
            max_retries=0,
            default_headers={"appid": appid} if appid else None,
        )
        self._sem = asyncio.Semaphore(max_concurrency)
        self._closed = False
        # Best-effort accounting from OpenAI-compatible response.usage.  This is
        # deliberately provider-reported (OpenRouter includes ``cost``; local
        # vLLM commonly reports tokens only) and never estimates a price.
        self.last_usage: Any = None
        self.last_usage_dict: Dict[str, Any] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
        }
        self.total_usage: Dict[str, Any] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
            "requests": 0,
        }
        self._limiter = None
        if rps:
            try:
                from aiolimiter import AsyncLimiter  # 可选依赖

                self._limiter = AsyncLimiter(max_rate=rps, time_period=1.0)
            except Exception:
                self._limiter = None

    async def __aenter__(self) -> "ChatClient":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._closed:
            return
        close_fn = getattr(self._sdk, "aclose", None)
        if callable(close_fn):
            await close_fn()
        self._closed = True

    @staticmethod
    def clean(text: str) -> str:
        """剥离思考段与代码围栏，返回可解析正文。"""
        from .text import clean_response

        return clean_response(text)

    def _extra_body(self) -> Optional[Dict[str, Any]]:
        eb: Dict[str, Any] = {}
        if (self.backend == "vllm" and not self.enable_thinking
                and "omni" not in (self.model or "").lower()):
            # Qwen3-Omni（vLLM-Omni 0.18）模板在多轮上下文 + enable_thinking=False
            # 下必然渲染坏、输出空正文（实测单变量复现）；omni 无思考模式，跳过注入。
            eb["chat_template_kwargs"] = {"enable_thinking": False}
        if self.backend == "openrouter" and self.reasoning_off:
            eb["reasoning"] = {"exclude": True}
        provider = _pinned_provider(self.model) if self.backend == "openrouter" else None
        if provider:
            eb["provider"] = {"order": [provider], "allow_fallbacks": False}
        if self._force_thinking:
            eb["thinking"] = {"type": "enabled"}
        elif self.backend == "baidu" and self.reasoning_off:
            eb["thinking"] = {"type": "disabled"}
        return eb or None

    async def chat_message(
        self,
        messages: List[Dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_retries: int = 6,
        timeout: Optional[float] = None,
    ) -> Dict[str, str]:
        """Raw assistant message: ``{"content", "reasoning_content"}`` without cleaning.

        For counselors whose own history must keep the think block (course
        protocol, ``history_raw``). Usage accounting is identical to ``chat_text``.
        """
        def _pick(response: Any) -> Optional[Dict[str, str]]:
            for choice in response.choices:
                message = getattr(choice, "message", None)
                if message is None:
                    continue
                content = message.content or ""
                reasoning = getattr(message, "reasoning_content", "") or ""
                if content.strip() or reasoning.strip():
                    return {"content": content, "reasoning_content": reasoning}
            return None

        response = await self._complete(messages, response_format=None, temperature=temperature,
                                        max_retries=max_retries, timeout=timeout,
                                        accept=lambda r: _pick(r) is not None)
        picked = _pick(response)
        if picked is None:
            raise EmptyModelResponseError("模型返回空正文")
        return picked

    async def _complete(
        self,
        messages: List[Dict[str, Any]],
        *,
        response_format: Optional[Dict[str, Any]],
        temperature: float,
        max_retries: int,
        timeout: Optional[float],
        accept: Any,
    ) -> Any:
        @retry(
            retry=_RETRY_COND,
            stop=stop_after_attempt(max_retries),
            wait=wait_random_exponential(min=1, max=30),
            reraise=True,
        )
        async def _call(seed: Optional[int] = None):
            if self._closed:
                raise RuntimeError("ChatClient 已关闭")
            if self._limiter is not None:
                async with self._limiter:
                    pass
            async with self._sem:
                kwargs: Dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": temperature,
                    "timeout": timeout or self._timeout,
                }
                if self.max_tokens is not None:
                    kwargs["max_tokens"] = self.max_tokens
                if seed is not None:
                    # 空正文重试路径：扰动采样种子，避免服务端对相同请求
                    # 确定性地复现同一个空响应（如 vLLM per-prompt seed）。
                    kwargs["seed"] = seed
                    kwargs["temperature"] = min(1.0, temperature + 0.1)
                if self._omit_temperature:
                    kwargs.pop("temperature", None)
                if response_format is not None:
                    kwargs["response_format"] = response_format
                extra_body = self._extra_body()
                if extra_body:
                    kwargs["extra_body"] = extra_body
                if self.stream:
                    return await _collect_stream(self._sdk, kwargs)
                return await self._sdk.chat.completions.create(**kwargs)

        # 空正文单独重试：偶发/种子确定性的空响应（如 vLLM-Omni 多段服务）
        # 不应直接杀死整个 session。重试带 seed 扰动。
        response = None
        for attempt in range(EMPTY_BODY_ATTEMPTS):
            response = await _call(seed=None if attempt == 0
                                   else random.randint(1, 2**31 - 1))
            self.last_usage = getattr(response, "usage", None)
            self.last_usage_dict = _normalize_usage(self.last_usage)
            self.total_usage["input_tokens"] += self.last_usage_dict["input_tokens"]
            self.total_usage["output_tokens"] += self.last_usage_dict["output_tokens"]
            self.total_usage["cost_usd"] = round(
                float(self.total_usage["cost_usd"]) + self.last_usage_dict["cost_usd"], 8
            )
            self.total_usage["requests"] += 1
            if not response.choices or not getattr(response.choices[0], "message", None):
                raise RuntimeError(f"模型返回结构异常: {response}")
            if accept(response):
                return response
        return response

    async def chat_text(
        self,
        messages: List[Dict[str, Any]],
        *,
        response_format: Optional[Dict[str, Any]] = None,
        temperature: float = 0.0,
        max_retries: int = 6,
        timeout: Optional[float] = None,
    ) -> str:
        def _pick(response: Any) -> str:
            # vLLM-Omni 等多段服务会返回多个 choice（文本/音频段各一），且偶发
            # 首个 choice 正文为空——遍历取第一个非空正文，而不是只看 choices[0]。
            for choice in response.choices:
                message = getattr(choice, "message", None)
                if message is None:
                    continue
                content = message.content or ""
                if not content:  # 某些思考模型把内容放进 reasoning_content
                    content = getattr(message, "reasoning_content", "") or ""
                text = self.clean(content)
                if text:
                    return text
            return ""

        response = await self._complete(messages, response_format=response_format, temperature=temperature,
                                        max_retries=max_retries, timeout=timeout,
                                        accept=lambda r: bool(_pick(r)))
        text = _pick(response)
        if text:
            return text
        raise EmptyModelResponseError("模型返回空正文")


async def _collect_stream(sdk: Any, kwargs: Dict[str, Any]) -> Any:
    """Run one streamed completion and return it in the shape of a non-streamed response."""
    content: List[str] = []
    reasoning: List[str] = []
    usage: Any = None
    stream = await sdk.chat.completions.create(**kwargs, stream=True, stream_options={"include_usage": True})
    async for chunk in stream:
        usage = getattr(chunk, "usage", None) or usage
        for choice in getattr(chunk, "choices", None) or []:
            if getattr(choice, "index", 0) != 0:
                continue
            delta = getattr(choice, "delta", None)
            if delta is None:
                continue
            content.append(getattr(delta, "content", None) or "")
            reasoning.append(getattr(delta, "reasoning_content", None) or "")
    message = SimpleNamespace(content="".join(content), reasoning_content="".join(reasoning))
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def _normalize_usage(raw: Any) -> Dict[str, Any]:
    """Normalize SDK/dict usage without guessing provider prices."""
    if raw is None:
        return {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    if isinstance(raw, dict):
        data = raw
    else:
        dump = getattr(raw, "model_dump", None)
        data = dump() if callable(dump) else {
            "prompt_tokens": getattr(raw, "prompt_tokens", 0),
            "input_tokens": getattr(raw, "input_tokens", 0),
            "completion_tokens": getattr(raw, "completion_tokens", 0),
            "output_tokens": getattr(raw, "output_tokens", 0),
            "cost": getattr(raw, "cost", 0),
        }
    return {
        "input_tokens": int(data.get("prompt_tokens") or data.get("input_tokens") or 0),
        "output_tokens": int(data.get("completion_tokens") or data.get("output_tokens") or 0),
        "cost_usd": float(data.get("cost") or data.get("cost_usd") or 0.0),
    }
