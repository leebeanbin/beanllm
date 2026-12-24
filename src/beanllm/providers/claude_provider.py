"""
Claude Provider
Anthropic Claude API 통합 (최신 SDK 사용)
"""

from typing import Any, AsyncGenerator, Dict, List, Optional

# 선택적 의존성 - 지연 import
try:
    from anthropic import APIError, APITimeoutError, AsyncAnthropic
except ImportError:
    APIError = Exception  # type: ignore
    APITimeoutError = Exception  # type: ignore
    AsyncAnthropic = None  # type: ignore

from beanllm.decorators.provider_error_handler import provider_error_handler
from beanllm.utils.config import EnvConfig
from beanllm.utils.constants import (
    CLAUDE_DEFAULT_MAX_TOKENS,
    DEFAULT_MAX_RETRIES,
    DEFAULT_TEMPERATURE,
    HEALTH_CHECK_MAX_TOKENS,
)
from beanllm.utils.logging import get_logger
from beanllm.utils.resilience.retry import retry

from .base_provider import BaseLLMProvider, LLMResponse

logger = get_logger(__name__)


class ClaudeProvider(BaseLLMProvider):
    """Claude 제공자 (최신 SDK: messages.stream() 사용)"""

    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config or {})
        if AsyncAnthropic is None:
            raise ImportError(
                "anthropic package is required. Install it with: pip install anthropic"
            )

        api_key = EnvConfig.ANTHROPIC_API_KEY
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is required for Claude provider")

        # 타임아웃 설정 (5분)
        self.client = AsyncAnthropic(
            api_key=api_key,
            timeout=300.0,  # 5분 타임아웃
        )
        self.default_model = "claude-3-5-sonnet-20241022"

    # 스트리밍 재시도를 적용하지 않는 이유: 부분 출력이 이미 caller에게 전달된 후
    # generator를 처음부터 재시작하면 중복 출력이 발생함 — 재시도 책임은 호출자에게 있음
    @provider_error_handler(
        operation="stream_chat",
        api_error_types=(APITimeoutError, APIError),
        custom_error_message="Claude stream_chat API error",
    )
    async def stream_chat(
        self,
        messages: List[Dict[str, str]],
        model: str,
        system: Optional[str] = None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: Optional[int] = None,
    ) -> AsyncGenerator[str, None]:
        """
        스트리밍 채팅 (최신 SDK: messages.stream() 사용, 재시도 로직 포함)
        """
        # Rate Limiting (분산 또는 인메모리)
        await self._acquire_rate_limit(f"claude:{model or self.default_model}", cost=1.0)

        # Claude 메시지 형식 변환
        claude_messages = []
        for msg in messages:
            if msg["role"] == "user":
                claude_messages.append({"role": "user", "content": msg["content"]})
            elif msg["role"] == "assistant":
                claude_messages.append({"role": "assistant", "content": msg["content"]})

        # 최신 SDK: messages.stream() 사용
        stream_kwargs: Dict[str, Any] = {
            "model": model or self.default_model,
            "max_tokens": max_tokens or CLAUDE_DEFAULT_MAX_TOKENS,
            "temperature": temperature,
            "messages": claude_messages,
        }
        if system:  # the API rejects a null system prompt
            stream_kwargs["system"] = system
        async with self.client.messages.stream(**stream_kwargs) as stream:
            # text_stream을 통해 텍스트만 추출
            async for text in stream.text_stream:
                if text:
                    yield text

    @retry(max_retries=DEFAULT_MAX_RETRIES, retry_on=(APITimeoutError, APIError))
    @provider_error_handler(
        operation="chat",
        api_error_types=(APITimeoutError, APIError),
        custom_error_message="Claude API error",
    )
    async def chat(
        self,
        messages: List[Dict[str, str]],
        model: str,
        system: Optional[str] = None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: Optional[int] = None,
        thinking_budget: Optional[int] = None,
        stream_thinking: bool = True,
        **kwargs,
    ) -> LLMResponse:
        """일반 채팅 (비스트리밍, 재시도 로직 포함)"""
        await self._acquire_rate_limit(f"claude:{model or self.default_model}", cost=1.0)

        claude_messages = []
        for msg in messages:
            if msg["role"] in ["user", "assistant"]:
                claude_messages.append({"role": msg["role"], "content": msg["content"]})

        create_kwargs: Dict = {
            "model": model or self.default_model,
            "max_tokens": max_tokens or CLAUDE_DEFAULT_MAX_TOKENS,
            "messages": claude_messages,
        }
        if system:  # the API rejects a null system prompt
            create_kwargs["system"] = system

        if thinking_budget is not None:
            # Extended thinking — temperature must be 1 per Anthropic spec
            # (messages.create has no `betas` argument; extended thinking needs anthropic>=0.47)
            create_kwargs["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
        else:
            create_kwargs["temperature"] = temperature

        response = await self._call_with_circuit_breaker(
            self.client.messages.create, **create_kwargs
        )

        # Extract text content, optionally filtering <thinking> blocks
        text_parts = []
        for block in response.content:
            if hasattr(block, "type") and block.type == "thinking":
                if stream_thinking:
                    text_parts.append(f"<thinking>{block.thinking}</thinking>")
            elif hasattr(block, "text"):
                text_parts.append(block.text)

        return LLMResponse(
            content="".join(text_parts),
            model=response.model,
            usage={
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            },
        )

    async def list_models(self) -> List[str]:
        """사용 가능한 모델 목록"""
        return [
            # Claude 3 Series
            "claude-3-5-sonnet-20241022",  # Latest Sonnet 3.5
            "claude-3-5-haiku-20241022",  # Latest Haiku 3.5
            "claude-3-opus-20240229",  # Opus 3
            "claude-3-sonnet-20240229",  # Sonnet 3.0
            "claude-3-haiku-20240307",  # Haiku 3.0
            # Claude 4 Series (2025)
            "claude-opus-4",  # Opus 4
            "claude-sonnet-4",  # Sonnet 4
            "claude-haiku-4",  # Haiku 4
            # Claude 4.1 Series (2025)
            "claude-opus-4-1",  # Opus 4.1
            "claude-sonnet-4-1",  # Sonnet 4.1
            # Claude 4.5 Series (2025)
            "claude-opus-4-5",  # Opus 4.5 (with thinking/effort)
            "claude-sonnet-4-5",  # Sonnet 4.5 (with thinking)
            "claude-haiku-4-5",  # Haiku 4.5
            # Claude 4.6/4.7/4.8 Series (2026)
            "claude-sonnet-4-6",  # Sonnet 4.6
            "claude-haiku-4-5-20251001",  # Haiku 4.5 dated
            "claude-opus-4-8",  # Opus 4.8 (extended thinking)
        ]

    def is_available(self) -> bool:
        """사용 가능 여부"""
        return EnvConfig.ANTHROPIC_API_KEY is not None

    async def health_check(self) -> bool:
        """건강 상태 확인"""
        try:
            response = await self.client.messages.create(
                model=self.default_model,
                max_tokens=HEALTH_CHECK_MAX_TOKENS,
                messages=[{"role": "user", "content": "test"}],
            )
            block = response.content[0]
            return getattr(block, "text", None) is not None
        except Exception as e:
            logger.error(f"Claude health check failed: {e}")
            return False
