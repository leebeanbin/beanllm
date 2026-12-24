"""
Search Engines - 검색 엔진 베이스 및 re-export hub

Base: SearchEngine enum, BaseSearchEngine
Implementations:
- engine_google: GoogleSearch
- engine_bing: BingSearch
- engine_duckduckgo: DuckDuckGoSearch
"""

import time
from abc import ABC
from collections import OrderedDict
from enum import Enum
from typing import Any, Optional

from beanllm.domain.web_search.security import validate_url
from beanllm.domain.web_search.types import SearchResponse


class SearchEngine(Enum):
    """지원하는 검색 엔진"""

    GOOGLE = "google"
    BING = "bing"
    DUCKDUCKGO = "duckduckgo"


class BaseSearchEngine(ABC):
    """
    검색 엔진 베이스 클래스

    Mathematical Foundation:
        Information Retrieval as Function:
        search: Query → [Document]

        Ranked Retrieval:
        search: Query → [(Document, Score)]
        where Score = relevance(Query, Document)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        max_results: int = 10,
        timeout: int = 10,
        cache_ttl: int = 3600,
        validate_urls: bool = False,
        max_cache_size: int = 500,
    ):
        """
        Args:
            api_key: API 키 (필요한 경우)
            max_results: 최대 결과 수
            timeout: 요청 타임아웃 (초)
            cache_ttl: 캐시 유효 시간 (초)
            validate_urls: 검색 결과 URL 검증 여부 (기본: False, SSRF 방지)
            max_cache_size: 인메모리 캐시 최대 항목 수. 초과 시 가장 오래된 항목 제거.
        """
        self.api_key = api_key
        self.max_results = max_results
        self.timeout = timeout
        self.cache_ttl = cache_ttl
        self.validate_urls = validate_urls
        self._max_cache_size = max_cache_size
        # OrderedDict으로 삽입 순서 추적 → OOM 방지를 위한 LRU eviction
        self._cache: OrderedDict[str, tuple[SearchResponse, float]] = OrderedDict()

    def search(self, query: str, **kwargs: Any) -> SearchResponse:
        """
        검색 실행 (동기)

        Args:
            query: 검색 쿼리
            **kwargs: 엔진별 추가 옵션

        Returns:
            SearchResponse
        """
        raise NotImplementedError

    async def search_async(self, query: str, **kwargs: Any) -> SearchResponse:
        """
        검색 실행 (비동기)

        Args:
            query: 검색 쿼리
            **kwargs: 엔진별 추가 옵션

        Returns:
            SearchResponse
        """
        raise NotImplementedError

    def _get_from_cache(self, query: str) -> Optional[SearchResponse]:
        """캐시에서 조회"""
        if query in self._cache:
            response, timestamp = self._cache[query]
            if time.time() - timestamp < self.cache_ttl:
                return response
            else:
                del self._cache[query]
        return None

    def _save_to_cache(self, query: str, response: SearchResponse) -> None:
        """캐시에 저장. max_cache_size 초과 시 가장 오래된 항목 제거."""
        if query in self._cache:
            self._cache.move_to_end(query)
        self._cache[query] = (response, time.time())
        if len(self._cache) > self._max_cache_size:
            self._cache.popitem(last=False)

    def _validate_result_url(self, url: str) -> Optional[str]:
        """
        검색 결과 URL 검증 (SSRF 방지)

        Args:
            url: 검증할 URL

        Returns:
            검증된 URL (실패 시 None)
        """
        if not self.validate_urls:
            return url

        try:
            return validate_url(url)
        except ValueError as e:
            # URL 검증 실패 - 로그만 남기고 None 반환
            import logging

            logger = logging.getLogger(__name__)
            logger.warning(f"Search result URL validation failed: {url} - {e}")
            return None


# Re-exports from implementation modules
from beanllm.domain.web_search.engine_bing import BingSearch  # noqa: E402 - after the base classes (circular)
from beanllm.domain.web_search.engine_duckduckgo import DuckDuckGoSearch  # noqa: E402 - after the base classes (circular)
from beanllm.domain.web_search.engine_google import GoogleSearch  # noqa: E402 - after the base classes (circular)

__all__ = [
    "SearchEngine",
    "BaseSearchEngine",
    "GoogleSearch",
    "BingSearch",
    "DuckDuckGoSearch",
]
