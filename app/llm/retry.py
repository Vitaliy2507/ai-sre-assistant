from collections.abc import Awaitable, Callable
from random import uniform

import anyio

from .client import LLMClient, LLMConnectionError, LLMHTTPError, LLMRequest, LLMResponse


class RetryingLLMClient:
    """Retry explicitly transient provider failures within a single completion."""

    def __init__(
        self,
        client: LLMClient,
        *,
        max_retries: int,
        base_delay: float,
        max_delay: float,
        on_retry: Callable[[str], None],
        sleep: Callable[[float], Awaitable[None]] = anyio.sleep,
        jitter: Callable[[float, float], float] = uniform,
    ) -> None:
        self._client = client
        self._max_retries = max_retries
        self._base_delay = base_delay
        self._max_delay = max_delay
        self._on_retry = on_retry
        self._sleep = sleep
        self._jitter = jitter

    async def complete(self, request: LLMRequest) -> LLMResponse:
        retries = 0
        ceiling = self._base_delay
        while True:
            try:
                return await self._client.complete(request)
            except (LLMConnectionError, LLMHTTPError) as error:
                if retries >= self._max_retries:
                    raise
                minimum = 0.0
                reason = "connection"
                if isinstance(error, LLMHTTPError):
                    if error.status_code not in (429, 500, 502, 503, 504):
                        raise
                    reason = f"http_{error.status_code}"
                    if error.status_code in (429, 503) and error.retry_after is not None:
                        minimum = error.retry_after
                        if minimum > self._max_delay:
                            raise

            await self._sleep(max(minimum, self._jitter(0.0, ceiling)))
            ceiling = min(self._max_delay, ceiling * 2)
            retries += 1
            # A cancelled sleep never counts as a provider attempt.
            self._on_retry(reason)
