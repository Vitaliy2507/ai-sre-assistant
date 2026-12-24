import asyncio
from collections import OrderedDict
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from time import monotonic

from prometheus_client import CollectorRegistry, Counter, Gauge

from app.agent import InvestigationRequest
from app.alertmanager import Alert, Key, Notification, Summary
from app.config import Settings
from app.investigation_metrics import Investigator

Factory = Callable[[], AbstractAsyncContextManager[Investigator]]


class WebhookTelemetry:
    def __init__(self, registry: CollectorRegistry):
        self.requests = Counter("ai_alertmanager_requests_total", "Webhook deliveries.",
                                ["outcome"], registry=registry)
        self.alerts = Counter("ai_alertmanager_alerts_total", "Delivered alerts.",
                              ["outcome"], registry=registry)
        self.depth = Gauge("ai_investigation_queue_depth", "Waiting investigations.", registry=registry)
        self.active = Gauge("ai_investigation_active_workers", "Busy workers.", registry=registry)
        self.rejections = Counter("ai_investigation_queue_rejections_total", "Rejected batches.",
                                  ["reason"], registry=registry)
        self.results = Counter("ai_background_investigations_total", "Background outcomes.",
                               ["outcome"], registry=registry)


class InvestigationQueue:
    def __init__(self, settings: Settings, metrics: WebhookTelemetry,
                 clock: Callable[[], float] = monotonic):
        self.metrics = metrics
        self.clock = clock
        self.queue: asyncio.Queue[tuple[Key, InvestigationRequest, Factory]] = asyncio.Queue(
            settings.max_investigation_queue_size
        )
        self.concurrency = settings.max_concurrent_investigations
        self.capacity = settings.investigation_dedup_capacity
        self.ttl = settings.investigation_dedup_ttl_seconds
        self.lock = asyncio.Lock()
        self.pending: set[Key] = set()
        self.completed: OrderedDict[Key, float] = OrderedDict()
        self.workers: list[asyncio.Task] = []
        self.closing = False

    async def submit(self, notification: Notification, factory: Factory) -> Summary:
        summary = Summary()
        async with self.lock:
            now = self.clock()
            while self.completed and next(iter(self.completed.values())) <= now:
                self.completed.popitem(last=False)

            batch: dict[Key, Alert] = {}
            for alert in notification.alerts:
                if notification.status != "firing" or not alert.eligible():
                    summary.ignored += 1
                    continue
                key = alert.key
                if key in self.pending or key in self.completed or key in batch:
                    summary.duplicate += 1
                else:
                    batch[key] = alert

            reason = None
            if self.closing or self.queue.qsize() + len(batch) > self.queue.maxsize:
                reason = "queue"
            elif len(self.pending) + len(self.completed) + len(batch) > self.capacity:
                reason = "dedup"

            if batch and reason:
                summary.rejected = len(batch)
                self.metrics.rejections.labels(reason).inc()
            else:
                # Prepare the entire group before mutating either queue or keys.
                jobs = [(key, alert.request(), factory) for key, alert in batch.items()]
                for job in jobs:
                    self.queue.put_nowait(job)
                    self.pending.add(job[0])
                summary.accepted = len(jobs)
                self.metrics.depth.set(self.queue.qsize())

        for outcome, count in summary.model_dump().items():
            self.metrics.alerts.labels(outcome).inc(count)
        return summary

    def start(self) -> None:
        self.workers = [asyncio.create_task(self._worker()) for _ in range(self.concurrency)]

    async def _worker(self) -> None:
        while not self.closing or not self.queue.empty():
            key, request, factory = await self.queue.get()
            self.metrics.depth.set(self.queue.qsize())
            self.metrics.active.inc()
            outcome = "exception"
            try:
                async with factory() as investigator:
                    result = await investigator.investigate(request)
                outcome = result.status.value
            except asyncio.CancelledError:
                outcome = "cancelled"
                if asyncio.current_task().cancelling():
                    raise
            except Exception:
                # Exception messages may contain raw provider data.
                outcome = "exception"
            finally:
                # No await here or inside admission's critical section. Completion
                # is atomic on the same event loop even during cancellation.
                self.pending.remove(key)
                self.completed[key] = self.clock() + self.ttl
                self.queue.task_done()
                self.metrics.active.dec()
                self.metrics.results.labels(outcome).inc()

    async def close(self, grace_seconds: float = 10) -> None:
        self.closing = True
        try:
            await asyncio.wait_for(self.queue.join(), timeout=grace_seconds)
        except TimeoutError:
            pass
        finally:
            for worker in self.workers:
                worker.cancel()
            await asyncio.gather(*self.workers, return_exceptions=True)
            while not self.queue.empty():
                key, _, _ = self.queue.get_nowait()
                self.pending.remove(key)
                self.queue.task_done()
                self.metrics.results.labels("cancelled").inc()
            self.metrics.depth.set(0)
