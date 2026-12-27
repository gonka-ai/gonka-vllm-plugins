"""PoC callback sender with retry-until-stop and bounded buffer."""
import asyncio
import os
import time
from collections import deque
from typing import Any, Dict, List, Optional

import aiohttp

from vllm.logger import init_logger
from .data import Artifact

logger = init_logger(__name__)


def _artifact_payload(a) -> dict:
    d = {"nonce": a.nonce, "vector_b64": a.vector_b64}
    if a.k_points_steps is not None:
        d["k_points_steps"] = a.k_points_steps
    if getattr(a, "sph_values_steps", None):
        d["sph_values_steps"] = a.sph_values_steps
    return d

POC_CALLBACK_INTERVAL_SEC = float(os.environ.get("POC_CALLBACK_INTERVAL_SEC", "5"))
POC_CALLBACK_MAX_ARTIFACTS = int(os.environ.get("POC_CALLBACK_MAX_ARTIFACTS", "1000000"))
POC_CALLBACK_TIMEOUT_SEC = 10.0
POC_CALLBACK_RETRY_BACKOFF_SEC = 1.0
POC_CALLBACK_RETRY_MAX_BACKOFF_SEC = 30.0
POC_CALLBACK_MAX_RETRIES = int(os.environ.get("POC_CALLBACK_MAX_RETRIES", "10"))
POC_CALLBACK_MAX_CONCURRENT = int(os.environ.get("POC_CALLBACK_MAX_CONCURRENT", "10"))
POC_CALLBACK_QUEUE_SIZE = int(os.environ.get("POC_CALLBACK_QUEUE_SIZE", "10000"))


class CallbackSender:
    """Manages callback sending with retry and bounded buffer."""
    
    def __init__(
        self,
        callback_url: str,
        stop_event: asyncio.Event,
        k_dim: int = 12,
        max_artifacts: int = POC_CALLBACK_MAX_ARTIFACTS,
    ):
        self.callback_url = callback_url
        self.stop_event = stop_event
        self.k_dim = k_dim
        self.max_artifacts = max_artifacts
        
        self._buffer: deque[Artifact] = deque()
        self._metadata: Dict[str, Any] = {}
        self._pending: List[Artifact] = []
        # Largest batch to try next while a backlog is being worked off; None = everything buffered.
        self._batch_limit: Optional[int] = None
        self._task: Optional[asyncio.Task] = None
    
    def add_artifacts(self, artifacts: List[Artifact], metadata: Dict[str, Any]):
        """Add artifacts to buffer, dropping oldest if cap exceeded."""
        self._metadata = metadata
        for artifact in artifacts:
            self._buffer.append(artifact)
        
        while len(self._buffer) > self.max_artifacts:
            self._buffer.popleft()
    
    def clear(self):
        """Clear all buffered artifacts."""
        self._buffer.clear()
        self._pending = []
        self._batch_limit = None

    def _take_batch(self) -> List[Artifact]:
        n = len(self._buffer)
        if self._batch_limit is None or self._batch_limit >= n:
            self._batch_limit = None
        else:
            n = self._batch_limit
        return [self._buffer.popleft() for _ in range(n)]

    def _split_pending(self):
        """Halve the batch that failed and put its tail back at the head of the buffer.

        A callback has a fixed time to finish. Artifacts pile up while one fails, so
        without this the next one is larger still, and on a slow link it never fits
        that time again: nothing more is delivered until the round ends."""
        keep = max(1, len(self._pending) // 2)
        self._buffer.extendleft(reversed(self._pending[keep:]))
        self._pending = self._pending[:keep]
        self._batch_limit = keep

    def _payload(self, artifacts: List[Artifact]) -> Dict[str, Any]:
        return {
            **self._metadata,
            # decode PoC adds the sphere_k trajectory; the vector
            # window (poc_vector_artifacts/debug) adds sph_values_steps.
            # Absent fields leave no key, so prefill payloads stay
            # byte-unchanged.
            "artifacts": [_artifact_payload(a) for a in artifacts],
            "encoding": {"dtype": "f16", "k_dim": self.k_dim, "endian": "le"},
        }

    async def run(self):
        """Main sender loop - batches and sends with retry-until-stop."""
        last_send_time = time.time()
        backoff = POC_CALLBACK_RETRY_BACKOFF_SEC
        retry_attempt = 0
        
        async with aiohttp.ClientSession() as session:
            while not self.stop_event.is_set():
                await asyncio.sleep(0.1)
                
                current_time = time.time()
                should_send = (
                    (self._buffer or self._pending) and
                    (self._batch_limit is not None or
                     current_time - last_send_time >= POC_CALLBACK_INTERVAL_SEC)
                )
                
                if not should_send:
                    continue
                
                if not self._pending and self._buffer:
                    self._pending = self._take_batch()
                    retry_attempt = 0
                
                if self._pending:
                    retry_attempt += 1
                    send_start = time.monotonic()
                    success = await self._send_callback(session, self._payload(self._pending), retry_attempt)
                    if success:
                        if retry_attempt > 1:
                            logger.info(f"Callback to {self.callback_url} succeeded after {retry_attempt} attempts")
                        self._pending = []
                        # Grow only when twice as much would also have fit the timeout.
                        if (self._batch_limit is not None and
                                time.monotonic() - send_start < POC_CALLBACK_TIMEOUT_SEC / 2):
                            self._batch_limit *= 2
                        backoff = POC_CALLBACK_RETRY_BACKOFF_SEC
                        retry_attempt = 0
                        last_send_time = current_time
                    elif retry_attempt >= POC_CALLBACK_MAX_RETRIES:
                        n_artifacts = len(self._pending)
                        logger.error(f"Callback to {self.callback_url} failed after {retry_attempt} attempts, dropping {n_artifacts} artifacts")
                        self._pending = []
                        backoff = POC_CALLBACK_RETRY_BACKOFF_SEC
                        retry_attempt = 0
                        last_send_time = current_time
                    else:
                        if retry_attempt == 1 or retry_attempt % 10 == 0:
                            logger.warning(f"Callback to {self.callback_url} failed (attempt {retry_attempt}/{POC_CALLBACK_MAX_RETRIES}, next backoff {backoff:.1f}s)")
                        self._split_pending()
                        await asyncio.sleep(backoff)
                        backoff = min(backoff * 2, POC_CALLBACK_RETRY_MAX_BACKOFF_SEC)
    
    async def _send_callback(self, session: aiohttp.ClientSession, payload: Dict, attempt: int = 1) -> bool:
        """Send callback, return True on success."""
        try:
            async with session.post(
                f"{self.callback_url}/generated",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=POC_CALLBACK_TIMEOUT_SEC)
            ) as resp:
                if resp.status < 400:
                    logger.debug(f"Callback sent: {len(payload.get('artifacts', []))} artifacts")
                    return True
                return False
        except Exception:
            return False


class CallbackQueue:
    """Queue for reliable callback delivery with bounded concurrency."""

    def __init__(
        self,
        stop_event: asyncio.Event,
        max_concurrent: int = POC_CALLBACK_MAX_CONCURRENT,
        max_queue_size: int = POC_CALLBACK_QUEUE_SIZE,
    ):
        self.stop_event = stop_event
        self.max_concurrent = max_concurrent
        self.max_queue_size = max_queue_size

        self._queue: deque[tuple] = deque(maxlen=max_queue_size)
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._active_tasks: set[asyncio.Task] = set()
        self._worker_task: Optional[asyncio.Task] = None
        self._session: Optional[aiohttp.ClientSession] = None
        self._dropped_count = 0

    def enqueue(self, url: str, path: str, payload: Dict[str, Any]):
        """Add callback to queue. Drops oldest if queue is full."""
        was_full = len(self._queue) >= self.max_queue_size
        self._queue.append((url, path, payload))
        if was_full:
            self._dropped_count += 1
            if self._dropped_count == 1 or self._dropped_count % 100 == 0:
                logger.warning(f"Callback queue full, dropped {self._dropped_count} callbacks total")


    async def start(self):
        """Start the callback worker."""
        if self._worker_task is None or self._worker_task.done():
            self._session = aiohttp.ClientSession()
            self._worker_task = asyncio.create_task(self._worker_loop())
            logger.info(f"Callback queue started (max_concurrent={self.max_concurrent}, max_queue={self.max_queue_size})")

    async def stop(self):
        """Stop the callback worker and cleanup."""
        if self._worker_task and not self._worker_task.done():
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass

        for task in list(self._active_tasks):
            task.cancel()
        if self._active_tasks:
            await asyncio.gather(*self._active_tasks, return_exceptions=True)
        self._active_tasks.clear()

        if self._session:
            await self._session.close()
            self._session = None

        remaining = len(self._queue)
        if remaining > 0:
            logger.warning(f"Callback queue stopped with {remaining} pending callbacks")
        self._queue.clear()

    async def _worker_loop(self):
        """Main worker loop - dispatches callbacks with bounded concurrency."""
        logger.info("Callback worker loop starting")
        try:
            while not self.stop_event.is_set():
                self._active_tasks = {t for t in self._active_tasks if not t.done()}

                if not self._queue:
                    await asyncio.sleep(0.05)
                    continue

                if self._queue:
                    url, path, payload = self._queue.popleft()
                    task = asyncio.create_task(
                        self._send_with_retry(url, path, payload)
                    )
                    self._active_tasks.add(task)

        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Callback worker loop crashed: {e}", exc_info=True)
        logger.info("Callback worker loop exited")

    async def _send_with_retry(self, url: str, path: str, payload: Dict) -> bool:
        """Send callback with exponential backoff retry."""
        async with self._semaphore:
            backoff = POC_CALLBACK_RETRY_BACKOFF_SEC
            attempt = 0
            url_path = f"{url}/{path}"

            while attempt < POC_CALLBACK_MAX_RETRIES:
                attempt += 1
                if self.stop_event.is_set():
                    return False

                try:
                    async with self._session.post(
                        url_path,
                        json=payload,
                        timeout=aiohttp.ClientTimeout(total=POC_CALLBACK_TIMEOUT_SEC)
                    ) as resp:
                        if resp.status < 400:
                            if attempt > 1:
                                logger.info(f"Callback to {url_path} succeeded after {attempt} attempts")
                            return True
                        logger.warning(f"Callback to {url_path} HTTP {resp.status} (attempt {attempt}/{POC_CALLBACK_MAX_RETRIES})")
                except Exception as e:
                    logger.warning(f"Callback to {url_path} failed: {e} (attempt {attempt}/{POC_CALLBACK_MAX_RETRIES})")

                if attempt < POC_CALLBACK_MAX_RETRIES:
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, POC_CALLBACK_RETRY_MAX_BACKOFF_SEC)

            logger.error(f"Callback to {url_path} failed after {POC_CALLBACK_MAX_RETRIES} attempts, giving up")
            return False


_callback_queue: Optional[CallbackQueue] = None


def get_callback_queue(stop_event: asyncio.Event) -> CallbackQueue:
    """Get or create singleton callback queue."""
    global _callback_queue
    if _callback_queue is None:
        _callback_queue = CallbackQueue(stop_event)
    return _callback_queue


async def clear_callback_queue():
    """Stop and clear the callback queue singleton."""
    global _callback_queue
    if _callback_queue:
        await _callback_queue.stop()
        _callback_queue = None
