"""Server-Sent Events for streamed answers, and the bounded pool they are written on."""

from __future__ import annotations

import asyncio
import contextvars
import json
import threading
from collections.abc import AsyncIterator, Callable
from concurrent.futures import Future, ThreadPoolExecutor

from pydantic import BaseModel

STREAM_TIMEOUT_SECONDS = 180.0
"""The whole stream, after which the connection is closed whatever its state."""


class ExecutorBusyError(Exception):
    """Every thread is writing an answer and the queue is full."""


class BoundedExecutor:
    """Runs streamed answers off the request's event loop. Each holds a thread while the model writes,
    so ``workers`` bounds how many stream at once; past ``queue`` waiting, a stream is refused rather
    than left waiting. Tasks run with the submitter's context (current trace)."""

    def __init__(self, workers: int = 32, queue: int = 64) -> None:
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="chat-stream")
        self._slots = threading.BoundedSemaphore(workers + queue)

    def submit(self, task: Callable[[], None]) -> Future[None]:
        if not self._slots.acquire(blocking=False):
            raise ExecutorBusyError
        context = contextvars.copy_context()
        try:
            future = self._pool.submit(context.run, task)
        except BaseException:
            self._slots.release()
            raise
        future.add_done_callback(lambda _: self._slots.release())
        return future

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


class Events:
    """One caller's event stream. Sends come from the answer's thread; once the caller has gone, they
    are dropped rather than raised, so a disconnect never fails the answer flow."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._queue: asyncio.Queue[tuple[str, str] | None] = asyncio.Queue()
        self.gone = False

    def send(self, event: str, body: BaseModel) -> None:
        if self.gone:
            return
        self._put((event, json.dumps(body.model_dump(), ensure_ascii=False)))

    def finish(self, event: str, body: BaseModel) -> None:
        self.send(event, body)
        self._put(None)

    def _put(self, item: tuple[str, str] | None) -> None:
        try:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, item)
        except RuntimeError:  # the event loop has closed
            self.gone = True

    async def stream(self, timeout: float = STREAM_TIMEOUT_SECONDS) -> AsyncIterator[str]:
        deadline = self._loop.time() + timeout
        try:
            while (remaining := deadline - self._loop.time()) > 0:
                try:
                    item = await asyncio.wait_for(self._queue.get(), remaining)
                except TimeoutError:
                    return
                if item is None:
                    return
                event, data = item
                yield f"event: {event}\ndata: {data}\n\n"
        finally:
            self.gone = True
