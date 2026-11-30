"""In-process async job manager + WebSocket event pub/sub channel."""

import asyncio
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List


class JobEventHub:
    """Thread-safe event broadcaster bridging worker threads to FastAPI WebSockets."""

    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=2)
        self._queues: Dict[str, List[tuple[asyncio.AbstractEventLoop, asyncio.Queue]]] = defaultdict(list)
        self._lock = threading.Lock()
        self._stop_events: Dict[str, threading.Event] = {}

    def submit(self, fn, *args, **kwargs):
        return self._executor.submit(fn, *args, **kwargs)

    def get_stop_event(self, job_id: str) -> threading.Event:
        with self._lock:
            ev = self._stop_events.get(job_id)
            if ev is None:
                ev = threading.Event()
                self._stop_events[job_id] = ev
            return ev

    def request_stop(self, job_id: str) -> None:
        with self._lock:
            ev = self._stop_events.get(job_id)
            if ev is not None:
                ev.set()

    def subscribe(self, channel: str, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=256)
        with self._lock:
            self._queues[channel].append((loop, q))
        return q

    def unsubscribe(self, channel: str, q: asyncio.Queue) -> None:
        with self._lock:
            self._queues[channel] = [(lp, item) for (lp, item) in self._queues[channel] if item is not q]

    def publish(self, channel: str, payload: Dict[str, Any]) -> None:
        with self._lock:
            subscribers = list(self._queues.get(channel, []))
        for loop, q in subscribers:
            if not loop.is_closed():
                loop.call_soon_threadsafe(self._safe_put, q, payload)

    @staticmethod
    def _safe_put(q: asyncio.Queue, payload: Dict[str, Any]) -> None:
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(payload)
        except asyncio.QueueFull:
            pass


job_hub = JobEventHub()
