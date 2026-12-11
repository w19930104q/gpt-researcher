"""Ordered, replayable event streams for one research task.

A task has one monotonic event log.  Every subscriber receives the same event
objects in the same order.  Subscribers that join after work has started are
replayed from the beginning (or from a supplied sequence number), so ten
clients attached to one task cannot diverge because they connected at slightly
different times.

The broker is intentionally in-process and asyncio-only.  The WebSocket
manager owns the per-connection write queues; this module owns task identity,
sequence numbers, history, and fan-out.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, AsyncIterator, Dict, Optional


class TaskStatus(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def error_info(error: BaseException | str | None) -> Dict[str, str]:
    if error is None:
        return {"type": "UnknownError", "message": "Unknown task failure"}
    if isinstance(error, BaseException):
        return {"type": type(error).__name__, "message": str(error) or type(error).__name__}
    return {"type": "TaskError", "message": str(error)}


@dataclass
class TaskSubscription:
    """A single client's live queue and resume position."""

    id: str
    task_id: str
    queue: asyncio.Queue[Dict[str, Any]] = field(default_factory=asyncio.Queue)
    after_seq: int = 0


@dataclass
class TaskStream:
    id: str
    request: Optional[Dict[str, Any]] = None
    status: TaskStatus = TaskStatus.WAITING
    sequence: int = 0
    runner_claimed: bool = False
    events: list[Dict[str, Any]] = field(default_factory=list)
    subscribers: Dict[str, TaskSubscription] = field(default_factory=dict)
    report_chunks: list[str] = field(default_factory=list)
    final_report: Optional[str] = None
    error: Optional[Dict[str, str]] = None
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)


class TaskEventBroker:
    """Assigns monotonic sequence numbers and fans events out to subscribers."""

    def __init__(self) -> None:
        self.tasks: Dict[str, TaskStream] = {}

    def create_task(
        self,
        task_id: Optional[str] = None,
        request: Optional[Dict[str, Any]] = None,
    ) -> TaskStream:
        task_id = str(task_id or uuid.uuid4().hex)
        task = TaskStream(id=task_id, request=request)
        self.tasks[task_id] = task
        return task

    def get_task(self, task_id: str) -> Optional[TaskStream]:
        return self.tasks.get(str(task_id))

    def get_or_create_task(
        self,
        task_id: Optional[str] = None,
        request: Optional[Dict[str, Any]] = None,
    ) -> TaskStream:
        task_id = str(task_id or uuid.uuid4().hex)
        task = self.get_task(task_id)
        if task is None:
            task = self.create_task(task_id, request=request)
        elif request is not None and task.request is None:
            task.request = request
        return task

    def claim_runner(self, task: TaskStream) -> bool:
        """Atomically choose the one command responsible for executing a task."""
        if task.runner_claimed:
            return False
        task.runner_claimed = True
        task.status = TaskStatus.RUNNING
        task.updated_at = utc_now_iso()
        return True

    def subscribe(
        self,
        task_id: str,
        after_seq: int = 0,
        *,
        create_if_missing: bool = False,
    ) -> TaskSubscription:
        task = self.get_or_create_task(task_id) if create_if_missing else self.get_task(task_id)
        if task is None:
            raise KeyError(f"Unknown task: {task_id}")

        try:
            resume_after = max(0, int(after_seq or 0))
        except (TypeError, ValueError):
            resume_after = 0

        subscription = TaskSubscription(
            id=uuid.uuid4().hex,
            task_id=task.id,
            after_seq=resume_after,
        )
        task.subscribers[subscription.id] = subscription

        # Replay before the caller can start the forwarder.  This method has no
        # await, so no live event can be assigned between the snapshot and the
        # subscription registration above.
        for event in task.events:
            if event.get("seq", 0) > resume_after:
                subscription.queue.put_nowait(event)
        return subscription

    def unsubscribe(self, subscription: TaskSubscription) -> None:
        task = self.get_task(subscription.task_id)
        if task is not None:
            task.subscribers.pop(subscription.id, None)

    async def publish(self, task_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        task = self.get_task(task_id)
        if task is None:
            raise KeyError(f"Unknown task: {task_id}")
        if not isinstance(payload, dict):
            payload = {"type": "message", "output": payload}

        task.sequence += 1
        event: Dict[str, Any] = {
            **payload,
            "task_id": task.id,
            "seq": task.sequence,
            "timestamp": utc_now_iso(),
        }
        # Canonical fields always win over caller-supplied values.
        event["task_id"] = task.id
        event["seq"] = task.sequence

        task.events.append(event)
        task.updated_at = event["timestamp"]

        if event.get("type") == "report" and isinstance(event.get("output"), str):
            task.report_chunks.append(event["output"])

        for subscription in list(task.subscribers.values()):
            subscription.queue.put_nowait(event)

        return event

    async def mark_succeeded(
        self,
        task_id: str,
        *,
        report: Optional[str] = None,
        result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        task = self._require_task(task_id)
        task.status = TaskStatus.SUCCEEDED
        if isinstance(report, str):
            task.final_report = report
        task.updated_at = utc_now_iso()
        return await self.publish(
            task_id,
            {
                "type": "task",
                "event": "task_succeeded",
                "status": TaskStatus.SUCCEEDED.value,
                "report": report if isinstance(report, str) else task.final_report,
                "result": result or {},
            },
        )

    async def mark_failed(
        self,
        task_id: str,
        error: BaseException | str | None,
        *,
        stage: Optional[str] = None,
    ) -> Dict[str, Any]:
        task = self._require_task(task_id)
        info = error_info(error)
        task.status = TaskStatus.FAILED
        task.error = info
        task.updated_at = utc_now_iso()
        return await self.publish(
            task_id,
            {
                "type": "error",
                "event": "task_failed",
                "status": TaskStatus.FAILED.value,
                "stage": stage,
                "output": f"Research task failed: {info['message']}",
                "error": info,
            },
        )

    def accumulated_report(self, task_id: str) -> str:
        task = self._require_task(task_id)
        return "".join(task.report_chunks)

    def _require_task(self, task_id: str) -> TaskStream:
        task = self.get_task(task_id)
        if task is None:
            raise KeyError(f"Unknown task: {task_id}")
        return task


class TaskEventBridge:
    """WebSocket-like object passed into the research pipeline.

    Existing agents and ``CustomLogsHandler`` only expect ``send_json``.  The
    bridge turns every legacy message into a sequenced broker event rather
    than writing directly to one browser socket.
    """

    def __init__(self, broker: TaskEventBroker, task_id: str) -> None:
        self.broker = broker
        self.task_id = str(task_id)

    async def send_json(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return await self.broker.publish(self.task_id, data)

    async def send_text(self, text: str) -> Dict[str, Any]:
        return await self.broker.publish(
            self.task_id,
            {"type": "text", "event": "text", "output": text},
        )


class StageContext:
    """Publish ``stage_start`` and a matching ``stage_end`` around work."""

    def __init__(
        self,
        broker: TaskEventBroker,
        task_id: str,
        stage: str,
        label: Optional[str] = None,
        *,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.broker = broker
        self.task_id = str(task_id)
        self.stage = stage
        self.label = label or stage.replace("_", " ").strip().title()
        self.metadata = metadata or {}
        self.start_event: Optional[Dict[str, Any]] = None
        self.end_event: Optional[Dict[str, Any]] = None

    async def __aenter__(self) -> "StageContext":
        self.start_event = await self.broker.publish(
            self.task_id,
            {
                "type": "stage",
                "event": "stage_start",
                "stage": self.stage,
                "stage_label": self.label,
                "status": TaskStatus.RUNNING.value,
                **self.metadata,
            },
        )
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> bool:
        if exc is None:
            self.end_event = await self.broker.publish(
                self.task_id,
                {
                    "type": "stage",
                    "event": "stage_end",
                    "stage": self.stage,
                    "stage_label": self.label,
                    "status": TaskStatus.SUCCEEDED.value,
                },
            )
        else:
            self.end_event = await self.broker.publish(
                self.task_id,
                {
                    "type": "stage",
                    "event": "stage_end",
                    "stage": self.stage,
                    "stage_label": self.label,
                    "status": TaskStatus.FAILED.value,
                    "error": error_info(exc),
                },
            )
        return False


class NullStageContext:
    async def __aenter__(self) -> "NullStageContext":
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> bool:
        return False


def resolve_event_target(websocket: Any) -> Optional[tuple[TaskEventBroker, str]]:
    """Find a broker bridge behind a pipeline websocket/log handler."""
    for candidate in (websocket, getattr(websocket, "websocket", None)):
        broker = getattr(candidate, "broker", None)
        task_id = getattr(candidate, "task_id", None)
        if isinstance(broker, TaskEventBroker) and task_id is not None:
            return broker, str(task_id)
    return None


def stage_context(
    websocket: Any,
    stage: str,
    label: Optional[str] = None,
    *,
    metadata: Optional[Dict[str, Any]] = None,
) -> Any:
    target = resolve_event_target(websocket)
    if target is None:
        return NullStageContext()
    broker, task_id = target
    return StageContext(broker, task_id, stage, label, metadata=metadata)


async def iter_subscription(subscription: TaskSubscription) -> AsyncIterator[Dict[str, Any]]:
    while True:
        event = await subscription.queue.get()
        if event is None:
            break
        yield event


# A process-wide default is useful for direct callers and tests that construct
# handlers without a WebSocketManager.  The FastAPI app's manager owns the
# broker used by the live /ws route.
default_task_broker = TaskEventBroker()
