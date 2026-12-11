"""Contract tests for ordered, identical task event fan-out.

The end-to-end cases start the real FastAPI/Uvicorn WebSocket stack and open
ten independent ``websockets`` clients against one task id.  A deterministic
pipeline emits stage and report events, so these tests do not call an LLM or
the network.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from unittest.mock import AsyncMock

import pytest
import uvicorn
import websockets

from backend.server import app as app_module
from backend.server import server_utils
from backend.server.server_utils import parse_subscribe_message
from backend.server.event_stream import TaskEventBroker


# backend/server/app.py supports both ``backend.server.app`` (root Procfile)
# and ``server.app`` (backend/Procfile).  When imported as
# ``backend.server.app`` it still imports the bare ``server.*`` modules after
# adding backend/ to sys.path.  Patch the exact module used by the live route.
LIVE_SERVER_UTILS = sys.modules.get("server.server_utils", server_utils)
REPORT = "# Chapter 2\n\nThis is the complete report.\n"
REPORT_CHUNKS = ["# Chapter 2\n\n", "This is the ", "complete report.\n"]


@pytest.fixture
def live_ws_url(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = uvicorn.Config(
        app=app_module.app,
        host="127.0.0.1",
        port=0,
        log_level="error",
        lifespan="on",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="task-event-uvicorn", daemon=True)
    thread.start()

    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.started, "test WebSocket server did not start"
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"ws://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        if thread.is_alive():
            server.force_exit = True
            thread.join(timeout=5)


async def collect_until_terminal(websocket) -> list[dict]:
    messages: list[dict] = []
    while True:
        raw = await asyncio.wait_for(websocket.recv(), timeout=10)
        message = json.loads(raw)
        messages.append(message)
        if message.get("type") == "path" or message.get("event") == "task_failed":
            return messages


def sequence_summary(messages: list[dict]) -> list[tuple]:
    return [
        (
            message.get("seq"),
            message.get("type"),
            message.get("event"),
            message.get("stage"),
            message.get("status"),
            message.get("output") if message.get("type") == "report" else None,
        )
        for message in messages
    ]


async def open_clients(base_url: str, task_id: str, count: int = 10) -> list:
    query = f"/ws?task_id={task_id}&after_seq=0"
    return [await websockets.connect(base_url + query) for _ in range(count)]


async def close_clients(clients: list) -> None:
    await asyncio.gather(*(client.close() for client in clients), return_exceptions=True)


async def test_broker_fans_out_same_order_and_replays_history():
    broker = TaskEventBroker()
    broker.create_task("task-broker")
    subscribers = [broker.subscribe("task-broker") for _ in range(10)]

    events = [
        {"type": "task", "event": "task_started"},
        {"type": "stage", "event": "stage_start", "stage": "plan", "stage_label": "Plan"},
        {"type": "stage", "event": "stage_end", "stage": "plan", "status": "succeeded"},
        {
            "type": "stage",
            "event": "stage_start",
            "stage": "writing_chapter_2",
            "stage_label": "正在写第二章",
        },
        {"type": "report", "output": REPORT_CHUNKS[0]},
        {"type": "report", "output": REPORT_CHUNKS[1]},
        {"type": "report", "output": REPORT_CHUNKS[2]},
        {
            "type": "stage",
            "event": "stage_end",
            "stage": "writing_chapter_2",
            "status": "succeeded",
        },
        {"type": "path", "output": {"md": "outputs/report.md"}},
        {"type": "task", "event": "task_succeeded", "report": REPORT},
    ]

    for event in events:
        await broker.publish("task-broker", event)

    collected = []
    for subscription in subscribers:
        messages = []
        while not subscription.queue.empty():
            messages.append(subscription.queue.get_nowait())
        collected.append(messages)

    expected_sequences = list(range(1, len(events) + 1))
    for messages in collected:
        assert [message["seq"] for message in messages] == expected_sequences
        assert sequence_summary(messages) == sequence_summary(collected[0])

    report_text = "".join(
        message["output"]
        for message in collected[0]
        if message.get("type") == "report"
    )
    assert report_text == REPORT

    late = broker.subscribe("task-broker")
    late_messages = []
    while not late.queue.empty():
        late_messages.append(late.queue.get_nowait())
    assert [message["seq"] for message in late_messages] == expected_sequences

    resumed = broker.subscribe("task-broker", after_seq=5)
    resumed_messages = []
    while not resumed.queue.empty():
        resumed_messages.append(resumed.queue.get_nowait())
    assert [message["seq"] for message in resumed_messages] == list(range(6, 11))


def test_subscribe_frame_parser_accepts_supported_aliases():
    assert parse_subscribe_message(
        json.dumps({"type": "subscribe", "taskId": "task-1", "after_seq": "3"})
    ) == {"task_id": "task-1", "after_seq": 3}
    assert parse_subscribe_message(
        json.dumps({"action": "watch", "task_id": "task-2"})
    ) == {"task_id": "task-2", "after_seq": 0}
    assert parse_subscribe_message(json.dumps({"type": "human_feedback", "content": "no"})) is None
    assert parse_subscribe_message("ping") is None
    assert parse_subscribe_message(json.dumps({"type": "subscribe"})) is None


async def test_json_subscribe_frame_can_join_before_start(live_ws_url, monkeypatch):
    task_id = "task-json-subscribe-before-start"
    report = "RAW_JSON_SUBSCRIPTION_REPORT"

    async def fake_start_streaming(*args, **kwargs):
        websocket = kwargs.get("websocket")
        if websocket is None:
            websocket = args[6]
        await websocket.send_json(
            {"type": "stage", "event": "stage_start", "stage": "chapter"}
        )
        await websocket.send_json({"type": "report", "output": report})
        return report

    monkeypatch.setattr(app_module.manager, "start_streaming", fake_start_streaming)
    monkeypatch.setattr(
        LIVE_SERVER_UTILS,
        "generate_report_files",
        AsyncMock(return_value={"md": "outputs/raw-subscribe.md"}),
    )

    subscriber = await websockets.connect(f"{live_ws_url}/ws")
    await subscriber.send(json.dumps({"type": "subscribe", "task_id": task_id}))

    starter = await websockets.connect(f"{live_ws_url}/ws")
    collector = asyncio.create_task(collect_until_terminal(subscriber))
    await starter.send(
        "start "
        + json.dumps(
            {
                "task_id": task_id,
                "task": "JSON subscription ordering",
                "report_type": "research_report",
                "report_source": "web",
                "tone": "Objective",
            }
        )
    )

    stream = await asyncio.wait_for(collector, timeout=10)
    await subscriber.close()
    await starter.close()

    assert [message["seq"] for message in stream] == list(range(1, len(stream) + 1))
    assert "".join(
        message["output"] for message in stream if message.get("type") == "report"
    ) == report
    assert stream[-1]["type"] == "path"
    assert stream[-1]["event"] == "task_succeeded"


async def test_ten_live_clients_receive_identical_complete_success_stream(
    live_ws_url, monkeypatch
):
    task_id = "task-ten-clients-success"

    async def fake_start_streaming(*args, **kwargs):
        websocket = kwargs.get("websocket")
        if websocket is None:
            websocket = args[6]
        await websocket.send_json(
            {
                "type": "stage",
                "event": "stage_start",
                "stage": "writing_chapter_2",
                "stage_label": "正在写第二章",
            }
        )
        for chunk in REPORT_CHUNKS:
            await websocket.send_json({"type": "report", "output": chunk})
        await websocket.send_json(
            {
                "type": "stage",
                "event": "stage_end",
                "stage": "writing_chapter_2",
                "status": "succeeded",
            }
        )
        return REPORT

    async def fake_report_files(report: str, filename: str):
        assert report == REPORT
        return {
            "pdf": f"outputs/{filename}.pdf",
            "docx": f"outputs/{filename}.docx",
            "md": f"outputs/{filename}.md",
        }

    monkeypatch.setattr(app_module.manager, "start_streaming", fake_start_streaming)
    monkeypatch.setattr(
        LIVE_SERVER_UTILS,
        "generate_report_files",
        AsyncMock(side_effect=fake_report_files),
    )

    clients = await open_clients(live_ws_url, task_id)
    collectors = [asyncio.create_task(collect_until_terminal(client)) for client in clients]

    start_frame = "start " + json.dumps(
        {
            "task_id": task_id,
            "task": "Ten-client ordering test",
            "report_type": "research_report",
            "report_source": "web",
            "tone": "Objective",
        }
    )
    await clients[0].send(start_frame)
    all_streams = await asyncio.gather(*collectors)
    await close_clients(clients)

    assert len(all_streams) == 10
    reference = all_streams[0]
    for stream in all_streams[1:]:
        assert [message["seq"] for message in stream] == [
            message["seq"] for message in reference
        ]
        assert sequence_summary(stream) == sequence_summary(reference)

    assert [message["seq"] for message in reference] == list(range(1, len(reference) + 1))
    assert reference[-1]["type"] == "path"
    assert reference[-1]["event"] == "task_succeeded"
    assert reference[-1]["output"]["md"].endswith(".md")

    report_chunks = [
        message["output"] for message in reference if message.get("type") == "report"
    ]
    assert "".join(report_chunks) == REPORT

    stage_pairs = [
        (message["stage"], message["event"])
        for message in reference
        if message.get("type") == "stage"
    ]
    assert ("writing_chapter_2", "stage_start") in stage_pairs
    assert ("writing_chapter_2", "stage_end") in stage_pairs
    assert stage_pairs.index(("writing_chapter_2", "stage_start")) < stage_pairs.index(
        ("writing_chapter_2", "stage_end")
    )

    task = app_module.manager.task_broker.get_task(task_id)
    assert task is not None
    assert task.status.value == "succeeded"
    assert task.final_report == REPORT

    # A client joining after completion receives the same full ordered history.
    late_client = await websockets.connect(
        f"{live_ws_url}/ws?task_id={task_id}&after_seq=0"
    )
    late_stream = await collect_until_terminal(late_client)
    await late_client.close()
    assert sequence_summary(late_stream) == sequence_summary(reference)


async def test_ten_live_clients_receive_one_explicit_failure_without_success_path(
    live_ws_url, monkeypatch
):
    task_id = "task-ten-clients-failure"
    failure = RuntimeError("chapter 2 model stream failed")

    async def fake_start_streaming(*args, **kwargs):
        websocket = kwargs.get("websocket")
        if websocket is None:
            websocket = args[6]
        await websocket.send_json(
            {
                "type": "stage",
                "event": "stage_start",
                "stage": "writing_chapter_2",
                "stage_label": "正在写第二章",
            }
        )
        await websocket.send_json({"type": "report", "output": "# Chapter 2\n\nPartial"})
        raise failure

    generate_files = AsyncMock()
    monkeypatch.setattr(app_module.manager, "start_streaming", fake_start_streaming)
    monkeypatch.setattr(LIVE_SERVER_UTILS, "generate_report_files", generate_files)

    clients = await open_clients(live_ws_url, task_id)
    collectors = [asyncio.create_task(collect_until_terminal(client)) for client in clients]
    await clients[0].send(
        "start "
        + json.dumps(
            {
                "task_id": task_id,
                "task": "Failure ordering test",
                "report_type": "research_report",
                "report_source": "web",
                "tone": "Objective",
            }
        )
    )
    all_streams = await asyncio.gather(*collectors)
    await close_clients(clients)

    for stream in all_streams:
        assert [message["seq"] for message in stream] == list(range(1, len(stream) + 1))
        assert sequence_summary(stream) == sequence_summary(all_streams[0])
        assert not any(message.get("type") == "path" for message in stream)
        terminal = stream[-1]
        assert terminal["type"] == "error"
        assert terminal["event"] == "task_failed"
        assert terminal["status"] == "failed"
        assert terminal["error"]["type"] == "RuntimeError"
        assert "chapter 2 model stream failed" in terminal["error"]["message"]
        assert any(
            message.get("type") == "stage"
            and message.get("stage") == "research_pipeline"
            and message.get("event") == "stage_end"
            and message.get("status") == "failed"
            for message in stream
        )

    generate_files.assert_not_called()
    task = app_module.manager.task_broker.get_task(task_id)
    assert task is not None
    assert task.status.value == "failed"
    assert task.error is not None
    assert task.error["message"] == str(failure)
