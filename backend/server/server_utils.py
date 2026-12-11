import asyncio
import json
import os
import re
import time
import shutil
import traceback
import uuid
from typing import Awaitable, Dict, List, Any
from fastapi.responses import JSONResponse, FileResponse
from gpt_researcher.document.document import DocumentLoader
from gpt_researcher import GPTResearcher
from gpt_researcher.actions import stream_output
# This module is imported under two different package names: as
# `backend.server.server_utils` (main.py / the Procfile entrypoint) and as
# `server.server_utils` (backend/server/app.py prepends backend/ to sys.path).
# Only the first can resolve `backend.utils`, so fall back to the bare name.
try:
    from backend.utils import write_md_to_pdf, write_md_to_word, write_text_to_md
except ImportError:  # pragma: no cover - legacy sys.path-shimmed import
    from utils import write_md_to_pdf, write_md_to_word, write_text_to_md
from pathlib import Path
from datetime import datetime
from fastapi import HTTPException, WebSocketDisconnect
import logging
import hashlib

from .multi_agent_runner import run_multi_agent_task
from .ws_security import restrict_client_mcp_configs
from .event_stream import (
    TaskEventBroker,
    TaskEventBridge,
    default_task_broker,
    stage_context,
)

# Import chat agent
try:
    import sys
    backend_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if backend_path not in sys.path:
        sys.path.insert(0, backend_path)
    from chat.chat import ChatAgentWithMemory
except ImportError:
    ChatAgentWithMemory = None

logger = logging.getLogger(__name__)

class CustomLogsHandler:
    """Custom handler to capture streaming logs from the research process"""
    def __init__(self, websocket, task: str):
        self.logs = []
        self.websocket = websocket
        sanitized_filename = sanitize_filename(f"task_{int(time.time())}_{task}")
        self.log_file = os.path.join("outputs", f"{sanitized_filename}.json")
        self.timestamp = datetime.now().isoformat()
        # Initialize log file with metadata
        os.makedirs("outputs", exist_ok=True)
        with open(self.log_file, 'w') as f:
            json.dump({
                "timestamp": self.timestamp,
                "events": [],
                "content": {
                    "query": "",
                    "sources": [],
                    "context": [],
                    "report": "",
                    "costs": 0.0
                }
            }, f, indent=2)

    async def send_json(self, data: Dict[str, Any]) -> None:
        """Store log data and send to websocket"""
        # Send to websocket for real-time display
        if self.websocket:
            await self.websocket.send_json(data)
            
        # Read current log file
        with open(self.log_file, 'r') as f:
            log_data = json.load(f)
            
        # Update appropriate section based on data type
        if data.get('type') == 'logs':
            log_data['events'].append({
                "timestamp": datetime.now().isoformat(),
                "type": "event",
                "data": data
            })
        else:
            # Update content section for other types of data
            log_data['content'].update(data)
            
        # Save updated log file
        with open(self.log_file, 'w') as f:
            json.dump(log_data, f, indent=2)


class Researcher:
    def __init__(self, query: str, report_type: str = "research_report"):
        self.query = query
        self.report_type = report_type
        # Generate unique ID for this research task
        self.research_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{hash(query)}"
        # Initialize logs handler with research ID
        self.logs_handler = CustomLogsHandler(None, self.research_id)
        self.researcher = GPTResearcher(
            query=query,
            report_type=report_type,
            websocket=self.logs_handler
        )

    async def research(self) -> dict:
        """Conduct research and return paths to generated files"""
        await self.researcher.conduct_research()
        report = await self.researcher.write_report()
        
        # Generate the files
        sanitized_filename = sanitize_filename(f"task_{int(time.time())}_{self.query}")
        file_paths = await generate_report_files(report, sanitized_filename)
        
        # Get the JSON log path that was created by CustomLogsHandler
        json_relative_path = os.path.relpath(self.logs_handler.log_file)
        
        return {
            "output": {
                **file_paths,  # Include PDF, DOCX, and MD paths
                "json": json_relative_path
            }
        }

def sanitize_filename(filename: str) -> str:
    # Split into components
    prefix, timestamp, *task_parts = filename.split('_')
    task = '_'.join(task_parts)
    task_hash = hashlib.md5(task.encode('utf-8', errors='ignore')).hexdigest()[:10]
            
    # Reassemble and clean the filename
    sanitized = f"{prefix}_{timestamp}_{task_hash}"
    return re.sub(r"[^\w\s-]", "", sanitized).strip()


async def handle_start_command(websocket, data: str, manager):
    json_data = json.loads(data[6:])
    (
        task,
        report_type,
        source_urls,
        document_urls,
        tone,
        headers,
        report_source,
        query_domains,
        mcp_enabled,
        mcp_strategy,
        mcp_configs,
        max_search_results,
    ) = extract_command_data(json_data)
    # No-op unless the operator sets RESTRICT_CLIENT_MCP_STDIO=true.
    mcp_configs = restrict_client_mcp_configs(mcp_configs)

    if not task or not report_type:
        print("Error: Missing task or report_type")
        await _send_manager_error(
            manager,
            websocket,
            "bad_request",
            "Missing task or report_type",
        )
        return

    sanitized_filename = sanitize_filename(f"task_{int(time.time())}_{task}")

    task_id = _extract_task_id(json_data)
    broker = _manager_broker(manager)
    task_stream = broker.get_task(task_id)

    # A second start command for an already-running/finished task is a
    # subscription, not a second execution of the same research task.
    if task_stream is not None and task_stream.runner_claimed:
        _attach_socket_to_task(manager, websocket, task_id)
        return

    task_stream = broker.get_or_create_task(
        task_id,
        request={
            "task": task,
            "report_type": report_type,
            "report_source": report_source,
            "tone": tone,
        },
    )
    if not broker.claim_runner(task_stream):
        _attach_socket_to_task(manager, websocket, task_id)
        return

    # The command socket is the first subscriber.  Query-string subscriptions
    # may already have attached it; subscribe_task is idempotent per task.
    _attach_socket_to_task(manager, websocket, task_id)
    bridge = TaskEventBridge(broker, task_id)

    await broker.publish(
        task_id,
        {
            "type": "task",
            "event": "task_started",
            "status": "running",
            "request": {
                "task": task,
                "report_type": report_type,
                "report_source": report_source,
                "tone": tone,
            },
        },
    )

    logs_handler = CustomLogsHandler(bridge, task)
    try:
        async with stage_context(bridge, "prepare", "Preparing research task"):
            # Initialize log content with query.  The bridge assigns the same
            # sequence to this legacy event for every subscriber.
            await logs_handler.send_json({
                "query": task,
                "sources": [],
                "context": [],
                "report": ""
            })

        async with stage_context(bridge, "research_pipeline", "Running research pipeline"):
            report = await manager.start_streaming(
                task,
                report_type,
                report_source,
                source_urls,
                document_urls,
                tone,
                bridge,
                headers,
                query_domains,
                mcp_enabled,
                mcp_strategy,
                mcp_configs,
                max_search_results,
            )
        report = str(report)

        async with stage_context(bridge, "publish_files", "Writing report files"):
            file_paths = await generate_report_files(report, sanitized_filename)
            # Add JSON log path to file_paths
            file_paths["json"] = os.path.relpath(logs_handler.log_file)

        # Preserve the historical terminal ``path`` message consumed by the
        # classic frontend.  It is published only after the complete report and
        # all output files have been produced successfully.
        await broker.publish(
            task_id,
            {
                "type": "path",
                "event": "task_succeeded",
                "status": "succeeded",
                "output": file_paths,
                "report": report,
            },
        )
        await broker.mark_succeeded(
            task_id,
            report=report,
            result={"paths": file_paths},
        )
    except Exception as exc:
        logger.error(f"Research task {task_id} failed: {exc}\n{traceback.format_exc()}")
        await broker.mark_failed(task_id, exc, stage="task")
        # Keep compatibility with direct/test doubles that do not route through
        # a real WebSocketManager broker subscription.
        if not isinstance(getattr(manager, "task_broker", None), TaskEventBroker):
            try:
                await websocket.send_json({
                    "type": "error",
                    "event": "task_failed",
                    "task_id": task_id,
                    "output": f"Error: {exc}",
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                })
            except Exception:
                logger.debug("Failed to deliver task failure to test websocket", exc_info=True)


def _extract_task_id(json_data: Dict[str, Any]) -> str:
    for key in (
        "task_id",
        "taskId",
        "stream_id",
        "streamId",
        "subscription_id",
        "subscriptionId",
    ):
        value = json_data.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return uuid.uuid4().hex


def _manager_broker(manager: Any) -> TaskEventBroker:
    broker = getattr(manager, "task_broker", None)
    return broker if isinstance(broker, TaskEventBroker) else default_task_broker


def _attach_socket_to_task(
    manager: Any,
    websocket: Any,
    task_id: str,
    after_seq: int = 0,
    *,
    create_if_missing: bool = False,
) -> Any:
    subscribe = getattr(manager, "subscribe_task", None)
    if not callable(subscribe):
        return None
    try:
        return subscribe(
            websocket,
            task_id,
            after_seq,
            create_if_missing=create_if_missing,
        )
    except TypeError:
        # Test doubles and older custom managers may use a simpler signature.
        return subscribe(websocket, task_id)


async def _send_manager_error(manager: Any, websocket: Any, event: str, message: str) -> None:
    payload = {"type": "error", "event": event, "output": message}
    await _send_manager_json(manager, websocket, payload)


async def _send_manager_json(manager: Any, websocket: Any, payload: Dict[str, Any]) -> None:
    send_json = getattr(manager, "send_json", None)
    if callable(send_json):
        try:
            result = send_json(websocket, payload)
            if asyncio.iscoroutine(result):
                await result
            return
        except Exception:
            logger.debug("Manager error delivery failed", exc_info=True)
    try:
        await websocket.send_json(payload)
    except Exception:
        logger.debug("WebSocket error delivery failed", exc_info=True)


def parse_subscribe_message(data: str) -> Optional[Dict[str, Any]]:
    """Return a normalized subscription request for JSON subscribe frames."""
    stripped = data.strip()
    if not stripped.startswith("{"):
        return None
    try:
        message = json.loads(stripped)
    except (ValueError, TypeError):
        return None
    if not isinstance(message, dict):
        return None

    message_type = str(message.get("type") or message.get("action") or message.get("command") or "").lower()
    is_subscribe = message_type in {"subscribe", "task_subscribe", "task-subscribe", "watch"}
    if not is_subscribe:
        return None

    task_id = message.get("task_id") or message.get("taskId") or message.get("stream_id") or message.get("streamId")
    if not task_id and isinstance(message.get("task"), dict):
        task_id = message["task"].get("id") or message["task"].get("task_id")
    if not task_id:
        return None

    try:
        after_seq = int(message.get("after_seq", message.get("afterSequence", 0)) or 0)
    except (TypeError, ValueError):
        after_seq = 0
    return {"task_id": str(task_id), "after_seq": max(0, after_seq)}


async def handle_subscribe_command(websocket, message: Dict[str, Any], manager) -> None:
    subscription = _attach_socket_to_task(
        manager,
        websocket,
        message["task_id"],
        after_seq=message.get("after_seq", 0),
        create_if_missing=True,
    )
    if subscription is None:
        await _send_manager_error(
            manager,
            websocket,
            "subscription_failed",
            f"Unable to subscribe to task {message['task_id']}",
        )


async def handle_human_feedback(data: str):
    feedback_data = json.loads(data[14:])  # Remove "human_feedback" prefix
    print(f"Received human feedback: {feedback_data}")
    # TODO: Add logic to forward the feedback to the appropriate agent or update the research state


async def handle_chat_command(websocket, data: str):
    """Handle chat command from WebSocket."""
    try:
        # Parse chat data - format is "chat {json_data}"
        json_str = data[5:].strip()  # Remove "chat " prefix
        chat_data = json.loads(json_str)
        
        message = chat_data.get("message", "")
        report = chat_data.get("report", "")
        messages = chat_data.get("messages", [])
        
        # If only message is provided, convert to messages format
        if message and not messages:
            messages = [{"role": "user", "content": message}]
        
        if not messages:
            await websocket.send_json({
                "type": "chat",
                "content": "No message provided.",
                "role": "assistant"
            })
            return
        
        # Check if ChatAgentWithMemory is available
        if ChatAgentWithMemory is None:
            await websocket.send_json({
                "type": "chat",
                "content": "Chat functionality is not available. Please check the server configuration.",
                "role": "assistant"
            })
            return
        
        # Create chat agent with the report context
        chat_agent = ChatAgentWithMemory(
            report=report,
            config_path="default",
            headers=None
        )
        
        # Process the chat
        response_content, tool_calls_metadata = await chat_agent.chat(messages, websocket)
        
        # Send response back via WebSocket
        await websocket.send_json({
            "type": "chat",
            "content": response_content,
            "role": "assistant",
            "metadata": {
                "tool_calls": tool_calls_metadata
            } if tool_calls_metadata else None
        })
        
        logger.info(f"Chat response sent successfully")
        
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse chat data: {e}")
        await websocket.send_json({
            "type": "chat",
            "content": f"Error: Invalid message format - {str(e)}",
            "role": "assistant"
        })
    except Exception as e:
        logger.error(f"Error handling chat command: {e}\n{traceback.format_exc()}")
        await websocket.send_json({
            "type": "chat",
            "content": f"Error processing your message: {str(e)}",
            "role": "assistant"
        })

async def generate_report_files(report: str, filename: str) -> Dict[str, str]:
    pdf_path = await write_md_to_pdf(report, filename)
    docx_path = await write_md_to_word(report, filename)
    md_path = await write_text_to_md(report, filename)
    return {"pdf": pdf_path, "docx": docx_path, "md": md_path}


async def send_file_paths(websocket, file_paths: Dict[str, str]):
    await websocket.send_json({"type": "path", "output": file_paths})


def get_config_dict(
    langchain_api_key: str, openai_api_key: str, tavily_api_key: str,
    google_api_key: str, google_cx_key: str, bing_api_key: str,
    searchapi_api_key: str, serpapi_api_key: str, serper_api_key: str, searx_url: str
) -> Dict[str, str]:
    return {
        "LANGCHAIN_API_KEY": langchain_api_key or os.getenv("LANGCHAIN_API_KEY", ""),
        "OPENAI_API_KEY": openai_api_key or os.getenv("OPENAI_API_KEY", ""),
        "TAVILY_API_KEY": tavily_api_key or os.getenv("TAVILY_API_KEY", ""),
        "GOOGLE_API_KEY": google_api_key or os.getenv("GOOGLE_API_KEY", ""),
        "GOOGLE_CX_KEY": google_cx_key or os.getenv("GOOGLE_CX_KEY", ""),
        "BING_API_KEY": bing_api_key or os.getenv("BING_API_KEY", ""),
        "SEARCHAPI_API_KEY": searchapi_api_key or os.getenv("SEARCHAPI_API_KEY", ""),
        "SERPAPI_API_KEY": serpapi_api_key or os.getenv("SERPAPI_API_KEY", ""),
        "SERPER_API_KEY": serper_api_key or os.getenv("SERPER_API_KEY", ""),
        "SEARX_URL": searx_url or os.getenv("SEARX_URL", ""),
        "LANGCHAIN_TRACING_V2": os.getenv("LANGCHAIN_TRACING_V2", "true"),
        "DOC_PATH": os.getenv("DOC_PATH", "./my-docs"),
        "RETRIEVER": os.getenv("RETRIEVER", ""),
        "EMBEDDING_MODEL": os.getenv("OPENAI_EMBEDDING_MODEL", "")
    }


def update_environment_variables(config: Dict[str, str]):
    for key, value in config.items():
        os.environ[key] = value


async def handle_file_upload(file, DOC_PATH: str) -> Dict[str, str]:
    file_path = os.path.join(DOC_PATH, os.path.basename(file.filename))
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    print(f"File uploaded to {file_path}")

    document_loader = DocumentLoader(DOC_PATH)
    await document_loader.load()

    return {"filename": file.filename, "path": file_path}


async def handle_file_deletion(filename: str, DOC_PATH: str) -> JSONResponse:
    file_path = os.path.join(DOC_PATH, os.path.basename(filename))
    if os.path.exists(file_path):
        os.remove(file_path)
        print(f"File deleted: {file_path}")
        return JSONResponse(content={"message": "File deleted successfully"})
    else:
        print(f"File not found: {file_path}")
        return JSONResponse(status_code=404, content={"message": "File not found"})


async def execute_multi_agents(manager) -> Any:
    websocket = manager.active_connections[0] if manager.active_connections else None
    if websocket:
        report = await run_multi_agent_task("Is AI in a hype cycle?", websocket, stream_output)
        return {"report": report}
    else:
        return JSONResponse(status_code=400, content={"message": "No active WebSocket connection"})


def is_human_feedback_message(data: str) -> bool:
    try:
        return json.loads(data).get("type") == "human_feedback"
    except (ValueError, AttributeError):
        return False


async def handle_websocket_communication(websocket, manager):
    running_task: asyncio.Task | None = None
    # This loop is the socket's only reader, so plan feedback for the
    # multi agent HumanAgent is handed over through this queue.
    websocket.state.human_feedback = asyncio.Queue()

    def run_long_running_task(awaitable: Awaitable) -> asyncio.Task:
        async def safe_run():
            try:
                await awaitable
            except asyncio.CancelledError:
                logger.info("Task cancelled.")
                raise
            except Exception as e:
                logger.error(f"Error running task: {e}\n{traceback.format_exc()}")
                await _send_manager_error(
                    manager,
                    websocket,
                    "task_failed",
                    f"Error: {e}",
                )

        return asyncio.create_task(safe_run())

    async def send_pong() -> None:
        send_text = getattr(manager, "send_text", None)
        if callable(send_text):
            try:
                result = send_text(websocket, "pong")
                if asyncio.iscoroutine(result):
                    await result
                return
            except Exception:
                logger.debug("Managed pong delivery failed", exc_info=True)
        await websocket.send_text("pong")

    try:
        while True:
            try:
                data = await websocket.receive_text()
                logger.info(f"Received WebSocket message: {data[:50]}..." if len(data) > 50 else data)
                
                if data == "ping":
                    await send_pong()
                elif parse_subscribe_message(data) is not None:
                    subscription_request = parse_subscribe_message(data)
                    await handle_subscribe_command(websocket, subscription_request, manager)
                elif running_task and not running_task.done() and is_human_feedback_message(data):
                    await websocket.state.human_feedback.put(data)
                elif running_task and not running_task.done():
                    # discard any new request if a task is already running
                    logger.warning(
                        f"Received request while task is already running. Request data preview: {data[: min(20, len(data))]}..."
                    )
                    await _send_manager_json(
                        manager,
                        websocket,
                        {
                            "type": "logs",
                            "content": "warning",
                            "output": "Task already running. Please wait.",
                        },
                    )
                # Normalize command detection by checking startswith after stripping whitespace
                elif data.strip().startswith("start"):
                    logger.info(f"Processing start command")
                    running_task = run_long_running_task(
                        handle_start_command(websocket, data, manager)
                    )
                elif data.strip().startswith("human_feedback"):
                    logger.info(f"Processing human_feedback command")
                    running_task = run_long_running_task(handle_human_feedback(data))
                elif data.strip().startswith("chat"):
                    logger.info(f"Processing chat command")
                    running_task = run_long_running_task(handle_chat_command(websocket, data))
                else:
                    error_msg = f"Error: Unknown command or not enough parameters provided. Received: '{data[:100]}...'" if len(data) > 100 else f"Error: Unknown command or not enough parameters provided. Received: '{data}'"
                    logger.error(error_msg)
                    print(error_msg)
                    await _send_manager_json(
                        manager,
                        websocket,
                        {
                            "type": "error",
                            "content": "error",
                            "event": "unknown_command",
                            "output": "Unknown command received by server",
                        },
                    )
            except WebSocketDisconnect:
                # A closed tab or a new research run closing the old socket is a
                # normal disconnect, not an error. Let the endpoint clean it up.
                raise
            except Exception as e:
                logger.error(f"WebSocket error: {str(e)}\n{traceback.format_exc()}")
                print(f"WebSocket error: {e}")
                break
    finally:
        if running_task and not running_task.done():
            running_task.cancel()

def extract_command_data(json_data: Dict) -> tuple:
    return (
        json_data.get("task"),
        json_data.get("report_type"),
        json_data.get("source_urls"),
        json_data.get("document_urls"),
        json_data.get("tone"),
        json_data.get("headers", {}),
        json_data.get("report_source"),
        json_data.get("query_domains", []),
        json_data.get("mcp_enabled", False),
        json_data.get("mcp_strategy", "fast"),
        json_data.get("mcp_configs", []),
        json_data.get("max_search_results"),
    )
