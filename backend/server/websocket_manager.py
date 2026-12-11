import os
import asyncio
import json
import logging
from typing import Any, Dict, List

from fastapi import WebSocket

from backend.report_type import BasicReport, DetailedReport

from gpt_researcher.utils.enum import ReportType, Tone
from gpt_researcher.actions import stream_output  # Import stream_output
from .multi_agent_runner import run_multi_agent_task
from .server_utils import CustomLogsHandler
from .event_stream import (
    TaskEventBroker,
    TaskSubscription,
    stage_context,
)

logger = logging.getLogger(__name__)

class WebSocketManager:
    """Manage websockets"""

    def __init__(self):
        """Initialize the WebSocketManager class."""
        self.active_connections: List[WebSocket] = []
        self.sender_tasks: Dict[WebSocket, asyncio.Task] = {}
        self.message_queues: Dict[WebSocket, asyncio.Queue] = {}
        self.task_broker = TaskEventBroker()
        self.task_subscriptions: Dict[WebSocket, Dict[str, TaskSubscription]] = {}
        self.task_forwarders: Dict[WebSocket, Dict[str, asyncio.Task]] = {}

    async def start_sender(self, websocket: WebSocket):
        """Start the sender task."""
        queue = self.message_queues.get(websocket)
        if not queue:
            return

        while True:
            try:
                message = await queue.get()
                if message is None:  # Shutdown signal
                    break
                    
                if websocket in self.active_connections:
                    if message == "ping":
                        await websocket.send_text("pong")
                    else:
                        await websocket.send_text(message)
                else:
                    break
            except Exception as e:
                print(f"Error in sender task: {e}")
                break

    async def enqueue_text(self, websocket: WebSocket, message: str) -> None:
        """Serialize one outbound text frame through the connection's ordered queue."""
        queue = self.message_queues.get(websocket)
        if queue is not None:
            queue.put_nowait(message)
        elif websocket in self.active_connections:
            await websocket.send_text(message)

    async def send_json(self, websocket: WebSocket, data: Dict[str, Any]) -> None:
        """Send JSON in the same order as calls to this manager."""
        message = json.dumps(data, ensure_ascii=False, default=str)
        await self.enqueue_text(websocket, message)

    async def send_text(self, websocket: WebSocket, message: str) -> None:
        await self.enqueue_text(websocket, message)

    def subscribe_task(
        self,
        websocket: WebSocket,
        task_id: str,
        after_seq: int = 0,
        *,
        create_if_missing: bool = False,
    ) -> TaskSubscription:
        """Attach a socket to a task's ordered event log.

        A socket is attached at most once to each task.  The broker replays
        history into the subscription queue; a dedicated forwarder then moves
        those events into the socket's single sender queue.
        """
        task_id = str(task_id)
        subscriptions = self.task_subscriptions.setdefault(websocket, {})
        existing = subscriptions.get(task_id)
        if existing is not None:
            return existing

        subscription = self.task_broker.subscribe(
            task_id,
            after_seq=after_seq,
            create_if_missing=create_if_missing,
        )
        subscriptions[task_id] = subscription

        forwarders = self.task_forwarders.setdefault(websocket, {})
        forwarder = asyncio.create_task(
            self._forward_task_events(websocket, subscription),
            name=f"task-event-forwarder-{task_id}",
        )
        forwarders[task_id] = forwarder
        forwarder.add_done_callback(
            lambda task, ws=websocket, tid=task_id: self._discard_forwarder(ws, tid, task)
        )
        return subscription

    async def _forward_task_events(
        self,
        websocket: WebSocket,
        subscription: TaskSubscription,
    ) -> None:
        try:
            while True:
                event = await subscription.queue.get()
                if event is None:
                    break
                queue = self.message_queues.get(websocket)
                if queue is None:
                    break
                queue.put_nowait(json.dumps(event, ensure_ascii=False, default=str))
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Error forwarding task events to WebSocket")

    def _discard_forwarder(
        self,
        websocket: WebSocket,
        task_id: str,
        task: asyncio.Task,
    ) -> None:
        forwarders = self.task_forwarders.get(websocket)
        if forwarders is not None and forwarders.get(task_id) is task:
            forwarders.pop(task_id, None)

        subscriptions = self.task_subscriptions.get(websocket)
        if subscriptions is not None and subscriptions.get(task_id) is not None:
            # The subscription remains registered until disconnect or an
            # explicit unsubscribe; a finished forwarder means the socket is
            # gone or the queue was closed.
            pass

    async def unsubscribe_task(self, websocket: WebSocket, task_id: str) -> None:
        task_id = str(task_id)
        subscription = self.task_subscriptions.get(websocket, {}).pop(task_id, None)
        forwarder = self.task_forwarders.get(websocket, {}).pop(task_id, None)
        if forwarder is not None:
            forwarder.cancel()
            await asyncio.gather(forwarder, return_exceptions=True)
        if subscription is not None:
            self.task_broker.unsubscribe(subscription)

    async def connect(self, websocket: WebSocket):
        """Connect a websocket."""
        try:
            await websocket.accept()
            self.active_connections.append(websocket)
            self.message_queues[websocket] = asyncio.Queue()
            self.sender_tasks[websocket] = asyncio.create_task(
                self.start_sender(websocket))
        except Exception as e:
            print(f"Error connecting websocket: {e}")
            if websocket in self.active_connections:
                await self.disconnect(websocket)

    async def disconnect(self, websocket: WebSocket):
        """Disconnect a websocket."""
        try:
            if websocket in self.active_connections:
                self.active_connections.remove(websocket)
                
                # Stop task fan-out first so no new event can enter the socket
                # queue while the connection's sender is being torn down.
                forwarders = list(self.task_forwarders.pop(websocket, {}).values())
                subscriptions = list(self.task_subscriptions.pop(websocket, {}).values())
                for forwarder in forwarders:
                    forwarder.cancel()
                if forwarders:
                    await asyncio.gather(*forwarders, return_exceptions=True)
                for subscription in subscriptions:
                    self.task_broker.unsubscribe(subscription)

                # Cancel sender task if it exists
                if websocket in self.sender_tasks:
                    try:
                        self.sender_tasks[websocket].cancel()
                        await self.message_queues[websocket].put(None)
                    except Exception as e:
                        logger.error(f"Error canceling sender task: {e}")
                    finally:
                        # Always try to clean up regardless of errors
                        if websocket in self.sender_tasks:
                            del self.sender_tasks[websocket]
                
                # Clean up message queue
                if websocket in self.message_queues:
                    del self.message_queues[websocket]
                
                # Finally close the WebSocket
                try:
                    await websocket.close()
                except Exception as e:
                    logger.info(f"WebSocket already closed: {e}")
        except Exception as e:
            logger.error(f"Error during WebSocket disconnection: {e}")
            # Still try to close the connection if possible
            try:
                await websocket.close()
            except Exception:
                pass  # If this fails too, there's nothing more we can do

    async def start_streaming(self, task, report_type, report_source, source_urls, document_urls, tone, websocket, headers=None, query_domains=[], mcp_enabled=False, mcp_strategy="fast", mcp_configs=[], max_search_results=None):
        """Start streaming the output."""
        tone = Tone[tone]
        # add customized JSON config file path here
        config_path = os.environ.get("CONFIG_PATH", "default")

        # Pass MCP parameters to run_agent
        report = await run_agent(
            task, report_type, report_source, source_urls, document_urls, tone, websocket, 
            headers=headers, query_domains=query_domains, config_path=config_path,
            mcp_enabled=mcp_enabled, mcp_strategy=mcp_strategy, mcp_configs=mcp_configs,
            max_search_results=max_search_results
        )
        return report

async def run_agent(task, report_type, report_source, source_urls, document_urls, tone: Tone, websocket, stream_output=stream_output, headers=None, query_domains=[], config_path="", return_researcher=False, mcp_enabled=False, mcp_strategy="fast", mcp_configs=[], max_search_results=None):
    """Run the agent."""    
    # Create logs handler for this research task
    async with stage_context(
        websocket,
        "agent_initialization",
        "Initializing research agent",
        metadata={"report_type": report_type},
    ):
        # Create logs handler for this research task
        logs_handler = CustomLogsHandler(websocket, task)

        # Log MCP initialization. Retriever and strategy are configured per-request
        # inside GPTResearcher via mcp_configs/mcp_strategy params — no os.environ
        # mutation needed here (mutating os.environ would persist across requests and
        # affect unrelated sessions, see issue #1676).
        if mcp_enabled and mcp_configs:
            print(f"🔧 MCP enabled with strategy '{mcp_strategy}' and {len(mcp_configs)} server(s)")
            await logs_handler.send_json({
                "type": "logs",
                "content": "mcp_init",
                "output": f"🔧 MCP enabled with strategy '{mcp_strategy}' and {len(mcp_configs)} server(s)"
            })

    # Initialize researcher based on report type
    if report_type == "multi_agents":
        async with stage_context(
            websocket,
            "multi_agents_workflow",
            "Running multi-agent research workflow",
        ):
            result = await run_multi_agent_task(
                query=task,
                websocket=logs_handler,  # Use logs_handler instead of raw websocket
                stream_output=stream_output,
                tone=tone,
                headers=headers
            )
            report = result.get("report", "") if isinstance(result, dict) else str(result)

    elif report_type == ReportType.DetailedReport.value:
        async with stage_context(
            websocket,
            "detailed_report",
            "Generating detailed report",
        ):
            researcher = DetailedReport(
                query=task,
                query_domains=query_domains,
                report_type=report_type,
                report_source=report_source,
                source_urls=source_urls,
                document_urls=document_urls,
                tone=tone,
                config_path=config_path,
                websocket=logs_handler,  # Use logs_handler instead of raw websocket
                headers=headers,
                mcp_configs=mcp_configs if mcp_enabled else None,
                mcp_strategy=mcp_strategy if mcp_enabled else None,
                max_search_results=max_search_results,
            )
            report = await researcher.run()

    else:
        async with stage_context(
            websocket,
            "research_report",
            "Generating research report",
        ):
            researcher = BasicReport(
                query=task,
                query_domains=query_domains,
                report_type=report_type,
                report_source=report_source,
                source_urls=source_urls,
                document_urls=document_urls,
                tone=tone,
                config_path=config_path,
                websocket=logs_handler,  # Use logs_handler instead of raw websocket
                headers=headers,
                mcp_configs=mcp_configs if mcp_enabled else None,
                mcp_strategy=mcp_strategy if mcp_enabled else None,
                max_search_results=max_search_results,
            )
            report = await researcher.run()

    if report_type != "multi_agents" and return_researcher:
        return report, researcher.gpt_researcher
    else:
        return report
