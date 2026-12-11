import asyncio
import hashlib
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

from fastapi import WebSocket

from backend.report_type.detailed_report.checkpoint import (
    ORIGIN_CURRENT,
    ORIGIN_PREVIOUS,
    ReportCheckpointState,
    ReportCheckpointStore,
    ResumeSectionStatus,
    ResumeSummary,
    SectionCheckpoint,
    build_report_fingerprint,
    first_markdown_heading,
    jsonable_value,
    resolve_checkpoint_path,
    section_key_for,
    sha256_text,
    utc_now_iso,
)
from gpt_researcher import GPTResearcher
from gpt_researcher.actions import stream_output


def _checkpoint_disabled_by_env() -> bool:
    return os.getenv("GPTR_REPORT_CHECKPOINT_DISABLED", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


class DetailedReport:
    def __init__(
        self,
        query: str,
        report_type: str,
        report_source: str,
        source_urls: List[str] = [],
        document_urls: List[str] = [],
        query_domains: List[str] = [],
        config_path: str = None,
        tone: Any = "",
        websocket: WebSocket = None,
        subtopics: List[Dict] = [],
        headers: Optional[Dict] = None,
        complement_source_urls: bool = False,
        mcp_configs=None,
        mcp_strategy=None,
        max_search_results=None,
        checkpoint_dir: Optional[Union[str, Path]] = None,
        checkpoint_path: Optional[Union[str, Path]] = None,
        resume: bool = True,
        checkpoint_enabled: bool = True,
        checkpoint_store: Optional[ReportCheckpointStore] = None,
    ):
        self.query = query
        self.report_type = report_type
        self.report_source = report_source
        self.source_urls = source_urls
        self.document_urls = document_urls
        self.query_domains = query_domains
        self.config_path = config_path
        self.tone = tone
        self.websocket = websocket
        self.subtopics = subtopics
        self.headers = headers or {}
        self.complement_source_urls = complement_source_urls
        self.max_search_results = max_search_results
        self.resume = bool(resume)
        self.checkpoint_enabled = bool(checkpoint_enabled) and not _checkpoint_disabled_by_env()
        self.checkpoint_store = checkpoint_store
        self.resume_summary = ResumeSummary()
        self.checkpoint_state: Optional[ReportCheckpointState] = None
        
        # Generate a unique research ID for this report
        self.research_id = self._generate_research_id(query)
        
        # Initialize researcher with optional MCP parameters
        gpt_researcher_params = {
            "query": self.query,
            "query_domains": self.query_domains,
            "report_type": "research_report",
            "report_source": self.report_source,
            "source_urls": self.source_urls,
            "document_urls": self.document_urls,
            "config_path": self.config_path,
            "tone": self.tone,
            "websocket": self.websocket,
            "headers": self.headers,
            "complement_source_urls": self.complement_source_urls,
        }

        # Add MCP parameters if provided
        if mcp_configs is not None:
            gpt_researcher_params["mcp_configs"] = mcp_configs
        if mcp_strategy is not None:
            gpt_researcher_params["mcp_strategy"] = mcp_strategy

        self.gpt_researcher = GPTResearcher(**gpt_researcher_params)

        # Override max_search_results_per_query if provided by user
        if max_search_results is not None:
            self.gpt_researcher.cfg.max_search_results_per_query = int(max_search_results)

        self._initialize_checkpoint(
            checkpoint_dir=checkpoint_dir,
            checkpoint_path=checkpoint_path,
        )
        self.resume_summary = ResumeSummary(
            checkpoint_path=str(self.checkpoint_store.path) if self.checkpoint_store else None,
            resume_enabled=self.resume and self.checkpoint_store is not None,
        )
        self.existing_headers: List[Dict] = []
        self.global_written_sections: List[str] = []
        self.global_urls: Set[str] = set(
            self.source_urls) if self.source_urls else set()

    def _config_fingerprint_data(self) -> Dict[str, Any]:
        cfg = getattr(self.gpt_researcher, "cfg", None)
        if cfg is None:
            return {}
        try:
            return {"effective_config": jsonable_value(vars(cfg))}
        except Exception:
            return {"effective_config": str(cfg)}

    def _build_checkpoint_fingerprint(self) -> str:
        tone_value = getattr(self.tone, "value", self.tone)
        return build_report_fingerprint(
            query=self.query,
            report_type=self.report_type,
            report_source=self.report_source,
            source_urls=list(self.source_urls or []),
            document_urls=list(self.document_urls or []),
            query_domains=list(self.query_domains or []),
            tone=tone_value,
            config_path=self.config_path,
            max_search_results=self.max_search_results,
            **self._config_fingerprint_data(),
        )

    def _initialize_checkpoint(
        self,
        *,
        checkpoint_dir: Optional[Union[str, Path]],
        checkpoint_path: Optional[Union[str, Path]],
    ) -> None:
        """Create the durable store unless the caller explicitly disabled it."""
        if self.checkpoint_store is not None:
            if not getattr(self.checkpoint_store, "fingerprint", ""):
                self.checkpoint_store.fingerprint = self._build_checkpoint_fingerprint()
            return

        if not self.checkpoint_enabled:
            self.checkpoint_store = None
            return

        fingerprint = self._build_checkpoint_fingerprint()
        resolved_path = resolve_checkpoint_path(
            checkpoint_path=checkpoint_path or os.getenv("GPTR_REPORT_CHECKPOINT_PATH"),
            checkpoint_dir=checkpoint_dir,
            checkpoint_id=fingerprint[:20],
        )
        self.checkpoint_store = ReportCheckpointStore(
            resolved_path,
            fingerprint=fingerprint,
            query=self.query,
        )
        self.checkpoint_state = self.checkpoint_store.state

    def _fresh_checkpoint_state(self) -> ReportCheckpointState:
        if self.checkpoint_store is not None:
            self.checkpoint_store.state = ReportCheckpointState(
                checkpoint_id=self.checkpoint_store.fingerprint[:20],
                fingerprint=self.checkpoint_store.fingerprint,
                query=self.query,
                run_id=self.checkpoint_store.run_id,
            )
            self.checkpoint_state = self.checkpoint_store.state
            return self.checkpoint_state
        self.checkpoint_state = ReportCheckpointState(
            fingerprint=self._build_checkpoint_fingerprint(),
            query=self.query,
        )
        return self.checkpoint_state

    async def _load_checkpoint_state(self) -> Optional[ReportCheckpointState]:
        if not self.checkpoint_store or not self.resume:
            return None
        state = await asyncio.to_thread(self.checkpoint_store.load)
        if state is not None:
            self.checkpoint_state = state
            self.resume_summary.checkpoint_path = str(self.checkpoint_store.path)
        return state

    async def _save_checkpoint_state(self, state: ReportCheckpointState) -> None:
        self.checkpoint_state = state
        if self.checkpoint_store is None:
            return
        await asyncio.to_thread(self.checkpoint_store.save, state)

    async def _emit_resume_message(
        self,
        message: str,
        *,
        metadata: Optional[Dict[str, Any]] = None,
        event: str = "report_resume",
    ) -> None:
        # Console output remains useful in a terminal or captured test output.
        # The WebSocket event carries the same chapter classification to clients.
        print(message, flush=True)
        try:
            await stream_output(
                "logs",
                event,
                message,
                self.websocket,
                metadata=metadata,
            )
        except Exception as exc:  # pragma: no cover - transport must not break report
            print(
                f"[report-resume] Warning: could not send resume event: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )

    def _generate_research_id(self, query: str) -> str:
        """Generate a unique research ID from query and timestamp."""
        timestamp = str(int(time.time()))
        query_hash = hashlib.md5(query.encode()).hexdigest()[:8]
        return f"detailed_{timestamp}_{query_hash}"

    async def run(self) -> str:
        summary = ResumeSummary(
            checkpoint_path=str(self.checkpoint_store.path) if self.checkpoint_store else None,
            resume_enabled=self.resume and self.checkpoint_store is not None,
        )
        self.resume_summary = summary

        state = await self._load_checkpoint_state()

        # A successfully completed checkpoint already contains the assembled
        # final report.  A repeated resume from that point is an idempotent
        # no-op for generation and cannot duplicate any chapter.
        if (
            self.resume
            and state is not None
            and state.status == "completed"
            and state.final_report
        ):
            self._restore_completed_checkpoint(state)
            summary.completed_cached = True
            for section in state.ordered_sections():
                summary.add_reused(
                    ResumeSectionStatus(
                        index=section.index,
                        key=section.key,
                        task=section.task,
                        title=section.title or first_markdown_heading(section.report, section.task),
                        origin=ORIGIN_PREVIOUS,
                        report_chars=len(section.report),
                        checkpoint_updated_at=section.updated_at,
                    )
                )
            message = summary.render()
            await self._emit_resume_message(message, metadata=summary.to_dict())
            return state.final_report

        if state is None or not self.resume:
            state = self._fresh_checkpoint_state()

        await self._initial_research()

        state.main_agent = self.gpt_researcher.agent
        state.main_role = self.gpt_researcher.role
        state.main_urls = sorted(self.gpt_researcher.visited_urls)
        state.main_cost_usd = float(self.gpt_researcher.get_costs() or 0.0)
        state.last_error = None
        await self._save_checkpoint_state(state)

        subtopics = await self._resolve_subtopics(state, summary)
        report_introduction = await self._resolve_introduction(state, summary)
        _, report_body = await self._generate_subtopic_reports(subtopics, state, summary)

        self.gpt_researcher.visited_urls.update(self.global_urls)
        report = await self._construct_detailed_report(report_introduction, report_body)

        state.final_report = report
        state.status = "completed"
        state.last_error = None
        state.total_cost_usd = float(self.gpt_researcher.get_costs() or 0.0)
        await self._save_checkpoint_state(state)

        message = summary.render()
        await self._emit_resume_message(message, metadata=summary.to_dict())
        return report

    def _restore_completed_checkpoint(self, state: ReportCheckpointState) -> None:
        """Restore lightweight runtime fields needed by CLI/source accounting."""
        self.gpt_researcher.visited_urls.update(state.all_visited_urls())
        total_cost = float(state.total_cost_usd or 0.0)
        if not total_cost:
            total_cost = float(state.main_cost_usd or 0.0)
            total_cost += float(state.introduction_cost_usd or 0.0)
            total_cost += sum(float(section.cost_usd or 0.0) for section in state.sections.values())
        self.gpt_researcher.research_costs = total_cost

    async def _resolve_subtopics(
        self,
        state: ReportCheckpointState,
        summary: ResumeSummary,
    ) -> List[Dict]:
        """Use the durable outline when present; otherwise plan and persist it."""
        saved_outline = [
            item for item in (state.outline or [])
            if isinstance(item, dict) and item.get("task")
        ]
        if self.resume and saved_outline:
            subtopics = [{"task": str(item["task"])} for item in saved_outline]
            summary.outline_reused = True
            titles = [item["task"] for item in saved_outline]
            await self._emit_resume_message(
                "[report-resume] 复用上次已确定的报告大纲 / reusing saved outline: "
                f"{len(subtopics)} chapter(s) -> {titles}",
                metadata={"outline_reused": True, "subtopics": titles},
                event="report_outline_resume",
            )
            return subtopics

        subtopics = await self._get_all_subtopics()
        state.outline = [
            {"index": index, "task": str(subtopic.get("task", ""))}
            for index, subtopic in enumerate(subtopics)
        ]
        state.section_order = [
            section_key_for(index, subtopic.get("task", ""))
            for index, subtopic in enumerate(subtopics)
        ]
        await self._save_checkpoint_state(state)
        return subtopics

    async def _resolve_introduction(
        self,
        state: ReportCheckpointState,
        summary: ResumeSummary,
    ) -> str:
        if self.resume and state.introduction is not None:
            summary.introduction_reused = True
            if state.introduction_cost_usd:
                try:
                    self.gpt_researcher.add_costs(float(state.introduction_cost_usd))
                except (TypeError, ValueError):
                    pass
            await self._emit_resume_message(
                "[report-resume] 复用上次已生成的引言 / reusing saved introduction",
                metadata={"introduction_reused": True},
                event="report_introduction_resume",
            )
            return state.introduction

        cost_before = float(self.gpt_researcher.get_costs() or 0.0)
        introduction = await self.gpt_researcher.write_introduction()
        cost_after = float(self.gpt_researcher.get_costs() or 0.0)
        state.introduction = introduction
        state.introduction_cost_usd = max(0.0, cost_after - cost_before)
        await self._save_checkpoint_state(state)
        return introduction

    async def _initial_research(self) -> None:
        await self.gpt_researcher.conduct_research()
        self.global_urls = self.gpt_researcher.visited_urls

    async def _get_all_subtopics(self) -> List[Dict]:
        subtopics_data = await self.gpt_researcher.get_subtopics()

        all_subtopics = []
        if subtopics_data and subtopics_data.subtopics:
            for subtopic in subtopics_data.subtopics:
                all_subtopics.append({"task": subtopic.task})
        else:
            print(f"Unexpected subtopics data format: {subtopics_data}")

        return all_subtopics

    async def _generate_subtopic_reports(
        self,
        subtopics: List[Dict],
        state: Optional[ReportCheckpointState] = None,
        summary: Optional[ResumeSummary] = None,
    ) -> tuple:
        """Generate chapters in outline order and checkpoint each completion.

        Research for all pending chapters is started concurrently, preserving the
        original parallel research behavior.  Writes and checkpoint commits are
        processed in outline order because later writing prompts use the
        accumulated earlier sections.
        """
        state = state or self.checkpoint_state or ReportCheckpointState()
        summary = summary or self.resume_summary
        results_by_index: Dict[int, Dict[str, str]] = {}
        reports_by_index: Dict[int, str] = {}
        research_tasks: Dict[int, asyncio.Task] = {}

        for index, subtopic in enumerate(subtopics):
            key = section_key_for(index, subtopic.get("task"))
            cached = self._get_cached_section(state, key) if self.resume else None
            if cached is None:
                # Research is independent per subtopic.  Start all pending
                # research before ordered writes so the original concurrency is
                # retained while completed chapters are still committed in order.
                research_tasks[index] = asyncio.create_task(self._research_subtopic(subtopic))

        try:
            for index, subtopic in enumerate(subtopics):
                key = section_key_for(index, subtopic.get("task"))
                cached = self._get_cached_section(state, key) if self.resume else None

                if cached is not None:
                    self._restore_cached_section(cached)
                    report = cached.report
                    results_by_index[index] = {"topic": subtopic, "report": report}
                    reports_by_index[index] = report
                    status = ResumeSectionStatus(
                        index=index,
                        key=key,
                        task=cached.task or subtopic.get("task", ""),
                        title=cached.title or first_markdown_heading(report, subtopic.get("task", "")),
                        origin=ORIGIN_PREVIOUS,
                        report_chars=len(report),
                        checkpoint_updated_at=cached.updated_at,
                    )
                    summary.add_reused(status)
                    await self._emit_section_status(status, len(subtopics))
                    continue

                research_task = research_tasks.get(index)
                if research_task is None:
                    # Defensive fallback for callers that invoke this method with
                    # an already-populated state outside run().
                    research_task = asyncio.create_task(self._research_subtopic(subtopic))
                    research_tasks[index] = research_task

                subtopic_assistant, draft_section_titles = await research_task
                result = await self._write_subtopic_report(
                    subtopic, subtopic_assistant, draft_section_titles
                )
                report = result.get("report") or ""
                if not report:
                    continue

                section_record = self._build_section_checkpoint(
                    index=index,
                    key=key,
                    subtopic=subtopic,
                    report=report,
                    draft_section_titles=draft_section_titles,
                    subtopic_assistant=subtopic_assistant,
                )
                ordered_keys = [
                    section_key_for(i, item.get("task"))
                    for i, item in enumerate(subtopics)
                ]
                if self.checkpoint_store is not None:
                    self.checkpoint_store.upsert_section(
                        state,
                        section_record,
                        ordered_keys=ordered_keys,
                    )
                else:
                    state.sections[key] = section_record
                    state.section_order = ordered_keys
                await self._save_checkpoint_state(state)

                results_by_index[index] = result
                reports_by_index[index] = report
                status = ResumeSectionStatus(
                    index=index,
                    key=key,
                    task=section_record.task,
                    title=section_record.title,
                    origin=ORIGIN_CURRENT,
                    report_chars=len(report),
                    checkpoint_updated_at=section_record.updated_at,
                )
                summary.add_generated(status)
                await self._emit_section_status(status, len(subtopics))
        except BaseException as exc:
            for research_task in research_tasks.values():
                if not research_task.done():
                    research_task.cancel()
            await asyncio.gather(*research_tasks.values(), return_exceptions=True)

            state.status = "in_progress"
            state.last_error = f"{type(exc).__name__}: {exc}"
            try:
                await self._save_checkpoint_state(state)
            except Exception as save_exc:
                print(
                    "[report-resume] Warning: could not persist interruption "
                    f"state: {type(save_exc).__name__}: {save_exc}",
                    flush=True,
                )
            raise

        subtopic_reports = [results_by_index[index] for index in range(len(subtopics)) if index in results_by_index]
        subtopics_report_body = "".join(
            f"\n\n\n{reports_by_index[index]}"
            for index in range(len(subtopics))
            if index in reports_by_index
        )
        return subtopic_reports, subtopics_report_body

    @staticmethod
    def _get_cached_section(
        state: ReportCheckpointState,
        key: str,
    ) -> Optional[SectionCheckpoint]:
        section = state.sections.get(key)
        if section is None or not str(section.report or "").strip():
            return None
        return section

    def _restore_cached_section(self, section: SectionCheckpoint) -> None:
        """Replay the side effects that a fresh section write would have made."""
        self.global_written_sections.extend(
            self.gpt_researcher.extract_sections(section.report)
        )
        self.global_urls.update(section.visited_urls or [])
        if section.cost_usd:
            try:
                self.gpt_researcher.add_costs(float(section.cost_usd))
            except (TypeError, ValueError):
                pass
        self.existing_headers.append(
            {
                "subtopic task": section.task,
                "headers": self.gpt_researcher.extract_headers(section.report),
            }
        )

    def _build_section_checkpoint(
        self,
        *,
        index: int,
        key: str,
        subtopic: Dict,
        report: str,
        draft_section_titles: List[str],
        subtopic_assistant: GPTResearcher,
    ) -> SectionCheckpoint:
        headers = self.gpt_researcher.extract_headers(report)
        extracted_sections = self.gpt_researcher.extract_sections(report)
        visited_urls = sorted(set(getattr(subtopic_assistant, "visited_urls", set()) or set()))
        try:
            cost_usd = float(subtopic_assistant.get_costs() or 0.0)
        except Exception:
            cost_usd = 0.0

        title = first_markdown_heading(report, subtopic.get("task", ""))
        now = utc_now_iso()
        return SectionCheckpoint(
            index=index,
            key=key,
            task=str(subtopic.get("task", "")),
            report=report,
            title=title,
            draft_section_titles=list(draft_section_titles or []),
            headers=headers,
            extracted_sections=extracted_sections,
            visited_urls=visited_urls,
            cost_usd=cost_usd,
            content_sha256=sha256_text(report),
            run_id=getattr(self.checkpoint_store, "run_id", "") or "",
            created_at=now,
            updated_at=now,
        )

    async def _emit_section_status(self, status: ResumeSectionStatus, total: int) -> None:
        if status.origin == ORIGIN_PREVIOUS:
            label = "复用上次进度章节 / reused previous section"
        else:
            label = "本次新生成章节 / generated new section"
        message = (
            f"[report-resume] {label} [{status.index + 1}/{total}] "
            f"{status.title or status.task}: {status.task}"
        )
        await self._emit_resume_message(
            message,
            metadata={
                "type": "report_section_resume",
                "origin": status.origin,
                "index": status.index,
                "total": total,
                "section": status.to_dict(),
            },
            event="report_section_resume",
        )

    async def _research_subtopic(self, subtopic: Dict) -> tuple:
        current_subtopic_task = subtopic.get("task")
        subtopic_assistant = GPTResearcher(
            query=current_subtopic_task,
            query_domains=self.query_domains,
            report_type="subtopic_report",
            report_source=self.report_source,
            websocket=self.websocket,
            headers=self.headers,
            parent_query=self.query,
            subtopics=self.subtopics,
            visited_urls=self.global_urls,
            agent=self.gpt_researcher.agent,
            role=self.gpt_researcher.role,
            tone=self.tone,
            complement_source_urls=self.complement_source_urls,
            source_urls=self.source_urls,
            document_urls=self.document_urls,
            config_path=self.config_path,
            # Propagate MCP configuration so follow-up researchers can use MCP
            mcp_configs=self.gpt_researcher.mcp_configs,
            mcp_strategy=self.gpt_researcher.mcp_strategy
        )

        # Propagate max_search_results override to subtopic researcher
        if self.max_search_results is not None:
            subtopic_assistant.cfg.max_search_results_per_query = int(self.max_search_results)

        await subtopic_assistant.conduct_research()

        draft_section_titles = await subtopic_assistant.get_draft_section_titles(current_subtopic_task)

        # get_draft_section_titles() returns the markdown split into lines. :-)
        if isinstance(draft_section_titles, (list, tuple)):
            draft_section_titles = "\n".join(str(title) for title in draft_section_titles)
        elif not isinstance(draft_section_titles, str):
            draft_section_titles = str(draft_section_titles)

        parse_draft_section_titles = self.gpt_researcher.extract_headers(draft_section_titles)
        parse_draft_section_titles_text = [header.get(
            "text", "") for header in parse_draft_section_titles]

        return subtopic_assistant, parse_draft_section_titles_text

    async def _write_subtopic_report(
        self, subtopic: Dict, subtopic_assistant: GPTResearcher, draft_section_titles: List[str]
    ) -> Dict[str, str]:
        current_subtopic_task = subtopic.get("task")
        relevant_contents = await subtopic_assistant.get_similar_written_contents_by_draft_section_titles(
            current_subtopic_task, draft_section_titles, self.global_written_sections
        )

        # Write subtopic report (images are pre-generated at the main research level)
        subtopic_report = await subtopic_assistant.write_report(
            existing_headers=self.existing_headers,
            relevant_written_contents=relevant_contents,
        )

        self.gpt_researcher.add_costs(subtopic_assistant.get_costs())
        self.global_written_sections.extend(self.gpt_researcher.extract_sections(subtopic_report))
        self.global_urls.update(subtopic_assistant.visited_urls)

        self.existing_headers.append({
            "subtopic task": current_subtopic_task,
            "headers": self.gpt_researcher.extract_headers(subtopic_report),
        })

        return {"topic": subtopic, "report": subtopic_report}

    async def _construct_detailed_report(self, introduction: str, report_body: str) -> str:
        toc = self.gpt_researcher.table_of_contents(report_body)
        conclusion = await self.gpt_researcher.write_report_conclusion(report_body)
        conclusion_with_references = self.gpt_researcher.add_references(
            conclusion, self.gpt_researcher.visited_urls)
        report = f"{introduction}\n\n{toc}\n\n{report_body}\n\n{conclusion_with_references}"
        
        # Note: Images are now pre-generated during conduct_research() and embedded during write_report()
        return report
