"""Durable chapter checkpoints for resumable detailed reports.

The detailed report is built one subtopic chapter at a time.  A long run can
be interrupted while an LLM is writing a later chapter, so every completed
chapter is persisted immediately.  On the next run the same request maps to
the same checkpoint directory and completed chapters are reused verbatim.

The store is intentionally framework-free: ``DetailedReport`` supplies the
report content and runtime metadata; this module owns the on-disk schema,
atomic updates, identity hashing and human-readable resume accounting.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Optional

from filelock import FileLock

SCHEMA_VERSION = 1
CHECKPOINT_FILENAME = "report_checkpoint.json"
DEFAULT_CHECKPOINT_DIRNAME = Path("outputs") / "report_checkpoints"

ENV_CHECKPOINT_DIRS = (
    "GPTR_REPORT_CHECKPOINT_DIR",
    "DETAILED_REPORT_CHECKPOINT_DIR",
    "REPORT_CHECKPOINT_DIR",
)
ENV_CHECKPOINT_PATH = "GPTR_REPORT_CHECKPOINT_PATH"

STATUS_IN_PROGRESS = "in_progress"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"

ORIGIN_PREVIOUS = "previous_progress"
ORIGIN_CURRENT = "generated_this_run"


def utc_now_iso() -> str:
    """Return a timezone-aware UTC timestamp with second precision."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def jsonable_value(value: Any) -> Any:
    """Convert runtime/config values into JSON-serializable data."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, Enum):
        return getattr(value, "value", str(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): jsonable_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [jsonable_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def canonical_json(value: Any) -> str:
    """Serialize a value deterministically for fingerprinting."""
    return json.dumps(
        jsonable_value(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def build_report_fingerprint(**payload: Any) -> str:
    """Build a stable fingerprint for a report request and its effective config."""
    payload = {"schema_version": SCHEMA_VERSION, **payload}
    return sha256_text(canonical_json(payload))


def normalize_section_task(task: str | None) -> str:
    return re.sub(r"\s+", " ", str(task or "")).strip().casefold()


def section_key_for(index: int, task: str | None) -> str:
    """Return the stable key for an outline position and subtopic task."""
    normalized_task = normalize_section_task(task)
    digest = sha256_text(f"{int(index)}|{normalized_task}")
    return f"sec_{digest[:16]}"


def first_markdown_heading(markdown: str | None, fallback: str = "") -> str:
    """Extract the first ATX heading text without requiring the Markdown parser."""
    for line in str(markdown or "").splitlines():
        match = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", line)
        if match:
            title = re.sub(r"[*_`\[\]]", "", match.group(1)).strip()
            if title:
                return title
    return str(fallback or "").strip()


def default_checkpoint_root() -> Path:
    """Resolve the process-wide default checkpoint root.

    Environment variables allow offline tests and deployments to redirect state
    without changing constructor call sites.  The default lives under
    ``outputs/`` because that directory is already the repository's generated
    artifact area and is ignored by git.
    """
    for env_name in ENV_CHECKPOINT_DIRS:
        raw = os.getenv(env_name)
        if raw:
            return Path(raw).expanduser()
    return DEFAULT_CHECKPOINT_DIRNAME


def resolve_checkpoint_path(
    checkpoint_path: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    checkpoint_id: str | None = None,
) -> Path:
    """Resolve the JSON state file for one report fingerprint."""
    if checkpoint_path:
        path = Path(checkpoint_path).expanduser()
        if path.is_dir():
            return path / CHECKPOINT_FILENAME
        return path

    root = Path(checkpoint_dir).expanduser() if checkpoint_dir else default_checkpoint_root()
    state_id = checkpoint_id or "report"
    return root / state_id / CHECKPOINT_FILENAME


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        # Some filesystems (notably some network/sandbox mounts) do not support
        # directory fsync.  The atomic rename itself still provides the main
        # crash boundary.
        pass
    finally:
        os.close(descriptor)


@dataclass
class SectionCheckpoint:
    """One completed subtopic chapter and the runtime metadata needed to reuse it."""

    index: int
    key: str
    task: str
    report: str
    title: str = ""
    draft_section_titles: list[str] = dataclasses.field(default_factory=list)
    headers: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    extracted_sections: list[dict[str, str]] = dataclasses.field(default_factory=list)
    visited_urls: list[str] = dataclasses.field(default_factory=list)
    cost_usd: float = 0.0
    content_sha256: str = ""
    run_id: str = ""
    created_at: str = dataclasses.field(default_factory=utc_now_iso)
    updated_at: str = dataclasses.field(default_factory=utc_now_iso)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SectionCheckpoint":
        return cls(
            index=int(data.get("index", 0)),
            key=str(data.get("key", "")),
            task=str(data.get("task", "")),
            report=str(data.get("report", "")),
            title=str(data.get("title", "")),
            draft_section_titles=list(data.get("draft_section_titles", []) or []),
            headers=list(data.get("headers", []) or []),
            extracted_sections=list(data.get("extracted_sections", []) or []),
            visited_urls=list(data.get("visited_urls", []) or []),
            cost_usd=float(data.get("cost_usd", 0.0) or 0.0),
            content_sha256=str(data.get("content_sha256", "")),
            run_id=str(data.get("run_id", "")),
            created_at=str(data.get("created_at", utc_now_iso())),
            updated_at=str(data.get("updated_at", data.get("created_at", utc_now_iso()))),
        )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class ReportCheckpointState:
    """All durable progress for one logical report request."""

    checkpoint_id: str = ""
    fingerprint: str = ""
    query: str = ""
    schema_version: int = SCHEMA_VERSION
    status: str = STATUS_IN_PROGRESS
    run_id: str = dataclasses.field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: str = dataclasses.field(default_factory=utc_now_iso)
    updated_at: str = dataclasses.field(default_factory=utc_now_iso)
    outline: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    section_order: list[str] = dataclasses.field(default_factory=list)
    sections: dict[str, SectionCheckpoint] = dataclasses.field(default_factory=dict)
    introduction: Optional[str] = None
    introduction_cost_usd: float = 0.0
    main_agent: Optional[str] = None
    main_role: Optional[str] = None
    main_urls: list[str] = dataclasses.field(default_factory=list)
    main_cost_usd: float = 0.0
    final_report: Optional[str] = None
    total_cost_usd: float = 0.0
    last_error: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReportCheckpointState":
        sections = {
            str(key): SectionCheckpoint.from_dict(section)
            for key, section in (data.get("sections", {}) or {}).items()
        }
        return cls(
            checkpoint_id=str(data.get("checkpoint_id", "")),
            fingerprint=str(data.get("fingerprint", "")),
            query=str(data.get("query", "")),
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
            status=str(data.get("status", STATUS_IN_PROGRESS)),
            run_id=str(data.get("run_id", "") or uuid.uuid4().hex[:12]),
            created_at=str(data.get("created_at", utc_now_iso())),
            updated_at=str(data.get("updated_at", utc_now_iso())),
            outline=list(data.get("outline", []) or []),
            section_order=list(data.get("section_order", []) or []),
            sections=sections,
            introduction=data.get("introduction"),
            introduction_cost_usd=float(data.get("introduction_cost_usd", 0.0) or 0.0),
            main_agent=data.get("main_agent"),
            main_role=data.get("main_role"),
            main_urls=list(data.get("main_urls", []) or []),
            main_cost_usd=float(data.get("main_cost_usd", 0.0) or 0.0),
            final_report=data.get("final_report"),
            total_cost_usd=float(data.get("total_cost_usd", 0.0) or 0.0),
            last_error=data.get("last_error"),
        )

    def to_dict(self) -> dict[str, Any]:
        data = dataclasses.asdict(self)
        # dataclasses.asdict already converts nested dataclasses; keep the JSON
        # shape explicit so older/newer readers can inspect it easily.
        data["sections"] = {key: section.to_dict() for key, section in self.sections.items()}
        return data

    def ordered_sections(self, outline: Iterable[dict[str, Any]] | None = None) -> list[SectionCheckpoint]:
        """Return completed sections in report/outline order."""
        if outline is not None:
            ordered_keys = [
                section_key_for(index, item.get("task", ""))
                for index, item in enumerate(outline)
            ]
        else:
            ordered_keys = list(self.section_order)
        result = []
        seen = set()
        for key in ordered_keys:
            section = self.sections.get(key)
            if section is not None and key not in seen:
                result.append(section)
                seen.add(key)
        # Preserve any records whose keys were not represented in the supplied
        # outline instead of silently dropping durable work.
        for key, section in self.sections.items():
            if key not in seen:
                result.append(section)
        return result

    def all_visited_urls(self) -> list[str]:
        urls = set(self.main_urls)
        for section in self.sections.values():
            urls.update(section.visited_urls)
        return sorted(urls)


@dataclass
class ResumeSectionStatus:
    """One chapter's origin in the current resume run."""

    index: int
    key: str
    task: str
    title: str
    origin: str
    report_chars: int
    checkpoint_updated_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class ResumeSummary:
    """Structured accounting of reused and newly generated chapters."""

    checkpoint_path: str | None = None
    resume_enabled: bool = True
    resumed: bool = False
    completed_cached: bool = False
    outline_reused: bool = False
    introduction_reused: bool = False
    reused_sections: list[ResumeSectionStatus] = dataclasses.field(default_factory=list)
    generated_sections: list[ResumeSectionStatus] = dataclasses.field(default_factory=list)

    def add_reused(self, section: ResumeSectionStatus) -> None:
        self.reused_sections.append(section)
        self.resumed = True

    def add_generated(self, section: ResumeSectionStatus) -> None:
        self.generated_sections.append(section)

    @property
    def reused_count(self) -> int:
        return len(self.reused_sections)

    @property
    def generated_count(self) -> int:
        return len(self.generated_sections)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_path": self.checkpoint_path,
            "resume_enabled": self.resume_enabled,
            "resumed": self.resumed,
            "completed_cached": self.completed_cached,
            "outline_reused": self.outline_reused,
            "introduction_reused": self.introduction_reused,
            "reused_sections": [item.to_dict() for item in self.reused_sections],
            "generated_sections": [item.to_dict() for item in self.generated_sections],
        }

    def render(self) -> str:
        lines = [
            "[report-resume] 报告断点恢复 / report checkpoint resume",
            f"[report-resume] checkpoint: {self.checkpoint_path or '(disabled)'}",
            (
                f"[report-resume] 来自上次进度的章节 / sections reused from previous "
                f"progress: {self.reused_count}"
            ),
        ]
        if self.reused_sections:
            for item in self.reused_sections:
                title = item.title or item.task
                lines.append(
                    f"  - [previous] #{item.index + 1} {title} "
                    f"(task: {item.task}; {item.report_chars} chars; saved: "
                    f"{item.checkpoint_updated_at or 'unknown'})"
                )
        else:
            lines.append("  - (none)")

        lines.append(
            f"[report-resume] 本次新生成的章节 / sections generated in this run: "
            f"{self.generated_count}"
        )
        if self.generated_sections:
            for item in self.generated_sections:
                title = item.title or item.task
                lines.append(
                    f"  - [current] #{item.index + 1} {title} "
                    f"(task: {item.task}; {item.report_chars} chars)"
                )
        else:
            lines.append("  - (none)")

        if self.completed_cached:
            lines.append(
                "[report-resume] 完整报告已存在于断点中，本次直接复用最终报告 / "
                "complete cached report returned without regenerating chapters"
            )
        return "\n".join(lines)


class ReportCheckpointStore:
    """Read and atomically write :class:`ReportCheckpointState` files."""

    def __init__(
        self,
        path: str | Path,
        *,
        fingerprint: str = "",
        query: str = "",
    ) -> None:
        self.path = Path(path).expanduser()
        self.fingerprint = fingerprint
        self.query = query
        self.run_id = uuid.uuid4().hex[:12]
        self._thread_lock = threading.RLock()
        self.state = ReportCheckpointState(
            checkpoint_id=fingerprint[:20] or self.path.parent.name,
            fingerprint=fingerprint,
            query=query,
            run_id=self.run_id,
        )

    def load(self) -> ReportCheckpointState | None:
        """Load an existing checkpoint, returning ``None`` when absent/invalid."""
        if not self.path.is_file():
            return None

        try:
            with self.path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            state = ReportCheckpointState.from_dict(data)
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            backup_path = self.path.with_name(
                f"{self.path.name}.corrupt-{datetime.now(timezone.utc):%Y%m%d%H%M%S}"
            )
            try:
                self.path.rename(backup_path)
            except OSError:
                pass
            print(
                f"[report-resume] Warning: unreadable checkpoint {self.path}: "
                f"{type(exc).__name__}: {exc}; starting a fresh progress state.",
                flush=True,
            )
            return None

        if self.fingerprint and state.fingerprint and state.fingerprint != self.fingerprint:
            print(
                f"[report-resume] Checkpoint fingerprint mismatch at {self.path}; "
                "ignoring progress from a different request/configuration.",
                flush=True,
            )
            return None

        self.state = state
        return state

    def save(self, state: ReportCheckpointState | None = None) -> Path:
        """Atomically persist ``state`` and return the checkpoint path."""
        state = state or self.state
        state.updated_at = utc_now_iso()
        self.state = state

        with self._thread_lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = self.path.with_name(self.path.name + ".lock")
            with FileLock(lock_path, timeout=10):
                temporary_path = self.path.with_name(
                    f".{self.path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
                )
                try:
                    with temporary_path.open("w", encoding="utf-8") as handle:
                        json.dump(state.to_dict(), handle, ensure_ascii=False, indent=2)
                        handle.write("\n")
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(temporary_path, self.path)
                    _fsync_directory(self.path.parent)
                except BaseException:
                    try:
                        temporary_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise
        return self.path

    def upsert_section(
        self,
        state: ReportCheckpointState,
        section: SectionCheckpoint,
        *,
        ordered_keys: list[str] | None = None,
    ) -> None:
        state.sections[section.key] = section
        if ordered_keys is not None:
            state.section_order = list(ordered_keys)
        elif section.key not in state.section_order:
            state.section_order.append(section.key)


# Descriptive aliases for callers that prefer progress-tracker terminology.
ReportProgressStore = ReportCheckpointStore
ReportProgressCheckpoint = ReportCheckpointState
SectionProgress = SectionCheckpoint
