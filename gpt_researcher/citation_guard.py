"""Citation grounding and research deadline contracts.

The report pipeline uses this module as a deterministic final gate.  Every
citation is resolved to a source record collected during the run and matched
to a sentence in that source's original text.  Claims that cannot be matched
are removed from the report instead of being presented as sourced findings.

The module is intentionally dependency-free so the verification rules can be
unit tested with small local samples and reused by alternative runners.
"""

from __future__ import annotations

import contextlib
import math
import re
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from html import unescape
from typing import Any, Callable, Iterable, Optional
from urllib.parse import urlsplit


#: The acceptance contract for the ten-source/five-page task is 15 minutes.
DEFAULT_RESEARCH_TIME_LIMIT_SECONDS = 15 * 60

#: A typical rendered page is about 500 words in this project's markdown/PDF
#: output path.  The CLI/spec helper uses this only when ``--target-pages``
#: is supplied; ordinary reports keep ``TOTAL_WORDS`` from configuration.
DEFAULT_WORDS_PER_PAGE = 500

#: Lexical acceptance threshold.  Exact normalized sentences score 1.0; this
#: threshold also admits small wording/normalization differences in samples.
DEFAULT_EVIDENCE_SCORE_THRESHOLD = 0.58

_REF_HEADING_RE = re.compile(
    r"(?im)^#{1,6}[ \t]*(?:references?|sources?|citations?|bibliography|"
    r"参考(?:文献|资料|来源)|引用(?:文献|来源)?|来源(?:列表|清单)?)\s*$"
)
_MARKDOWN_LINK_RE = re.compile(
    r"(?<!!)\[(?P<label>[^\]\n]+)\]\((?P<target>[^)\s]+)\)"
)
_NUMERIC_CITATION_RE = re.compile(
    r"(?<![\w\[])\[(?P<numbers>\d+(?:\s*[,，;；\-–—~至]\s*\d+)*)\](?!\s*\()"
)
_BARE_URL_RE = re.compile(r"https?://[^\s)>\]\"']+")
_FENCED_CODE_RE = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)
_FRONTMATTER_RE = re.compile(r"\A---\n.*?\n---\n?", re.DOTALL)
_SENTENCE_UNIT_RE = re.compile(
    r"[^.!?。！？；;\n]+(?:[.!?。！？；;]+|\n|$)", re.UNICODE
)
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*%?")
_HAN_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_LATIN_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.%+-]*")

_META_CLAIM_PREFIXES = (
    "this report",
    "this article",
    "this section",
    "this chapter",
    "the report",
    "we will",
    "we discuss",
    "we examine",
    "let us",
    "table of contents",
    "in this report",
    "in this section",
    "本报告",
    "本文",
    "本章",
    "本节",
    "接下来",
    "下面",
    "以上",
)


class ResearchTimeoutError(RuntimeError):
    """Raised when a research run exceeds its configured wall-clock budget."""

    def __init__(self, message: str, *, limit_seconds: float, elapsed_seconds: float,
                 stage: str = "research"):
        super().__init__(message)
        self.limit_seconds = float(limit_seconds)
        self.elapsed_seconds = float(elapsed_seconds)
        self.stage = stage


class CitationGroundingError(RuntimeError):
    """Raised when a grounding gate cannot produce a safe report."""


@dataclass(frozen=True)
class ResearchTaskSpec:
    """Typed encoding of the acceptance task's scale and time constraints."""

    source_count: Optional[int] = None
    target_pages: Optional[int] = None
    words_per_page: int = DEFAULT_WORDS_PER_PAGE
    time_limit_seconds: float = DEFAULT_RESEARCH_TIME_LIMIT_SECONDS
    citation_grounding: bool = True

    @property
    def target_word_count(self) -> Optional[int]:
        if not self.target_pages or self.target_pages <= 0:
            return None
        return max(1, int(self.target_pages) * int(self.words_per_page))

    @classmethod
    def from_config(cls, cfg: Any, **overrides: Any) -> "ResearchTaskSpec":
        values = {
            "source_count": getattr(cfg, "target_source_count", None),
            "target_pages": getattr(cfg, "target_pages", None),
            "time_limit_seconds": getattr(
                cfg, "research_time_limit_seconds", DEFAULT_RESEARCH_TIME_LIMIT_SECONDS
            ),
            "citation_grounding": getattr(cfg, "citation_grounding_enabled", True),
        }
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)


@dataclass
class ResearchDeadline:
    """Monotonic wall-clock deadline with a clear timeout error."""

    limit_seconds: float = DEFAULT_RESEARCH_TIME_LIMIT_SECONDS
    started_at: float = field(default_factory=time.monotonic)
    clock: Callable[[], float] = time.monotonic

    def __post_init__(self) -> None:
        self.limit_seconds = validate_time_limit(self.limit_seconds)
        # The default factory binds time.monotonic at construction; allow tests
        # to inject a clock while keeping the public constructor simple.
        if self.clock is not time.monotonic and self.started_at == time.monotonic():
            self.started_at = self.clock()

    def reset(self) -> "ResearchDeadline":
        self.started_at = self.clock()
        return self

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, self.clock() - self.started_at)

    @property
    def remaining_seconds(self) -> Optional[float]:
        if self.limit_seconds <= 0:
            return None
        return max(0.0, self.limit_seconds - self.elapsed_seconds)

    @property
    def expired(self) -> bool:
        return self.limit_seconds > 0 and self.elapsed_seconds >= self.limit_seconds

    def check(self, stage: str = "research") -> None:
        if not self.expired:
            return
        raise ResearchTimeoutError(
            f"Research {stage} exceeded its {self.limit_seconds:g} second "
            f"({self.limit_seconds / 60:g} minute) limit after "
            f"{self.elapsed_seconds:.1f} seconds.",
            limit_seconds=self.limit_seconds,
            elapsed_seconds=self.elapsed_seconds,
            stage=stage,
        )


def validate_time_limit(value: Any) -> float:
    try:
        if isinstance(value, bool):
            raise ValueError("boolean is not a duration")
        limit = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("research_time_limit_seconds must be a finite non-negative number") from exc
    if not math.isfinite(limit) or limit < 0:
        raise ValueError("research_time_limit_seconds must be a finite non-negative number")
    return limit


@contextlib.contextmanager
def deadline_context(limit_seconds: float):
    """Use ``asyncio.timeout`` when a positive limit is configured."""

    import asyncio

    limit = validate_time_limit(limit_seconds)
    if limit <= 0:
        yield
        return
    try:
        with asyncio.timeout(limit):
            yield
    except TimeoutError as exc:
        raise ResearchTimeoutError(
            f"Research exceeded its {limit:g} second ({limit / 60:g} minute) limit.",
            limit_seconds=limit,
            elapsed_seconds=limit,
        ) from exc


def source_key(url: Optional[str]) -> str:
    """Stable identity for a source URL, ignoring protocol/www/trailing slash."""

    if not url:
        return ""
    value = str(url).strip().strip("<>").rstrip(".,;)")
    try:
        parsed = urlsplit(value)
        host = parsed.netloc.lower().removeprefix("www.")
        if not host:
            return value.lower()
        path = re.sub(r"/+$", "", parsed.path or "")
        if parsed.query:
            return f"{host}{path}?{parsed.query}"
        return f"{host}{path}"
    except Exception:
        return value.lower()


def source_path_key(url: Optional[str]) -> str:
    key = source_key(url)
    return key.split("?", 1)[0]


def normalize_text(text: Any) -> str:
    """Normalize prose for lexical comparison without changing offsets."""

    if text is None:
        return ""
    value = unescape(str(text))
    value = _BARE_URL_RE.sub(" ", value)
    value = value.replace("*", " ").replace("#", " ").replace("`", " ")
    value = value.replace("_", " ")
    value = re.sub(r"[^\w\u4e00-\u9fff]+", " ", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip().lower()


def tokenize_for_evidence(text: str) -> set[str]:
    normalized = normalize_text(text)
    tokens = set(_LATIN_TOKEN_RE.findall(normalized))
    for run in _HAN_RUN_RE.findall(normalized):
        if len(run) == 1:
            tokens.add(run)
        else:
            tokens.update(run[i : i + 2] for i in range(len(run) - 1))
    return {token for token in tokens if len(token) > 1 or re.search(r"[\u4e00-\u9fff]", token)}


def split_sentences(text: Any) -> list[str]:
    """Split cleaned source text into candidate supporting sentences."""

    if not text:
        return []
    value = unescape(str(text))
    value = _BARE_URL_RE.sub(" ", value)
    sentences: list[str] = []
    for match in _SENTENCE_UNIT_RE.finditer(value):
        sentence = re.sub(r"\s+", " ", match.group(0)).strip()
        if len(normalize_text(sentence)) >= 2:
            sentences.append(sentence)
    return sentences


def evidence_score(claim: str, sentence: str) -> float:
    """Return a 0..1 support score for a claim against one source sentence."""

    claim_norm = normalize_text(claim)
    sentence_norm = normalize_text(sentence)
    if not claim_norm or not sentence_norm:
        return 0.0
    if claim_norm == sentence_norm:
        return 1.0
    if claim_norm in sentence_norm:
        # A claim may be a clause inside a longer source sentence.  Require a
        # nontrivial claim so generic phrases do not score as evidence.
        return 0.98 if len(claim_norm.split()) >= 3 or len(claim_norm) >= 12 else 0.72
    if sentence_norm in claim_norm and len(sentence_norm) >= 20:
        return 0.95

    sequence = SequenceMatcher(None, claim_norm, sentence_norm, autojunk=False).ratio()
    claim_tokens = tokenize_for_evidence(claim)
    sentence_tokens = tokenize_for_evidence(sentence)
    if claim_tokens:
        coverage = len(claim_tokens & sentence_tokens) / len(claim_tokens)
        union = claim_tokens | sentence_tokens
        jaccard = len(claim_tokens & sentence_tokens) / len(union) if union else 0.0
    else:
        coverage = jaccard = 0.0

    claim_numbers = set(_NUMBER_RE.findall(claim.replace(",", "")))
    sentence_numbers = set(_NUMBER_RE.findall(sentence.replace(",", "")))
    if claim_numbers:
        number_coverage = len(claim_numbers & sentence_numbers) / len(claim_numbers)
    else:
        number_coverage = 1.0

    lexical = max(coverage, 0.65 * coverage + 0.35 * jaccard)
    score = max(sequence, 0.72 * lexical + 0.28 * number_coverage)
    if number_coverage < 1.0 and claim_numbers:
        score *= 0.72 + 0.28 * number_coverage
    return min(1.0, round(score, 4))


@dataclass
class EvidenceMatch:
    sentence: str
    score: float


def find_supporting_sentence(
    claim: str,
    source_content: str,
    threshold: float = DEFAULT_EVIDENCE_SCORE_THRESHOLD,
) -> Optional[EvidenceMatch]:
    """Find the best source sentence supporting ``claim``.

    Returns the best match even when it is below threshold; callers use
    :attr:`EvidenceMatch.score` and the configured threshold to decide.
    """

    sentences = split_sentences(source_content)
    if not sentences:
        return None

    # Cheap exact containment fast path avoids SequenceMatcher over every chunk.
    claim_norm = normalize_text(claim)
    for sentence in sentences:
        sentence_norm = normalize_text(sentence)
        if claim_norm and (claim_norm == sentence_norm or claim_norm in sentence_norm):
            return EvidenceMatch(sentence=sentence, score=1.0 if claim_norm == sentence_norm else 0.98)

    best: Optional[EvidenceMatch] = None
    claim_tokens = tokenize_for_evidence(claim)
    candidates = sentences
    if claim_tokens:
        ranked = []
        for index, sentence in enumerate(sentences):
            overlap = len(claim_tokens & tokenize_for_evidence(sentence))
            if overlap:
                ranked.append((overlap, index, sentence))
        if ranked:
            ranked.sort(key=lambda item: (-item[0], item[1]))
            candidates = [item[2] for item in ranked[:12]]

    for sentence in candidates:
        score = evidence_score(claim, sentence)
        if best is None or score > best.score:
            best = EvidenceMatch(sentence=sentence, score=score)
    if best is not None and best.score >= threshold:
        return best
    # Keep the closest candidate for diagnostics, but mark callers decide.
    return best


@dataclass
class SourceRecord:
    url: str = ""
    source_id: Optional[str] = None
    title: str = ""
    content: str = ""
    fetch_ok: bool = True
    failure_reason: Optional[str] = None
    order: int = 0

    @property
    def key(self) -> str:
        return source_key(self.url) or (f"id:{self.source_id}" if self.source_id is not None else "")

    @property
    def has_content(self) -> bool:
        return bool(self.content and self.content.strip())

    @classmethod
    def from_mapping(cls, data: Any, order: int = 0) -> "SourceRecord":
        if isinstance(data, str):
            return cls(url=data, order=order, fetch_ok=False)
        if not isinstance(data, dict):
            return cls(order=order, fetch_ok=False)

        url = _first_string(data, ("url", "href", "link", "source_url", "source", "target"))
        content_value = _first_value(data, ("raw_content", "content", "text", "body", "page_content", "summary"))
        if isinstance(content_value, (list, tuple)):
            content = "\n".join(str(item) for item in content_value if item is not None)
        elif content_value is None:
            content = ""
        else:
            content = str(content_value)

        source_id = _first_value(data, ("source_id", "cite_id", "citation_id", "id", "number", "index"))
        if source_id is not None:
            source_id = str(source_id).strip()
        title = _first_string(data, ("title", "name", "document_title"))
        failure_reason = _first_string(data, ("failure_reason", "error", "error_message", "reason_code", "reason"))
        status = str(data.get("status") or "").lower()
        fetch_ok = (
            bool(content.strip())
            and status != "failed"
            and data.get("fetch_failed") is not True
            and data.get("fetch_ok") is not False
            and data.get("raw_content") is not None
            if "raw_content" in data
            else bool(content.strip())
            and status != "failed"
            and data.get("fetch_failed") is not True
            and data.get("fetch_ok") is not False
        )
        if failure_reason and not content.strip():
            fetch_ok = False
        return cls(
            url=url or "",
            source_id=source_id,
            title=title or "",
            content=content or "",
            fetch_ok=fetch_ok,
            failure_reason=failure_reason or None,
            order=order,
        )


def _first_string(data: dict[str, Any], keys: Iterable[str]) -> str:
    value = _first_value(data, keys)
    return str(value).strip() if value is not None and not isinstance(value, (dict, list)) else ""


def _first_value(data: dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        value = data.get(key)
        if value not in (None, ""):
            return value
    return None


def build_source_records(
    sources: Optional[Iterable[Any]] = None,
    failures: Optional[Iterable[Any]] = None,
    attempted_urls: Optional[Iterable[str]] = None,
) -> list[SourceRecord]:
    """Merge source payloads, failure rows, and attempted URLs by URL identity."""

    records: dict[str, SourceRecord] = {}
    order = 0

    def add(record: SourceRecord) -> SourceRecord:
        nonlocal order
        key = record.key
        existing = records.get(key) if key else None
        if existing is None and record.source_id is not None:
            existing = next((r for r in records.values() if r.source_id == record.source_id), None)
        if existing is not None:
            if record.content and not existing.content:
                existing.content = record.content
            if record.title and not existing.title:
                existing.title = record.title
            if record.source_id and not existing.source_id:
                existing.source_id = record.source_id
            if record.failure_reason and not existing.failure_reason:
                existing.failure_reason = record.failure_reason
            if record.has_content:
                existing.fetch_ok = True
                existing.failure_reason = None
            elif not existing.has_content:
                existing.fetch_ok = existing.fetch_ok and record.fetch_ok
            return existing
        record.order = order
        order += 1
        if key:
            records[key] = record
        else:
            records[f"__unkeyed_{order}"] = record
        return record

    for item in sources or []:
        if isinstance(item, SourceRecord):
            add(item)
        else:
            add(SourceRecord.from_mapping(item, order=order))
    for item in failures or []:
        if isinstance(item, SourceRecord):
            add(item)
        elif isinstance(item, dict):
            record = SourceRecord.from_mapping(item)
            if not record.failure_reason:
                record.failure_reason = "CONTENT_UNAVAILABLE"
            record.fetch_ok = False
            add(record)
        else:
            add(SourceRecord(url=str(item), fetch_ok=False, failure_reason="FETCH_FAILED"))
    for url in attempted_urls or []:
        if isinstance(url, str) and url.strip():
            add(SourceRecord(url=url.strip(), fetch_ok=False, failure_reason="NO_USABLE_CONTENT"))
    return list(records.values())


@dataclass
class ReferenceMap:
    number_to_url: dict[str, str] = field(default_factory=dict)
    url_to_number: dict[str, str] = field(default_factory=dict)


def parse_reference_map(reference_text: str) -> ReferenceMap:
    """Parse numbered/linked reference entries into numeric and URL maps."""

    ref_map = ReferenceMap()
    if not reference_text:
        return ref_map

    for match in re.finditer(r"(?m)^\s*\[(\d{1,3})\]\s*:\s*(\S+)", reference_text):
        number, target = match.group(1), match.group(2).rstrip(".,;)")
        _register_reference(ref_map, number, target)

    lines = reference_text.splitlines()
    for line_index, line in enumerate(lines, start=1):
        numbered = re.match(
            r"^\s*(?:\[?(?P<number>\d{1,3})\]?[.)、]|\d{1,3}[.)、])\s*(?P<rest>.*)$",
            line,
        )
        if not numbered:
            continue
        number = numbered.group("number") or re.match(r"^\s*\[?(\d{1,3})", line).group(1)
        rest = numbered.group("rest")
        link = _MARKDOWN_LINK_RE.search(rest)
        target = link.group("target") if link else None
        if target is None:
            bare = _BARE_URL_RE.search(rest)
            target = bare.group(0) if bare else None
        if target:
            _register_reference(ref_map, str(number), target)

    for index, link in enumerate(_MARKDOWN_LINK_RE.finditer(reference_text), start=1):
        target = link.group("target")
        label = link.group("label").strip()
        number = label if label.isdigit() else ref_map.url_to_number.get(source_key(target)) or str(index)
        _register_reference(ref_map, number, target)
    return ref_map


def _register_reference(ref_map: ReferenceMap, number: str, target: str) -> None:
    number = str(number).strip()
    target = target.strip().strip("<>").rstrip(".,;)")
    if number and target and number not in ref_map.number_to_url:
        ref_map.number_to_url[number] = target
    key = source_key(target)
    if key and key not in ref_map.url_to_number:
        ref_map.url_to_number[key] = number


@dataclass
class CitationCheck:
    ordinal: int
    raw: str
    label: str
    target: str = ""
    number: Optional[str] = None
    claim: str = ""
    unit_start: int = 0
    unit_end: int = 0
    marker_start: int = 0
    marker_end: int = 0
    source_url: str = ""
    source_id: Optional[str] = None
    evidence: Optional[str] = None
    evidence_score: float = 0.0
    supported: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ordinal": self.ordinal,
            "raw": self.raw,
            "label": self.label,
            "target": self.target,
            "number": self.number,
            "claim": self.claim,
            "source_url": self.source_url,
            "source_id": self.source_id,
            "evidence": self.evidence,
            "evidence_score": self.evidence_score,
            "supported": self.supported,
            "reason": self.reason,
        }


@dataclass
class ClaimFinding:
    text: str
    start: int
    end: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "start": self.start, "end": self.end, "reason": self.reason}


@dataclass
class CitationAudit:
    report: str
    citations: list[CitationCheck] = field(default_factory=list)
    unsupported_claims: list[ClaimFinding] = field(default_factory=list)
    source_count: int = 0
    usable_source_count: int = 0
    threshold: float = DEFAULT_EVIDENCE_SCORE_THRESHOLD
    reference_map: ReferenceMap = field(default_factory=ReferenceMap)

    @property
    def valid(self) -> bool:
        return not self.invalid_citations and not self.unsupported_claims

    @property
    def invalid_citations(self) -> list[CitationCheck]:
        return [citation for citation in self.citations if not citation.supported]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "source_count": self.source_count,
            "usable_source_count": self.usable_source_count,
            "threshold": self.threshold,
            "citation_count": len(self.citations),
            "supported_citation_count": sum(c.supported for c in self.citations),
            "invalid_citations": [c.to_dict() for c in self.invalid_citations],
            "unsupported_claims": [c.to_dict() for c in self.unsupported_claims],
        }


@dataclass
class GroundingEnforcement:
    report: str
    audit: CitationAudit
    removed_units: list[dict[str, Any]] = field(default_factory=list)
    status: str = "grounded"

    @property
    def changed(self) -> bool:
        return bool(self.removed_units)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "changed": self.changed,
            "removed_units": self.removed_units,
            "audit": self.audit.to_dict(),
        }


def _mask_url_punctuation(text: str) -> str:
    """Replace punctuation inside URLs with same-length characters for splitting."""

    def mask_target(match: re.Match[str]) -> str:
        target = match.group(1)
        return "(" + re.sub(r"[.!?。！？；;]", "_", target) + ")"

    masked = re.sub(r"\((?P<target>[^)\s]+)\)", mask_target, text)
    masked = _BARE_URL_RE.sub(lambda m: re.sub(r"[.!?。！？；;]", "_", m.group(0)), masked)
    return masked


def _strip_citation_markup(text: str) -> str:
    cleaned = _MARKDOWN_LINK_RE.sub(" ", text)
    cleaned = _NUMERIC_CITATION_RE.sub(" ", cleaned)
    cleaned = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.strip(" \t\r\n()[]（）")


def _fenced_ranges(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _FENCED_CODE_RE.finditer(text)]


def _in_ranges(start: int, end: int, ranges: list[tuple[int, int]]) -> bool:
    return any(start >= lo and end <= hi for lo, hi in ranges)


def is_unsupported_claim(text: str) -> bool:
    """Heuristic for a substantive factual unit that has no citation marker."""

    stripped = text.strip()
    if not stripped or stripped.lstrip().startswith("#"):
        return False
    if re.fullmatch(r"[\s|:\-=]+", stripped):
        return False
    if re.fullmatch(r"[-*_]{3,}", stripped):
        return False
    if stripped.rstrip().endswith(("?", "？")):
        return False

    plain = _strip_citation_markup(stripped)
    normalized = normalize_text(plain)
    han_length = sum(len(run) for run in _HAN_RUN_RE.findall(plain))
    if len(normalized) < 24 and han_length < 12:
        return False
    lower = plain.lower().lstrip("-*•0123456789.、) ")
    if any(lower.startswith(prefix) for prefix in _META_CLAIM_PREFIXES):
        # Meta sentences can still contain a concrete factual assertion; number
        # signals keep those under the citation gate.
        if not _NUMBER_RE.search(plain):
            return False
    return True


def _resolve_source(
    *,
    target: str,
    number: Optional[str],
    reference_map: ReferenceMap,
    records_by_key: dict[str, SourceRecord],
    records_by_id: dict[str, SourceRecord],
    ordered_records: list[SourceRecord],
) -> Optional[SourceRecord]:

    if target:
        key = source_key(target)
        record = records_by_key.get(key) or records_by_key.get(source_path_key(target))
        if record is not None:
            return record
        mapped_number = reference_map.url_to_number.get(key)
        if mapped_number:
            record = records_by_id.get(str(mapped_number))
            if record:
                return record

    if number is not None:
        record = records_by_id.get(str(number))
        if record is not None:
            return record
        mapped_target = reference_map.number_to_url.get(str(number))
        if mapped_target:
            record = records_by_key.get(source_key(mapped_target)) or records_by_key.get(
                source_path_key(mapped_target)
            )
            if record is not None:
                return record
        if str(number).isdigit():
            index = int(number) - 1
            if 0 <= index < len(ordered_records):
                return ordered_records[index]
    return None


def audit_report(
    report: str,
    sources: Optional[Iterable[Any]] = None,
    *,
    failures: Optional[Iterable[Any]] = None,
    attempted_urls: Optional[Iterable[str]] = None,
    threshold: float = DEFAULT_EVIDENCE_SCORE_THRESHOLD,
    check_uncited_claims: bool = True,
) -> CitationAudit:
    """Audit all inline citations and uncited substantive claims in ``report``.

    ``sources`` accepts :class:`SourceRecord` objects, scraper dictionaries,
    or URL strings.  The returned audit contains evidence sentences and the
    exact spans that enforcement should remove.
    """

    if not isinstance(report, str):
        report = "" if report is None else str(report)
    records = build_source_records(sources, failures=failures, attempted_urls=attempted_urls)
    usable = [record for record in records if record.has_content]
    records_by_key: dict[str, SourceRecord] = {}
    records_by_id: dict[str, SourceRecord] = {}
    for record in records:
        if record.key:
            records_by_key.setdefault(record.key, record)
            records_by_key.setdefault(source_path_key(record.url), record)
        if record.source_id is not None:
            records_by_id.setdefault(str(record.source_id), record)

    ref_match = _REF_HEADING_RE.search(report)
    body = report[: ref_match.start()] if ref_match else report
    reference_text = report[ref_match.start() :] if ref_match else ""
    reference_map = parse_reference_map(reference_text)

    frontmatter = _FRONTMATTER_RE.match(report)
    skip_ranges = _fenced_ranges(report)
    if frontmatter:
        skip_ranges.append((frontmatter.start(), frontmatter.end()))

    audit = CitationAudit(
        report=report,
        source_count=len(records),
        usable_source_count=len(usable),
        threshold=float(threshold),
        reference_map=reference_map,
    )
    citation_ordinal = 0

    # Audit blank-line-separated blocks.  A citation may be on the same line,
    # after the terminal period, or on the next wrapped line; keeping the whole
    # block together prevents the marker from becoming an empty claim unit.
    # Source evidence matching still splits the original source into sentences.
    block_spans: list[tuple[int, int, str]] = []
    block_pos = 0
    for separator in re.finditer(r"(?:\r?\n)[ \t]*(?:\r?\n)+", body):
        block = body[block_pos:separator.start()]
        if block.strip():
            block_spans.append((block_pos, separator.start(), block))
        block_pos = separator.end()
    tail_block = body[block_pos:]
    if tail_block.strip():
        block_spans.append((block_pos, len(body), tail_block))

    for unit_start, unit_end, unit in block_spans:
        if _in_ranges(unit_start, unit_end, skip_ranges):
            continue
        unit_citations: list[CitationCheck] = []

        for link in _MARKDOWN_LINK_RE.finditer(unit):
            citation_ordinal += 1
            target = link.group("target").strip()
            label = link.group("label").strip()
            number = label if label.isdigit() else (None if not target.startswith("#") else target.lstrip("#"))
            citation = CitationCheck(
                ordinal=citation_ordinal,
                raw=link.group(0),
                label=label,
                target=target,
                number=number,
                claim=_strip_citation_markup(unit),
                unit_start=unit_start,
                unit_end=unit_end,
                marker_start=unit_start + link.start(),
                marker_end=unit_start + link.end(),
            )
            unit_citations.append(citation)

        for numeric in _NUMERIC_CITATION_RE.finditer(unit):
            numbers = [part.strip() for part in re.split(r"[,，;；\-–—~至]", numeric.group("numbers")) if part.strip()]
            for number in numbers:
                citation_ordinal += 1
                citation = CitationCheck(
                    ordinal=citation_ordinal,
                    raw=numeric.group(0),
                    label=number,
                    number=number,
                    claim=_strip_citation_markup(unit),
                    unit_start=unit_start,
                    unit_end=unit_end,
                    marker_start=unit_start + numeric.start(),
                    marker_end=unit_start + numeric.end(),
                )
                unit_citations.append(citation)

        for citation in unit_citations:
            source = _resolve_source(
                target=citation.target,
                number=citation.number,
                reference_map=reference_map,
                records_by_key=records_by_key,
                records_by_id=records_by_id,
                ordered_records=records,
            )
            if source is None:
                citation.reason = "SOURCE_NOT_FOUND_IN_RETRIEVED_SOURCES"
            elif not source.has_content:
                citation.source_url = source.url
                citation.source_id = source.source_id
                citation.reason = source.failure_reason or "SOURCE_CONTENT_UNAVAILABLE"
            else:
                citation.source_url = source.url
                citation.source_id = source.source_id
                match = find_supporting_sentence(citation.claim, source.content, threshold)
                if match is None:
                    citation.reason = "NO_SOURCE_SENTENCE"
                else:
                    citation.evidence = match.sentence
                    citation.evidence_score = match.score
                    if match.score >= threshold:
                        citation.supported = True
                    else:
                        citation.reason = f"WEAK_EVIDENCE_SCORE_{match.score:.2f}"
            audit.citations.append(citation)

        if check_uncited_claims and not unit_citations and is_unsupported_claim(unit):
            audit.unsupported_claims.append(
                ClaimFinding(
                    text=_strip_citation_markup(unit),
                    start=unit_start,
                    end=unit_end,
                    reason="SUBSTANTIVE_CLAIM_WITHOUT_CITATION",
                )
            )

    return audit


def _merge_spans(spans: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    if not spans:
        return []
    ordered = sorted(spans, key=lambda item: (item[0], item[1]))
    merged: list[list[Any]] = []
    for start, end, reason in ordered:
        if not merged or start > merged[-1][1]:
            merged.append([start, end, {reason}])
        else:
            merged[-1][1] = max(merged[-1][1], end)
            merged[-1][2].add(reason)
    return [(start, end, ";".join(sorted(reasons))) for start, end, reasons in merged]


def _remove_spans(text: str, spans: list[tuple[int, int, str]]) -> str:
    result = text
    for start, end, _reason in sorted(spans, key=lambda item: item[0], reverse=True):
        result = result[:start] + result[end:]
    return result


def _normalize_clean_report(text: str) -> str:
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if re.fullmatch(r"[-*_>\s]+", stripped) and not stripped.startswith("#"):
            continue
        lines.append(line.rstrip())
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip() + "\n"


def filter_reference_section(
    report: str,
    allowed_keys: set[str],
    allowed_numbers: set[str],
) -> str:
    """Remove reference entries that are not backed by a surviving citation."""

    match = _REF_HEADING_RE.search(report)
    if not match:
        return report
    head = report[: match.start()]
    heading = report[match.start() : report.find("\n", match.start())]
    refs = report[report.find("\n", match.start()) + 1 :]

    kept_lines: list[str] = []
    for line in refs.splitlines():
        is_entry = bool(
            re.match(r"^\s*(?:\d{1,3}[.)、]|\[?\d{1,3}\]?[.)、]?|[-*]\s+)", line)
            or _MARKDOWN_LINK_RE.search(line)
            or _BARE_URL_RE.search(line)
        )
        if not is_entry:
            kept_lines.append(line)
            continue
        targets = [link.group("target") for link in _MARKDOWN_LINK_RE.finditer(line)]
        targets.extend(_BARE_URL_RE.findall(line))
        number_match = re.match(r"^\s*\[?(\d{1,3})\]?[.)、]?", line)
        line_number = number_match.group(1) if number_match else None
        allowed = bool(line_number and line_number in allowed_numbers)
        for target in targets:
            key = source_key(target)
            if key in allowed_keys or source_path_key(target) in allowed_keys:
                allowed = True
            map_number = None
            # The caller passes keys only; numeric matching is also handled by
            # line number above when the report uses numbered references.
            if map_number:
                allowed = allowed or map_number in allowed_numbers
        if allowed or not targets and not line_number:
            kept_lines.append(line)

    filtered_refs = "\n".join(kept_lines).strip()
    if not filtered_refs:
        return head.rstrip() + "\n"
    return head.rstrip() + "\n\n" + heading.strip() + "\n\n" + filtered_refs + "\n"


def _allowed_identity_sets(audit: CitationAudit) -> tuple[set[str], set[str]]:
    keys: set[str] = set()
    numbers: set[str] = set()
    for citation in audit.citations:
        if not citation.supported:
            continue
        if citation.source_url:
            keys.add(source_key(citation.source_url))
            keys.add(source_path_key(citation.source_url))
        if citation.target:
            keys.add(source_key(citation.target))
            keys.add(source_path_key(citation.target))
        if citation.number:
            numbers.add(str(citation.number))
        if citation.source_id is not None:
            numbers.add(str(citation.source_id))
    return keys, numbers


def enforce_citation_grounding(
    report: str,
    sources: Optional[Iterable[Any]] = None,
    *,
    failures: Optional[Iterable[Any]] = None,
    attempted_urls: Optional[Iterable[str]] = None,
    threshold: float = DEFAULT_EVIDENCE_SCORE_THRESHOLD,
    check_uncited_claims: bool = True,
    filter_references: bool = True,
) -> GroundingEnforcement:
    """Remove unsupported claim units and invalid reference entries.

    The returned report is safe to publish under the contract: every remaining
    inline citation has a matching source sentence and every remaining
    substantive claim carries a citation.
    """

    audit = audit_report(
        report,
        sources,
        failures=failures,
        attempted_urls=attempted_urls,
        threshold=threshold,
        check_uncited_claims=check_uncited_claims,
    )
    if audit.valid:
        return GroundingEnforcement(report=report, audit=audit, status="grounded")

    spans: list[tuple[int, int, str]] = []
    removed: list[dict[str, Any]] = []
    for citation in audit.invalid_citations:
        span = (citation.unit_start, citation.unit_end, f"UNVERIFIED_CITATION:{citation.reason}")
        if span not in spans:
            spans.append(span)
            removed.append({
                "start": citation.unit_start,
                "end": citation.unit_end,
                "reason": citation.reason,
                "citation": citation.raw,
                "claim": citation.claim[:500],
            })
    for claim in audit.unsupported_claims:
        spans.append((claim.start, claim.end, claim.reason))
        removed.append({"start": claim.start, "end": claim.end, "reason": claim.reason, "claim": claim.text[:500]})

    merged_spans = _merge_spans(spans)
    cleaned = _remove_spans(report, merged_spans)
    cleaned = _normalize_clean_report(cleaned)

    post_audit = audit_report(
        cleaned,
        sources,
        failures=failures,
        attempted_urls=attempted_urls,
        threshold=threshold,
        check_uncited_claims=check_uncited_claims,
    )
    final_report = cleaned
    if filter_references:
        allowed_keys, allowed_numbers = _allowed_identity_sets(post_audit)
        final_report = filter_reference_section(final_report, allowed_keys, allowed_numbers)

    substantive = re.sub(r"[#\s\-\*|>\[\]()]", "", final_report)
    status = "sanitized"
    if len(normalize_text(substantive)) < 40:
        status = "no_verifiable_claims"

    # Re-audit the exact string that will be published.  The removal spans are
    # derived from the first audit, but this final check is the safety contract
    # for callers that consume GroundingEnforcement directly.
    final_audit = audit_report(
        final_report,
        sources,
        failures=failures,
        attempted_urls=attempted_urls,
        threshold=threshold,
        check_uncited_claims=check_uncited_claims,
    )
    if not final_audit.valid and status != "no_verifiable_claims":
        status = "failed"
    return GroundingEnforcement(report=final_report, audit=final_audit, removed_units=removed, status=status)


class CitationGroundingGuard:
    """Small stateful facade for callers that prefer an object API."""

    def __init__(
        self,
        sources: Optional[Iterable[Any]] = None,
        *,
        failures: Optional[Iterable[Any]] = None,
        attempted_urls: Optional[Iterable[str]] = None,
        threshold: float = DEFAULT_EVIDENCE_SCORE_THRESHOLD,
        check_uncited_claims: bool = True,
    ):
        self.sources = sources
        self.failures = failures
        self.attempted_urls = attempted_urls
        self.threshold = threshold
        self.check_uncited_claims = check_uncited_claims

    def audit(self, report: str) -> CitationAudit:
        return audit_report(
            report,
            self.sources,
            failures=self.failures,
            attempted_urls=self.attempted_urls,
            threshold=self.threshold,
            check_uncited_claims=self.check_uncited_claims,
        )

    def enforce(self, report: str) -> GroundingEnforcement:
        return enforce_citation_grounding(
            report,
            self.sources,
            failures=self.failures,
            attempted_urls=self.attempted_urls,
            threshold=self.threshold,
            check_uncited_claims=self.check_uncited_claims,
        )


def _failure_source_lines(records: list[SourceRecord], failures: Optional[Iterable[Any]] = None) -> list[str]:
    lines: list[str] = []
    seen: set[str] = set()
    for record in records:
        if record.has_content:
            continue
        identity = record.url or record.source_id or "unknown-source"
        if identity in seen:
            continue
        seen.add(identity)
        reason = record.failure_reason or "CONTENT_UNAVAILABLE"
        lines.append(f"- {identity} — {reason}")
    for item in failures or []:
        if isinstance(item, dict):
            url = item.get("url") or item.get("href") or "unknown-source"
            reason = item.get("failure_reason") or item.get("reason_code") or item.get("error") or "FETCH_FAILED"
            if url not in seen:
                lines.append(f"- {url} — {reason}")
                seen.add(url)
        elif isinstance(item, str) and item not in seen:
            lines.append(f"- {item} — FETCH_FAILED")
            seen.add(item)
    return lines


def build_all_sources_failed_report(
    *,
    query: Optional[str] = None,
    records: Optional[list[SourceRecord]] = None,
    failures: Optional[Iterable[Any]] = None,
    attempted_urls: Optional[Iterable[str]] = None,
    target_source_count: Optional[int] = None,
) -> str:
    """Build the explicit failure report required when no source is readable."""

    records = records if records is not None else build_source_records(failures=failures, attempted_urls=attempted_urls)
    failed_lines = _failure_source_lines(records, failures)
    attempted_count = target_source_count or len({r.url for r in records if r.url}) or len(failed_lines)
    lines = [
        "# 研究任务未能生成报告：全部来源抓取失败",
        "",
        "## 失败原因",
        "",
        "所有配置或检索到的来源都没有返回可读取、可核验的原文。为避免把搜索摘要、"
        "模型记忆或无法点击核验的编号写成引用，本次运行没有生成任何研究结论。",
        "",
        "No usable source text was retrieved from any configured source. "
        "The research pipeline stopped before writing conclusions so that no "
        "unsupported or fabricated citation could enter the report.",
        "",
        "## 运行信息",
        "",
        f"- 任务 / Query: {query or '未提供 / not provided'}",
        f"- 尝试来源数 / Attempted sources: {attempted_count}",
        f"- 失败来源数 / Failed sources: {len(failed_lines)}",
        "- 错误码 / Reason code: ALL_SOURCES_FETCH_FAILED",
        "",
        "## 各来源失败详情 / Source failure details",
        "",
    ]
    if failed_lines:
        lines.extend(failed_lines)
    else:
        lines.append("- 未记录到具体 URL；检索器可能没有返回候选来源，或网络/凭证配置失败。")
        lines.append("- No concrete URL was recorded; the search/retrieval provider may have returned no results or failed.")
    lines.extend([
        "",
        "## 建议处理 / Next steps",
        "",
        "1. 检查检索源 API Key、网络代理和目标站点是否可访问。",
        "2. 对被反爬或拒绝访问的来源更换抓取器或提供可直接读取的源文件。",
        "3. 确认配置的来源 URL 与随题样本中的原文一致后重新运行。",
        "",
    ])
    return "\n".join(lines)


def build_timeout_failure_report(
    *,
    query: Optional[str] = None,
    limit_seconds: float = DEFAULT_RESEARCH_TIME_LIMIT_SECONDS,
    elapsed_seconds: Optional[float] = None,
    stage: str = "research",
    usable_source_count: int = 0,
) -> str:
    """Build an explainable timeout output instead of a partial confident report."""

    limit = validate_time_limit(limit_seconds)
    minutes = limit / 60
    elapsed_text = f"{elapsed_seconds:.1f} 秒" if elapsed_seconds is not None else "超过配置时限"
    if abs(limit - DEFAULT_RESEARCH_TIME_LIMIT_SECONDS) < 1e-9:
        duration_phrase = f"{limit:g} 秒（{minutes:g} 分钟，即验收要求的 15 分钟）"
        english_duration = f"{limit:g} seconds ({minutes:g} minutes, the required 15-minute contract)"
    else:
        duration_phrase = f"{limit:g} 秒（约 {minutes:g} 分钟）"
        english_duration = f"{limit:g} seconds (about {minutes:g} minutes)"
    lines = [
        "# 研究任务超时：未在规定时限内完成",
        "",
        "## 失败原因",
        "",
        f"研究任务在配置的{duration_phrase}总时限内没有完成，"
        f"当前阶段：{stage}；已耗时：{elapsed_text}。",
        "",
        f"The research run exceeded its configured wall-clock limit of {english_duration} "
        f"at stage '{stage}'. The pipeline stopped and returned this "
        "explainable failure instead of emitting an unverified report.",
        "",
        "## 运行信息",
        "",
        f"- 任务 / Query: {query or '未提供 / not provided'}",
        f"- 时限 / Time limit: {limit:g}s ({minutes:g} min)",
        f"- 已耗时 / Elapsed: {elapsed_text}",
        f"- 已获得可用来源 / Usable sources before stop: {usable_source_count}",
        "- 错误码 / Reason code: RESEARCH_TIMEOUT",
        "",
        "## 建议处理 / Next steps",
        "",
        "1. 检查配置模型的响应速度、检索源延迟和并发限制。",
        "2. 减少单次来源数量、子问题数量或要求篇幅，或提高 RESEARCH_TIME_LIMIT_SECONDS。",
        "3. 若需要保留五页篇幅，可先缓存十个来源原文，再分阶段生成和核验报告。",
        "",
    ]
    return "\n".join(lines)


def build_grounding_failure_report(
    *,
    query: Optional[str] = None,
    audit: Optional[CitationAudit] = None,
    removed_count: int = 0,
) -> str:
    """Failure output when cleanup leaves no safely supported report content."""

    invalid_count = len(audit.invalid_citations) if audit else 0
    uncited_count = len(audit.unsupported_claims) if audit else 0
    lines = [
        "# 研究报告未通过引用溯源校验",
        "",
        "## 失败原因",
        "",
        "报告中的部分引用无法在对应来源原文中找到支撑句，或存在没有来源的实质结论。"
        "门禁已移除这些内容，但剩余内容不足以构成可靠报告，因此不输出未经核验的结论。",
        "",
        "The citation grounding gate could not produce a sufficient fully supported "
        "report. Unsupported claims and unverifiable citations were removed; the run "
        "therefore returns this failure rather than publishing fabricated evidence.",
        "",
        "## 校验摘要",
        "",
        f"- 无法核验的引用 / Unverifiable citations: {invalid_count}",
        f"- 无引用实质结论 / Uncited substantive claims: {uncited_count}",
        f"- 已移除单元 / Removed units: {removed_count}",
        "- 错误码 / Reason code: CITATION_GROUNDING_FAILED",
        "",
    ]
    if audit is not None:
        for citation in audit.invalid_citations[:10]:
            lines.append(
                f"- Citation {citation.ordinal}: {citation.raw or citation.target} "
                f"— {citation.reason}"
            )
    return "\n".join(lines)


def run_research_deadline_sync_checked(deadline: ResearchDeadline, stage: str = "research") -> None:
    """Convenience boundary for long-running orchestration loops."""

    deadline.check(stage)


# Descriptive aliases for integrations and tests that use verify/audit naming.
verify_report_citations = audit_report
check_report_citations_grounded = audit_report
CitationVerifier = CitationGroundingGuard
