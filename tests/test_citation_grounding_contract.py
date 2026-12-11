"""Contract tests for citation grounding, source failure, and 15-minute deadline."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpt_researcher.citation_guard import (
    DEFAULT_RESEARCH_TIME_LIMIT_SECONDS,
    ResearchDeadline,
    ResearchTimeoutError,
    CitationGroundingGuard,
    audit_report,
    build_all_sources_failed_report,
    build_timeout_failure_report,
    enforce_citation_grounding,
    validate_time_limit,
)


def _ten_sources():
    return [
        {
            "url": f"https://sample-research.test/source-{index}",
            "title": f"Sample Source {index}",
            "raw_content": (
                f"Finding {index}: the measured value for item {index} was "
                f"{100 + index} percent in the original source sentence."
            ),
        }
        for index in range(1, 11)
    ]


def _ten_source_report():
    lines = ["# Ten-source five-page research sample", ""]
    for index in range(1, 11):
        lines.append(
            f"Section {index}. The measured value for item {index} was "
            f"{100 + index} percent in the original source sentence. "
            f"([Source {index}](https://sample-research.test/source-{index}))"
        )
    lines.extend(["", "## References", ""])
    lines.extend(f"- [Source {index}](https://sample-research.test/source-{index})"
                 for index in range(1, 11))
    return "\n\n".join(lines)


def test_task_spec_encodes_ten_sources_five_pages_and_900_seconds():
    from gpt_researcher.citation_guard import ResearchTaskSpec

    spec = ResearchTaskSpec(
        source_count=10,
        target_pages=5,
        time_limit_seconds=DEFAULT_RESEARCH_TIME_LIMIT_SECONDS,
    )
    assert spec.source_count == 10
    assert spec.target_pages == 5
    assert spec.target_word_count == 2500
    assert spec.time_limit_seconds == 900


def test_ten_citations_each_find_supporting_original_sentence():
    sources = _ten_sources()
    report = _ten_source_report()

    audit = audit_report(report, sources)

    assert audit.source_count == 10
    assert audit.usable_source_count == 10
    assert len(audit.citations) == 10
    assert audit.valid is True
    for citation in audit.citations:
        assert citation.supported is True, citation.reason
        assert citation.evidence is not None
        assert citation.evidence_score >= audit.threshold
        assert citation.source_url.endswith(f"/source-{citation.ordinal}")
        assert str(100 + citation.ordinal) in citation.evidence


def test_guard_object_api_matches_function_contract():
    guard = CitationGroundingGuard(_ten_sources())
    audit = guard.audit(_ten_source_report())
    assert audit.valid is True

    enforcement = guard.enforce(_ten_source_report())
    assert enforcement.status == "grounded"
    assert enforcement.changed is False


def test_fabricated_citation_and_uncited_conclusion_are_removed():
    sources = [{
        "url": "https://example.com/solar",
        "title": "Solar article",
        "raw_content": "Solar panels convert sunlight into electricity in the source study.",
    }]
    report = """# Energy report

Solar panels convert sunlight into electricity in the source study.
([Solar Source](https://example.com/solar))

A fabricated claim says fusion powers every home.
([Fake Source](https://example.com/missing))

The market grew 400 percent in a conclusion with no citation.

## References

- [Solar Source](https://example.com/solar)
- [Fake Source](https://example.com/missing)
"""

    audit = audit_report(report, sources)
    assert any(not citation.supported and citation.target.endswith("/missing")
               for citation in audit.citations)
    assert any("400 percent" in claim.text for claim in audit.unsupported_claims)

    enforcement = enforce_citation_grounding(report, sources)
    cleaned = enforcement.report

    assert enforcement.changed is True
    assert "Solar panels convert sunlight" in cleaned
    assert "fusion powers every home" not in cleaned
    assert "400 percent" not in cleaned
    assert "https://example.com/missing" not in cleaned
    assert "https://example.com/solar" in cleaned
    assert "Fake Source" not in cleaned


def test_numbered_citations_resolve_through_reference_list_and_source_order():
    sources = [
        {"url": f"https://numbered.test/{index}", "raw_content": f"Numbered fact {index} is documented."}
        for index in range(1, 4)
    ]
    report = """# Numbered report

Numbered fact 1 is documented. [1]
Numbered fact 2 is documented. [2]
Numbered fact 3 is documented. [3]

## References

1. [First](https://numbered.test/1)
2. [Second](https://numbered.test/2)
3. [Third](https://numbered.test/3)
"""

    audit = audit_report(report, sources)
    assert len(audit.citations) == 3
    assert audit.valid is True
    assert {citation.number for citation in audit.citations} == {"1", "2", "3"}
    assert all(citation.supported for citation in audit.citations)
    assert audit.citations[1].source_url == "https://numbered.test/2"


def test_all_sources_failed_report_explains_each_reason():
    failures = [
        {"url": f"https://failed-{index}.example/source", "failure_reason": f"HTTP_{400 + index}"}
        for index in range(10)
    ]
    report = build_all_sources_failed_report(
        query="Ten-source research task",
        failures=failures,
        target_source_count=10,
    )

    assert "ALL_SOURCES_FETCH_FAILED" in report
    assert "全部来源抓取失败" in report
    assert "Ten-source research task" in report
    assert report.count("https://failed-") == 10
    assert "HTTP_401" in report
    assert "没有生成任何研究结论" in report


def test_timeout_deadline_reports_15_minute_contract():
    now = 1_000.0
    deadline = ResearchDeadline(
        DEFAULT_RESEARCH_TIME_LIMIT_SECONDS, started_at=now, clock=lambda: now
    )
    assert deadline.limit_seconds == 900
    assert deadline.remaining_seconds == 900
    assert deadline.expired is False

    now += 901
    assert deadline.elapsed_seconds == 901
    assert deadline.expired is True
    with pytest.raises(ResearchTimeoutError) as exc_info:
        deadline.check(stage="research")
    assert exc_info.value.limit_seconds == 900
    assert exc_info.value.elapsed_seconds == 901

    report = build_timeout_failure_report(
        query="Ten-source five-page task",
        limit_seconds=900,
        elapsed_seconds=901.4,
        stage="research_report",
        usable_source_count=4,
    )
    assert "RESEARCH_TIMEOUT" in report
    assert "900" in report
    assert "15 分钟" in report
    assert "Ten-source five-page task" in report
    assert "4" in report


@pytest.mark.parametrize("value", ["900", 900, 0, 0.0])
def test_time_limit_validation_accepts_non_negative_values(value):
    assert validate_time_limit(value) >= 0


@pytest.mark.parametrize("value", [-1, "not-a-number", True])
def test_time_limit_validation_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        validate_time_limit(value)


def test_cli_parses_task_scale_and_deadline_options():
    import cli

    args = cli.cli.parse_args([
        "Ten-source task",
        "--report_type", "research_report",
        "--time-limit-seconds", "42",
        "--target-sources", "10",
        "--target-pages", "5",
        "--no-pdf",
        "--no-docx",
    ])
    assert args.time_limit_seconds == 42.0
    assert args.target_sources == 10
    assert args.target_pages == 5


def test_research_contract_config_reads_environment_overrides(monkeypatch):
    from gpt_researcher.config import Config

    monkeypatch.setenv("RESEARCH_TIME_LIMIT_SECONDS", "12.5")
    monkeypatch.setenv("CITATION_GROUNDING_ENABLED", "false")
    monkeypatch.setenv("TARGET_SOURCE_COUNT", "10")
    monkeypatch.setenv("TARGET_PAGES", "5")

    config = Config()

    assert config.research_time_limit_seconds == 12.5
    assert config.citation_grounding_enabled is False
    assert config.target_source_count == 10
    assert config.target_pages == 5


def test_target_pages_translate_to_report_word_budget(monkeypatch):
    agent_module = _install_agent_constructor_stubs(monkeypatch)

    researcher = agent_module.GPTResearcher(query="five-page task", target_pages=5)

    assert researcher.target_pages == 5
    assert researcher.cfg.total_words == 2500


@pytest.mark.asyncio
async def test_scrape_urls_collects_failed_source_diagnostics():
    from gpt_researcher.actions import web_scraping

    class FakeScraper:
        def __init__(self, urls, user_agent, scraper, worker_pool, event_handler=None):
            self.last_results = [{
                "url": "https://failed.example/source",
                "title": "Blocked page",
                "raw_content": None,
                "failure_reason": "HTTP_503",
            }]
            self.session = SimpleNamespace(close=lambda: None)

        async def run(self):
            return []

    original_scraper = web_scraping.Scraper
    web_scraping.Scraper = FakeScraper
    try:
        sink: list[dict] = []
        scraped, images = await web_scraping.scrape_urls(
            ["https://failed.example/source"],
            SimpleNamespace(user_agent="test-agent", scraper="bs"),
            object(),
            failure_sink=sink,
        )
    finally:
        web_scraping.Scraper = original_scraper

    assert scraped == []
    assert images == []
    assert sink == [{
        "url": "https://failed.example/source",
        "title": "Blocked page",
        "failure_reason": "HTTP_503",
    }]


@pytest.mark.asyncio
async def test_cli_timeout_writes_explainable_failure_and_returns_nonzero(
    tmp_path, monkeypatch
):
    import cli

    monkeypatch.chdir(tmp_path)

    class SlowResearcher:
        def __init__(self, **kwargs):
            self.research_time_limit_seconds = 0.05
            self.research_status = "running"
            self.failure_reason_code = None
            self.visited_urls = set()
            self.cfg = SimpleNamespace(
                fast_llm_model="offline",
                fast_llm_provider="offline",
                llm_kwargs={},
            )

        async def conduct_research(self):
            await asyncio.sleep(0.2)

        async def write_report(self):
            raise AssertionError("report writing must not run after deadline")

        def get_source_records(self):
            return []

        def get_costs(self):
            return 0.0

        def add_costs(self, _cost):
            return None

    monkeypatch.setattr(cli, "GPTResearcher", SlowResearcher)
    title_mock = AsyncMock()
    monkeypatch.setattr(cli, "_generate_task_title", title_mock)

    args = cli.cli.parse_args([
        "Ten-source five-page task",
        "--report_type", "research_report",
        "--time-limit-seconds", "0.05",
        "--no-pdf",
        "--no-docx",
    ])

    exit_code = await cli.main(args)

    assert exit_code == 1
    title_mock.assert_not_called()
    markdown_files = list((tmp_path / "outputs").glob("*.md"))
    assert len(markdown_files) == 1
    report_text = markdown_files[0].read_text(encoding="utf-8")
    assert "RESEARCH_TIMEOUT" in report_text
    assert "0.05" in report_text
    assert "15 分钟" not in report_text  # explicit tiny limit is shown as 0.00083 min


def _install_agent_constructor_stubs(monkeypatch):
    import gpt_researcher.agent as agent_module

    class FakeConfig:
        prompt_family = "default"
        embedding_provider = "test"
        embedding_model = "test"
        embedding_kwargs = {}
        mcp_strategy = "fast"
        research_time_limit_seconds = 900.0
        citation_grounding_enabled = True
        citation_match_threshold = 0.58
        target_source_count = 0
        target_pages = 0

        def __init__(self, _config_path=None):
            pass

        def set_verbose(self, _verbose):
            pass

    monkeypatch.setattr(agent_module, "Config", FakeConfig)
    monkeypatch.setattr(agent_module, "get_prompt_family", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(agent_module, "get_retrievers", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(agent_module, "Memory", lambda *_args, **_kwargs: object())
    for name in (
        "ResearchConductor",
        "ReportGenerator",
        "ContextManager",
        "BrowserManager",
        "SourceCurator",
        "ImageGenerator",
    ):
        monkeypatch.setattr(agent_module, name, lambda *_args, **_kwargs: object())
    return agent_module


@pytest.mark.asyncio
async def test_researcher_gate_uses_collected_sources_and_sets_status(monkeypatch):
    agent_module = _install_agent_constructor_stubs(monkeypatch)
    researcher = agent_module.GPTResearcher(query="grounded task", verbose=False)
    researcher.research_sources = [{
        "url": "https://example.com/good",
        "title": "Good source",
        "raw_content": "Solar panels convert sunlight into electricity in the source study.",
    }]
    report = (
        "Solar panels convert sunlight into electricity in the source study. "
        "([Good](https://example.com/good))"
    )

    output = await researcher.enforce_citation_grounding(report, stage="test")

    assert "Solar panels convert sunlight" in output
    assert researcher.research_status == "completed"
    assert researcher.failure_reason_code is None
    assert researcher.citation_audit.valid is True


@pytest.mark.asyncio
async def test_researcher_gate_returns_explicit_failure_when_all_attempts_fail(monkeypatch):
    agent_module = _install_agent_constructor_stubs(monkeypatch)
    researcher = agent_module.GPTResearcher(query="all failed task", verbose=False)
    researcher.source_urls = ["https://fail.example/ten-source-1"]
    researcher.research_sources = []
    researcher.visited_urls = set()
    researcher.source_fetch_failures = [{
        "url": "https://fail.example/ten-source-1",
        "failure_reason": "HTTP_503",
    }]

    output = await researcher.enforce_citation_grounding(
        "A conclusion with a fake number. ([Bad](https://fail.example/ten-source-1))",
        stage="test",
    )

    assert "ALL_SOURCES_FETCH_FAILED" in output
    assert "HTTP_503" in output
    assert researcher.research_status == "failed"
    assert researcher.failure_reason_code == "ALL_SOURCES_FETCH_FAILED"


@pytest.mark.asyncio
async def test_run_full_research_timeout_returns_structured_failure(monkeypatch):
    agent_module = _install_agent_constructor_stubs(monkeypatch)
    researcher = agent_module.GPTResearcher(query="slow task", verbose=False)
    researcher.research_time_limit_seconds = 0.05
    researcher.deadline = ResearchDeadline(0.05)

    async def slow_conduct(on_progress=None):
        await asyncio.sleep(0.2)
        return "context"

    async def forbidden_write():
        raise AssertionError("write_report must not run after the deadline")

    researcher.conduct_research = slow_conduct
    researcher.write_report = forbidden_write

    result = await researcher.run_full_research()

    assert result["status"] == "failed"
    assert result["reason_code"] == "RESEARCH_TIMEOUT"
    assert result["researcher"] is researcher
    assert "RESEARCH_TIMEOUT" in result["report"]
    assert researcher.failure_reason_code == "RESEARCH_TIMEOUT"


@pytest.mark.asyncio
async def test_detailed_report_timeout_returns_explainable_failure(monkeypatch):
    import backend.report_type.detailed_report.detailed_report as detailed_module

    report = detailed_module.DetailedReport.__new__(detailed_module.DetailedReport)
    report.query = "Ten-source five-page task"
    report.time_limit_seconds = 0.05
    report.gpt_researcher = SimpleNamespace(
        research_status="running",
        failure_reason_code=None,
        get_source_records=lambda: [],
    )

    async def slow_pipeline():
        await asyncio.sleep(0.2)
        return "should not be returned"

    report._run_pipeline = AsyncMock(side_effect=slow_pipeline)

    output = await detailed_module.DetailedReport.run(report)

    assert "RESEARCH_TIMEOUT" in output
    assert "0.05" in output
    assert "should not be returned" not in output
    assert report.gpt_researcher.failure_reason_code == "RESEARCH_TIMEOUT"
