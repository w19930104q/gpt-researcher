"""Offline regression tests for resumable detailed-report chapter checkpoints.

The tests use the tracked sample in ``tests/fixtures`` and replace only the
LLM/researcher boundary.  They simulate a process interruption by letting the
second chapter's write call raise after the first chapter has been committed.
"""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

import backend.report_type.detailed_report.detailed_report as detailed_report
from gpt_researcher.actions.markdown_processing import (
    add_references,
    extract_headers,
    extract_sections,
    table_of_contents,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "resumable_report_sample.json"
CHECKPOINT_NAME = "report_checkpoint.json"


class RecordingWebSocket:
    def __init__(self):
        self.messages = []

    async def send_json(self, data):
        self.messages.append(data)


class FakeResearcher:
    """Deterministic GPTResearcher replacement with call accounting."""

    sample = None
    instances = []
    research_calls = []
    subtopic_calls = []
    write_calls = []
    fail_queries = set()

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.query = kwargs.get("query")
        self.agent = "Fake research agent"
        self.role = "Fake research role"
        self.cfg = SimpleNamespace(
            language="english",
            total_words=1200,
            report_format="apa",
            temperature=0.2,
            smart_llm_model="fake-smart",
            smart_llm_provider="fake",
            smart_token_limit=4000,
            llm_kwargs={},
            agent_role="Fake research role",
            verbose=False,
            max_search_results_per_query=5,
        )
        self.visited_urls = set()
        self.websocket = kwargs.get("websocket")
        self.mcp_configs = kwargs.get("mcp_configs")
        self.mcp_strategy = kwargs.get("mcp_strategy")
        self.research_costs = 0.0
        self.step_costs = {}
        FakeResearcher.instances.append(self)

    async def conduct_research(self):
        FakeResearcher.research_calls.append(self.query)
        if self.query == FakeResearcher.sample["query"]:
            self.visited_urls.add("https://example.com/main-research")
        return ["Offline research context"]

    async def get_subtopics(self):
        FakeResearcher.subtopic_calls.append(self.query)
        return SimpleNamespace(
            subtopics=[SimpleNamespace(task=section["task"]) for section in FakeResearcher.sample["sections"]]
        )

    async def write_introduction(self):
        return FakeResearcher.sample["introduction"]

    async def write_report_conclusion(self, report_body):
        return FakeResearcher.sample["conclusion"]

    async def get_draft_section_titles(self, current_subtopic):
        return [f"### {current_subtopic} outline"]

    async def get_similar_written_contents_by_draft_section_titles(self, *args, **kwargs):
        return []

    async def write_report(self, **kwargs):
        FakeResearcher.write_calls.append(self.query)
        if self.query in FakeResearcher.fail_queries:
            raise RuntimeError("simulated report-generation interruption")
        section = next(
            section
            for section in FakeResearcher.sample["sections"]
            if section["task"] == self.query
        )
        self.visited_urls.update(section["visited_urls"])
        return section["report"]

    def add_costs(self, cost):
        self.research_costs += float(cost or 0.0)

    def get_costs(self):
        return self.research_costs

    def extract_headers(self, markdown_text):
        return extract_headers(markdown_text)

    def extract_sections(self, markdown_text):
        return extract_sections(markdown_text)

    def table_of_contents(self, markdown_text):
        return table_of_contents(markdown_text)

    def add_references(self, report_markdown, visited_urls):
        return add_references(report_markdown, visited_urls)


@pytest.fixture
def sample(monkeypatch):
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    FakeResearcher.sample = data
    FakeResearcher.instances.clear()
    FakeResearcher.research_calls.clear()
    FakeResearcher.subtopic_calls.clear()
    FakeResearcher.write_calls.clear()
    FakeResearcher.fail_queries.clear()
    monkeypatch.setattr(detailed_report, "GPTResearcher", FakeResearcher)
    return data


def make_report(tmp_path: Path, sample: dict, checkpoint_dir: Path, websocket=None):
    return detailed_report.DetailedReport(
        query=sample["query"],
        report_type="detailed_report",
        report_source="web",
        checkpoint_dir=str(checkpoint_dir),
        websocket=websocket or RecordingWebSocket(),
    )


def checkpoint_path(checkpoint_dir: Path) -> Path:
    paths = list(checkpoint_dir.rglob(CHECKPOINT_NAME))
    assert len(paths) == 1
    return paths[0]


async def interrupt_after_first_section(tmp_path: Path, sample: dict):
    checkpoint_dir = tmp_path / "checkpoints"
    websocket = RecordingWebSocket()
    report = make_report(tmp_path, sample, checkpoint_dir, websocket)
    FakeResearcher.fail_queries.add(sample["sections"][1]["task"])

    with pytest.raises(RuntimeError, match="simulated report-generation interruption"):
        await report.run()

    state_file = checkpoint_path(checkpoint_dir)
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert [section["task"] for section in state["sections"].values()] == [
        sample["sections"][0]["task"]
    ]
    assert state["status"] == "in_progress"
    assert "simulated report-generation interruption" in state["last_error"]
    assert state["sections"][next(iter(state["sections"]))]["report"] == sample["sections"][0]["report"]
    return checkpoint_dir, state_file, websocket


async def test_sequential_resume_preserves_sections_and_is_idempotent(
    tmp_path, sample, capsys
):
    checkpoint_dir, state_file, first_websocket = await interrupt_after_first_section(
        tmp_path, sample
    )
    first_section = sample["sections"][0]

    # The failed second chapter and the not-yet-run third chapter are regenerated.
    FakeResearcher.fail_queries.clear()
    resume_ws = RecordingWebSocket()
    resumed = make_report(tmp_path, sample, checkpoint_dir, resume_ws)
    result = await resumed.run()

    for section in sample["sections"]:
        assert result.count(f"## {section['title']}") == 1
        assert section["report"] in result
    assert result.count("## Executive summary") == 1
    assert first_section["report"] in result
    assert sample["introduction"] in result
    assert sample["conclusion"] in result

    summary = resumed.resume_summary
    assert [item.task for item in summary.reused_sections] == [first_section["task"]]
    assert [item.task for item in summary.generated_sections] == [
        sample["sections"][1]["task"],
        sample["sections"][2]["task"],
    ]
    assert summary.reused_count == 1
    assert summary.generated_count == 2

    section_events = [
        message["metadata"]
        for message in resume_ws.messages
        if message.get("content") == "report_section_resume"
    ]
    assert [event["origin"] for event in section_events] == [
        "previous_progress",
        "generated_this_run",
        "generated_this_run",
    ]
    assert {event["index"] for event in section_events} == {0, 1, 2}

    captured = capsys.readouterr().out
    assert "来自上次进度的章节" in captured
    assert "本次新生成的章节" in captured
    assert first_section["title"] in captured
    assert sample["sections"][1]["title"] in captured
    assert sample["sections"][2]["title"] in captured

    completed_state = json.loads(state_file.read_text(encoding="utf-8"))
    assert completed_state["status"] == "completed"
    assert completed_state["final_report"] == result
    assert len(completed_state["sections"]) == 3
    assert len(first_websocket.messages) >= 1

    # A second resume from the now-complete checkpoint must return the same
    # structure and make no chapter-generation calls.
    writes_before_second_resume = len(FakeResearcher.write_calls)
    final_ws = RecordingWebSocket()
    final_run = make_report(tmp_path, sample, checkpoint_dir, final_ws)
    final_result = await final_run.run()

    assert final_result == result
    assert len(FakeResearcher.write_calls) == writes_before_second_resume
    final_summary = final_run.resume_summary
    assert final_summary.completed_cached is True
    assert final_summary.reused_count == 3
    assert final_summary.generated_count == 0
    assert [item.origin for item in final_summary.reused_sections] == [
        "previous_progress",
        "previous_progress",
        "previous_progress",
    ]


async def test_two_independent_resumes_from_same_partial_progress(
    tmp_path, sample
):
    partial_dir, _state_file, _ws = await interrupt_after_first_section(tmp_path, sample)
    FakeResearcher.fail_queries.clear()

    results = []
    for resume_name in ("resume_a", "resume_b"):
        resume_root = tmp_path / resume_name
        shutil.copytree(partial_dir, resume_root)
        report = make_report(tmp_path, sample, resume_root)
        result = await report.run()
        results.append(result)

        for section in sample["sections"]:
            assert result.count(f"## {section['title']}") == 1
            assert section["report"] in result

        summary = report.resume_summary
        assert [item.task for item in summary.reused_sections] == [
            sample["sections"][0]["task"]
        ]
        assert [item.task for item in summary.generated_sections] == [
            sample["sections"][1]["task"],
            sample["sections"][2]["task"],
        ]
        saved = json.loads(checkpoint_path(resume_root).read_text(encoding="utf-8"))
        assert saved["status"] == "completed"
        assert len(saved["sections"]) == 3

    # Independent copies of the same progress point yield equivalent complete
    # reports and neither path duplicates or omits an outline chapter.
    assert results[0] == results[1]


async def test_disabled_checkpoint_runs_are_not_persisted(tmp_path, sample, monkeypatch):
    checkpoint_dir = tmp_path / "disabled"
    monkeypatch.setenv("GPTR_REPORT_CHECKPOINT_DISABLED", "1")
    report = detailed_report.DetailedReport(
        query=sample["query"],
        report_type="detailed_report",
        report_source="web",
        checkpoint_dir=str(checkpoint_dir),
    )
    result = await report.run()

    assert report.checkpoint_store is None
    assert not checkpoint_dir.exists()
    for section in sample["sections"]:
        assert result.count(f"## {section['title']}") == 1
    assert report.resume_summary.reused_count == 0
    assert report.resume_summary.generated_count == 3


async def test_resumed_report_matches_one_shot_structure(tmp_path, sample):
    # A checkpoint-disabled run is the one-shot structural reference.
    fresh_report = detailed_report.DetailedReport(
        query=sample["query"],
        report_type="detailed_report",
        report_source="web",
        checkpoint_dir=str(tmp_path / "fresh"),
        checkpoint_enabled=False,
    )
    fresh_result = await fresh_report.run()
    fresh_header_tree = extract_headers(fresh_result)
    fresh_top_level_titles = [header["text"] for header in fresh_header_tree]

    checkpoint_dir, _state_file, _ws = await interrupt_after_first_section(tmp_path, sample)
    FakeResearcher.fail_queries.clear()

    resumed_report = make_report(tmp_path, sample, checkpoint_dir)
    resumed_result = await resumed_report.run()

    # The resumed assembly uses the same intro -> TOC -> ordered chapters ->
    # conclusion -> references pipeline and therefore has the same header tree.
    assert extract_headers(resumed_result) == fresh_header_tree
    assert [header["text"] for header in extract_headers(resumed_result)] == fresh_top_level_titles
    for section in sample["sections"]:
        assert resumed_result.count(f"## {section['title']}") == 1
        assert section["report"] in resumed_result
    assert resumed_result == fresh_result
