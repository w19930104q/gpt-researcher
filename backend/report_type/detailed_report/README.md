## Detailed Reports

Introducing long and detailed reports, built by researching each subtopic of the task in depth and combining the results into a single report.

In this method we do the following:

1. Trigger Initial GPT Researcher report based on task
2. Generate subtopics from research summary
3. For each subtopic the headers of the subtopic report are extracted and accumulated
4. For each subtopic a report is generated making sure that any information about the headers accumulated until now are not re-generated.
5. An additional introduction section is written along with a table of contents constructed from the entire report.
6. The final report is constructed by appending these : Intro + Table of contents + Subsection reports

## Resuming interrupted reports

`DetailedReport` persists durable chapter progress under `outputs/report_checkpoints/<request-fingerprint>/report_checkpoint.json` by default. The fingerprint includes the query, report/source/tone options, URLs, config path and effective configuration, so rerunning the same request reuses exactly the same progress. Each completed chapter is written atomically before the next chapter starts; an interrupted run keeps every chapter that was committed.

On resume, completed chapters are restored verbatim and their subtopic research/write calls are skipped. The saved outline and introduction are reused when available. The run emits `[report-resume]` log lines and WebSocket `report_section_resume` / `report_resume` events that list:

- chapters reused from the previous progress (`previous_progress`);
- chapters generated in the current run (`generated_this_run`).

The same checkpoint can be resumed repeatedly. Once the final report is committed, another run returns that cached report without regenerating chapters; resuming from a partial snapshot never duplicates an outline chapter or skips a pending one because chapters are keyed by outline position plus normalized task and reassembled in outline order.

CLI controls:

```shell
python cli.py "Long research topic" --report_type detailed_report
python cli.py "Long research topic" --report_type detailed_report \
  --checkpoint-dir /path/to/report-checkpoints
python cli.py "Long research topic" --report_type detailed_report --no-resume
```

The `GPTR_REPORT_CHECKPOINT_DIR`, `DETAILED_REPORT_CHECKPOINT_DIR`, `REPORT_CHECKPOINT_DIR` and `GPTR_REPORT_CHECKPOINT_PATH` environment variables can redirect state. Set `GPTR_REPORT_CHECKPOINT_DISABLED=1` to disable persistence for a run.

Python callers can pass `checkpoint_dir`, `checkpoint_path`, `resume=False`, `checkpoint_enabled=False`, or an injected `ReportCheckpointStore`. After `await report.run()`, `report.resume_summary` contains the reused and generated chapter lists and can be serialized with `report.resume_summary.to_dict()`.
