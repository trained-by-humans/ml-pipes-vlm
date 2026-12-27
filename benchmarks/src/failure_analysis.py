"""Export recorded benchmark diagnostics."""
from __future__ import annotations

from collections import defaultdict
import csv
import json

from .artifacts import digest, run_config_path, verified_dataset_samples
from .task_misses import summarize_misses
from .task_registry import DATASETS

ERROR_CATEGORIES = {
    "ResponseSyntaxError": "syntax",
    "ResponseSchemaError": "schema",
    "ResponseConstraintError": "constraint",
    "ResponseContentError": "constraint",
    "ModelExecutionError": "execution",
}
ERROR_FIELDS = (
    "run", "model", "task", "sample_index", "sample_id", "attempt", "category", "sample_status",
    "source", "response", "error_type", "details", "generation_signals",
)
MISS_FIELDS = ("run", "model", "task", "category", "unit", "count", "denominator", "rate",
               "coverage", "source", "sample_id", "example", "review_note")
COORDINATES = {"x", "y", "x1", "x2", "y1", "y2"}


def journal_rows(path, *, interrupted=False):
    if not path.is_file():
        return
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if interrupted and not line.endswith("\n"):
                    return
                raise
            yield number, row


def _signals(meta, tokens, raw, limit, violations):
    provider = raw.get("provider_response", {})
    reason = (provider.get("stopReason") or meta.get("provider_reason")
              or (meta.get("provider_details") or {}).get("finish_reason"))
    finish = meta.get("finish_reason")
    usage = provider.get("usage", {})
    output = tokens.get("output_tokens", usage.get("outputTokens", meta.get("output_tokens")))
    limit = tokens.get("effective_limit", limit)
    signals = []
    at_cap = isinstance(output, int) and isinstance(limit, int) and output >= limit
    if at_cap:
        signals.append("at_output_cap")
    if tokens.get("eos_at_end"):
        signals.append("end_of_sequence")
    if reason in ("max_tokens", "max_output_tokens"):
        signals.append("output_limit_stop")
    elif reason == "model_context_window_exceeded":
        signals.append("context_overflow")
    elif finish == "length":
        signals.append("length_stop")
    if meta.get("refusal") or reason == "refusal":
        signals.append("refusal")
    elif finish == "content_filter" or reason in ("content_filtered", "guardrail_intervened"):
        signals.append("provider_filtering")
    stopped_at_limit = any(s in signals for s in ("output_limit_stop", "length_stop"))
    local_cap_without_eos = at_cap and tokens.get("eos_at_end") is False
    if (stopped_at_limit or local_cap_without_eos) and any(
        v["code"] == "json_invalid" and "EOF" in v.get("message", "") for v in violations
    ):
        signals.append("incomplete_output")
    for detail in violations:
        path, code = detail["path"], detail["code"]
        if not path:
            continue
        if path[-1] in COORDINATES and code in {"greater_than_equal", "less_than_equal"}:
            signals.append("out_of_bounds_coordinate")
        if code == "literal_error" and detail.get("string_value") and (
            path[0] in ("labels", "attributes") or path[-1] == "label"
        ):
            signals.append("out_of_vocabulary_value")
    return list(dict.fromkeys(signals))


def _category(error, meta, mode, signals):
    cause = error.get("cause_type")
    if cause == "ModelContextWindowExceededError" or "context_overflow" in signals:
        return "context_overflow"
    if "refusal" in signals:
        return "refusal"
    if cause == "ContentFilterError" or "provider_filtering" in signals:
        return "provider_filtering"
    channels = meta.get("channels")
    if channels is not None and error["type"] != "ModelExecutionError":
        if "tool-call" in channels and "text" not in channels and mode == "prompted":
            return "unexpected_response_channel"
        if set(channels) <= {"thinking"}:
            return "empty_response"
        if set(channels) <= {"text", "thinking"} and meta.get("has_text") is False:
            return "empty_response"
    return ERROR_CATEGORIES.get(error["type"], "unknown_response_failure")


def task_errors(run, task, config, samples):
    """Yield one error per attempt, with legacy sample errors as fallback."""
    completed = (run / f"{task}.json").is_file()
    journal = run / f"{task}.jsonl"
    attempts_path = run / f"{task}.attempts.jsonl"
    calls = {row["index"]: (line, row) for line, row in journal_rows(journal, interrupted=not completed)
             if "index" in row}
    findings_path = run / f"{task}.failure-analysis.json"
    final_errors = {}
    if calls and findings_path.is_file():
        findings = json.loads(findings_path.read_text())
        if findings.get("journal_sha256") == digest(journal.read_bytes()):
            final_errors = {row["index"]: row["error"] for row in findings["samples"] if "error" in row}
    events = defaultdict(lambda: defaultdict(dict))
    terminal_samples = set()
    for line, event in journal_rows(attempts_path, interrupted=not completed):
        phases = events[event["index"]][event["attempt"]]
        kind = event["event"]
        terminal = kind == "error" and event.get("terminal") is True
        if terminal:
            terminal_samples.add(event["index"])
        # Keep the detailed rejection when the same attempt later becomes terminal.
        if not terminal or kind not in phases:
            phases[kind] = event
        if kind == "response":
            phases["response_line"] = line

    for index in sorted(calls.keys() | events.keys()):
        call_line, call = calls.get(index, (None, {}))
        error = call.get("error") or final_errors.get(index)
        accepted = "prediction" in call and error is None
        failed = error is not None or index in terminal_samples
        status = "recovered" if accepted else "terminal_failure" if failed else "interrupted"
        generations = call.get("generations", [])
        last = call.get("attempted_requests", len(generations))
        by_attempt = events[index]
        sample_events = by_attempt.get(None, {})
        mode = sample_events.get("sample", {}).get("output_mode") or config.get("output_mode", "prompted")
        active = by_attempt.keys() - {None}
        last_started = max((attempt for attempt in active if "started" in by_attempt[attempt]), default=0)
        if (error and not last) or "error" in sample_events:
            active.add(None)
        if error and last:
            active.add(last)
        for attempt in sorted(active, key=lambda value: value or 0):
            phases = by_attempt.get(attempt, {})
            item = phases.get("error")
            generation = generations[attempt - 1] if attempt and attempt <= len(generations) else {}
            if item is None and error and (attempt or 0) == last:
                item = error
            if (item is None and attempt and attempt < last_started
                    and ("response" in phases or "response_metadata" in phases)):
                # A new request confirms the earlier response was rejected, even if there was no error hook.
                item = {"type": "InvalidModelResponseError"}
            if item is None:
                continue
            meta = phases.get("response_metadata", generation)
            response = phases.get("response", {})
            violations = item.get("violations", [])
            limit = phases.get("started", {}).get("effective_limit", config.get("max_new_tokens"))
            signals = _signals(meta, phases.get("tokens", {}), response, limit, violations)
            reference = ""
            if "response_line" in phases:
                reference = f"{run.name}/{attempts_path.name}#L{phases['response_line']}"
            elif generation and call_line is not None:
                reference = f"{run.name}/{journal.name}#L{call_line}"
            category = _category(item, meta, mode, signals)
            if attempt is None and category == "unknown_response_failure":
                category = "request_preparation_error"
            yield {"run": run.name, "model": config.get("model", run.name), "task": task, "sample_index": index,
                   "sample_id": samples[index].get("sample_id") if 0 <= index < len(samples) else None,
                   "attempt": attempt, "category": category,
                   "sample_status": status, "source": "recorded", "response": reference,
                   "error_type": item["type"], "details": json.dumps(violations) if violations else "",
                   "generation_signals": ",".join(signals)}


def write_csv(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _error_rows(directory, reports, *, selected):
    fingerprints = {(path.parent, report["task"]): report.get("dataset_fingerprint_sha256")
                    for path, report in reports}
    for run in sorted(directory.iterdir()):
        if not run.is_dir() or not run_config_path(run).is_file():
            continue
        if selected is not None and run.name not in selected:
            continue
        config = json.loads(run_config_path(run).read_text())
        manifest = run / "manifest.json"
        datasets = json.loads(manifest.read_text()).get("datasets", {}) if manifest.is_file() else {}
        for task in config["tasks"]:
            samples = verified_dataset_samples(datasets.get(DATASETS[task], {}), fingerprints.get((run, task)))
            yield from task_errors(run, task, config, samples)


def export_failure_tables(directory, output, reports, *, selected=None):
    """Collect diagnostic CSVs and return the inputs used to generate them."""
    errors = list(_error_rows(directory, reports, selected=selected))
    misses = [
        {**row, "model": report["model"]}
        for path, report in reports
        for row in summarize_misses(path.parent, report)
        if row["coverage"] != "unavailable"
    ]
    tasks = {(directory / error["run"], error["task"]) for error in errors}
    tasks.update((path.parent, report["task"]) for path, report in reports)
    sources = set()
    for run, task in tasks:
        candidates = (run_config_path(run), run / "manifest.json", run / f"{task}.jsonl",
                      run / f"{task}.attempts.jsonl", run / f"{task}.failure-analysis.json",
                      run / f"{task}.reviews.jsonl")
        sources.update(path for path in candidates if path.is_file())
    write_csv(output / "error.csv", ERROR_FIELDS, errors)
    misses_path = output / "task-misses.csv"
    if misses:
        write_csv(misses_path, MISS_FIELDS, misses)
    else:
        misses_path.unlink(missing_ok=True)
    return sources
