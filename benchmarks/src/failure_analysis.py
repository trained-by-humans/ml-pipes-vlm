"""Derive benchmark diagnostics from journals and frozen samples."""
from __future__ import annotations

from collections import defaultdict
import csv
from functools import lru_cache
import json

from pydantic_ai._utils import strip_markdown_fences
from pydantic_core import from_json

from ml_pipes.vlm import InvalidModelResponseError
from ml_pipes.vlm._response_errors import error_details
from ml_pipes.vlm._schemas import (
    answer_spec, attributes_spec, classification_spec, description_spec, detection_spec, grounding_spec,
)

from .artifacts import encoded, run_config_path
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


@lru_cache(maxsize=64)
def archived_spec(task, schema_text):
    """Reconstruct only the task contracts that still match their saved schema."""
    schema = json.loads(schema_text)
    try:
        props = schema["properties"]
        if task.startswith("ground_"):
            spec = grounding_spec(task.removeprefix("ground_"), single_target="status" in props)
        elif task == "detect":
            labels = schema["$defs"]["DetectedInstance"]["properties"]["label"]
            spec = detection_spec(dict.fromkeys(labels.get("enum", [labels.get("const")])))
        elif task == "attributes":
            groups = schema["$defs"]["AttributeValues"]["properties"]
            spec = attributes_spec({name: dict.fromkeys(field.get("enum", [field.get("const")]))
                                    for name, field in groups.items()})
        elif task == "classify":
            labels = props["labels"]["items"]
            spec = classification_spec(dict.fromkeys(labels.get("enum", [labels.get("const")])), multiple=False)
        elif task == "answer":
            spec = answer_spec()
        elif task == "describe":
            spec = description_spec()
        else:
            return None
    except (KeyError, TypeError, ValueError):
        return None
    return spec if spec.schema == schema else None


def reconstruct_error(task, call, generation, mode):
    text = generation.get("raw_text")
    if mode != "prompted" or not isinstance(text, str) or not text.strip():
        return None
    try:
        value = from_json(strip_markdown_fences(text))
    except ValueError as exc:
        return {"type": "ResponseSyntaxError", "violations": [
            {"code": "json_invalid", "path": [], "message": str(exc)}]}
    schema = call.get("response_schema")
    if schema is not None and (spec := archived_spec(task, encoded(schema))) is not None:
        try:
            spec.validate(value)
        except InvalidModelResponseError as exc:
            return {"type": type(exc).__name__, "violations": error_details(exc)}
    return None


def _signals(meta, tokens, raw, config, violations):
    provider = raw.get("provider_response", {})
    reason = provider.get("stopReason") or meta.get("provider_reason")
    finish = meta.get("finish_reason")
    usage = provider.get("usage", {})
    output = tokens.get("output_tokens", usage.get("outputTokens", meta.get("output_tokens")))
    limit = tokens.get("effective_limit", config.get("max_new_tokens"))
    signals = []
    if isinstance(output, int) and isinstance(limit, int) and output >= limit:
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
    if any(s in signals for s in ("output_limit_stop", "length_stop")) and any(
        v["code"] == "json_invalid" and "EOF" in v.get("message", "") for v in violations
    ):
        signals.append("incomplete_output")
    for detail in violations:
        path, code = detail["path"], detail["code"]
        if not path:
            continue
        if path[-1] in COORDINATES and code in {"greater_than_equal", "less_than_equal"}:
            signals.append("out_of_bounds_coordinate")
        if code == "literal_error" and (path[0] in ("labels", "attributes") or path[-1] == "label"):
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
    if category := ERROR_CATEGORIES.get(error["type"]):
        return category
    channels = meta.get("channels")
    if channels is not None:
        if "tool-call" in channels and "text" not in channels and mode == "prompted":
            return "unexpected_response_channel"
        if set(channels) <= {"thinking"}:
            return "empty_response"
    return "unknown_response_failure"


def task_errors(run, task, config, samples):
    """Yield one error per attempt, with legacy sample errors as fallback."""
    completed = (run / f"{task}.json").is_file()
    journal = run / f"{task}.jsonl"
    attempts_path = run / f"{task}.attempts.jsonl"
    calls = {row["index"]: (line, row) for line, row in journal_rows(journal, interrupted=not completed)
             if "index" in row}
    events = defaultdict(lambda: defaultdict(dict))
    for line, event in journal_rows(attempts_path, interrupted=not completed):
        phases = events[event["index"]][event["attempt"]]
        kind = event["event"]
        # Keep the detailed rejection when the same attempt later becomes terminal.
        if kind != "error" or "error" not in phases or not event.get("terminal"):
            phases[kind] = event
        if kind == "response":
            phases["response_line"] = line

    for index in sorted(calls.keys() | events.keys()):
        call_line, call = calls.get(index, (None, {}))
        error = call.get("error")
        accepted = "prediction" in call
        generations = call.get("generations", [])
        last = call.get("attempted_requests", len(generations))
        by_attempt = events[index]
        sample_events = by_attempt.get(None, {})
        mode = sample_events.get("sample", {}).get("output_mode") or config.get("output_mode", "prompted")
        active = by_attempt.keys() - {None}
        if (error and not last) or "error" in sample_events:
            active.add(None)
        for attempt in sorted(active | set(range(1, last + 1)), key=lambda value: value or 0):
            phases = by_attempt.get(attempt, {})
            item = phases.get("error")
            source = "recorded"
            generation = generations[attempt - 1] if attempt and attempt <= len(generations) else {}
            if item is None and error and (attempt or 0) == last:
                item = error
            if item is None and (accepted or error) and generation and attempt < last:
                item = reconstruct_error(task, call, generation, mode) or {"type": "InvalidModelResponseError"}
                source = "reconstructed" if item["type"] in ERROR_CATEGORIES else "unavailable"
            if item is None:
                continue
            status = "recovered" if accepted else "terminal_failure" if error else "interrupted"
            meta = phases.get("response_metadata", generation)
            response = phases.get("response", {})
            violations = item.get("violations", [])
            signals = _signals(meta, phases.get("tokens", {}), response, config, violations)
            reference = ""
            if "response_line" in phases:
                reference = f"{run.name}/{attempts_path.name}#L{phases['response_line']}"
            elif generation and call_line is not None:
                reference = f"{run.name}/{journal.name}#L{call_line}"
            category = _category(item, meta, mode, signals)
            if attempt is None and category == "unknown_response_failure":
                category = "request_preparation_error"
            yield {"run": run.name, "model": config.get("model", run.name), "task": task, "sample_index": index,
                   "sample_id": samples[index]["sample_id"] if index < len(samples) else index,
                   "attempt": attempt, "category": category,
                   "sample_status": status, "source": source, "response": reference,
                   "error_type": item["type"], "details": json.dumps(violations) if violations else "",
                   "generation_signals": ",".join(signals)}


def write_csv(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export_errors(directory, output):
    rows = []
    for run in sorted(directory.iterdir()):
        if not run.is_dir() or not run_config_path(run).is_file():
            continue
        config = json.loads(run_config_path(run).read_text())
        manifest = run / "manifest.json"
        datasets = json.loads(manifest.read_text())["datasets"] if manifest.is_file() else {}
        for task in config["tasks"]:
            samples = datasets.get(DATASETS[task], {}).get("samples", [])
            rows.extend(task_errors(run, task, config, samples))
    write_csv(output / "error.csv", ERROR_FIELDS, rows)
    return rows
