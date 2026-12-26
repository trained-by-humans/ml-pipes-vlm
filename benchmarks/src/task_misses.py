"""Task diagnostics over accepted predictions and frozen targets."""
from __future__ import annotations

from collections import defaultdict
import json
import re

import numpy as np

from ml_pipes.vlm.ops import _pixel_box
from ml_pipes.vlm.validation._vqa import score_answer
from ml_pipes.vlm.validation.metrics import _box_iou, _detection_matches, _point_in_box

from .artifacts import digest, encoded, write_json
from .task_registry import DATASETS

_DETECTION = {
    "wrong_object_label": "predicted boxes", "poor_localization": "predicted boxes",
    "wrong_label_and_poor_localization": "predicted boxes", "duplicate_detection": "predicted boxes",
    "no_close_annotation": "predicted boxes", "no_nearby_prediction": "annotated objects",
    "targets_on_empty_predictions": "annotated objects", "unmatched_targets": "annotated objects",
    "unmatched_predictions": "predicted boxes", "hallucinated_object": "reviewed boxes",
}
_GROUNDING = {
    "missed_object": "expressions", "multiple_plausible_matches": "expressions",
    "poor_localization": "returned locations", "duplicate_detection": "returned locations",
    "hallucinated_object": "reviewed locations", "inconsistent_outcomes": "reviewed pairs",
    "inconsistent_outcome_candidates": "candidate pairs",
}
TASK_CATEGORIES = {
    "classify": {"wrong_label": "images"},
    "detect": _DETECTION,
    "ground_box": _GROUNDING,
    "ground_point": _GROUNDING,
    "attributes": {"wrong_attribute_value": "known attribute decisions"},
    "answer": {"abstention": "questions", "zero_agreement": "questions", "partial_agreement": "questions",
               "full_agreement": "questions", "extra_answer_text": "yes/no answers",
               "answerability_error": "questions with answerability labels"},
    "describe": {"caption_word_count_violation": "captions with a word limit",
                 "caption_factuality_miss": "reviewed captions"},
}
REVIEW_CATEGORIES = {"hallucinated_object", "inconsistent_outcomes", "caption_factuality_miss"}
CANDIDATE_CATEGORIES = {"no_nearby_prediction", "no_close_annotation", "inconsistent_outcome_candidates"}
DETECTION_CATEGORIES = (
    "duplicate_detection", "wrong_object_label", "poor_localization",
    "wrong_label_and_poor_localization", "no_close_annotation",
)
CAPTION_LIMIT = "Write exactly one sentence of 10 to 15 words"
YES_NO_EXTRA = re.compile(r"^(yes|no)[^\w\s]\s*\S", re.IGNORECASE)
MISS_FLOOR = 0.1
ANALYSIS_REVISION = 1


def _check(count, denominator, subjects=None):
    result = {"count": int(count), "denominator": denominator}
    if subjects:
        result["subjects"] = subjects
    return result


def detection_checks(prediction, sample, features, threshold, matches=None):
    preds = prediction["detections"]
    objects = sample["targets"]["objects"]
    if matches is None:
        names = features["objects"]["category"]["feature"]["names"]
        matches = _detection_matches(
            np.asarray(objects["bbox"]).reshape(-1, 4),
            np.asarray([_pixel_box(item["box"], sample["image_size"]) for item in preds]).reshape(-1, 4),
            [names[value] for value in objects["category"]], [item["label"] for item in preds], threshold,
        )
    overlap, equal, targets, predictions = matches
    target_count, prediction_count = overlap.shape
    unmatched_targets = sorted(set(range(target_count)) - targets)
    unmatched_predictions = sorted(set(range(prediction_count)) - predictions)
    no_nearby = [i for i in unmatched_targets if not np.any(overlap[i] >= MISS_FLOOR)]
    checks = {
        "unmatched_targets": _check(len(unmatched_targets), target_count, unmatched_targets),
        "unmatched_predictions": _check(len(unmatched_predictions), prediction_count, unmatched_predictions),
        "no_nearby_prediction": _check(len(no_nearby), target_count, no_nearby),
        "targets_on_empty_predictions": _check(target_count if not preds else 0, target_count),
    }
    subjects = {name: [] for name in DETECTION_CATEGORIES}
    for index in unmatched_predictions:
        close = overlap[:, index] >= threshold
        nearby = overlap[:, index] >= MISS_FLOOR
        same = equal[:, index]
        first = next((i for i, present in enumerate(
            (np.any(close & same), np.any(close & ~same), np.any(nearby & same), np.any(nearby & ~same))
        ) if present), len(DETECTION_CATEGORIES) - 1)
        subjects[DETECTION_CATEGORIES[first]].append(index)
    checks.update({kind: _check(len(indices), prediction_count, indices) for kind, indices in subjects.items()})
    return checks


def prediction_checks(task, prediction, sample, features, instruction, *, threshold=0.5, scored=None):
    """Use live scores when available and the same scoring rules for backfill."""
    scored = scored or {}
    targets = sample["targets"]
    if task == "classify":
        return {"wrong_label": _check(prediction["labels"] != [features["label"]["names"][targets["label"]]], 1)}
    if task == "attributes":
        values = prediction["attributes"]
        groups = [(name, features["attributes"][name]["names"][index])
                  for name, index in targets["attributes"].items() if index is not None and name in values]
        wrong = [name for name, label in groups if values[name] != label]
        return {"wrong_attribute_value": _check(len(wrong), len(groups), wrong)}
    if task == "detect":
        return detection_checks(prediction, sample, features, threshold, scored.get("detection"))
    if task.startswith("ground_"):
        status = prediction.get("status")
        if status not in {"found", "not_found", "ambiguous"}:
            return {}
        checks = {"missed_object": _check(status == "not_found", 1),
                  "multiple_plausible_matches": _check(status == "ambiguous", 1)}
        if status == "found":
            score = scored.get("grounding")
            target = np.asarray(targets["bbox"])
            if task == "ground_box":
                if score is None:
                    box = np.asarray(_pixel_box(prediction["box"], sample["image_size"]))
                    score = _box_iou(target[None, :], box[None, :])[0, 0]
                miss = score < 0.5
            else:
                if score is None:
                    point = prediction["point"]
                    score = _point_in_box(np.asarray([point["x"], point["y"]]) * sample["image_size"], target)
                miss = not score
            checks["poor_localization"] = _check(miss, 1)
        return checks
    if task == "answer":
        abstains = prediction["status"] == "unanswerable"
        answer, votes = prediction["answer"], targets["answers"]
        score = scored.get("answer")
        if score is None:
            score = 0.0 if abstains else score_answer(answer, votes)
        checks = {
            "abstention": _check(abstains, 1), "zero_agreement": _check(not abstains and score == 0, 1),
            "partial_agreement": _check(0 < score < 1, 1), "full_agreement": _check(score == 1, 1),
        }
        if not abstains and targets.get("answer_type") == "yes/no":
            prefix = YES_NO_EXTRA.match(answer.strip())
            checks["extra_answer_text"] = _check(score == 0 and bool(prefix)
                                                and set(votes) == {prefix[1].lower()}, 1)
        if isinstance(targets.get("answerable"), bool):
            checks["answerability_error"] = _check(abstains == targets["answerable"], 1)
        return checks
    if task == "describe" and CAPTION_LIMIT in instruction:
        return {"caption_word_count_violation": _check(not 10 <= len(prediction["description"].split()) <= 15, 1)}
    return {}


def save_findings(run, task, findings):
    write_json(run / f"{task}.failure-analysis.json", {
        "revision": ANALYSIS_REVISION,
        "journal_sha256": digest((run / f"{task}.jsonl").read_bytes()),
        "manifest_sha256": digest((run / "manifest.json").read_bytes()),
        "samples": findings,
    })


def task_findings(run, report):
    """Read scored observations or derive them from an intact frozen archive."""
    task = report["task"]
    journal, manifest_path = run / f"{task}.jsonl", run / "manifest.json"
    if not journal.is_file() or not manifest_path.is_file():
        return [], "unavailable"
    manifest_bytes, journal_bytes = manifest_path.read_bytes(), journal.read_bytes()
    dataset = json.loads(manifest_bytes).get("datasets", {}).get(DATASETS[task])
    if not dataset or dataset["fingerprint_sha256"] != report.get("dataset_fingerprint_sha256"):
        return [], "unavailable"
    samples, features = dataset["samples"], dataset["features"]
    if digest(encoded({"samples": samples, "features": features}).encode()) != dataset["fingerprint_sha256"]:
        return [], "unavailable"
    calls = [json.loads(line) for line in journal_bytes.splitlines()]
    if (len(calls) != len(samples) or len(calls) != report["metrics"]["samples"]
            or any(i != call.get("index") or i != sample["index"] for i, (call, sample) in enumerate(zip(calls, samples)))):
        return [], "unavailable"
    path = run / f"{task}.failure-analysis.json"
    if path.is_file():
        saved = json.loads(path.read_text())
        if (saved["revision"] == ANALYSIS_REVISION and saved["journal_sha256"] == digest(journal_bytes)
                and saved["manifest_sha256"] == digest(manifest_bytes)
                and [item["index"] for item in saved["samples"]] == list(range(len(samples)))):
            return saved["samples"], "recorded"
    if sum("error" in call for call in calls) != report["metrics"]["failures"]:
        return [], "unavailable"
    threshold = report["metrics"].get("match_iou", 0.5)
    rows = []
    for call, sample in zip(calls, samples, strict=True):
        prediction = call.get("prediction")
        checks = (prediction_checks(task, prediction, sample, features, call.get("instruction", ""), threshold=threshold)
                  if prediction is not None else {})
        rows.append({"index": sample["index"], "sample_id": sample["sample_id"],
                     "accepted": prediction is not None, "checks": checks})
    return rows, "reconstructed"


def summarize_misses(run, report):
    """Aggregate measured and reviewed evidence with their own denominators."""
    task = report["task"]
    findings, source = task_findings(run, report)
    measured = defaultdict(list)
    for row in findings:
        for category, check in row["checks"].items():
            measured[category].append((row, check))
    if findings and task.startswith("ground_"):
        dataset = json.loads((run / "manifest.json").read_text())["datasets"][DATASETS[task]]
        groups = defaultdict(list)
        for row, sample in zip(findings, dataset["samples"], strict=True):
            if "missed_object" in row["checks"]:
                targets = sample["targets"]
                check = row["checks"].get("poor_localization")
                groups[sample["image_rgb_sha256"], tuple(targets["bbox"])].append(
                    (row, targets["text"], check is not None and check["count"] == 0))
        for pair in groups.values():
            if len(pair) == 2 and pair[0][1] != pair[1][1]:
                measured["inconsistent_outcome_candidates"].append((pair[0][0], _check(pair[0][2] != pair[1][2], 1)))

    reviewed = defaultdict(list)
    review_path = run / f"{task}.reviews.jsonl"
    if findings and review_path.is_file():
        seen = set()
        for line in review_path.read_text().splitlines():
            review = json.loads(line)
            index, category, subject = review["index"], review["category"], review["subject"]
            key = (index, category, subject)
            if (key in seen or category not in TASK_CATEGORIES[task] or category not in REVIEW_CATEGORIES
                    or not 0 <= index < len(findings) or not findings[index]["accepted"]
                    or not isinstance(review["confirmed"], bool)
                    or not isinstance(review.get("note"), str) or not review["note"].strip()):
                raise ValueError(f"Invalid or duplicate review in {review_path}: {key}")
            seen.add(key)
            reviewed[category].append((findings[index], review))

    for category, unit in TASK_CATEGORIES[task].items():
        items = measured[category]
        reviews = reviewed[category]
        status, evidence_source, example, sample_id, review_note = "unavailable", "", "", "", ""
        count = denominator = None
        if reviews:
            status, evidence_source, denominator = "reviewed", "reviewed", len(reviews)
            hits = [(row, review) for row, review in reviews if review["confirmed"]]
            count = len(hits)
            if hits:
                row, review = hits[0]
                example = f"{run.name}/{task}.jsonl#L{row['index'] + 1}"
                sample_id = row["sample_id"]
                review_note = review["note"]
        elif items:
            status, evidence_source = ("candidate" if category in CANDIDATE_CATEGORIES else "measured"), source
            count = sum(check["count"] for _, check in items)
            denominator = sum(check["denominator"] for _, check in items)
            first = next((row for row, check in items if check["count"]), None)
            if first is not None:
                example = f"{run.name}/{task}.jsonl#L{first['index'] + 1}"
                sample_id = first["sample_id"]
        yield {"run": run.name, "task": task, "category": category, "unit": unit, "count": count,
               "denominator": denominator, "rate": count / denominator if denominator else None,
               "coverage": status, "source": evidence_source, "sample_id": sample_id,
               "example": example, "review_note": review_note}
