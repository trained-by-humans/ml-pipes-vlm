"""Task diagnostics over accepted predictions and frozen targets."""
from __future__ import annotations

from collections import defaultdict
import json
import re

import numpy as np

from ml_pipes.vlm.validation._vqa import score_answer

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


def _check(count, denominator, subjects=None):
    result = {"count": int(count), "denominator": denominator}
    if subjects:
        result["subjects"] = subjects
    return result


def detection_checks(matches, threshold):
    overlap, equal, targets, predictions = matches
    target_count, prediction_count = overlap.shape
    unmatched_targets = sorted(set(range(target_count)) - targets)
    unmatched_predictions = sorted(set(range(prediction_count)) - predictions)
    no_nearby = [i for i in unmatched_targets if not np.any(overlap[i] >= MISS_FLOOR)]
    checks = {
        "unmatched_targets": _check(len(unmatched_targets), target_count, unmatched_targets),
        "unmatched_predictions": _check(len(unmatched_predictions), prediction_count, unmatched_predictions),
        "no_nearby_prediction": _check(len(no_nearby), target_count, no_nearby),
        "targets_on_empty_predictions": _check(target_count if not prediction_count else 0, target_count),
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


def prediction_checks(task, prediction, sample, features, instruction, *, threshold, scored):
    """Record task findings alongside validation using its scoring evidence."""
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
        return detection_checks(scored["detection"], threshold)
    if task.startswith("ground_"):
        status = prediction.get("status")
        if status not in {"found", "not_found", "ambiguous"}:
            return {}
        checks = {"missed_object": _check(status == "not_found", 1),
                  "multiple_plausible_matches": _check(status == "ambiguous", 1)}
        if status == "found":
            score = scored["grounding"]
            miss = score < 0.5 if task == "ground_box" else not score
            checks["poor_localization"] = _check(miss, 1)
        return checks
    if task == "answer":
        abstains = prediction["status"] == "unanswerable"
        answer, votes = prediction["answer"], targets["answers"]
        score = scored["answer"]
        checks = {
            "abstention": _check(abstains, 1), "zero_agreement": _check(not abstains and score == 0, 1),
            "partial_agreement": _check(0 < score < 1, 1), "full_agreement": _check(score == 1, 1),
        }
        if not abstains and targets.get("answer_type") == "yes/no":
            prefix = YES_NO_EXTRA.match(answer.strip())
            checks["extra_answer_text"] = _check(score == 0 and prefix is not None
                                                and score_answer(prefix[1], votes) == 1.0, 1)
        if isinstance(targets.get("answerable"), bool):
            checks["answerability_error"] = _check(abstains == targets["answerable"], 1)
        return checks
    if task == "describe" and CAPTION_LIMIT in instruction:
        return {"caption_word_count_violation": _check(not 10 <= len(prediction["description"].split()) <= 15, 1)}
    return {}


def save_findings(run, task, findings):
    write_json(run / f"{task}.failure-analysis.json", {
        "journal_sha256": digest((run / f"{task}.jsonl").read_bytes()),
        "manifest_sha256": digest((run / "manifest.json").read_bytes()),
        "samples": findings,
    })


def task_findings(run, report):
    """Load validation findings and verify that they match the saved inputs."""
    task = report["task"]
    path = run / f"{task}.failure-analysis.json"
    journal, manifest_path = run / f"{task}.jsonl", run / "manifest.json"
    if not all(artifact.is_file() for artifact in (path, journal, manifest_path)):
        return [], [], []
    manifest_bytes, journal_bytes = manifest_path.read_bytes(), journal.read_bytes()
    saved = json.loads(path.read_text())
    if (saved.get("journal_sha256") != digest(journal_bytes)
            or saved.get("manifest_sha256") != digest(manifest_bytes)):
        return [], [], []
    dataset = json.loads(manifest_bytes).get("datasets", {}).get(DATASETS[task])
    if not dataset or dataset["fingerprint_sha256"] != report.get("dataset_fingerprint_sha256"):
        return [], [], []
    samples, features = dataset["samples"], dataset["features"]
    if digest(encoded({"samples": samples, "features": features}).encode()) != dataset["fingerprint_sha256"]:
        return [], [], []
    calls = [json.loads(line) for line in journal_bytes.splitlines()]
    findings = saved["samples"]
    indices = list(range(report["metrics"]["samples"]))
    if any([row.get("index") for row in records] != indices for records in (calls, samples, findings)):
        return [], [], []
    return findings, calls, samples


def _review_item(task, category, index, subject, prediction, partners):
    if category == "inconsistent_outcomes":
        if partners.get(index) == subject:
            return tuple(sorted((index, subject)))
        return None
    if category == "caption_factuality_miss":
        count = int(bool(prediction.get("description")))
    elif task == "detect":
        count = len(prediction.get("detections", ()))
    else:
        geometry = task.removeprefix("ground_")
        count = len(prediction.get(f"{geometry}s", ())) + int(prediction.get(geometry) is not None)
    return (index, subject) if 0 <= subject < count else None


def summarize_misses(run, report):
    """Aggregate measured and reviewed evidence with their own denominators."""
    task = report["task"]
    findings, calls, samples = task_findings(run, report)
    measured = defaultdict(list)
    for row in findings:
        for category, check in row["checks"].items():
            measured[category].append((row, check))
    partners = {}
    if findings and task.startswith("ground_"):
        groups = defaultdict(list)
        for row, sample in zip(findings, samples, strict=True):
            if "missed_object" in row["checks"]:
                targets = sample["targets"]
                check = row["checks"].get("poor_localization")
                groups[sample["image_rgb_sha256"], tuple(targets["bbox"])].append(
                    (row, targets["text"], check is not None and check["count"] == 0))
        for pair in groups.values():
            if len(pair) == 2 and pair[0][1] != pair[1][1]:
                measured["inconsistent_outcome_candidates"].append((pair[0][0], _check(pair[0][2] != pair[1][2], 1)))
                first, second = pair[0][0]["index"], pair[1][0]["index"]
                partners[first], partners[second] = second, first

    reviewed = defaultdict(list)
    review_path = run / f"{task}.reviews.jsonl"
    if findings and review_path.is_file():
        seen = set()
        for line in review_path.read_text().splitlines():
            review = json.loads(line)
            index, category, subject = review.get("index"), review.get("category"), review.get("subject")
            if (type(index) is not int or not 0 <= index < len(findings) or not findings[index]["accepted"]
                    or not isinstance(category, str) or category not in TASK_CATEGORIES[task]
                    or category not in REVIEW_CATEGORIES or type(subject) is not int
                    or not isinstance(review.get("confirmed"), bool)
                    or not isinstance(review.get("note"), str) or not review["note"].strip()):
                raise ValueError(f"Invalid review in {review_path}: {(index, category, subject)}")
            item = _review_item(task, category, index, subject, calls[index].get("prediction", {}), partners)
            key = (category, item)
            if item is None or key in seen:
                raise ValueError(f"Invalid or duplicate review in {review_path}: {(index, category, subject)}")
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
            status = "candidate" if category in CANDIDATE_CATEGORIES else "measured"
            evidence_source = "recorded"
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
