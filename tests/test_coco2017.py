"""COCO validation selection, bounded acquisition and public entrypoints."""
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from threading import Thread
from zipfile import ZIP_STORED, ZIP_DEFLATED, ZipFile
import hashlib
import json

import datasets as hf
from PIL import Image
import pytest

from ml_pipes.vlm import Detect, ModelResponse, validation
from ml_pipes.vlm.validation import default_datasets as defaults


CATEGORY_IDS = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
    43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
    62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90,
)


def annotation_data():
    return {
        "images": [{"id": i, "file_name": f"{i:012d}.jpg", "width": 120, "height": 60, "license": 4}
                   for i in (5, 4, 3, 2, 1)],
        "categories": [{"id": i, "name": name} for i, name in zip(CATEGORY_IDS, defaults.COCO_NAMES)][::-1],
        "licenses": [{"id": 4, "url": "https://creativecommons.org/licenses/by/2.0/"}],
        "annotations": [
            {"id": 11, "image_id": 1, "category_id": 1, "bbox": [10, 5, 20, 15]},
            {"id": 12, "image_id": 1, "category_id": 1, "bbox": [50, 10, 30, 40]},
            {"id": 13, "image_id": 1, "category_id": 13, "bbox": [90, 10, 10, 10]},
            {"id": 31, "image_id": 3, "category_id": 1, "bbox": [10, 10, 20, 20]},
            {"id": 32, "image_id": 3, "category_id": 1, "bbox": [0, 0, 120, 60], "iscrowd": 1},
            {"id": 41, "image_id": 4, "category_id": 1, "bbox": [10, 10, 20, 20]},
            {"id": 42, "image_id": 4, "category_id": 1, "bbox": [0, 0, 10, 10], "ignore": 1},
            {"id": 51, "image_id": 5, "category_id": 90, "bbox": [0, 0, 120, 60]},
        ],
    }


@pytest.fixture
def source(hf_downloads, monkeypatch):
    data = annotation_data()
    content = json.dumps(data).encode()
    hf_downloads[0][defaults.COCO2017_ANNOTATIONS_URL] = content
    monkeypatch.setattr(defaults, "COCO2017_CHECKSUM", "sha256:" + hashlib.sha256(content).hexdigest())
    stream = BytesIO()
    Image.new("RGB", (120, 60), (30, 60, 90)).save(stream, format="JPEG")
    for image in data["images"]:
        hf_downloads[0][defaults.COCO2017_IMAGE_URL + image["file_name"]] = stream.getvalue()
    return data, hf_downloads


def test_selection_preserves_instances_empty_images_and_source_mapping():
    data = annotation_data()
    rows = defaults._coco2017_selection(data)
    assert {r["image_id"] for r in rows} == {1, 2, 5}
    positive = next(r for r in rows if r["image_id"] == 1)
    assert positive["objects"] == {
        "bbox": [[10, 5, 30, 20], [50, 10, 80, 50], [90, 10, 100, 20]],
        "category": [0, 0, 11], "annotation_id": [11, 12, 13], "source_category_id": [1, 1, 13],
    }
    assert next(r for r in rows if r["image_id"] == 5)["objects"]["category"] == [79]
    assert next(r for r in rows if r["image_id"] == 2)["objects"]["bbox"] == []
    assert positive["sample_id"] == "000000000001.jpg" and positive["license_id"] == 4
    assert positive["license_url"] == "https://creativecommons.org/licenses/by/2.0/"
    reordered = deepcopy(data)
    reordered["images"].reverse()
    assert [r["sample_id"] for r in defaults._coco2017_selection(reordered)] == [r["sample_id"] for r in rows]


def test_loader_limits_image_downloads_and_reuses_arrow(tmp_path, source, monkeypatch):
    _, (_, calls) = source
    small = validation.load_coco2017(max_samples=1, cache_dir=tmp_path)
    assert isinstance(small, hf.Dataset) and isinstance(small[0]["image"], Image.Image)
    assert calls == [defaults.COCO2017_ANNOTATIONS_URL, defaults.COCO2017_IMAGE_URL + small[0]["sample_id"]]
    larger = validation.load_coco2017(max_samples=3, cache_dir=tmp_path)
    assert larger["sample_id"][:1] == small["sample_id"]
    assert len(calls) == 4  # One annotation member and exactly three eligible images.
    assert not any(f"{i:012d}.jpg" in url for i in (3, 4) for url in calls)
    assert larger.features["objects"]["category"].feature.names == list(defaults.COCO_NAMES)
    assert larger.info.dataset_name == "coco2017" and str(larger.split) == "val"
    assert "individual source licenses" in larger.info.license
    assert "coco2017-v1:order:1234:" in larger.info.description
    builder = defaults.COCO2017Builder(max_samples=1, cache_dir=tmp_path)
    monkeypatch.setattr(hf.DownloadManager, "download", lambda *a, **kw: pytest.fail("Must reuse completed Arrow"))
    builder.download_and_prepare()
    assert builder.as_dataset(split="val")._fingerprint == small._fingerprint


@pytest.mark.parametrize("options", [{"split": "train"}, {"split": "test"}, {"max_samples": 0}, {"max_samples": True}])
def test_invalid_options_fail_before_download(tmp_path, hf_downloads, options):
    with pytest.raises(ValueError):
        validation.load_coco2017(cache_dir=tmp_path, **options)
    assert not hf_downloads[1]


def test_checksum_failure_precedes_images(tmp_path, hf_downloads):
    hf_downloads[0][defaults.COCO2017_ANNOTATIONS_URL] = b"corrupted"
    with pytest.raises(ValueError, match="checksum mismatch"):
        validation.load_coco2017(cache_dir=tmp_path)
    assert hf_downloads[1] == [defaults.COCO2017_ANNOTATIONS_URL]


@pytest.mark.parametrize("change", [
    lambda d: d["categories"].pop(),
    lambda d: d["categories"].append(d["categories"][0]),
    lambda d: d["images"].append(d["images"][0]),
    lambda d: d["images"][0].update(file_name="../escape.jpg"),
    lambda d: d["images"][0].update(width=0),
    lambda d: d["images"][0].update(license=999),
    lambda d: d["annotations"].append(d["annotations"][0]),
    lambda d: d["annotations"][0].update(image_id=999),
    lambda d: d["annotations"][0].update(category_id=999),
    lambda d: d["annotations"][0].update(iscrowd="false"),
    lambda d: d["annotations"][0].update(bbox=[0, 0, 0, 10]),
    lambda d: d["annotations"][0].update(bbox=[0, 0, 121, 10]),
    lambda d: d["annotations"][0].update(bbox=[0, 0, float("nan"), 10]),
])
def test_bad_annotations_fail_before_images(tmp_path, source, monkeypatch, change):
    data, (sources, calls) = source
    change(data)
    content = json.dumps(data).encode()
    sources[defaults.COCO2017_ANNOTATIONS_URL] = content
    monkeypatch.setattr(defaults, "COCO2017_CHECKSUM", "sha256:" + hashlib.sha256(content).hexdigest())
    with pytest.raises(ValueError):
        validation.load_coco2017(max_samples=1, cache_dir=tmp_path)
    assert calls == [defaults.COCO2017_ANNOTATIONS_URL]


def test_decoded_dimensions_match_metadata(tmp_path, source):
    _, (sources, _) = source
    stream = BytesIO()
    Image.new("RGB", (40, 20)).save(stream, format="JPEG")
    for key in sources:
        if key.endswith(".jpg"):
            sources[key] = stream.getvalue()
    with pytest.raises(hf.exceptions.DatasetGenerationError, match="generating") as error:
        validation.load_coco2017(max_samples=1, cache_dir=tmp_path)
    assert "dimensions differ" in str(error.value.__cause__)


def test_task_default_and_benchmark_evaluator_accept_dataset(tmp_path, source, monkeypatch):
    from benchmarks.src.evaluation import evaluate

    monkeypatch.setattr(validation, "load_coco128", lambda **kw: pytest.fail("Unexpected COCO128 loading"))
    backend = lambda request: ModelResponse(({"detections": []},))
    metrics = Detect(backend, labels=["unrelated"]).val(max_samples=3, cache_dir=tmp_path, verbose=False)
    assert metrics.seen == 3 and len(metrics.names) == 80
    assert metrics.dataset_metadata["dataset_name"] == "coco2017" and sum(metrics.fn) == 4
    dataset = validation.load_coco2017(max_samples=3, cache_dir=tmp_path)
    benchmark = evaluate("detect", backend, dataset, tmp_path)
    assert benchmark.results_dict == metrics.results_dict


@pytest.mark.parametrize("dataset_name", [None, "coco2017", "coco128"])
def test_cli_selects_default_and_explicit_sources(tmp_path, source, monkeypatch, dataset_name):
    from examples import run_validation

    dataset = validation.load_coco2017(max_samples=1, cache_dir=tmp_path)
    calls = []
    monkeypatch.setattr(validation, "load_coco128", lambda **kw: calls.append("coco128") or dataset)
    monkeypatch.setattr(run_validation, "create_backend", lambda args: lambda request: ModelResponse(({"detections": []},)))
    output = tmp_path / "report.json"
    args = ["--task", "detect", "--model", "test", "--max-samples", "1", "--cache-dir", str(tmp_path), "--output", str(output)]
    if dataset_name:
        args.extend(["--data", dataset_name])
    assert run_validation.main(args) == 0
    assert json.loads(output.read_text())["metrics"]["samples"] == 1
    assert calls == (["coco128"] if dataset_name == "coco128" else [])


def test_native_hf_zip_download_uses_ranges(tmp_path, monkeypatch):
    """Exercise actual fsspec/HF I/O against a ZIP with large unused members."""
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        archive.writestr("unused.bin", b"x" * (3 * 1024 * 1024), compress_type=ZIP_STORED)
        archive.writestr("annotations/instances_val2017.json", json.dumps(annotation_data()), compress_type=ZIP_DEFLATED)
    content = stream.getvalue()
    transferred = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self):
            value = self.headers.get("Range")
            if value:
                first, last = value.removeprefix("bytes=").split("-")
                start, end = int(first), min(int(last) if last else len(content) - 1, len(content) - 1)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(content)}")
            else:
                start, end = 0, len(content) - 1
                self.send_response(200)
            body = content[start:end + 1]
            transferred.append(len(body))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    uri = f"zip://annotations/instances_val2017.json::http://127.0.0.1:{server.server_port}/source.zip"
    monkeypatch.setattr(defaults, "COCO2017_ANNOTATIONS_URL", uri)
    annotation = json.dumps(annotation_data()).encode()
    monkeypatch.setattr(defaults, "COCO2017_CHECKSUM", "sha256:" + hashlib.sha256(annotation).hexdigest())
    builder = defaults.COCO2017Builder(cache_dir=tmp_path)
    manager = hf.DownloadManager(download_config=hf.DownloadConfig(cache_dir=str(tmp_path)))
    # No image I/O: this test isolates the production annotation acquisition path.
    original_options = deepcopy(manager.download_config.storage_options)

    def images(rows, **kwargs):
        assert kwargs["manager"].download_config.storage_options == original_options
        return rows

    monkeypatch.setattr(defaults.utils, "_images", images)
    try:
        assert builder._split_generators(manager)
        assert sum(transferred) < 300_000
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
