"""HF source acquisition, canonical datasets, and default validation loading."""
from __future__ import annotations

from io import BytesIO
import hashlib
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import cv2
import datasets as hf
import numpy as np
from PIL import Image
import pytest

from ml_pipes.vlm import Classify, Detect, Ground, ModelResponse
from ml_pipes.vlm import validation
from ml_pipes.vlm.validation import ClassificationValidator, load_caltech101, load_caltech256, load_classification, load_refcocog, load_cifar10, load_coco128
from ml_pipes.vlm.validation import default_datasets as constants


@pytest.fixture
def http(hf_downloads):
    return hf_downloads


def tar_bytes(members, *, compressed=True):
    stream = BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz" if compressed else "w") as archive:
        for name, content in members.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, BytesIO(content))
    return stream.getvalue()


def jpeg(value=0):
    success, pixels = cv2.imencode(".jpg", np.full((60, 120, 3), value, np.uint8))
    assert success
    return pixels.tobytes()


def caltech_source(http, monkeypatch):
    members = {
        f"101_ObjectCategories/{category}/image_{index:04d}.jpg": jpeg(index)
        for category, count in (("Faces_easy", 33), ("BACKGROUND_Google", 34), ("accordion", 35))
        for index in range(count, 0, -1)
    }
    members["101_ObjectCategories/accordion/.DS_Store"] = b"not an image"
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        archive.writestr("caltech-101/101_ObjectCategories.tar.gz", tar_bytes(members))
        archive.writestr("caltech-101/Annotations.tar", b"unused annotations")
    content = stream.getvalue()
    http[0][constants.CALTECH101_URL] = content
    monkeypatch.setattr(constants, "CALTECH101_CHECKSUM", "sha256:" + hashlib.sha256(content).hexdigest())


def caltech256_source(http, monkeypatch, *, omit=None):
    pixels = jpeg(42)
    names = {1: "ak47", 2: "american-flag", 257: "clutter"}
    members = {
        f"256_ObjectCategories/{category:03d}.{names.get(category, f'object-{category:03d}')}/{category:03d}_{index:04d}.jpg": pixels
        for category in range(257, 0, -1) if category != omit
        for index in range(31, 0, -1)
    }
    members["256_ObjectCategories/.DS_Store"] = b"not an image"
    content = tar_bytes(members, compressed=False)
    http[0][constants.CALTECH256_URL] = content
    monkeypatch.setattr(constants, "CALTECH256_CHECKSUM", "sha256:" + hashlib.sha256(content).hexdigest())


def coco_source(http, monkeypatch):
    sources, _ = http
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        for index in (3, 1, 2):
            archive.writestr(f"coco128/images/train2017/{index:012d}.jpg", jpeg(index))
            archive.writestr(f"coco128/labels/train2017/{index:012d}.txt", "0 0.5 0.5 0.5 0.5\n")
        archive.writestr("../../outside", "must never be extracted")
        archive.writestr("coco128/data.yaml", "download: arbitrary command must never run")
    content = stream.getvalue()
    sources[constants.COCO_URL] = content
    monkeypatch.setattr(constants, "COCO_CHECKSUM", "sha256:" + hashlib.sha256(content).hexdigest())


def ground_source(http):
    sources, _ = http
    filenames = [f"COCO_train2014_{index:012d}.jpg" for index in (1, 1, 2)]
    data = {
        "images": [
            {"id": query, "caption": f"the animal {query}", "file_name": filename, "width": 120, "height": 60}
            for query, filename in zip((91, 7, 440), filenames)
        ],
        "annotations": [
            {"id": query, "image_id": query, "category_id": 17, "bbox": [30, 15, 60, 30]}
            for query in (440, 91, 7)
        ],
        "categories": [{"id": 17, "name": "cat"}],
    }
    members = {f"OpenSource/finetune_refcocog_{split}.json": json.dumps(data).encode() for split in ("train", "val", "test")}
    members["../../outside"] = b"must never be extracted"
    sources[constants.MDETR_URL] = tar_bytes(members)
    for filename in set(filenames):
        sources[constants.COCO_IMAGE_URL + filename] = jpeg()
    return data


@pytest.fixture
def cifar(monkeypatch):
    calls = []
    original = hf.load_dataset

    def load(path, **kwargs):
        if path != constants.CIFAR_REPO:
            return original(path, **kwargs)
        calls.append(kwargs)
        return hf.Dataset.from_dict({
            'img': [Image.new('RGB', (32, 32), (180, 90, 30))] * 4,
            'label': [5, 3, 3, 5],
        }, features=hf.Features({'img': hf.Image(), 'label': hf.ClassLabel(names=list(constants.CIFAR_NAMES))}))

    monkeypatch.setattr(hf, 'load_dataset', load)
    return calls


def test_cifar_uses_pinned_hub_revision_and_filters_before_limit(tmp_path, cifar):
    dataset = load_cifar10(split='val', classes=['cat'], max_samples=1, cache_dir=tmp_path)
    assert len(dataset) == 1
    assert dataset.features['label'].names == list(constants.CIFAR_NAMES)
    assert dataset[0]['label'] == 3
    np.testing.assert_array_equal(dataset[0]['image'].getpixel((0, 0)), [180, 90, 30])
    assert cifar == [{'revision': constants.CIFAR_REVISION, 'split': 'test', 'cache_dir': tmp_path}]


@pytest.mark.parametrize('split', ['train', 'test'])
def test_cifar_passes_requested_split_to_hf(split, cifar):
    assert len(load_cifar10(split=split, max_samples=2)) == 2
    assert cifar[0]['split'] == split


def test_caltech_partitions_keep_source_ids_background_and_complete_vocabulary(tmp_path, http, monkeypatch):
    caltech_source(http, monkeypatch)
    train = load_caltech101(split="train", cache_dir=tmp_path)
    test = load_caltech101(split="test", cache_dir=tmp_path)
    val = load_caltech101(cache_dir=tmp_path)
    assert isinstance(val, hf.Dataset) and isinstance(val[0]["image"], Image.Image)
    assert len(train) == 90 and len(test) == len(val) == 12
    assert set(train["sample_id"]).isdisjoint(test["sample_id"])
    assert val["sample_id"] == test["sample_id"]
    assert list(val["sample_id"][:4]) == [
        "accordion/image_0034.jpg", "accordion/image_0012.jpg",
        "BACKGROUND_Google/image_0011.jpg", "Faces_easy/image_0017.jpg",
    ]
    assert list(val["label"][:4]) == [0, 0, 4, 38]
    assert val.features["label"].names == list(constants.CALTECH101_NAMES)
    assert len(val.features["label"].names) == 102
    assert val.info.license == "CC-BY-4.0"
    assert "10.22002/D1.20086" in val.info.homepage
    assert "not the TFDS/VTAB split" in val.info.description
    assert val[0]["image"].size == (120, 60)
    assert http[1] == [constants.CALTECH101_URL]


def test_caltech_limits_are_nested_and_completed_cache_is_reused(tmp_path, http, monkeypatch):
    caltech_source(http, monkeypatch)
    small = load_caltech101(max_samples=2, cache_dir=tmp_path)
    larger = load_caltech101(max_samples=4, cache_dir=tmp_path)
    assert list(small["sample_id"]) == list(larger["sample_id"][:2])
    assert small.features == larger.features
    monkeypatch.setattr(hf.DownloadManager, "download", lambda *args, **kwargs: pytest.fail("Must reuse Arrow cache"))
    assert load_caltech101(max_samples=2, cache_dir=tmp_path)._fingerprint == small._fingerprint


def test_caltech256_maps_all_numeric_categories_and_partitions_clutter(tmp_path, http, monkeypatch):
    caltech256_source(http, monkeypatch)
    train = load_caltech256(split="train", cache_dir=tmp_path)
    test = load_caltech256(split="test", cache_dir=tmp_path)
    val = load_caltech256(max_samples=3, cache_dir=tmp_path)
    assert len(train) == 7710 and len(test) == 257
    assert set(train["sample_id"]).isdisjoint(test["sample_id"])
    assert list(val["sample_id"]) == list(test["sample_id"][:3])
    assert list(val["sample_id"]) == [
        "207.object-207/207_0027.jpg", "148.object-148/148_0015.jpg", "068.object-068/068_0021.jpg",
    ]
    assert list(val["label"]) == [206, 147, 67]
    names = val.features["label"].names
    assert len(names) == 257 and names[:2] == ["ak47", "american-flag"] and names[-1] == "clutter"
    assert set(test["label"]) == set(range(257))
    clutter = next(row for row in test if row["label"] == 256)
    assert clutter["sample_id"] == "257.clutter/257_0031.jpg"
    assert val[0]["image"].size == (120, 60) and val[0]["image"].mode == "RGB"
    assert val.info.dataset_name == "caltech256" and val.info.license == "CC-BY-4.0"
    assert val.info.homepage == "https://doi.org/10.22002/D1.20087"
    assert "caltech256-v1:split:1234:" in val.info.description
    assert http[1] == [constants.CALTECH256_URL]
    task = Classify(lambda request: ModelResponse({"labels": ["object-207"]}))
    metrics = task.val(dataset=val, verbose=False)
    assert metrics.top1 == pytest.approx(1 / 3) and metrics.names == tuple(names)


def test_caltech256_builder_and_loader_share_cache_and_nested_limits(tmp_path, http, monkeypatch):
    caltech256_source(http, monkeypatch)
    builder = constants.Caltech256Builder(max_samples=2, cache_dir=tmp_path)
    builder.download_and_prepare()
    small = builder.as_dataset(split="val")
    larger = load_caltech256(max_samples=4, cache_dir=tmp_path)
    assert list(small["sample_id"]) == list(larger["sample_id"][:2])
    assert small.features == larger.features
    monkeypatch.setattr(hf.DownloadManager, "download", lambda *args, **kwargs: pytest.fail("Must reuse Arrow cache"))
    assert load_caltech256(max_samples=2, cache_dir=tmp_path)._fingerprint == small._fingerprint


def test_caltech256_rejects_incomplete_category_vocabulary(tmp_path, http, monkeypatch):
    caltech256_source(http, monkeypatch, omit=257)
    with pytest.raises(ValueError, match="requires 256 object categories"):
        load_caltech256(max_samples=1, cache_dir=tmp_path)
    assert not list(tmp_path.rglob("*.arrow"))


@pytest.mark.parametrize('loader, url', [
    (load_caltech101, constants.CALTECH101_URL),
    (load_caltech256, constants.CALTECH256_URL),
])
def test_caltech_checksum_is_verified_before_extraction(tmp_path, http, loader, url):
    http[0][url] = b"wrong archive"
    with pytest.raises(ValueError, match="checksum mismatch"):
        loader(cache_dir=tmp_path)
    assert not list(tmp_path.rglob("*.arrow"))


def test_coco_returns_native_features_and_reuses_completed_arrow(tmp_path, http, monkeypatch):
    coco_source(http, monkeypatch)
    first = load_coco128(max_samples=2, cache_dir=tmp_path)
    assert isinstance(first, hf.Dataset)
    assert first[0]['objects']['bbox'] == [[30, 15, 90, 45]]
    assert first.features['objects']['category'].feature.names == list(constants.COCO_NAMES)
    assert first.info.dataset_name == 'coco128'
    assert first.info.splits['val'].num_examples == 2
    assert not (tmp_path / 'outside').exists()
    assert not list(tmp_path.rglob('prepared.json'))
    count = len(http[1])
    monkeypatch.setattr(hf.DownloadManager, 'download', lambda *args, **kwargs: pytest.fail('Completed Arrow cache must be reused'))
    again = load_coco128(max_samples=2, cache_dir=tmp_path)
    assert again._fingerprint == first._fingerprint and len(http[1]) == count


def test_coco_builder_direct_use_shares_loader_cache(tmp_path, http, monkeypatch):
    from ml_pipes.vlm.validation.default_datasets import COCO128Builder

    coco_source(http, monkeypatch)
    builder = COCO128Builder(max_samples=2, cache_dir=tmp_path)
    builder.download_and_prepare()
    dataset = builder.as_dataset(split="val")
    assert dataset.info.dataset_name == dataset.info.config_name == "coco128"
    assert isinstance(dataset[0]["image"], Image.Image) and dataset.format["type"] is None
    assert dataset[0]["objects"]["bbox"] == [[30, 15, 90, 45]]
    monkeypatch.setattr(hf.DownloadManager, "download", lambda *args, **kwargs: pytest.fail("Must reuse Arrow cache"))
    assert load_coco128(max_samples=2, cache_dir=tmp_path)._fingerprint == dataset._fingerprint
    metrics = Detect(lambda request: ModelResponse({"detections": []})).val(dataset=dataset, verbose=False)
    assert metrics.seen == 2


def test_refcocog_builder_direct_use_has_source_and_split_defaults(tmp_path, http):
    from ml_pipes.vlm.validation.default_datasets import RefCOCOBuilder

    ground_source(http)
    builder = RefCOCOBuilder(max_samples=1, cache_dir=tmp_path)
    builder.download_and_prepare()
    dataset = builder.as_dataset(split="val")
    assert dataset.info.dataset_name == dataset.info.config_name == "refcocog"
    assert dataset[0]["sample_id"] == 91 and dataset.features["label"].names == ["cat"]
    assert load_refcocog(max_samples=1, cache_dir=tmp_path)._fingerprint == dataset._fingerprint


@pytest.mark.parametrize("builder, options", [
    (constants.Caltech101Builder, {"source_split": "unknown"}),
    (constants.Caltech256Builder, {"source_split": "unknown"}),
    (constants.COCO128Builder, {"source_split": "test"}),
    (constants.RefCOCOBuilder, {"source_split": "testA"}),
    (constants.RefCOCOBuilder, {"config_name": "refcoco"}),
    (constants.OVADBuilder, {"groups": ["color"]}),
    (constants.VQAv2Builder, {"source_split": "test"}),
    (constants.COCOCaptionsBuilder, {"source_split": "test"}),
    (constants.YOLOBuilder, {}),
    (constants.COCO128Builder, {"max_samples": 0}),
])
def test_direct_builder_invalid_requests_fail_before_download(tmp_path, http, builder, options):
    with pytest.raises(ValueError):
        builder(cache_dir=tmp_path, **options).download_and_prepare()
    assert not http[1]


@pytest.mark.parametrize('split', ['train', 'val', 'test'])
def test_refcocog_preserves_expressions_and_downloads_distinct_selected_images(tmp_path, http, split):
    ground_source(http)
    dataset = load_refcocog(split=split, max_samples=2, cache_dir=tmp_path)
    assert [row['sample_id'] for row in dataset] == [91, 7]
    assert dataset.features['label'].names == ['cat']
    assert dataset[0]['bbox'] == [30, 15, 90, 45]
    assert len(http[1]) == 2
    assert str(dataset.split) == split
    assert 'UMD' in dataset.info.description
    assert not list(tmp_path.rglob('finetune_*.json'))
    count = len(http[1])
    again = load_refcocog(split=split, max_samples=2, cache_dir=tmp_path)
    assert len(again) == 2 and len(http[1]) == count


def test_larger_grounding_request_reuses_source_cache_with_distinct_arrow_config(tmp_path, http):
    ground_source(http)
    first = load_refcocog(max_samples=1, cache_dir=tmp_path)
    second = load_refcocog(max_samples=3, cache_dir=tmp_path)
    assert len(first) == 1 and len(second) == 3
    assert first.cache_files != second.cache_files
    assert http[1].count(constants.MDETR_URL) == 1 and len(http[1]) == 3


def test_exported_grounding_dataset_keeps_images_when_source_cache_is_removed(tmp_path, http):
    ground_source(http)
    dataset = load_refcocog(max_samples=1, cache_dir=tmp_path)
    expected = dataset[0]['image'].copy()
    destination = tmp_path / 'export'
    dataset.save_to_disk(destination)
    Path(dataset[0]['im_file']).unlink()
    restored = hf.load_from_disk(destination)
    assert restored.features['label'].names == ['cat']
    np.testing.assert_array_equal(restored[0]['image'], expected)
    metrics = Ground(lambda request: ModelResponse({'status': 'not_found', 'box': None})).val(dataset=restored, verbose=False)
    assert metrics.seen == 1 and metrics.dataset_metadata['dataset_name'] == 'refcocog'


def test_invalid_archive_checksum_does_not_publish_arrow_dataset(tmp_path, http):
    http[0][constants.COCO_URL] = b'wrong archive'
    with pytest.raises(ValueError, match='checksum mismatch'):
        load_coco128(cache_dir=tmp_path)
    assert not list(tmp_path.rglob('*.arrow'))


@pytest.mark.parametrize('loader, settings', [
    (load_caltech101, {'split': 'unknown'}),
    (load_caltech101, {'max_samples': 0}),
    (load_caltech101, {'max_samples': True}),
    (load_caltech256, {'split': 'unknown'}),
    (load_caltech256, {'max_samples': 0}),
    (load_caltech256, {'max_samples': True}),
    (load_coco128, {'split': 'test'}),
    (load_refcocog, {'split': '../val'}),
    (load_cifar10, {'max_samples': 0}),
    (load_cifar10, {'max_samples': True}),
    (load_cifar10, {'classes': ['unknown']}),
    (validation.load_ovad, {'groups': ['color']}),
    (validation.load_vqav2, {'split': 'test'}),
    (validation.load_coco_captions2017, {'split': 'test'}),
])
def test_invalid_requests_fail_before_download(tmp_path, http, loader, settings):
    with pytest.raises((ValueError, TypeError)):
        loader(cache_dir=tmp_path, **settings)
    assert not http[1]


@pytest.mark.parametrize('geometry', ['box', 'point'])
def test_ground_val_loads_default_hf_dataset_and_reports_evaluated_counts(tmp_path, http, geometry):
    ground_source(http)
    response = {'status': 'found', 'point': {'x': .5, 'y': .5}} if geometry == 'point' else {
        'status': 'found', 'box': {'x1': .25, 'y1': .25, 'x2': .75, 'y2': .75},
    }
    metrics = Ground(lambda request: ModelResponse(response), geometry=geometry).val(max_samples=2, cache_dir=tmp_path, verbose=False)
    assert metrics.seen == 2 and metrics.unique_images == 1
    assert metrics.dataset_metadata['dataset_name'] == 'refcocog'
    assert metrics.dataset_counts == {'evaluated_samples': 2, 'evaluated_expressions': 2, 'evaluated_images': 1}
    score = 'point_in_box_accuracy' if geometry == 'point' else 'mean_iou'
    assert metrics.results_dict[score] == 1


def test_classification_default_uses_caltech_and_complete_vocabulary(tmp_path, http, monkeypatch):
    caltech_source(http, monkeypatch)
    monkeypatch.setattr(validation, 'load_cifar10', lambda **kwargs: pytest.fail('Unexpected CIFAR loading'))
    task = Classify(lambda request: ModelResponse({'labels': ['accordion']}), ['musical instrument'])
    metrics = task.val(max_samples=3, cache_dir=tmp_path, verbose=False)
    assert metrics.top1 == pytest.approx(2 / 3) and metrics.names == constants.CALTECH101_NAMES
    assert metrics.dataset_metadata['dataset_name'] == 'caltech101'
    assert task.labels == {'musical instrument': ''}


def test_task_val_loads_dataset_before_constructing_validator(tmp_path, http, monkeypatch):
    caltech_source(http, monkeypatch)
    events = []
    load = validation.load_caltech101

    def record_loading(**kwargs):
        events.append('load')
        return load(**kwargs)

    class RecordingValidator(ClassificationValidator):
        def __init__(self, task, dataset, **kwargs):
            events.append('construct')
            assert isinstance(dataset, hf.Dataset) and dataset.features['label'].names
            super().__init__(task, dataset, **kwargs)

        def setup(self):
            events.append('setup')

    monkeypatch.setattr(validation, 'load_caltech101', record_loading)
    task = Classify(lambda request: ModelResponse({'labels': ['accordion']}))
    assert task.val(validator=RecordingValidator, max_samples=1, cache_dir=tmp_path, verbose=False).top1 == 1
    assert events == ['load', 'construct', 'setup']


@pytest.mark.parametrize('source', [None, 'caltech101', 'caltech256', 'cifar10'])
def test_runner_classification_selects_named_source(tmp_path, http, cifar, monkeypatch, capsys, source):
    from examples import run_validation

    if source == 'caltech256':
        caltech256_source(http, monkeypatch)
    else:
        caltech_source(http, monkeypatch)
    label = {'cifar10': 'dog', 'caltech256': 'object-207'}.get(source, 'accordion')
    monkeypatch.setattr(run_validation, 'create_backend', lambda args: lambda request: ModelResponse({'labels': [label]}))
    args = ['--task', 'classify', '--model', 'test', '--max-samples', '1', '--cache-dir', str(tmp_path)]
    if source is not None:
        args += ['--data', source]
    assert run_validation.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['metrics']['accuracy_top1'] == 1
    assert len(report['per_class']) == {'cifar10': 10, 'caltech256': 257}.get(source, 102)
    if source == 'caltech256':
        assert report['dataset_metadata']['dataset_name'] == 'caltech256'
    assert bool(cifar) == (source == 'cifar10')


def test_supplied_dataset_skips_default_loading_even_when_setup_fails(tmp_path, http):
    class UnavailableValidator(ClassificationValidator):
        def setup(self):
            raise RuntimeError('metric unavailable')

    task = Classify(lambda request: pytest.fail('Must not run inference'))
    with pytest.raises(RuntimeError, match='metric unavailable'):
        task.val(dataset=[], validator=UnavailableValidator, cache_dir=tmp_path)
    assert not http[1]


def test_direct_validators_require_loaded_inputs(tmp_path, http):
    with pytest.raises(TypeError, match='loaded dataset'):
        ClassificationValidator(Classify(lambda request: None), 'cifar10', cache_dir=tmp_path, verbose=False)
    assert not http[1]


def test_runner_grounding_default_builds_hf_dataset_and_saves_report(tmp_path, http, monkeypatch, capsys):
    from examples import run_validation

    ground_source(http)
    response = {'status': 'found', 'box': {'x1': .25, 'y1': .25, 'x2': .75, 'y2': .75}}
    monkeypatch.setattr(run_validation, 'create_backend', lambda args: lambda request: ModelResponse(response))
    output = tmp_path / 'report.json'
    assert run_validation.main(['--task', 'ground', '--model', 'test', '--max-samples', '2', '--cache-dir', str(tmp_path), '--output', str(output)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(output.read_text())
    assert report['metrics']['mean_iou'] == 1
    assert report['dataset_metadata']['dataset_name'] == 'refcocog'
    assert report['dataset_counts']['evaluated_expressions'] == 2
