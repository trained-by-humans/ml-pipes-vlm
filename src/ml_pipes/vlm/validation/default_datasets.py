"""Native Hugging Face builders and source definitions for validation datasets."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

try:
    import datasets as hf
except ImportError as exc:
    raise ImportError("Dataset builders require: pip install 'ml-pipes-vlm[validation]'") from exc
import numpy as np
from PIL import Image

from . import _dataset_utils as utils
from ._caption import validate_captions
from ._vqa import validate_targets

__all__ = [
    "Caltech101Builder", "Caltech256Builder", "COCO2017Builder", "COCO128Builder", "YOLOBuilder", "RefCOCOBuilder", "OVADBuilder",
    "VQAv2Builder", "COCOCaptionsBuilder",
]


@dataclass(frozen=True)
class DatasetInfo:
    task: str
    splits: tuple[str, ...]


DATASETS = {
    "caltech101": DatasetInfo("classify", ("train", "val", "test")),
    "caltech256": DatasetInfo("classify", ("train", "val", "test")),
    "cifar10": DatasetInfo("classify", ("train", "val", "test")),
    "coco2017": DatasetInfo("detect", ("val",)),
    "coco128": DatasetInfo("detect", ("train", "val")),
    "refcocog": DatasetInfo("ground", ("train", "val", "test")),
    "ovad": DatasetInfo("attributes", ("test", "val")),
    "vqav2": DatasetInfo("answer", ("train", "val")),
    "coco_captions2017": DatasetInfo("describe", ("train", "val")),
}

DEFAULT_DATASETS = {
    "classify": "caltech101", "detect": "coco2017", "ground": "refcocog",
    "attributes": "ovad", "answer": "vqav2", "describe": "coco_captions2017",
}


# Shared HF builder

@dataclass
class _SourceConfig(hf.BuilderConfig):
    source_split: str = "val"
    max_samples: int | None = None


class _RowsBuilder(hf.GeneratorBasedBuilder):
    """Share HF row writing; each source implements its own acquisition and joins."""

    BUILDER_CONFIG_CLASS = _SourceConfig
    VERSION = hf.Version("1.0.0")

    def __init__(self, *args, config_name=None, dataset_name=None, source_split="val", max_samples=None, **kwargs):
        utils._limit(max_samples)
        utils._split(source_split)
        config_name = self.DEFAULT_CONFIG_NAME if config_name is None else config_name
        super().__init__(
            *args, config_name=config_name, dataset_name=dataset_name or config_name,
            source_split=source_split, max_samples=max_samples, **kwargs,
        )

    def _info(self):
        return hf.DatasetInfo(description=self.__doc__ or "")

    def _split(self, rows, features):
        if not rows:
            raise ValueError("No samples available for the selected dataset options")
        self.info.features = hf.Features({
            "image": hf.Image(), "im_file": hf.Value("string"), **features,
        })
        return [hf.SplitGenerator(name=self.config.source_split, gen_kwargs={"rows": rows})]

    def _generate_examples(self, rows):
        for index, original in enumerate(rows):
            row = dict(original)
            size = row.pop("image_size", None)
            crop = row.pop("crop_box", None)
            if size is not None:
                with Image.open(row["image"]) as image:
                    if image.size != tuple(size):
                        raise ValueError("Image dimensions differ from dataset annotation")
                    if crop is not None:
                        row["image"] = image.convert("RGB").crop(crop)
            yield index, row


# Classification sources

class _CaltechBuilder(_RowsBuilder):
    """Shared image schema and deterministic partitioning for Caltech datasets."""

    def _split_images(self, directory, class_ids, names):
        rows = []
        for category in sorted(directory.iterdir()):
            if not category.is_dir():
                continue
            label = class_ids.get(category.name.lower())
            if label is None:
                raise ValueError(f"Unknown {self.DEFAULT_CONFIG_NAME} category: {category.name}")
            images = sorted(category.glob("*.jpg"), key=lambda path: self._rank(path, "split"))
            if len(images) <= 30:
                raise ValueError(f"{self.DEFAULT_CONFIG_NAME} category requires more than 30 images: {category.name}")
            images = images[:30] if self.config.source_split == "train" else images[30:]
            rows.extend({"image": str(path), "im_file": str(path), "label": label,
                         "sample_id": f"{category.name}/{path.name}"} for path in images)
        rows.sort(key=lambda row: self._rank(Path(row["image"]), "order"))
        if self.config.max_samples is not None:
            rows = rows[:self.config.max_samples]
        return self._split(rows, {"label": hf.ClassLabel(names=list(names)), "sample_id": hf.Value("string")})

    def _rank(self, path, purpose):
        source_id = f"{path.parent.name}/{path.name}"
        return hashlib.sha256(f"{self.DEFAULT_CONFIG_NAME}-v1:{purpose}:1234:{source_id}".encode()).digest()


CALTECH101_URL = "https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip"
CALTECH101_CHECKSUM = "md5:3138e1922a9193bfa496528edbbc45d0"

# Lowercase source folder names in alphabetical order, including background.
CALTECH101_NAMES = (
    "accordion", "airplanes", "anchor", "ant", "background_google", "barrel", "bass",
    "beaver", "binocular", "bonsai", "brain", "brontosaurus", "buddha", "butterfly",
    "camera", "cannon", "car_side", "ceiling_fan", "cellphone", "chair", "chandelier",
    "cougar_body", "cougar_face", "crab", "crayfish", "crocodile", "crocodile_head",
    "cup", "dalmatian", "dollar_bill", "dolphin", "dragonfly", "electric_guitar",
    "elephant", "emu", "euphonium", "ewer", "faces", "faces_easy", "ferry", "flamingo",
    "flamingo_head", "garfield", "gerenuk", "gramophone", "grand_piano", "hawksbill",
    "headphone", "hedgehog", "helicopter", "ibis", "inline_skate", "joshua_tree",
    "kangaroo", "ketch", "lamp", "laptop", "leopards", "llama", "lobster", "lotus",
    "mandolin", "mayfly", "menorah", "metronome", "minaret", "motorbikes", "nautilus",
    "octopus", "okapi", "pagoda", "panda", "pigeon", "pizza", "platypus", "pyramid",
    "revolver", "rhino", "rooster", "saxophone", "schooner", "scissors", "scorpion",
    "sea_horse", "snoopy", "soccer_ball", "stapler", "starfish", "stegosaurus",
    "stop_sign", "strawberry", "sunflower", "tick", "trilobite", "umbrella", "watch",
    "water_lilly", "wheelchair", "wild_cat", "windsor_chair", "wrench", "yin_yang",
)

CALTECH101_PROTOCOL = (
    "Caltech-101, CaltechDATA DOI 10.22002/D1.20086, version 1.0; CC BY 4.0. "
    "All 102 source categories, including background_google. Project partition v1: "
    "rank each class by SHA-256 of 'caltech101-v1:split:1234:' + source ID; "
    "first 30 images per class are train, remainder test; val aliases test. "
    "Order each split by SHA-256 of 'caltech101-v1:order:1234:' + source ID "
    "before max_samples. Source IDs are Class/image_NNNN.jpg with original case. "
    "This partition is not the TFDS/VTAB split. Images retain source resolution."
)


class Caltech101Builder(_CaltechBuilder):
    """Caltech-101 original images with a deterministic held-out partition."""

    DEFAULT_CONFIG_NAME = "caltech101"

    def _info(self):
        return hf.DatasetInfo(
            description=CALTECH101_PROTOCOL,
            homepage="https://doi.org/10.22002/D1.20086",
            license="CC-BY-4.0",
            citation=(
                "Fei-Fei Li, Marco Andreeto, Marc'Aurelio Ranzato, Pietro Perona. "
                "Caltech 101, version 1.0. CaltechDATA. https://doi.org/10.22002/D1.20086"
            ),
        )

    def _split_generators(self, manager):
        utils._split(self.config.source_split, DATASETS["caltech101"].splits)
        archive = manager.download(CALTECH101_URL)
        utils.check_checksum(archive, CALTECH101_CHECKSUM)
        directory = Path(manager.extract(archive)) / "caltech-101"
        directory = Path(manager.extract(str(directory / "101_ObjectCategories.tar.gz"))) / "101_ObjectCategories"
        class_ids = {name: index for index, name in enumerate(CALTECH101_NAMES)}
        return self._split_images(directory, class_ids, CALTECH101_NAMES)


CALTECH256_URL = "https://data.caltech.edu/records/nyy15-4j048/files/256_ObjectCategories.tar"
CALTECH256_CHECKSUM = "md5:67b4f42ca05d46448c6bb8ecd2220f6d"

CALTECH256_PROTOCOL = (
    "Caltech-256, CaltechDATA DOI 10.22002/D1.20087, version 1.0; CC BY 4.0. "
    "All 257 source categories, including clutter. Labels follow numeric source "
    "category order with folder-number prefixes removed; integer labels are source IDs minus one. "
    "Project partition v1: rank each class by SHA-256 of 'caltech256-v1:split:1234:' "
    "+ source ID; first 30 images per class are train, remainder test; val aliases test. "
    "Order each split by SHA-256 of 'caltech256-v1:order:1234:' + source ID before max_samples. "
    "Source IDs are NNN.category/NNN_NNNN.jpg. This is a project-specific partition. "
    "Images retain source resolution."
)


class Caltech256Builder(_CaltechBuilder):
    """Caltech-256 original images with a deterministic held-out partition."""

    DEFAULT_CONFIG_NAME = "caltech256"

    def _info(self):
        return hf.DatasetInfo(
            description=CALTECH256_PROTOCOL,
            homepage="https://doi.org/10.22002/D1.20087",
            license="CC-BY-4.0",
            citation=(
                "Gregory Griffin, Alex Holub, Pietro Perona. Caltech 256, version 1.0. "
                "CaltechDATA. https://doi.org/10.22002/D1.20087"
            ),
        )

    def _split_generators(self, manager):
        utils._split(self.config.source_split, DATASETS["caltech256"].splits)
        archive = manager.download(CALTECH256_URL)
        utils.check_checksum(archive, CALTECH256_CHECKSUM)
        directory = Path(manager.extract(archive)) / "256_ObjectCategories"
        categories = sorted(path.name for path in directory.iterdir() if path.is_dir())
        names = []
        for index, category in enumerate(categories, 1):
            prefix, _, name = category.partition(".")
            if prefix != f"{index:03d}" or not name:
                raise ValueError(f"Invalid Caltech-256 category: {category}")
            names.append(name)
        if len(names) != 257 or len(set(names)) != 257 or names[-1] != "clutter":
            raise ValueError("Caltech-256 requires 256 object categories and category 257.clutter")
        class_ids = {category.lower(): index for index, category in enumerate(categories)}
        return self._split_images(directory, class_ids, names)


CIFAR_NAMES = (
    "airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck",
)

CIFAR_REPO = "uoft-cs/cifar10"

CIFAR_REVISION = "0b2714987fa478483af9968de7c934580d0bb9a2"


# Detection: COCO val2017, COCO128 and local YOLO

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}

COCO_NAMES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)

COCO_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"

COCO_CHECKSUM = "sha256:61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e"

COCO2017_ANNOTATIONS_URL = (
    "zip://annotations/instances_val2017.json::"
    "https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"
)
COCO2017_CHECKSUM = "sha256:e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
COCO2017_IMAGE_URL = "https://s3.us-east-1.amazonaws.com/images.cocodataset.org/val2017/"
COCO2017_PROTOCOL = (
    "COCO val2017 instances; annotations CC BY 4.0, images retain individual source licenses. "
    "All 80 source categories. Exclude whole images containing crowd/ignore annotations; "
    "keep all ordinary instances and empty images. Project selection v1: order by SHA-256 "
    "of 'coco2017-v1:order:1234:' + source filename before max_samples. "
    "Original-resolution images, pixel xyxy boxes, source image/annotation/category IDs "
    "and image license metadata retained. Pooled precision/recall/F1, not official COCO AP."
)


class COCO2017Builder(_RowsBuilder):
    """COCO val2017 instances with whole-image crowd/ignore exclusion."""

    DEFAULT_CONFIG_NAME = "coco2017"

    def _info(self):
        return hf.DatasetInfo(
            description=COCO2017_PROTOCOL, homepage="https://cocodataset.org/",
            license="Annotations: CC-BY-4.0; images: individual source licenses (see license_id/license_url).",
            citation="Lin et al. Microsoft COCO: Common Objects in Context. ECCV 2014. doi:10.1007/978-3-319-10602-1_48",
        )

    def _split_generators(self, manager):
        utils._split(self.config.source_split, DATASETS["coco2017"].splits)
        # Native fsspec ZIP-over-HTTP reads just this member; bound read-ahead so
        # locating the ZIP directory does not fetch large neighboring members.
        storage_options = manager.download_config.storage_options
        try:
            manager.download_config.storage_options = {
                **storage_options, "zip": {},
                "https": {**storage_options.get("https", {}), "block_size": 65536},
                "http": {**storage_options.get("http", {}), "block_size": 65536},
            }
            annotation = manager.download(COCO2017_ANNOTATIONS_URL)
        finally:
            manager.download_config.storage_options = storage_options
        utils.check_checksum(annotation, COCO2017_CHECKSUM)
        rows = _coco2017_selection(json.loads(Path(annotation).read_text()))
        rows = utils._images(rows[:self.config.max_samples], manager=manager, prefix=COCO2017_IMAGE_URL)
        features = _detection_features(COCO_NAMES)
        features["objects"].update(annotation_id=hf.List(hf.Value("int64")),
                                   source_category_id=hf.List(hf.Value("int64")))
        features.update(image_id=hf.Value("int64"), sample_id=hf.Value("string"),
                        license_id=hf.Value("int64"), license_url=hf.Value("string"))
        return self._split(rows, features)


def _coco2017_selection(data):
    """Validate original instances and select eligible images before image I/O."""
    if (not isinstance(data, dict)
            or any(not isinstance(data.get(key), list) for key in ("images", "annotations", "categories", "licenses"))):
        raise ValueError("Expected COCO images, annotations, categories and licenses lists")
    categories = data["categories"]
    if any(not isinstance(c, dict) or type(c.get("id")) is not int for c in categories):
        raise ValueError("Invalid COCO category ID")
    categories = sorted(categories, key=lambda c: c["id"])
    if (tuple(c.get("name") for c in categories) != COCO_NAMES
            or len({c["id"] for c in categories}) != len(COCO_NAMES)):
        raise ValueError("COCO val2017 requires the complete 80-category vocabulary")
    category_ids = {c["id"]: i for i, c in enumerate(categories)}
    licenses = {}
    for license in data["licenses"]:
        if (not isinstance(license, dict) or type(license.get("id")) is not int
                or license["id"] in licenses or not isinstance(license.get("url"), str) or not license["url"]):
            raise ValueError("Invalid or duplicate COCO license")
        licenses[license["id"]] = license["url"]
    images = {}
    for image in data["images"]:
        if (not isinstance(image, dict) or type(image.get("id")) is not int or image["id"] < 0
                or image["id"] in images or image.get("file_name") != f"{image['id']:012d}.jpg"
                or any(type(image.get(key)) is not int or image[key] <= 0 for key in ("width", "height"))
                or type(image.get("license")) is not int or image["license"] not in licenses):
            raise ValueError("Invalid or duplicate COCO image metadata")
        images[image["id"]] = {
            "image_id": image["id"], "sample_id": image["file_name"], "file_name": image["file_name"],
            "image_size": (image["width"], image["height"]),
            "license_id": image["license"], "license_url": licenses[image["license"]],
            "objects": {"bbox": [], "category": [], "annotation_id": [], "source_category_id": []},
        }
    seen, excluded = set(), set()
    for annotation in data["annotations"]:
        if (not isinstance(annotation, dict) or type(annotation.get("id")) is not int
                or annotation["id"] in seen or type(annotation.get("image_id")) is not int
                or annotation["image_id"] not in images or type(annotation.get("category_id")) is not int
                or annotation["category_id"] not in category_ids
                or any(type(annotation.get(key, 0)) not in (int, bool) or annotation.get(key, 0) not in (0, 1)
                       for key in ("iscrowd", "ignore"))):
            raise ValueError("Invalid COCO annotation ID, reference or crowd/ignore flag")
        seen.add(annotation["id"])
        row = images[annotation["image_id"]]
        box = annotation.get("bbox")
        if (not isinstance(box, list) or len(box) != 4
                or any(type(v) not in (int, float) for v in box) or not np.isfinite(box).all()):
            raise ValueError("Invalid COCO bounding box")
        x, y, w, h = box
        if (w <= 0 or h <= 0 or x < 0 or y < 0
                or x + w > row["image_size"][0] + 1e-6 or y + h > row["image_size"][1] + 1e-6):
            raise ValueError("COCO bounding box must have positive size and lie within its image")
        if annotation.get("iscrowd", 0) or annotation.get("ignore", 0):
            excluded.add(annotation["image_id"])
        objects = row["objects"]
        objects["bbox"].append([x, y, x + w, y + h])
        objects["category"].append(category_ids[annotation["category_id"]])
        objects["annotation_id"].append(annotation["id"])
        objects["source_category_id"].append(annotation["category_id"])
    rows = [row for image_id, row in images.items() if image_id not in excluded]
    rows.sort(key=lambda row: hashlib.sha256(f"coco2017-v1:order:1234:{row['sample_id']}".encode()).digest())
    return rows


class COCO128Builder(_RowsBuilder):
    """COCO128: train and val share the same 128 COCO training images."""

    DEFAULT_CONFIG_NAME = "coco128"

    def _split_generators(self, manager):
        utils._split(self.config.source_split, DATASETS["coco128"].splits)
        archive = manager.download(COCO_URL)
        utils.check_checksum(archive, COCO_CHECKSUM)
        directory = Path(manager.extract(archive)) / "coco128" / "images" / "train2017"
        names = dict(enumerate(COCO_NAMES))
        rows = _detection_rows(_image_files(directory), names, self.config.max_samples)
        return self._split(rows, _detection_features(names.values()))


class YOLOBuilder(_RowsBuilder):
    """Local YOLO YAML/TXT annotations with original-image pixel xyxy boxes."""

    DEFAULT_CONFIG_NAME = "yolo"

    def _split_generators(self, manager):
        import yaml

        if not self.config.data_files or "annotations" not in self.config.data_files:
            raise ValueError("YOLOBuilder requires data_files={'annotations': path_to_yaml}")
        path = Path(self.config.data_files["annotations"][0])
        config = yaml.safe_load(path.read_text())
        if not isinstance(config, dict):
            raise ValueError(f"Expected a dataset YAML mapping: {path}")
        names = _names(config.get("names"))
        root_value = config.get("path", ".")
        if not isinstance(root_value, str) or not root_value:
            raise ValueError("Dataset path must be a nonempty string")
        root = utils._resolve(root_value, path.parent)
        entries = config.get(self.config.source_split)
        if isinstance(entries, str):
            entries = [entries]
        if (not isinstance(entries, list) or not entries
                or any(not isinstance(entry, str) or not entry for entry in entries)):
            raise ValueError(f"Dataset YAML must define a nonempty {self.config.source_split!r} split")
        images = sorted({image for entry in entries for image in _detection_images(entry, root)})
        rows = _detection_rows(images, names, self.config.max_samples)
        return self._split(rows, _detection_features(names.values()))


def _names(value: object) -> dict[int, str]:
    if isinstance(value, list):
        names = dict(enumerate(value))
    elif isinstance(value, Mapping):
        names = dict(value)
    else:
        raise ValueError("Detection YAML must define names as a list or integer-keyed mapping")
    if (
        not names
        or any(type(key) is not int for key in names)
        or set(names) != set(range(len(names)))
        or any(not isinstance(name, str) or not name.strip() for name in names.values())
        or len(set(names.values())) != len(names)
    ):
        raise ValueError("Dataset names must be unique nonempty strings with consecutive class IDs from zero")
    return dict(sorted(names.items()))


def _detection_images(entry: str, root: Path) -> list[Path]:
    path = utils._resolve(entry, root)
    if path.is_dir():
        return _image_files(path)
    if not path.is_file():
        raise FileNotFoundError(f"Detection images or image list not found: {path}")
    if path.suffix.lower() == ".txt":
        images = [
            utils._resolve(line.strip(), path.parent)
            for line in path.read_text().splitlines() if line.strip()
        ]
    elif path.suffix.lower() in IMAGE_SUFFIXES:
        images = [path]
    else:
        raise ValueError(f"Expected an image directory, image, or TXT image list: {path}")
    for image in images:
        if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Invalid image entry in {path}: {image}")
    return images


def _image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory not found: {directory}")
    return sorted(
        path.resolve() for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _detection_rows(images, names, max_samples):
    rows = []
    for path in images[:max_samples]:
        categories, boxes = _read_labels(_label_path(path), names)
        with Image.open(path) as image:
            width, height = image.size
        rows.append({
            "image": str(path), "im_file": str(path),
            "objects": {"bbox": (boxes * [width, height, width, height]).tolist(),
                        "category": categories.tolist()},
        })
    return rows


def _read_labels(path: Path, names: dict[int, str]) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        return np.empty(0, dtype=np.int64), np.empty((0, 4))
    rows = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            values = np.asarray([float(part) for part in line.split()], dtype=np.float64)
            if values.shape != (5,) or not np.isfinite(values).all():
                raise ValueError("expected five finite values: class x_center y_center width height")
            class_id, x, y, w, h = values
            if class_id != int(class_id) or int(class_id) not in names:
                raise ValueError("unknown or noninteger class ID")
            box = np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
            # YOLO TXT's rounded centers and sizes can put an edge a fraction
            # of a pixel outside the image. Preserve the annotation values.
            if w <= 0 or h <= 0 or (box < -1e-6).any() or (box > 1 + 1e-6).any():
                raise ValueError("expected positive normalized boxes within the image")
        except ValueError as exc:
            raise ValueError(f"Invalid detection annotation {path}:{line_number}: {exc}") from exc
        rows.append((int(class_id), box))
    return (
        np.array([row[0] for row in rows], dtype=np.int64),
        np.array([row[1] for row in rows], dtype=np.float64).reshape(-1, 4),
    )


def _label_path(image: Path) -> Path:
    parts = list(image.parts)
    # Match the final 'images' directory, as in YOLO's image-to-label convention.
    indices = [i for i, part in enumerate(parts[:-1]) if part == "images"]
    if indices:
        parts[indices[-1]] = "labels"
    return Path(*parts).with_suffix(".txt")


def _detection_features(names):
    return {"objects": {
        "bbox": hf.List(hf.List(hf.Value("float64"), length=4)),
        "category": hf.List(hf.ClassLabel(names=list(names))),
    }}


# Grounding: RefCOCO

MDETR_URL = "https://zenodo.org/records/4729015/files/mdetr_annotations.tar.gz?download=1"

COCO_IMAGE_URL = "https://s3.amazonaws.com/images.cocodataset.org/train2014/"


class RefCOCOBuilder(_RowsBuilder):
    """MDETR RefCOCO annotations; RefCOCOg uses UMD splits, RefCOCO/+ use UNC."""

    DEFAULT_CONFIG_NAME = "refcocog"

    def _split_generators(self, manager):
        if self.config.name not in ("refcocog", "refcoco", "refcoco+"):
            raise ValueError("config_name must be refcocog, refcoco, or refcoco+")
        if not self.config.data_files:
            if self.config.name != "refcocog":
                raise ValueError("Only RefCOCOg supports automatic downloads; supply local data_files for other variants")
            utils._split(self.config.source_split, DATASETS["refcocog"].splits)
        filename = f"finetune_{self.config.name}_{self.config.source_split}.json"
        if self.config.data_files:
            data = json.loads(Path(self.config.data_files["annotations"][0]).read_text())
        else:
            data = utils._json_member(manager, manager.download(MDETR_URL), filename)
        rows, names = _refcoco_selection(data)
        rows = utils._images(rows[:self.config.max_samples], directory=self.config.data_dir,
                             manager=manager, prefix=COCO_IMAGE_URL)
        return self._split(rows, {
            "text": hf.Value("string"), "bbox": hf.List(hf.Value("float64"), length=4),
            "label": hf.ClassLabel(names=names), "sample_id": hf.Value("int64"),
        })


def _refcoco_selection(data):
    """Validate MDETR joins and emit one canonical row per expression."""
    if not isinstance(data, dict):
        raise ValueError("Expected a grounding annotation mapping")
    queries = _indexed_records(data, "images")
    categories = _indexed_records(data, "categories")
    targets = _indexed_records(data, "annotations")
    names = [item.get("name") for item in categories.values()]
    if (not names or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Grounding category names must be nonempty and unique")
    category_ids = {key: index for index, key in enumerate(categories)}
    query_targets = {}
    for annotation in targets.values():
        query_id = annotation.get("image_id")
        if type(query_id) is not int or query_id not in queries:
            raise ValueError(f"Orphan grounding annotation: {annotation['id']}")
        if query_id in query_targets:
            raise ValueError(f"Multiple target annotations for grounding query {query_id}")
        query_targets[query_id] = annotation
    rows = []
    for query_id, query in queries.items():
        annotation = query_targets.get(query_id)
        if annotation is None:
            raise ValueError(f"Missing target annotation for grounding query {query_id}")
        text = query.get("caption")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Invalid expression for grounding query {query_id}")
        size = (query.get("width"), query.get("height"))
        if any(type(value) is not int or value <= 0 for value in size):
            raise ValueError(f"Invalid image dimensions for grounding query {query_id}")
        filename = query.get("file_name")
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError(f"Invalid image filename for grounding query {query_id}")
        category_id = annotation.get("category_id")
        if type(category_id) is not int or category_id not in category_ids:
            raise ValueError(f"Unknown category for grounding query {query_id}")
        bbox = annotation.get("bbox")
        if (not isinstance(bbox, list) or len(bbox) != 4
                or any(type(value) not in (int, float) for value in bbox)):
            raise ValueError(f"Invalid box for grounding query {query_id}: expected numeric xywh")
        x, y, width, height = bbox
        box = [x, y, x + width, y + height]
        if (not np.isfinite(box).all() or width <= 0 or height <= 0
                or box[2] <= box[0] or box[3] <= box[1]):
            raise ValueError(f"Invalid box for grounding query {query_id}: expected finite positive dimensions")
        rows.append({
            "file_name": filename, "image_size": size, "text": text,
            "bbox": box, "label": category_ids[category_id], "sample_id": query_id,
        })
    if not rows:
        raise ValueError("No grounding expressions found")
    return rows, names


def _indexed_records(data: dict, key: str) -> dict[int, dict]:
    records = data.get(key)
    if not isinstance(records, list):
        raise ValueError(f"Grounding annotations must define a {key} list")
    indexed = {}
    for record in records:
        if not isinstance(record, dict) or type(record.get("id")) is not int:
            raise ValueError(f"Grounding {key} records require integer IDs")
        if record["id"] in indexed:
            raise ValueError(f"Duplicate grounding {key} ID: {record['id']}")
        indexed[record["id"]] = record
    return indexed


# Attributes: OVAD

OVAD_GROUPS = (
    "cleanliness", "clothes pattern", "color quantity", "cooked", "face expression",
    "gender", "group", "hair color", "hair length", "hair tone", "hair type", "length",
    "material", "maturity", "optical property", "order", "pattern", "position", "size",
    "state", "texture", "tone",
)

OVAD_EXCLUDED = {"color", "clothes color"}

OVAD_PROTOCOL = "OVAD categorical object attributes (22 groups; excludes color and clothes color); not official mAP"

OVAD_URL = "https://lmb.informatik.uni-freiburg.de/resources/datasets/ovad.zip"

OVAD_CHECKSUM = "sha256:1716fc5216dd040c3803ca7d91444140d02bc6a98f40a60b85f16c97174dc1ec"

OVAD_IMAGE_URL = "https://s3.amazonaws.com/images.cocodataset.org/val2017/"


@dataclass
class _OVADConfig(_SourceConfig):
    groups: tuple[str, ...] | None = None


class OVADBuilder(_RowsBuilder):
    """Categorical OVAD targets and cached subject crops."""

    DEFAULT_CONFIG_NAME = "ovad"

    BUILDER_CONFIG_CLASS = _OVADConfig

    def __init__(self, *args, groups=None, **kwargs):
        groups = _ovad_groups(groups)
        super().__init__(*args, groups=None if groups == OVAD_GROUPS else groups, **kwargs)

    def _info(self):
        return hf.DatasetInfo(description=OVAD_PROTOCOL)

    def _split_generators(self, manager):
        utils._split(self.config.source_split, DATASETS["ovad"].splits)
        if self.config.data_files:
            data = json.loads(Path(self.config.data_files["annotations"][0]).read_text())
        else:
            archive = manager.download(OVAD_URL)
            utils.check_checksum(archive, OVAD_CHECKSUM)
            data = utils._json_member(manager, archive, "ovad2000.json")
        attributes, rows = _ovad_selection(data, self.config.groups, self.config.max_samples)
        if not rows:
            raise ValueError("No eligible OVAD objects for the selected groups")
        rows = utils._images(rows, directory=self.config.data_dir, manager=manager, prefix=OVAD_IMAGE_URL)
        return self._split(rows, {
            "attributes": {group: hf.ClassLabel(names=list(choices)) for group, choices in attributes.items()},
            "sample_id": hf.Value("int64"), "image_id": hf.Value("int64"),
        })


def _ovad_selection(data: dict, groups=None, max_samples=None):
    """Validate source annotations and select objects before image I/O."""
    if not isinstance(data, dict):
        raise ValueError("Expected an OVAD annotation mapping")
    groups = _ovad_groups(groups)
    values = _ovad_index(data, "attributes")
    if set(values) != set(range(len(values))):
        raise ValueError("OVAD attribute IDs must be consecutive from zero for att_vec")
    schema, indices = {}, {}
    for value_id, value in sorted(values.items()):
        group, name = value.get("type"), value.get("name")
        if not isinstance(group, str) or group not in {*OVAD_GROUPS, *OVAD_EXCLUDED}:
            raise ValueError(f"Unsupported OVAD attribute type: {group!r}")
        if not isinstance(name, str) or not name.startswith(group + ":"):
            raise ValueError(f"Invalid OVAD attribute name: {name!r}")
        description = name.split(":", 1)[1]
        synonyms = description.split("/")
        if any(not synonym.strip() or synonym != synonym.strip() for synonym in synonyms):
            raise ValueError(f"Invalid OVAD attribute synonyms: {name!r}")
        if group in OVAD_EXCLUDED:
            continue
        label = synonyms[0]
        choices = schema.setdefault(group, {})
        if label in choices:
            raise ValueError(f"Duplicate OVAD canonical label in {group}: {label}")
        choices[label] = description
        indices.setdefault(group, []).append((value_id, label))
    if not schema:
        raise ValueError("No supported OVAD attribute groups")
    if groups is not None and set(groups) - schema.keys():
        raise ValueError(f"Missing OVAD groups: {sorted(set(groups) - schema.keys())}")
    selected_schema = {group: choices for group, choices in schema.items() if groups is None or group in groups}
    images = _ovad_index(data, "images")
    categories = _ovad_index(data, "categories")
    annotations = _ovad_index(data, "annotations")
    for image in images.values():
        if any(type(image.get(key)) is not int or image[key] <= 0 for key in ("width", "height")):
            raise ValueError(f"Invalid OVAD image dimensions: {image['id']}")
        filename = image.get("file_name")
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError(f"Invalid OVAD image filename: {image['id']}")
    selected = []
    for annotation in annotations.values():
        sample_id = annotation["id"]
        image_id, category_id = annotation.get("image_id"), annotation.get("category_id")
        if type(image_id) is not int or image_id not in images:
            raise ValueError(f"Orphan OVAD image join for annotation {sample_id}")
        if type(category_id) is not int or category_id not in categories:
            raise ValueError(f"Unknown OVAD category for annotation {sample_id}")
        vector = annotation.get("att_vec")
        if not isinstance(vector, list) or len(vector) != len(values) or any(
            type(value) is not int or value not in (-1, 0, 1) for value in vector
        ):
            raise ValueError(f"Invalid OVAD att_vec for annotation {sample_id}")
        targets = {}
        for group, entries in indices.items():
            positives = [choice_id for choice_id, (index, _) in enumerate(entries) if vector[index] == 1]
            if len(positives) > 1:
                raise ValueError(f"Multiple positive OVAD values for {group} in annotation {sample_id}")
            if positives and group in selected_schema:
                targets[group] = positives[0]
        area, bbox = annotation.get("area"), annotation.get("bbox")
        if type(area) not in (int, float) or not np.isfinite(area) or area < 0:
            raise ValueError(f"Invalid OVAD area for annotation {sample_id}")
        if not isinstance(bbox, list) or len(bbox) != 4 or any(type(v) not in (int, float) for v in bbox):
            raise ValueError(f"Invalid OVAD box for annotation {sample_id}: expected numeric xywh")
        x, y, width, height = bbox
        edges = np.array([x, y, x + width, y + height], dtype=np.float64)
        if not np.isfinite(edges).all() or width <= 0 or height <= 0:
            raise ValueError(f"Invalid OVAD box for annotation {sample_id}: expected finite positive dimensions")
        image = images[image_id]
        size = (image["width"], image["height"])
        clipped = np.clip(edges, 0, [*size, *size])
        crop_box = (*np.floor(clipped[:2]).astype(int), *np.ceil(clipped[2:]).astype(int))
        if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
            raise ValueError(f"Empty clipped OVAD box for annotation {sample_id}")
        if area >= 50 and targets and (max_samples is None or len(selected) < max_samples):
            selected.append({
                "sample_id": sample_id, "image_id": image_id,
                "file_name": image["file_name"], "image_size": size,
                "crop_box": [int(v) for v in crop_box],
                "attributes": {group: targets.get(group) for group in selected_schema},
            })
    return selected_schema, selected


def _ovad_groups(groups) -> tuple[str, ...] | None:
    if groups is None:
        return None
    if isinstance(groups, (str, bytes)):
        raise ValueError("OVAD groups must be a nonempty collection of supported group names")
    groups = tuple(groups)
    if not groups or any(not isinstance(group, str) or group not in OVAD_GROUPS for group in groups):
        raise ValueError(f"Unsupported OVAD groups; expected a subset of {OVAD_GROUPS}")
    return tuple(sorted(set(groups)))


def _ovad_index(data: dict, key: str) -> dict[int, dict]:
    records = data.get(key)
    if not isinstance(records, list) or not records:
        raise ValueError(f"OVAD annotations require a nonempty {key} list")
    indexed = {}
    for item in records:
        if not isinstance(item, dict) or type(item.get("id")) is not int or item["id"] < 0:
            raise ValueError(f"OVAD {key} require nonnegative integer IDs")
        if item["id"] in indexed:
            raise ValueError(f"Duplicate OVAD {key} ID: {item['id']}")
        indexed[item["id"]] = item
    return indexed


# Visual question answering: VQA v2

VQA_URL = "https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/v2_{kind}_{split}_mscoco.zip"

VQA_IMAGE_URL = "https://s3.amazonaws.com/images.cocodataset.org/{split}2014/"


class VQAv2Builder(_RowsBuilder):
    """VQA v2 labeled questions, preserving all ten annotator answer votes."""

    DEFAULT_CONFIG_NAME = "vqav2"

    def _split_generators(self, manager):
        utils._split(self.config.source_split, DATASETS["vqav2"].splits)
        originals = {}
        for kind, key in (("Questions", "questions"), ("Annotations", "annotations")):
            filename = (f"v2_OpenEnded_mscoco_{self.config.source_split}2014_questions.json" if key == "questions"
                        else f"v2_mscoco_{self.config.source_split}2014_annotations.json")
            if self.config.data_files:
                originals[key] = json.loads(Path(self.config.data_files[key][0]).read_text())
            else:
                url = VQA_URL.format(kind=kind, split=self.config.source_split.title())
                originals[key] = utils._json_member(manager, manager.download(url), filename)
        rows = _vqav2_selection(originals["questions"], originals["annotations"], self.config.max_samples)
        for row in rows:
            row["file_name"] = f"COCO_{self.config.source_split}2014_{row['image_id']:012d}.jpg"
        rows = utils._images(rows, directory=self.config.data_dir, manager=manager,
                             prefix=VQA_IMAGE_URL.format(split=self.config.source_split))
        return self._split(rows, {
            "question": hf.Value("string"), "answers": hf.List(hf.Value("string")),
            "answer_type": hf.Value("string"), "question_type": hf.Value("string"),
            "sample_id": hf.Value("int64"), "image_id": hf.Value("int64"),
        })


def _vqav2_selection(questions, annotations, max_samples=None):
    """Validate ID joins and targets before selecting in source question order."""
    indexed = []
    for data, key in ((questions, "questions"), (annotations, "annotations")):
        records = data.get(key) if isinstance(data, dict) else None
        if not isinstance(records, list) or not records:
            raise ValueError(f"VQA v2 requires a nonempty {key} list")
        index = {}
        for record in records:
            if not isinstance(record, dict):
                raise ValueError(f"Invalid VQA v2 {key} record")
            question_id, image_id = record.get("question_id"), record.get("image_id")
            if any(type(value) is not int or value < 0 for value in (question_id, image_id)):
                raise ValueError(f"VQA v2 {key} require nonnegative integer question/image IDs")
            if question_id in index:
                raise ValueError(f"Duplicate VQA v2 {key} question ID: {question_id}")
            index[question_id] = record
        indexed.append(index)
    queries, targets = indexed
    if queries.keys() != targets.keys():
        raise ValueError("VQA v2 questions and annotations must have matching question IDs")
    selected = []
    for question_id, query in queries.items():
        target = targets[question_id]
        if target["image_id"] != query["image_id"]:
            raise ValueError(f"VQA v2 image IDs disagree for question {question_id}")
        question = query.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Invalid VQA v2 question: {question_id}")
        votes = target.get("answers")
        if not isinstance(votes, list) or any(not isinstance(vote, dict) for vote in votes):
            raise ValueError("VQA v2 answers must be a list of answer annotations")
        answers = [vote.get("answer") for vote in votes]
        answer_type, question_type = target.get("answer_type"), target.get("question_type")
        validate_targets(answers, answer_type, question_type)
        if max_samples is None or len(selected) < max_samples:
            selected.append({
                "sample_id": question_id, "image_id": query["image_id"],
                "question": question, "answers": answers,
                "answer_type": answer_type, "question_type": question_type,
            })
    return selected


# Captioning: COCO Captions 2017

CAPTIONS_URL = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"

CAPTIONS_IMAGE_URL = "https://s3.amazonaws.com/images.cocodataset.org/{split}2017/"


class COCOCaptionsBuilder(_RowsBuilder):
    """COCO Captions 2017, one row per image with every reference caption."""

    DEFAULT_CONFIG_NAME = "coco_captions2017"

    def _split_generators(self, manager):
        utils._split(self.config.source_split, DATASETS["coco_captions2017"].splits)
        if self.config.data_files:
            data = json.loads(Path(self.config.data_files["annotations"][0]).read_text())
        else:
            data = utils._json_member(manager, manager.download(CAPTIONS_URL),
                                      f"captions_{self.config.source_split}2017.json")
        rows = _coco_captions_selection(data, self.config.max_samples)
        rows = utils._images(rows, directory=self.config.data_dir, manager=manager,
                             prefix=CAPTIONS_IMAGE_URL.format(split=self.config.source_split))
        return self._split(rows, {
            "captions": hf.List(hf.Value("string")),
            "sample_id": hf.Value("int64"), "image_id": hf.Value("int64"),
        })


def _coco_captions_selection(data, max_samples=None):
    """Join all captions to image IDs before selecting source-order images."""
    if not isinstance(data, dict):
        raise ValueError("Expected a COCO captions annotation mapping")
    indexed = {}
    for key in ("images", "annotations"):
        records = data.get(key)
        if not isinstance(records, list) or not records:
            raise ValueError(f"COCO captions require a nonempty {key} list")
        index = {}
        for item in records:
            if not isinstance(item, dict) or type(item.get("id")) is not int or item["id"] < 0:
                raise ValueError(f"COCO captions {key} require nonnegative integer IDs")
            if item["id"] in index:
                raise ValueError(f"Duplicate COCO captions {key} ID: {item['id']}")
            index[item["id"]] = item
        indexed[key] = index
    images = indexed["images"]
    captions = {image_id: [] for image_id in images}
    filenames = set()
    for image in images.values():
        size = (image.get("width"), image.get("height"))
        if any(type(value) is not int or value <= 0 for value in size):
            raise ValueError(f"Invalid COCO caption image dimensions: {image['id']}")
        filename = image.get("file_name")
        if (not isinstance(filename, str) or not filename.strip() or "\\" in filename
                or Path(filename).is_absolute() or ".." in Path(filename).parts
                or filename in {".", ".."}):
            raise ValueError(f"Invalid COCO caption image filename: {filename!r}")
        if filename in filenames:
            raise ValueError(f"Duplicate COCO caption image filename: {filename}")
        filenames.add(filename)
    for annotation in indexed["annotations"].values():
        image_id = annotation.get("image_id")
        if type(image_id) is not int or image_id not in images:
            raise ValueError(f"Unknown COCO caption image ID: {image_id!r}")
        caption = annotation.get("caption")
        validate_captions([caption])
        captions[image_id].append(caption)
    for refs in captions.values():
        validate_captions(refs)
    selected = [
        {"sample_id": image_id, "image_id": image_id, "file_name": image["file_name"],
         "image_size": (image["width"], image["height"]), "captions": captions[image_id]}
        for image_id, image in list(images.items())[:max_samples]
    ]
    return selected
