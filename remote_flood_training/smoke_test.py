from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import tempfile
import types
import os
from pathlib import Path

import numpy as np
import yaml
from PIL import Image


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "prepared" / "_smoke_test"


def save_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (96, 64), color).save(path)


def make_yolo(root: Path, names: list[str], label: str, color: tuple[int, int, int]) -> None:
    save_image(root / "train" / "images" / "sample.jpg", color)
    label_path = root / "train" / "labels" / "sample.txt"
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text(label, encoding="utf-8")
    (root / "data.yaml").write_text(
        yaml.safe_dump({"names": names}, sort_keys=False), encoding="utf-8"
    )


def make_semantic(root: Path) -> None:
    split = root / "train"
    save_image(split / "camera.jpg", (30, 90, 150))
    mask = np.zeros((64, 96), dtype=np.uint8)
    mask[30:60, 8:90] = 1
    Image.fromarray(mask).save(split / "camera.png")
    (split / "_classes.csv").write_text(
        "Pixel Value,Class\n0,background\n1,water\n", encoding="utf-8"
    )


def make_binary_exif(root: Path) -> None:
    images = root / "JPEGImages"
    masks = root / "SegmentationClass"
    images.mkdir(parents=True, exist_ok=True)
    masks.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (96, 64), (100, 20, 70))
    exif = Image.Exif()
    exif[274] = 6
    image.save(images / "rotated.jpg", exif=exif)
    mask = np.zeros((96, 64), dtype=np.uint8)
    mask[45:90, 5:58] = 1
    Image.fromarray(mask).save(masks / "rotated.png")


def run(*args: str) -> None:
    command = [sys.executable, *args]
    print("RUN", " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def test_downloader(temp_root: Path) -> None:
    class FakeVersion:
        def download(self, model_format: str, location: str) -> None:
            target = Path(location)
            if target.exists():
                raise AssertionError("downloader must pass a non-existing location to the SDK")
            (target / "train" / "labels").mkdir(parents=True)
            (target / "train" / "labels" / "sample.txt").write_text(
                "0 0.1 0.1 0.9 0.1 0.9 0.9\n", encoding="utf-8"
            )
            save_image(target / "train" / "images" / "sample.jpg", (1, 2, 3))
            (target / "data.yaml").write_text("names: [water]\n", encoding="utf-8")

    class FakeProject:
        def version(self, _: int) -> FakeVersion:
            return FakeVersion()

    class FakeWorkspace:
        def project(self, _: str) -> FakeProject:
            return FakeProject()

    class FakeRoboflow:
        def __init__(self, api_key: str) -> None:
            if api_key != "smoke-test-key":
                raise AssertionError("unexpected API key")

        def workspace(self, _: str) -> FakeWorkspace:
            return FakeWorkspace()

    fake_module = types.ModuleType("roboflow")
    fake_module.Roboflow = FakeRoboflow  # type: ignore[attr-defined]
    previous_module = sys.modules.get("roboflow")
    previous_key = os.environ.get("ROBOFLOW_API_KEY")
    previous_argv = sys.argv[:]
    sys.modules["roboflow"] = fake_module
    os.environ["ROBOFLOW_API_KEY"] = "smoke-test-key"
    try:
        config = temp_root / "download_test" / "downloads.yaml"
        config.parent.mkdir(parents=True)
        config.write_text(
            yaml.safe_dump(
                {
                    "datasets": [
                        {
                            "name": "mock",
                            "ref": "workspace/project/1",
                            "upstream_version": False,
                            "format": "yolov8",
                            "output": "raw/mock",
                        }
                    ]
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        from download_roboflow import main as download_main

        sys.argv = ["download_roboflow.py", "--config", str(config)]
        if download_main() != 0:
            raise AssertionError("mock download failed")
        marker = config.parent / "raw" / "mock" / ".roboflow_download_complete.json"
        if not marker.is_file():
            raise AssertionError("download completion marker was not written")
        if (config.parent / "raw" / "mock.partial").exists():
            raise AssertionError("partial directory remained after successful download")
    finally:
        sys.argv = previous_argv
        if previous_key is None:
            os.environ.pop("ROBOFLOW_API_KEY", None)
        else:
            os.environ["ROBOFLOW_API_KEY"] = previous_key
        if previous_module is None:
            sys.modules.pop("roboflow", None)
        else:
            sys.modules["roboflow"] = previous_module


def test_split_rules() -> None:
    from prepare_dataset import configured_force_split

    rules = {
        "split_rules": {
            "train": [r"E06_(034|035)_f\d+"],
            "val": [r"E06_036_f\d+"],
            "test": [r"E06_042_f\d+"],
        }
    }
    expected = {
        "train/TS_flood_1_etc_E06_034_f0001.jpg": "train",
        "valid/TS_flood_2_alley_E06_036_f0002.jpg": "val",
        "test/TS_flood_2_alley_E06_042_f0003.jpg": "test",
    }
    for source_file, split in expected.items():
        actual = configured_force_split(rules, source_file)
        if actual != split:
            raise AssertionError(f"split rule routed {source_file} to {actual!r}, expected {split!r}")

    try:
        configured_force_split(rules, "train/TS_flood_2_alley_E06_999_f0001.jpg")
    except ValueError as exc:
        if "exactly one split rule" not in str(exc):
            raise AssertionError(f"unexpected unmatched-rule error: {exc}") from exc
    else:
        raise AssertionError("an unmatched source file must fail split-rule validation")

    ambiguous = {
        "split_rules": {
            "train": [r"E06_034_f\d+"],
            "val": [r"034_f0001"],
        }
    }
    try:
        configured_force_split(ambiguous, "train/TS_flood_1_etc_E06_034_f0001.jpg")
    except ValueError as exc:
        if "exactly one split rule" not in str(exc):
            raise AssertionError(f"unexpected ambiguous-rule error: {exc}") from exc
    else:
        raise AssertionError("a source file matching multiple split rules must fail validation")


def test_binary_rgb_masks(temp_root: Path) -> None:
    from prepare_dataset import read_binary_mask

    config = {
        "background_color_rgb": [3, 7, 11],
        "foreground_colors_rgb": [[128, 0, 0]],
    }
    rgb = np.full((5, 7, 3), config["background_color_rgb"], dtype=np.uint8)
    rgb[1:4, 2:6] = config["foreground_colors_rgb"][0]
    expected = np.zeros((5, 7), dtype=bool)
    expected[1:4, 2:6] = True

    mask_path = temp_root / "rgb_masks" / "accepted.png"
    mask_path.parent.mkdir(parents=True)
    Image.fromarray(rgb, mode="RGB").save(mask_path)
    actual = read_binary_mask(mask_path, config)
    if actual.dtype != np.bool_ or not np.array_equal(actual, expected):
        raise AssertionError("configured RGB background/foreground colors were not decoded correctly")

    rgb[0, 0] = [1, 2, 3]
    unexpected_path = mask_path.with_name("unexpected.png")
    Image.fromarray(rgb, mode="RGB").save(unexpected_path)
    try:
        read_binary_mask(unexpected_path, config)
    except ValueError as exc:
        if "unconfigured RGB colors" not in str(exc):
            raise AssertionError(f"unexpected RGB palette error: {exc}") from exc
    else:
        raise AssertionError("an RGB mask containing an unconfigured color must fail validation")

    grayscale = np.zeros((5, 7), dtype=np.uint8)
    grayscale_path = mask_path.with_name("negative_grayscale.png")
    Image.fromarray(grayscale, mode="L").save(grayscale_path)
    negative = read_binary_mask(grayscale_path, config)
    if negative.dtype != np.bool_ or negative.shape != grayscale.shape or np.any(negative):
        raise AssertionError("an all-zero grayscale mask must decode as an empty negative mask")

    grayscale[2, 3] = 1
    nonzero_path = mask_path.with_name("nonzero_grayscale.png")
    Image.fromarray(grayscale, mode="L").save(nonzero_path)
    try:
        read_binary_mask(nonzero_path, config)
    except ValueError as exc:
        if "nonzero grayscale mask" not in str(exc):
            raise AssertionError(f"unexpected nonzero grayscale error: {exc}") from exc
    else:
        raise AssertionError("a nonzero grayscale mask in an RGB dataset must fail validation")


def test_drop_all_duplicate_conflicts(temp_root: Path) -> None:
    from prepare_dataset import Candidate, write_dataset, write_metadata

    source_dir = temp_root / "duplicate_conflict_source"
    first_image = source_dir / "train" / "images" / "first.jpg"
    second_image = source_dir / "valid" / "images" / "second.jpg"
    save_image(first_image, (17, 31, 47))
    second_image.parent.mkdir(parents=True)
    shutil.copyfile(first_image, second_image)
    if first_image.read_bytes() != second_image.read_bytes():
        raise AssertionError("duplicate-conflict fixture images must be byte-identical")

    candidates = [
        Candidate(
            source="duplicate_conflict",
            kind="yolo_seg",
            image_path=first_image,
            source_file="train/images/first.jpg",
            input_split="train",
            label_text="0 0.10 0.10 0.90 0.10 0.90 0.90",
            polygons=1,
            normalized_image=False,
            force_split=None,
        ),
        Candidate(
            source="duplicate_conflict",
            kind="yolo_seg",
            image_path=second_image,
            source_file="valid/images/second.jpg",
            input_split="val",
            label_text="0 0.20 0.20 0.80 0.20 0.80 0.80",
            polygons=1,
            normalized_image=False,
            force_split=None,
        ),
    ]
    output = temp_root / "duplicate_conflict_output"
    manifest, duplicates, stats = write_dataset(
        candidates,
        output,
        {"duplicate_conflict_policy": "drop_all", "split_mode": "vendor"},
    )
    if manifest or stats["images_written"] != 0:
        raise AssertionError("drop_all must remove every sample in a conflicting pixel group")
    if list((output / "images").rglob("*.*")) or list((output / "labels").rglob("*.*")):
        raise AssertionError("drop_all left image or label files for a conflicting pixel group")
    if stats["duplicate_conflict_groups_dropped"] != 1:
        raise AssertionError(f"expected one dropped conflict group, got {dict(stats)}")
    if len(duplicates) != 1 or duplicates[0].get("resolution") != "dropped_all":
        raise AssertionError(f"unexpected duplicate-conflict resolution: {duplicates}")

    write_metadata(output, "flood_water", manifest, duplicates, {}, stats)
    with (output / "manifests" / "duplicates.csv").open(
        "r", newline="", encoding="utf-8-sig"
    ) as handle:
        duplicate_rows = list(csv.DictReader(handle))
    if len(duplicate_rows) != 1 or duplicate_rows[0].get("resolution") != "dropped_all":
        raise AssertionError(f"duplicates.csv did not record dropped_all: {duplicate_rows}")

    run("validate_dataset.py", "--dataset", str(output), "--no-previews")
    report = json.loads((output / "validation_report.json").read_text(encoding="utf-8"))
    if not report.get("ok") or report.get("errors"):
        raise AssertionError(f"validator treated a dropped_all conflict as unresolved: {report}")


def main() -> int:
    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)
    with tempfile.TemporaryDirectory(prefix="flood_training_smoke_") as temp:
        temp_root = Path(temp)
        test_downloader(temp_root)
        test_split_rules()
        test_binary_rgb_masks(temp_root)
        test_drop_all_duplicate_conflicts(temp_root)
        flooded = temp_root / "floodedroads"
        dataset_0111 = temp_root / "0111"
        cctv = temp_root / "real_cctv"
        binary = temp_root / "binary"
        make_yolo(
            flooded,
            ["water", "road"],
            "0 0.05 0.50 0.95 0.50 0.95 0.95 0.05 0.95\n"
            "1 0.00 0.40 1.00 0.40 1.00 1.00 0.00 1.00\n",
            (20, 50, 100),
        )
        make_yolo(
            dataset_0111,
            ["car", "flooding", "person", "scooter"],
            "1 0.10 0.55 0.90 0.55 0.90 0.90 0.10 0.90\n"
            "0 0.20 0.20 0.40 0.20 0.40 0.40 0.20 0.40\n",
            (80, 40, 20),
        )
        make_semantic(cctv / "nested_export")
        make_binary_exif(binary)
        config_path = temp_root / "sources.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "output_dir": str(OUTPUT),
                    "target_class": "flood_water",
                    "split_mode": "vendor",
                    "sources": [
                        {
                            "name": "floodedroads",
                            "type": "yolo_seg",
                            "path": str(flooded),
                            "keep_classes": ["water"],
                            "required": True,
                        },
                        {
                            "name": "0111",
                            "type": "yolo_seg",
                            "path": str(dataset_0111),
                            "keep_classes": ["flooding"],
                            "required": True,
                        },
                        {
                            "name": "real_cctv_flood",
                            "type": "semantic_mask",
                            "path": str(cctv),
                            "keep_classes": ["water"],
                            "required": True,
                        },
                        {
                            "name": "binary_exif",
                            "type": "binary_mask",
                            "path": str(binary),
                            "images_dir": "JPEGImages",
                            "masks_dir": "SegmentationClass",
                            "required": True,
                        },
                    ],
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        run("prepare_dataset.py", "--config", str(config_path), "--clean")
        run("validate_dataset.py", "--dataset", str(OUTPUT), "--no-previews")
        try:
            from ultralytics.data.utils import check_det_dataset
        except ImportError:
            check_det_dataset = None
        if check_det_dataset is not None:
            checked = check_det_dataset(str(OUTPUT / "data.yaml"), autodownload=False)
            if Path(checked["path"]).resolve() != OUTPUT.resolve():
                raise AssertionError(
                    f"portable data.yaml resolved to {checked['path']}, expected {OUTPUT}"
                )
        checkpoint = ROOT / "models" / "flood_yolo26s_current_best.pt"
        if checkpoint.is_file():
            run(
                "train.py",
                "--data",
                str(OUTPUT / "data.yaml"),
                "--model",
                str(checkpoint),
                "--device",
                "cpu",
                "--check-only",
            )
        labels = sorted((OUTPUT / "labels").rglob("*.txt"))
        if len(labels) != 4:
            raise AssertionError(f"expected 4 labels, got {len(labels)}")
        for path in labels:
            for line in path.read_text(encoding="utf-8").splitlines():
                if line and not line.startswith("0 "):
                    raise AssertionError(f"non-water class leaked into {path}: {line}")
        print("SMOKE TEST PASSED")
    shutil.rmtree(OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
