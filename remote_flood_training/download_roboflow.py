from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download configured Roboflow dataset versions.")
    parser.add_argument("--config", default=str(ROOT / "roboflow_downloads.yaml"))
    parser.add_argument("--only", action="append", help="Download only this dataset name; repeatable.")
    parser.add_argument(
        "--allow-upstream-versions",
        action="store_true",
        help="Explicitly accept uploader-generated versions that may contain resize/augmentation.",
    )
    return parser


def parse_ref(value: str) -> tuple[str, str, int]:
    parts = value.strip("/").split("/")
    if len(parts) != 3:
        raise ValueError(f"ref must be workspace/project/version, got: {value!r}")
    try:
        version = int(parts[2])
    except ValueError as exc:
        raise ValueError(f"version must be an integer in ref: {value!r}") from exc
    return parts[0], parts[1], version


def completion_marker(path: Path) -> Path:
    return path / ".roboflow_download_complete.json"


def is_nonempty(path: Path) -> bool:
    return path.exists() and any(path.iterdir())


def validate_download(path: Path, model_format: str) -> None:
    if not is_nonempty(path):
        raise RuntimeError(f"Roboflow returned without creating dataset files: {path}")
    if model_format == "yolov8":
        if not list(path.rglob("data.yaml")):
            raise RuntimeError(f"YOLO export has no data.yaml: {path}")
        if not list(path.rglob("*.txt")):
            raise RuntimeError(f"YOLO export has no label txt files: {path}")
        if not any(
            item.is_file() and item.suffix.casefold() in {".jpg", ".jpeg", ".png", ".webp"}
            for item in path.rglob("*")
        ):
            raise RuntimeError(f"YOLO export has no images: {path}")
    elif model_format == "png-mask-semantic":
        if not list(path.rglob("_classes.csv")):
            raise RuntimeError(f"semantic export has no _classes.csv: {path}")
        if not list(path.rglob("*.png")):
            raise RuntimeError(f"semantic export has no PNG masks: {path}")
        if not any(
            item.is_file() and item.suffix.casefold() in {".jpg", ".jpeg", ".webp", ".bmp"}
            for item in path.rglob("*")
        ):
            raise RuntimeError(f"semantic export has no source images: {path}")


def main() -> int:
    args = build_parser().parse_args()
    config_path = Path(args.config).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    entries = config.get("datasets") or []
    selected = set(args.only or [])
    if selected:
        known = {str(entry.get("name")) for entry in entries}
        unknown = selected - known
        if unknown:
            raise SystemExit(f"unknown dataset name(s): {sorted(unknown)}")

    unsafe_upstream = [
        str(entry.get("name"))
        for entry in entries
        if (not selected or str(entry.get("name")) in selected)
        and bool(entry.get("upstream_version", False))
    ]
    if unsafe_upstream and not args.allow_upstream_versions:
        raise SystemExit(
            "Refusing uploader-generated Roboflow version(s) because preprocessing/augmentation "
            f"is not controlled: {unsafe_upstream}\n"
            "Recommended: Fork each project, create an Auto-Orient-only version with NO resize or "
            "augmentation, update each ref, and set upstream_version: false.\n"
            "To deliberately download the listed public versions anyway, pass "
            "--allow-upstream-versions."
        )

    api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        raise SystemExit(
            "ROBOFLOW_API_KEY is not set. In PowerShell, set it only for this session:\n"
            "$env:ROBOFLOW_API_KEY = 'your key'"
        )
    try:
        from roboflow import Roboflow
    except ImportError as exc:
        raise SystemExit("Install requirements.txt first.") from exc

    rf = Roboflow(api_key=api_key)
    for entry in entries:
        name = str(entry["name"])
        if selected and name not in selected:
            continue
        destination = (config_path.parent / str(entry["output"])).resolve()
        raw_root = (config_path.parent / "raw").resolve()
        if destination == raw_root or raw_root not in destination.parents:
            raise SystemExit(f"download output must be a child of {raw_root}: {destination}")
        marker = completion_marker(destination)
        if marker.is_file():
            try:
                completed = json.loads(marker.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise SystemExit(f"invalid download completion marker: {marker}: {exc}") from exc
            expected_ref = str(entry["ref"])
            expected_format = str(entry["format"])
            if completed.get("ref") != expected_ref or completed.get("format") != expected_format:
                raise SystemExit(
                    f"download config changed after the existing download: {destination}\n"
                    f"marker ref/format: {completed.get('ref')!r} / {completed.get('format')!r}\n"
                    f"current ref/format: {expected_ref!r} / {expected_format!r}\n"
                    "Keep the old folder for provenance, or move it aside and download the new version."
                )
            validate_download(destination, expected_format)
            print(f"skip {name}: completed download marker exists: {destination}")
            continue
        if is_nonempty(destination):
            raise SystemExit(
                f"partial or manually populated destination has no completion marker: {destination}\n"
                "Do not delete it blindly. Inspect it, then move/remove only this dataset folder "
                "before retrying, or skip the downloader and run prepare_dataset.py directly if "
                "the manual ZIP extraction is complete."
            )
        if destination.exists():
            destination.rmdir()  # Safe: the preceding check proved it is empty.
        partial = destination.with_name(destination.name + ".partial")
        if partial.exists():
            raise SystemExit(
                f"a previous partial download exists: {partial}\n"
                "Inspect it, then move/remove only that .partial folder before retrying."
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        workspace, project_slug, version_number = parse_ref(str(entry["ref"]))
        model_format = str(entry["format"])
        print(f"downloading {name}: {workspace}/{project_slug}/{version_number} as {model_format}")
        project = rf.workspace(workspace).project(project_slug)
        project.version(version_number).download(
            model_format=model_format,
            location=str(partial),
        )
        validate_download(partial, model_format)
        partial.rename(destination)
        marker.write_text(
            json.dumps(
                {
                    "name": name,
                    "ref": str(entry["ref"]),
                    "format": model_format,
                    "source_url": str(entry.get("source_url", "")),
                    "license": str(entry.get("license", "")),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"saved: {destination}")

    print("Download complete. Run prepare_dataset.py next.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
