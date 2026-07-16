from __future__ import annotations

import shutil
import zipfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from bible.lora_registry import compute_sha256, load_registry
from models.config import napkin_art_home


class ArchiveMode(str, Enum):
    PROJECT_ONLY = "project_only"
    PROJECT_WITH_PREVIEWS = "project_with_previews"
    PROJECT_WITH_LORAS = "project_with_loras"


@dataclass(frozen=True)
class ArchiveItem:
    source: Path
    archive_name: str


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".apng"}
ARCHIVE_SUFFIXES = {".zip"}


def _is_preview(path: Path) -> bool:
    return path.name.endswith("_preview.png")


def _include_project_file(path: Path, mode: ArchiveMode) -> bool:
    if path.name == ".DS_Store" or "__pycache__" in path.parts:
        return False
    if path.parts and "weights" in path.parts:
        return False
    if path.suffix.lower() in ARCHIVE_SUFFIXES:
        return False
    if path.suffix.lower() in IMAGE_SUFFIXES:
        return mode != ArchiveMode.PROJECT_ONLY and _is_preview(path)
    return True


def _project_items(project_folder: Path, mode: ArchiveMode, output: Path | None = None) -> list[ArchiveItem]:
    project_folder = Path(project_folder)
    if not (project_folder / "project.json").is_file():
        raise FileNotFoundError(f"No project.json found in {project_folder}")
    project_root = project_folder.resolve()
    items: list[ArchiveItem] = []
    output_resolved = output.resolve() if output is not None else None
    for path in sorted(project_folder.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        resolved = path.resolve()
        if output_resolved is not None and resolved == output_resolved:
            continue
        try:
            resolved.relative_to(project_root)
        except ValueError:
            continue
        relative = path.relative_to(project_folder)
        if _include_project_file(relative, mode):
            items.append(ArchiveItem(source=path, archive_name=relative.as_posix()))
    return items


def _lora_weight_items(project_folder: Path, lora_library: Path | None = None) -> list[ArchiveItem]:
    registry = load_registry(project_folder)
    wanted_hashes = {entry.sha256 for entry in registry.values() if entry.sha256}
    if not wanted_hashes:
        return []
    library = Path(lora_library) if lora_library is not None else napkin_art_home() / "lora_library"
    if not library.exists():
        return []

    items: list[ArchiveItem] = []
    used_names: set[str] = set()
    for path in sorted(library.rglob("*.safetensors")):
        if path.is_symlink() or not path.is_file():
            continue
        digest = compute_sha256(path)
        if digest in wanted_hashes:
            archive_name = f"loras/weights/{path.name}"
            if archive_name in used_names:
                archive_name = f"loras/weights/{path.stem}_{digest[:12]}{path.suffix}"
            used_names.add(archive_name)
            items.append(ArchiveItem(source=path, archive_name=archive_name))
    return items


def archive_items(project_folder: Path, mode: ArchiveMode | str, output: Path | None = None, lora_library: Path | None = None) -> list[ArchiveItem]:
    archive_mode = ArchiveMode(mode)
    items = _project_items(project_folder, archive_mode, output=output)
    if archive_mode == ArchiveMode.PROJECT_WITH_LORAS:
        items.extend(_lora_weight_items(project_folder, lora_library=lora_library))
    return items


def estimate_archive_size(project_folder: Path, mode: ArchiveMode | str, lora_library: Path | None = None) -> int:
    return sum(item.source.stat().st_size for item in archive_items(project_folder, mode, lora_library=lora_library))


def export_project_archive(
    project_folder: Path,
    mode: ArchiveMode | str = ArchiveMode.PROJECT_WITH_PREVIEWS,
    output: Path | None = None,
    lora_library: Path | None = None,
) -> Path:
    project_folder = Path(project_folder)
    output = Path(output) if output is not None else project_folder / "export" / f"{project_folder.name}.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    items = archive_items(project_folder, mode, output=output, lora_library=lora_library)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for item in items:
            archive.write(item.source, item.archive_name)
    return output


def restore_project_archive(archive_path: Path, destination: Path, overwrite: bool = False) -> Path:
    archive_path = Path(archive_path)
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()) and not overwrite:
        raise FileExistsError(f"Restore destination is not empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    destination_root = destination.resolve()

    with zipfile.ZipFile(archive_path) as archive:
        names = {name.replace("\\", "/") for name in archive.namelist()}
        if "project.json" not in names:
            raise ValueError("Archive does not contain a Napkin Art project.json at its root")
        for info in archive.infolist():
            archive_name = info.filename.replace("\\", "/")
            if not archive_name or archive_name.endswith("/"):
                continue
            target = (destination / archive_name).resolve()
            try:
                target.relative_to(destination_root)
            except ValueError as exc:
                raise ValueError(f"Archive entry escapes restore destination: {info.filename}") from exc
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
    return destination
