from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image

from bible._json import utc_now, write_json
from bible.vignette import (
    Vignette,
    VignetteStatus,
    VignetteVersion,
    get_versions_dir,
    list_versions as list_saved_versions,
    load_version,
)


def _project_relative(chapter_path: Path, path: Path) -> str:
    chapter_path = Path(chapter_path)
    path = Path(path)
    if chapter_path.parent.name == "chapters":
        project_folder = chapter_path.parent.parent
        return path.relative_to(project_folder).as_posix()
    return path.relative_to(chapter_path).as_posix()


def _resolve_saved_path(chapter_path: Path, saved_path: str | None) -> Path | None:
    if not saved_path:
        return None
    path = Path(saved_path)
    if path.is_absolute():
        return path
    if chapter_path.parent.name == "chapters":
        return chapter_path.parent.parent / path
    return chapter_path / path


def _clear_animation(vignette: Vignette, chapter_path: Path) -> None:
    animation_path = _resolve_saved_path(chapter_path, vignette.animation_path)
    if animation_path and animation_path.exists():
        animation_path.unlink()
    vignette.animation_path = None


def current_image_path(vignette: Vignette, chapter_path: Path, is_preview: bool = True) -> Path:
    suffix = "_preview.png" if is_preview else ".png"
    return Path(chapter_path) / "images" / f"v{vignette.index:03d}{suffix}"


def version_image_path(chapter_path: Path, vignette_index: int, version_num: int, is_preview: bool = True) -> Path:
    suffix = "_preview.png" if is_preview else ".png"
    return get_versions_dir(chapter_path, vignette_index) / f"v{version_num}{suffix}"


def best_version_image_path(chapter_path: Path, vignette_index: int, version_num: int) -> Path | None:
    preview = version_image_path(chapter_path, vignette_index, version_num, is_preview=True)
    if preview.exists():
        return preview
    render = version_image_path(chapter_path, vignette_index, version_num, is_preview=False)
    return render if render.exists() else None


def _version_metadata(vignette: Vignette, image: Image.Image, version_num: int, is_preview: bool, steps: int) -> VignetteVersion:
    return VignetteVersion(
        version=version_num,
        timestamp=utc_now(),
        blurb=vignette.blurb,
        layers=vignette.layers,
        image_prompt=vignette.image_prompt,
        negative_prompt=vignette.negative_prompt,
        seed=vignette.seed or 0,
        steps=steps,
        resolution=image.size,
        aspect_ratio=vignette.aspect_ratio,
        loras_active=vignette.loras_active,
        prompt_manual=vignette.prompt_manual,
        is_preview=is_preview,
    )


def save_version(vignette: Vignette, image: Image.Image, chapter_path: Path, is_preview: bool = True, steps: int = 0) -> int:
    chapter_path = Path(chapter_path)
    _clear_animation(vignette, chapter_path)
    version_num = max(1, vignette.next_version)
    versions_dir = get_versions_dir(chapter_path, vignette.index)
    versions_dir.mkdir(parents=True, exist_ok=True)

    version_path = version_image_path(chapter_path, vignette.index, version_num, is_preview=is_preview)
    current_path = current_image_path(vignette, chapter_path, is_preview=is_preview)
    current_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(version_path)
    shutil.copy2(version_path, current_path)

    metadata = _version_metadata(vignette, image, version_num, is_preview, steps)
    write_json(versions_dir / f"v{version_num}_prompt.json", metadata.to_dict())

    if is_preview:
        vignette.preview_path = _project_relative(chapter_path, current_path)
        vignette.status = VignetteStatus.PREVIEW
    else:
        vignette.image_path = _project_relative(chapter_path, current_path)
        vignette.status = VignetteStatus.RENDERED
    vignette.current_version = version_num
    vignette.next_version = version_num + 1
    vignette.dirty = False
    return version_num


def replace_current_image(
    vignette: Vignette,
    image: Image.Image,
    chapter_path: Path,
    is_preview: bool = True,
    steps: int = 0,
) -> Path:
    chapter_path = Path(chapter_path)
    _clear_animation(vignette, chapter_path)
    current_path = current_image_path(vignette, chapter_path, is_preview=is_preview)
    current_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(current_path)

    if is_preview:
        vignette.preview_path = _project_relative(chapter_path, current_path)
        vignette.status = VignetteStatus.PREVIEW
    else:
        vignette.image_path = _project_relative(chapter_path, current_path)
        vignette.status = VignetteStatus.RENDERED
    vignette.current_version = 0
    vignette.next_version = max(1, vignette.next_version)
    vignette.dirty = False
    return current_path


def make_current(vignette: Vignette, version_num: int, chapter_path: Path) -> None:
    version = load_version(chapter_path, vignette.index, version_num)
    if version is None:
        raise FileNotFoundError(f"No metadata for vignette {vignette.index} version {version_num}")
    _clear_animation(vignette, chapter_path)

    copied = False
    preview_path = version_image_path(chapter_path, vignette.index, version_num, is_preview=True)
    if preview_path.exists():
        current_preview = current_image_path(vignette, chapter_path, is_preview=True)
        current_preview.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(preview_path, current_preview)
        vignette.preview_path = _project_relative(chapter_path, current_preview)
        copied = True

    render_path = version_image_path(chapter_path, vignette.index, version_num, is_preview=False)
    if render_path.exists():
        current_render = current_image_path(vignette, chapter_path, is_preview=False)
        current_render.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(render_path, current_render)
        vignette.image_path = _project_relative(chapter_path, current_render)
        copied = True

    if not copied:
        raise FileNotFoundError(f"No image file for vignette {vignette.index} version {version_num}")

    vignette.blurb = version.blurb
    vignette.layers = version.layers
    vignette.image_prompt = version.image_prompt
    vignette.negative_prompt = version.negative_prompt
    vignette.last_generated_prompt = version.image_prompt
    vignette.last_generated_negative_prompt = version.negative_prompt
    vignette.prompt_manual = version.prompt_manual
    vignette.seed = version.seed
    vignette.aspect_ratio = version.aspect_ratio
    vignette.loras_active = version.loras_active
    vignette.current_version = version_num
    vignette.status = VignetteStatus.PREVIEW if version.is_preview else VignetteStatus.RENDERED
    vignette.dirty = False


def delete_version(vignette: Vignette, version_num: int, chapter_path: Path) -> None:
    if version_num == vignette.current_version:
        raise ValueError("Cannot delete the current version")
    for path in (
        version_image_path(chapter_path, vignette.index, version_num, is_preview=True),
        version_image_path(chapter_path, vignette.index, version_num, is_preview=False),
        get_versions_dir(chapter_path, vignette.index) / f"v{version_num}_prompt.json",
    ):
        if path.exists():
            path.unlink()


def clear_vignette(vignette: Vignette, chapter_path: Path) -> None:
    versions_dir = get_versions_dir(chapter_path, vignette.index)
    if versions_dir.exists():
        shutil.rmtree(versions_dir)

    for saved_path in (vignette.preview_path, vignette.image_path, vignette.animation_path):
        path = _resolve_saved_path(chapter_path, saved_path)
        if path and path.exists():
            path.unlink()

    vignette.preview_path = None
    vignette.image_path = None
    vignette.animation_path = None
    vignette.current_version = 0
    vignette.next_version = 1
    vignette.status = VignetteStatus.PENDING
    vignette.dirty = False
    vignette.last_generated_prompt = ""
    vignette.last_generated_negative_prompt = ""


def list_versions(vignette: Vignette, chapter_path: Path) -> list[int]:
    return list_saved_versions(chapter_path, vignette.index)
