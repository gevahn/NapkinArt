from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .chapter_detection import detect_chapter_entries
from .screenplay import detect_screenplay_scene_entries, storyboard_passages_for_scene
from ._json import read_json, utc_now, write_json


NAPKIN_ART_VERSION = "0.1.0"
MAX_RECENT_PROJECTS = 10
DEFAULT_TARGET_VIGNETTES_PER_CHAPTER = 10
DEFAULT_IMAGE_SAMPLER = "res_multistep"
IMAGE_SAMPLERS = {DEFAULT_IMAGE_SAMPLER, "flow_match_euler"}
GENERIC_NEGATIVE_PROMPT = (
    "lowres, bad anatomy, malformed anatomy, anatomically impossible pose, bad hands, disconnected hands, "
    "reversed hands, hands attached to wrong arms, broken hand contact, dislocated joints, broken joints, "
    "unnatural limb angles, twisted limbs, twisted torso, detached limbs, floating limbs, duplicated body parts, "
    "fused bodies, merged people, intersecting bodies, intersecting limbs, overlapping faces, duplicated person, "
    "extra person, incorrect person count, inconsistent body scale, body clipping, floating objects, "
    "text, readable text, letters, captions, labels, logo, typography, handwriting, "
    "printed words, subtitles, signs, signage, poster, book text, page text, "
    "error, missing fingers, extra digit, fewer digits, cropped, "
    "worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry, "
    "artist name, deformed, disfigured, ugly, extra limbs, missing limbs, poorly drawn face, mutated, "
    "mutated hands, extra fingers, bad proportions, gross proportions, malformed limbs, missing arms, "
    "missing legs, extra arms, extra legs, fused fingers, long neck"
)


@dataclass
class ImageGenSettings:
    steps: int = 25
    cfg_scale: float = 3.5
    resolution: tuple[int, int] = (512, 512)
    sampler: str = DEFAULT_IMAGE_SAMPLER
    suppress_explicit: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ImageGenSettings":
        data = data or {}
        resolution = data.get("resolution", cls.resolution)
        if not isinstance(resolution, (list, tuple)) or len(resolution) != 2:
            resolution = cls.resolution
        sampler = str(data.get("sampler", DEFAULT_IMAGE_SAMPLER)).strip().lower()
        if sampler not in IMAGE_SAMPLERS:
            sampler = DEFAULT_IMAGE_SAMPLER
        return cls(
            steps=int(data.get("steps", 25)),
            cfg_scale=float(data.get("cfg_scale", 3.5)),
            resolution=(int(resolution[0]), int(resolution[1])),
            sampler=sampler,
            suppress_explicit=bool(data.get("suppress_explicit", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "cfg_scale": self.cfg_scale,
            "resolution": list(self.resolution),
            "sampler": self.sampler,
            "suppress_explicit": self.suppress_explicit,
        }


@dataclass
class StyleConfig:
    suffix: str = ""
    negative_base: str = GENERIC_NEGATIVE_PROMPT

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "StyleConfig":
        data = data or {}
        return cls(
            suffix=str(data.get("suffix", cls.suffix)),
            negative_base=str(data.get("negative_base", cls.negative_base)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "suffix": self.suffix,
            "negative_base": self.negative_base,
        }


@dataclass
class Project:
    name: str
    napkin_art_version: str = NAPKIN_ART_VERSION
    mode: str = "illustrate"
    mode_options: dict[str, Any] = field(default_factory=lambda: default_mode_options())
    image_gen: ImageGenSettings = field(default_factory=ImageGenSettings)
    illustration_directions: str = ""
    style: StyleConfig = field(default_factory=StyleConfig)
    loras_enabled: list[str] = field(default_factory=list)
    chapter_map: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Project":
        chapter_map = list(data.get("chapter_map", []))
        illustration_directions = str(data.get("illustration_directions", ""))
        if not illustration_directions.strip():
            illustration_directions = next(
                (
                    str(entry.get("illustration_directions", ""))
                    for entry in chapter_map
                    if isinstance(entry, dict) and str(entry.get("illustration_directions", "")).strip()
                ),
                "",
            )
        return cls(
            name=str(data.get("project_name", data.get("name", "Untitled Napkin Art Project"))),
            napkin_art_version=str(data.get("napkin_art_version", NAPKIN_ART_VERSION)),
            mode=str(data.get("mode", "illustrate")),
            mode_options=merge_mode_options(data.get("mode_options")),
            image_gen=ImageGenSettings.from_dict(data.get("image_gen")),
            illustration_directions=illustration_directions,
            style=StyleConfig.from_dict(data.get("style")),
            loras_enabled=list(data.get("loras_enabled", [])),
            chapter_map=chapter_map,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_name": self.name,
            "napkin_art_version": self.napkin_art_version,
            "mode": self.mode,
            "mode_options": self.mode_options,
            "image_gen": self.image_gen.to_dict(),
            "illustration_directions": self.illustration_directions,
            "style": self.style.to_dict(),
            "loras_enabled": self.loras_enabled,
            "chapter_map": self.chapter_map,
        }


def default_mode_options() -> dict[str, Any]:
    return {
        "illustrate": {
            "chapter_detection": "auto",
            "target_vignettes_per_chapter": DEFAULT_TARGET_VIGNETTES_PER_CHAPTER,
        },
        "storyboard": {"input_format": "fountain"},
    }


def merge_mode_options(data: Any) -> dict[str, Any]:
    merged = default_mode_options()
    if not isinstance(data, dict):
        return merged
    for mode, options in data.items():
        if isinstance(options, dict):
            existing = dict(merged.get(str(mode), {}))
            existing.update(options)
            merged[str(mode)] = existing
        else:
            merged[str(mode)] = options
    return merged


@dataclass
class RecentProject:
    path: str
    last_opened: str = ""
    mode: str = "illustrate"
    chapter_count: int = 0
    vignette_count: int = 0
    name: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RecentProject":
        def safe_int(value: Any) -> int:
            try:
                return int(value or 0)
            except (TypeError, ValueError):
                return 0

        return cls(
            path=str(data.get("path", "")),
            last_opened=str(data.get("last_opened", "")),
            mode=str(data.get("mode", "illustrate")),
            chapter_count=safe_int(data.get("chapter_count", 0)),
            vignette_count=safe_int(data.get("vignette_count", 0)),
            name=str(data.get("name", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "last_opened": self.last_opened,
            "mode": self.mode,
            "chapter_count": self.chapter_count,
            "vignette_count": self.vignette_count,
            "name": self.name,
        }

    @property
    def folder(self) -> Path:
        return Path(self.path).expanduser()


def is_napkin_art_project(folder: Path) -> bool:
    return (Path(folder) / "project.json").is_file()


def load_project(folder: Path) -> Project:
    data = read_json(Path(folder) / "project.json", default=None)
    if data is None:
        raise FileNotFoundError(f"No project.json found in {folder}")
    return Project.from_dict(data)


def save_project(project: Project, folder: Path) -> None:
    write_json(Path(folder) / "project.json", project.to_dict())


def get_chapter_path(folder: Path, chapter_num: int) -> Path:
    return Path(folder) / "chapters" / f"ch{chapter_num:02d}"


def get_images_path(folder: Path, chapter_num: int) -> Path:
    return get_chapter_path(folder, chapter_num) / "images"


def get_loras_path(folder: Path) -> Path:
    return Path(folder) / "loras"


def napkin_art_user_data_dir() -> Path:
    return Path(os.environ.get("NAPKIN_ART_HOME", Path.home() / ".napkin-art")).expanduser()


def recent_projects_path() -> Path:
    return napkin_art_user_data_dir() / "recent_projects.json"


def _normalized_recent_path(folder: Path) -> str:
    try:
        return str(Path(folder).expanduser().resolve(strict=False))
    except OSError:
        return str(Path(folder).expanduser())


def _chapter_folder_from_entry(entry: dict[str, Any], fallback: int) -> str:
    folder = str(entry.get("folder", "")).strip()
    return folder or f"ch{fallback:02d}"


def _vignette_count_for_folder(chapter_path: Path) -> int:
    data = read_json(chapter_path / "vignettes.json", default=[])
    if isinstance(data, dict):
        data = data.get("vignettes", [])
    return len(data) if isinstance(data, list) else 0


def _project_counts(folder: Path, project: Project) -> tuple[int, int]:
    chapters_root = Path(folder) / "chapters"
    input_path = Path(folder) / "input.txt"
    try:
        source_text = input_path.read_text(encoding="utf-8") if input_path.is_file() else ""
    except (OSError, UnicodeDecodeError):
        source_text = ""

    if project.mode == "storyboard" and source_text.strip():
        screenplay_entries = detect_screenplay_scene_entries(source_text)
        if screenplay_entries:
            panel_count = 0
            for entry in screenplay_entries:
                scene_text = source_text[int(entry["_start"]) : int(entry["_end"])].strip()
                panel_count += len(storyboard_passages_for_scene(scene_text))
            return len(screenplay_entries), panel_count

    if project.chapter_map:
        chapter_folders = [
            _chapter_folder_from_entry(entry, index + 1)
            for index, entry in enumerate(project.chapter_map)
            if isinstance(entry, dict)
        ]
        chapter_count = len(chapter_folders)
    else:
        chapter_folders = [
            child.name
            for child in sorted(chapters_root.glob("ch*"))
            if child.is_dir()
        ]
        detected_chapters: list[dict[str, object]] = []
        if source_text.strip():
            detected_chapters = detect_chapter_entries(source_text)
        if detected_chapters:
            chapter_count = len(detected_chapters)
            chapter_folders = [
                _chapter_folder_from_entry(entry, index + 1)
                for index, entry in enumerate(detected_chapters)
                if isinstance(entry, dict)
            ]
        else:
            chapter_count = len(chapter_folders) or (1 if source_text.strip() else 0)
        if not chapter_folders and chapter_count:
            chapter_folders = ["ch01"]

    vignette_count = sum(_vignette_count_for_folder(chapters_root / chapter_folder) for chapter_folder in chapter_folders)
    return chapter_count, vignette_count


def summarize_project(folder: Path) -> RecentProject:
    folder = Path(folder)
    project = load_project(folder)
    chapter_count, vignette_count = _project_counts(folder, project)
    return RecentProject(
        path=_normalized_recent_path(folder),
        last_opened=utc_now(),
        mode=project.mode,
        chapter_count=chapter_count,
        vignette_count=vignette_count,
        name=project.name,
    )


def load_recent_projects() -> list[RecentProject]:
    data = read_json(recent_projects_path(), default=[])
    if not isinstance(data, list):
        return []
    recent: list[RecentProject] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        project = RecentProject.from_dict(item)
        if project.path:
            recent.append(project)
    return recent[:MAX_RECENT_PROJECTS]


def save_recent_projects(recent: list[RecentProject]) -> None:
    write_json(recent_projects_path(), [item.to_dict() for item in recent[:MAX_RECENT_PROJECTS]])


def add_recent_project(folder: Path) -> RecentProject:
    summary = summarize_project(folder)
    normalized = summary.path.casefold()
    rest = [item for item in load_recent_projects() if _normalized_recent_path(item.folder).casefold() != normalized]
    save_recent_projects([summary, *rest])
    return summary


def remove_recent_project(folder: Path) -> None:
    normalized = _normalized_recent_path(folder).casefold()
    remaining = [item for item in load_recent_projects() if _normalized_recent_path(item.folder).casefold() != normalized]
    save_recent_projects(remaining)


def init_project_folder(
    folder: Path,
    mode: str = "illustrate",
    starter_text: str = "",
    visual_style: str = "",
) -> Project:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "chapters").mkdir(exist_ok=True)
    (folder / "export").mkdir(exist_ok=True)
    get_loras_path(folder).mkdir(exist_ok=True)
    input_path = folder / "input.txt"
    if starter_text and not input_path.exists():
        get_images_path(folder, 1).mkdir(parents=True, exist_ok=True)
        input_path.write_text(starter_text, encoding="utf-8")
    else:
        input_path.touch(exist_ok=True)

    visual_style = " ".join(str(visual_style or "").split()).strip(" ,")
    project = Project(
        name=folder.name,
        mode=mode,
        style=StyleConfig(suffix=visual_style),
    )
    save_project(project, folder)

    from .bible import Bible, save_bible
    from .lora_registry import save_registry

    bible = Bible()
    bible.world_setting.art_style = visual_style
    save_bible(bible, folder)
    save_registry({}, folder)
    return project
