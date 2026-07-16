from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from imgui_bundle import ImVec2, imgui

from bible.project import RecentProject, load_recent_projects, remove_recent_project


DEFAULT_PROJECT_NAME = "Untitled Napkin Art Project"
DEFAULT_VISUAL_STYLE_KEY = "book_illustration"


@dataclass(frozen=True)
class VisualStyleOption:
    key: str
    label: str
    description: str
    prompt: str


VISUAL_STYLE_OPTIONS: tuple[VisualStyleOption, ...] = (
    VisualStyleOption(
        key="hyper_real",
        label="Hyper-real",
        description="Lifelike people and materials with cinematic natural light and realistic lens depth.",
        prompt="cinematic hyper-realism, lifelike skin and materials, natural light, realistic lens depth",
    ),
    VisualStyleOption(
        key="anime",
        label="Anime",
        description="Polished cinematic anime with expressive characters, crisp linework, and cel-shaded color.",
        prompt="polished cinematic anime illustration, expressive proportionate characters, crisp linework, cel-shaded color",
    ),
    VisualStyleOption(
        key="book_illustration",
        label="Book illustration",
        description="Painterly narrative images with tactile brushwork and composed, readable staging.",
        prompt="painterly narrative book illustration, natural proportions, tactile brushwork, composed visual storytelling",
    ),
    VisualStyleOption(
        key="graphic_novel",
        label="Graphic novel",
        description="Confident ink contours, selective color, and dramatic cinematic contrast.",
        prompt="cinematic graphic novel illustration, confident ink contours, dramatic contrast, selective color",
    ),
    VisualStyleOption(
        key="watercolor",
        label="Watercolor and ink",
        description="Traditional translucent washes, textured paper, and restrained hand-drawn linework.",
        prompt="traditional watercolor and ink book illustration, translucent washes, textured paper, restrained linework",
    ),
    VisualStyleOption(
        key="custom",
        label="Custom",
        description="Describe a specific medium, rendering style, visual movement, or production target.",
        prompt="",
    ),
)


def visual_style_prompt(key: str, custom: str = "") -> str:
    if key == "custom":
        return " ".join(custom.split()).strip(" ,")
    for option in VISUAL_STYLE_OPTIONS:
        if option.key == key:
            return option.prompt
    return next(option.prompt for option in VISUAL_STYLE_OPTIONS if option.key == DEFAULT_VISUAL_STYLE_KEY)


def default_project_parent() -> Path:
    return Path.home() / "Documents" / "Napkin Art Projects"


@dataclass
class LauncherState:
    recent_projects: list[RecentProject] = field(default_factory=load_recent_projects)
    pending_folder: Path | None = None
    creating_project: bool = False
    new_project_name: str = DEFAULT_PROJECT_NAME
    new_project_parent: str = field(default_factory=lambda: str(default_project_parent()))
    new_project_mode: str = "illustrate"
    new_project_style_key: str = DEFAULT_VISUAL_STYLE_KEY
    new_project_custom_style: str = ""
    visual_style_dialog_open: bool = False
    visual_style_error: str = ""
    pending_project_action: str = ""
    pending_project_path: Path | None = None
    pending_project_mode: str = ""
    pending_project_name: str = ""
    status: str = ""
    error: str = ""

    def refresh(self) -> None:
        self.recent_projects = load_recent_projects()


@dataclass(frozen=True)
class LauncherEvent:
    action: str
    path: Path | None = None
    mode: str = ""
    name: str = ""
    style: str = ""


def pick_project_folder(title: str = "Open or create Napkin Art project") -> Path | None:
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return None

    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(title=title)
    finally:
        root.destroy()
    return Path(selected) if selected else None


def sample_project_destination(name: str = "Sample Project") -> Path:
    return default_project_parent() / name


def _unique_folder(base: Path) -> Path:
    if not base.exists():
        return base
    for suffix in range(2, 100):
        candidate = base.with_name(f"{base.name} {suffix}")
        if not candidate.exists():
            return candidate
    raise FileExistsError(f"Could not find a free sample project folder near {base}")


def safe_project_folder_name(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", name.strip())
    cleaned = " ".join(cleaned.split()).strip(" ._")
    cleaned = re.sub(r"_+\s+", " ", cleaned)
    cleaned = re.sub(r"\s+_+", " ", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned or DEFAULT_PROJECT_NAME


def project_folder_for_name(parent: Path, name: str) -> Path:
    return _unique_folder(Path(parent).expanduser() / safe_project_folder_name(name))


def starter_project_text(mode: str) -> str:
    if mode == "storyboard":
        return "INT. LOCATION - DAY\n\nYour scene here.\n"
    return "Chapter 1\n\nYour text here.\n"


def copy_sample_project(source: Path, destination: Path | None = None, destination_name: str = "Sample Project") -> Path:
    destination = destination or sample_project_destination(destination_name)
    source = Path(source)
    destination = Path(destination)
    if (destination / "project.json").is_file():
        return destination
    if destination.exists():
        destination = _unique_folder(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination)
    return destination


def project_display_path(path: Path) -> str:
    path = Path(path).expanduser()
    try:
        relative = path.relative_to(Path.home())
        return f"~/{relative.as_posix()}"
    except ValueError:
        return str(path)


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    word = singular if count == 1 else plural or f"{singular}s"
    return f"{count} {word}"


def _last_opened_label(last_opened: str) -> str:
    if not last_opened:
        return "not opened yet"
    try:
        parsed = datetime.fromisoformat(last_opened.replace("Z", "+00:00"))
    except ValueError:
        return "recently"
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    delta = datetime.now(timezone.utc) - parsed.astimezone(timezone.utc)
    days = max(0, delta.days)
    if days == 0:
        return "today"
    if days == 1:
        return "yesterday"
    if days < 14:
        return f"{days} days ago"
    weeks = max(1, days // 7)
    if weeks < 8:
        return _plural(weeks, "week") + " ago"
    months = max(1, days // 30)
    return _plural(months, "month") + " ago"


def format_recent_summary(project: RecentProject) -> str:
    mode = "Storyboard" if project.mode == "storyboard" else "Illustrate"
    if project.mode == "storyboard":
        count_label = _plural(project.vignette_count, "scene")
    else:
        count_label = f"{_plural(project.chapter_count, 'chapter')} - {_plural(project.vignette_count, 'vignette')}"
    return f"{mode} - {count_label} - {_last_opened_label(project.last_opened)}"


def _center_cursor_for(width: float) -> None:
    available = imgui.get_content_region_avail().x
    if available > width:
        imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + (available - width) * 0.5)


def _wrapped_muted(text: str, wrap_width: float) -> None:
    imgui.push_style_color(imgui.Col_.text.value, (0.68, 0.68, 0.68, 1.0))
    imgui.push_text_wrap_pos(imgui.get_cursor_screen_pos().x + wrap_width)
    imgui.text_unformatted(text)
    imgui.pop_text_wrap_pos()
    imgui.pop_style_color()


def _recent_project_row(project: RecentProject, index: int, width: float, row_height: float) -> LauncherEvent | None:
    folder = project.folder
    exists = folder.exists() and (folder / "project.json").is_file()
    label = project.name or folder.name or "Untitled project"
    event: LauncherEvent | None = None

    imgui.begin_child(f"RecentProject{index}", ImVec2(width, row_height), True)
    if exists:
        if imgui.button(f"{label}##open_recent_{index}", ImVec2(width - 18.0, 30.0)):
            event = LauncherEvent("open", folder)
    else:
        imgui.push_style_color(imgui.Col_.text.value, (0.50, 0.50, 0.50, 1.0))
        imgui.text(label)
        imgui.pop_style_color()

    if exists:
        _wrapped_muted(project_display_path(folder), width - 22.0)
        _wrapped_muted(format_recent_summary(project), width - 22.0)
    else:
        _wrapped_muted(f"{project_display_path(folder)} - folder moved or deleted", width - 22.0)
        if imgui.button(f"Remove##remove_recent_{index}", ImVec2(92.0, 26.0)):
            remove_recent_project(folder)
            event = LauncherEvent("refresh")
    imgui.end_child()
    return event


def _pending_folder_panel(state: LauncherState, width: float) -> LauncherEvent | None:
    if state.pending_folder is None:
        return None

    imgui.spacing()
    imgui.begin_child("PendingProjectFolder", ImVec2(width, 158.0), True)
    imgui.text("This folder doesn't contain a Napkin Art project.")
    _wrapped_muted(project_display_path(state.pending_folder), width - 22.0)
    imgui.spacing()
    if imgui.button("Illustrate - prose fiction##init_illustrate", ImVec2(width - 22.0, 32.0)):
        _begin_visual_style_dialog(state, "init", state.pending_folder, "illustrate", state.pending_folder.name)
    if imgui.button("Storyboard - screenplay##init_storyboard", ImVec2(width - 22.0, 32.0)):
        _begin_visual_style_dialog(state, "init", state.pending_folder, "storyboard", state.pending_folder.name)
    if imgui.button("Cancel##init_cancel", ImVec2(width - 22.0, 28.0)):
        state.pending_folder = None
    imgui.end_child()
    return None


def _mode_button(state: LauncherState, mode: str, label: str, width: float) -> None:
    prefix = ">" if state.new_project_mode == mode else " "
    if imgui.button(f"{prefix} {label}##new_project_mode_{mode}", ImVec2(width, 30.0)):
        state.new_project_mode = mode


def _begin_visual_style_dialog(
    state: LauncherState,
    action: str,
    path: Path,
    mode: str,
    name: str,
) -> None:
    state.pending_project_action = action
    state.pending_project_path = Path(path)
    state.pending_project_mode = mode
    state.pending_project_name = name
    state.visual_style_dialog_open = True
    state.visual_style_error = ""


def _clear_pending_project(state: LauncherState) -> None:
    state.visual_style_dialog_open = False
    state.visual_style_error = ""
    state.pending_project_action = ""
    state.pending_project_path = None
    state.pending_project_mode = ""
    state.pending_project_name = ""


def _new_project_panel(state: LauncherState, width: float) -> LauncherEvent | None:
    if not state.creating_project:
        return None

    imgui.spacing()
    imgui.begin_child("NewProjectPanel", ImVec2(width, 218.0), True)
    imgui.text("Create new project")
    imgui.text_disabled("Napkin Art will create the folder and seed a starter manuscript.")
    imgui.spacing()

    imgui.text("Project name")
    imgui.set_next_item_width(width - 22.0)
    _, state.new_project_name = imgui.input_text("##new_project_name", state.new_project_name)

    imgui.text("Location")
    imgui.set_next_item_width(width - 128.0)
    _, state.new_project_parent = imgui.input_text("##new_project_parent", state.new_project_parent)
    imgui.same_line()
    if imgui.button("Browse##new_project_parent_browse", ImVec2(96.0, 0.0)):
        selected = pick_project_folder("Choose where to create the project folder")
        if selected is not None:
            state.new_project_parent = str(selected)

    button_w = max(120.0, (width - 30.0) * 0.5)
    _mode_button(state, "illustrate", "Illustrate", button_w)
    imgui.same_line()
    _mode_button(state, "storyboard", "Storyboard", button_w)

    target_folder = project_folder_for_name(Path(state.new_project_parent), state.new_project_name)
    _wrapped_muted(f"Folder: {project_display_path(target_folder)}", width - 22.0)

    if imgui.button("Create Project##create_new_project", ImVec2(132.0, 32.0)):
        _begin_visual_style_dialog(
            state,
            "new",
            target_folder,
            state.new_project_mode,
            state.new_project_name,
        )
    imgui.same_line()
    if imgui.button("Cancel##cancel_new_project", ImVec2(86.0, 32.0)):
        state.creating_project = False
    imgui.end_child()
    return None


def _visual_style_dialog(state: LauncherState) -> LauncherEvent | None:
    if state.visual_style_dialog_open:
        imgui.open_popup("Choose visual style")

    event: LauncherEvent | None = None
    opened, _ = imgui.begin_popup_modal(
        "Choose visual style",
        None,
        imgui.WindowFlags_.always_auto_resize.value,
    )
    if not opened:
        return None

    dialog_width = 540.0
    imgui.text("How should this project look?")
    _wrapped_muted(
        "This becomes the visual contract for every scene. You can refine it later in Bible > World > Style.",
        dialog_width,
    )
    imgui.spacing()

    for option in VISUAL_STYLE_OPTIONS:
        selected = state.new_project_style_key == option.key
        marker = ">" if selected else " "
        if imgui.button(
            f"{marker} {option.label}##visual_style_{option.key}",
            ImVec2(dialog_width, 29.0),
        ):
            state.new_project_style_key = option.key
            state.visual_style_error = ""
        _wrapped_muted(option.description, dialog_width)
        imgui.spacing()

    if state.new_project_style_key == "custom":
        imgui.text("Custom style")
        imgui.set_next_item_width(dialog_width)
        _, state.new_project_custom_style = imgui.input_text_multiline(
            "##new_project_custom_style",
            state.new_project_custom_style,
            ImVec2(dialog_width, 64.0),
        )

    chosen_style = visual_style_prompt(state.new_project_style_key, state.new_project_custom_style)
    if state.visual_style_error:
        imgui.push_style_color(imgui.Col_.text.value, (0.86, 0.25, 0.20, 1.0))
        imgui.text_wrapped(state.visual_style_error)
        imgui.pop_style_color()

    imgui.separator()
    if imgui.button("Start Project##confirm_visual_style", ImVec2(132.0, 32.0)):
        if not chosen_style:
            state.visual_style_error = "Describe the custom style before creating the project."
        elif state.pending_project_path is not None:
            event = LauncherEvent(
                action=state.pending_project_action or "new",
                path=state.pending_project_path,
                mode=state.pending_project_mode or "illustrate",
                name=state.pending_project_name,
                style=chosen_style,
            )
            _clear_pending_project(state)
            imgui.close_current_popup()
    imgui.same_line()
    if imgui.button("Back##cancel_visual_style", ImVec2(86.0, 32.0)):
        _clear_pending_project(state)
        imgui.close_current_popup()

    imgui.end_popup()
    return event


def draw_project_launcher(state: LauncherState, width: float, height: float) -> LauncherEvent | None:
    panel_w = min(640.0, max(320.0, width - 48.0))
    panel_h = min(620.0, max(320.0, height - 48.0))
    imgui.set_cursor_pos_y(imgui.get_cursor_pos_y() + max(0.0, (height - panel_h) * 0.42))
    _center_cursor_for(panel_w)

    event: LauncherEvent | None = None
    imgui.begin_child("ProjectLauncher", ImVec2(panel_w, panel_h), True)
    imgui.text("Napkin Art")
    imgui.text_disabled("Select a project folder")
    imgui.separator()

    if imgui.button("Open folder##launcher_open_folder", ImVec2(150.0, 34.0)):
        selected = pick_project_folder()
        if selected is not None:
            event = LauncherEvent("choose", selected)
    imgui.same_line()
    if imgui.button("Create new project##launcher_create_project", ImVec2(166.0, 34.0)):
        state.creating_project = not state.creating_project
        state.pending_folder = None
        state.error = ""
    imgui.same_line()
    if imgui.button("Open sample project##launcher_open_sample", ImVec2(172.0, 34.0)):
        event = LauncherEvent("sample")

    if state.status:
        imgui.same_line()
        imgui.text_disabled(state.status)

    imgui.spacing()
    if imgui.button("Open storyboard sample##launcher_open_storyboard_sample", ImVec2(190.0, 32.0)):
        event = LauncherEvent("storyboard_sample")

    if state.error:
        imgui.spacing()
        imgui.push_style_color(imgui.Col_.text.value, (0.86, 0.25, 0.20, 1.0))
        imgui.text_wrapped(state.error)
        imgui.pop_style_color()

    pending_event = _pending_folder_panel(state, panel_w - 18.0)
    if pending_event is not None:
        event = pending_event

    new_project_event = _new_project_panel(state, panel_w - 18.0)
    if new_project_event is not None:
        event = new_project_event

    visual_style_event = _visual_style_dialog(state)
    if visual_style_event is not None:
        event = visual_style_event

    imgui.spacing()
    imgui.text("Recent projects")
    imgui.separator()
    if state.recent_projects:
        list_h = max(120.0, imgui.get_content_region_avail().y - 10.0)
        imgui.begin_child("RecentProjectList", ImVec2(panel_w - 18.0, list_h), False)
        for index, project in enumerate(state.recent_projects):
            row_event = _recent_project_row(project, index, panel_w - 28.0, 94.0)
            if row_event is not None:
                event = row_event
            imgui.spacing()
        imgui.end_child()
    else:
        _wrapped_muted("No recent projects yet. Open a folder or start with the sample project.", panel_w - 22.0)

    imgui.end_child()
    return event
