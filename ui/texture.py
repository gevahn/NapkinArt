from __future__ import annotations

import bisect
import time
from dataclasses import dataclass
from pathlib import Path

from imgui_bundle import ImVec2, imgui
from OpenGL import GL
from PIL import Image


@dataclass
class Texture:
    texture_id: int
    width: int
    height: int
    source_path: Path
    loaded_mtime_ns: int = 0


@dataclass
class AnimatedTexture:
    texture_id: int
    width: int
    height: int
    source_path: Path
    frames: list[bytes]
    frame_end_times_ms: list[int]
    total_duration_ms: int
    loaded_mtime_ns: int = 0
    current_frame: int = 0
    started_at: float = 0.0


def _create_gl_texture(width: int, height: int, pixels: bytes) -> int:
    texture_id = GL.glGenTextures(1)
    GL.glBindTexture(GL.GL_TEXTURE_2D, texture_id)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
    GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
    GL.glTexImage2D(
        GL.GL_TEXTURE_2D,
        0,
        GL.GL_RGBA,
        width,
        height,
        0,
        GL.GL_RGBA,
        GL.GL_UNSIGNED_BYTE,
        pixels,
    )
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    return int(texture_id)


def load_texture(path: Path) -> Texture:
    loaded_mtime_ns = path.stat().st_mtime_ns
    with Image.open(path) as source:
        image = source.convert("RGBA")
    width, height = image.size
    texture_id = _create_gl_texture(width, height, image.tobytes())
    return Texture(
        texture_id=int(texture_id),
        width=width,
        height=height,
        source_path=path,
        loaded_mtime_ns=loaded_mtime_ns,
    )


def load_animated_texture(path: Path) -> AnimatedTexture:
    loaded_mtime_ns = path.stat().st_mtime_ns
    frames: list[bytes] = []
    frame_end_times_ms: list[int] = []
    elapsed_ms = 0
    with Image.open(path) as source:
        frame_count = int(getattr(source, "n_frames", 1))
        if frame_count <= 1:
            raise ValueError(f"Animation contains only one frame: {path}")
        width, height = source.size
        for frame_index in range(frame_count):
            source.seek(frame_index)
            frame = source.convert("RGBA")
            if frame.size != (width, height):
                frame = frame.resize((width, height), Image.Resampling.LANCZOS)
            frames.append(frame.tobytes())
            elapsed_ms += max(1, int(source.info.get("duration", 83)))
            frame_end_times_ms.append(elapsed_ms)
    texture_id = _create_gl_texture(width, height, frames[0])
    return AnimatedTexture(
        texture_id=texture_id,
        width=width,
        height=height,
        source_path=path,
        frames=frames,
        frame_end_times_ms=frame_end_times_ms,
        total_duration_ms=max(1, elapsed_ms),
        loaded_mtime_ns=loaded_mtime_ns,
        started_at=time.monotonic(),
    )


def advance_animated_texture(texture: AnimatedTexture, now: float | None = None) -> None:
    if not texture.frames or texture.texture_id <= 0:
        return
    elapsed_ms = int(((now if now is not None else time.monotonic()) - texture.started_at) * 1000)
    position_ms = elapsed_ms % texture.total_duration_ms
    frame_index = min(len(texture.frames) - 1, bisect.bisect_right(texture.frame_end_times_ms, position_ms))
    if frame_index == texture.current_frame:
        return
    GL.glBindTexture(GL.GL_TEXTURE_2D, texture.texture_id)
    GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
    GL.glTexSubImage2D(
        GL.GL_TEXTURE_2D,
        0,
        0,
        0,
        texture.width,
        texture.height,
        GL.GL_RGBA,
        GL.GL_UNSIGNED_BYTE,
        texture.frames[frame_index],
    )
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    texture.current_frame = frame_index


def release_texture(texture: Texture | AnimatedTexture | None) -> None:
    if texture is None or texture.texture_id <= 0:
        return
    try:
        GL.glDeleteTextures([int(texture.texture_id)])
    except Exception:
        return
    texture.texture_id = 0


def display_texture(texture: Texture | AnimatedTexture, max_size: ImVec2) -> None:
    scale = min(max_size.x / texture.width, max_size.y / texture.height)
    width = texture.width * scale
    height = texture.height * scale
    imgui.image(texture.texture_id, ImVec2(width, height))


def texture_display_size(texture: Texture | AnimatedTexture, max_size: ImVec2) -> ImVec2:
    scale = min(max_size.x / texture.width, max_size.y / texture.height)
    return ImVec2(texture.width * scale, texture.height * scale)
