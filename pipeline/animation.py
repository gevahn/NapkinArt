from __future__ import annotations

import math
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image

from pipeline.animation_planning import (
    AnimationMotionPlan,
    explicit_motion_plan,
    generic_motion_plan,
)
from pipeline.image_backend import ImageProgress, ProgressCallback, emit_image_progress


ANIMATION_FPS = 12
MAX_ANIMATION_SECONDS = 5
DEFAULT_ANIMATION_SECONDS = 4
MAX_ANIMATION_DIMENSION = 512
MAX_GENERATED_KEYFRAMES = MAX_ANIMATION_SECONDS + 2
DEFAULT_MOTION_PROMPT = (
    "Locked camera. Preserve every face, expression, gaze, head position, body pose, hand, garment, prop, "
    "and the composition exactly. Animate only low-amplitude secondary details: a faint breeze moving a few "
    "loose hairs and nearby foliage, subtle breathing, slowly shifting dappled light, and tiny reflection "
    "changes. No blinking, head movement, limb movement, camera movement, new objects, or scene redesign."
)


@dataclass(frozen=True)
class AnimationJob:
    chapter_num: int
    chapter_folder: str
    vignette_index: int
    source_image_path: Path
    output_path: Path
    scene_prompt: str
    motion_prompt: str = DEFAULT_MOTION_PROMPT
    phase_guidance: tuple[str, ...] = ()
    identity_reference_paths: tuple[Path, ...] = ()
    identity_reference_labels: tuple[str, ...] = ()
    seed: int = 1
    duration_seconds: int = DEFAULT_ANIMATION_SECONDS
    fps: int = ANIMATION_FPS
    steps: int = 8


@dataclass(frozen=True)
class AnimationResult:
    chapter_num: int
    chapter_folder: str
    vignette_index: int
    output_path: Path
    duration_seconds: int
    fps: int
    frame_count: int
    generated_keyframes: int
    visual_keyframes: int = 0
    guidance_source: str = "generic"
    guidance_note: str = ""
    motion_plan: tuple[str, ...] = ()
    animation_prompt: str = ""


FrameGenerator = Callable[
    [str, int, Path, int, int, int, list[Path], list[str], ProgressCallback | None],
    Path,
]


def clamp_animation_duration(value: int) -> int:
    try:
        duration = int(value)
    except (TypeError, ValueError):
        duration = 1
    return max(1, min(duration, MAX_ANIMATION_SECONDS))


def clamp_animation_fps(value: int) -> int:
    try:
        fps = int(value)
    except (TypeError, ValueError):
        fps = ANIMATION_FPS
    return max(1, min(fps, ANIMATION_FPS))


def animation_generated_keyframe_count(duration_seconds: int) -> int:
    duration = clamp_animation_duration(duration_seconds)
    return min(MAX_GENERATED_KEYFRAMES, max(1, duration + 2))


def animation_frame_size(size: tuple[int, int], max_dimension: int = MAX_ANIMATION_DIMENSION) -> tuple[int, int]:
    width, height = (max(1, int(size[0])), max(1, int(size[1])))
    scale = min(1.0, float(max_dimension) / float(max(width, height)))
    width = max(64, int(math.floor(width * scale / 16.0)) * 16)
    height = max(64, int(math.floor(height * scale / 16.0)) * 16)
    return width, height


def animation_keyframe_prompt(
    scene_prompt: str,
    motion_prompt: str,
    index: int,
    total: int,
    *,
    phase_instruction: str = "",
    locked_elements: tuple[str, ...] = (),
) -> str:
    motion = " ".join(str(motion_prompt or DEFAULT_MOTION_PROMPT).split())
    scene = " ".join(str(scene_prompt or "").split())
    phase = " ".join(str(phase_instruction or "").split())
    locks = "; ".join(" ".join(str(item).split()) for item in locked_elements if str(item).strip())
    requested_state = phase or motion
    return (
        "Create one nearby mood-animation keyframe. The reference is the original identity, composition, camera, "
        "palette, and style anchor. "
        f"Exact cumulative state for this phase: {requested_state} "
        "This exact state is authoritative: do not render a later or peak state early, and do not add other "
        "semantic signs of the overall action. "
        f"Locked elements: {locks or 'camera, identity, anatomy, and every element not named in the requested motion.'} "
        "Change only the explicitly requested elements relative to the original reference. Preserve identity, anatomy, "
        "ground contact, clothing design, object design, and composition. Do not blink, add, remove, replace, "
        "redesign, or introduce any unrelated pose change. Avoid cuts, unrequested camera motion, text changes, "
        "and pose discontinuities. This is the outward half of a subtle "
        "oscillation; playback will reverse the keyframes to return smoothly to the original. "
        f"This is progressive half-cycle phase {index} of {total}; move only a fraction farther from the original. "
        f"Scene context: {scene}"
    ).strip()


def _normalize_explicit_plan(job: AnimationJob, phase_count: int) -> AnimationMotionPlan:
    supplied = explicit_motion_plan(job.motion_prompt, job.phase_guidance)
    fallback = generic_motion_plan(job.motion_prompt, phase_count)
    phases = tuple(
        supplied.phases[index] if index < len(supplied.phases) else fallback.phases[index]
        for index in range(phase_count)
    )
    return AnimationMotionPlan(
        summary=supplied.summary,
        locked_elements=supplied.locked_elements,
        phases=phases,
        source=supplied.source,
    )


def _motion_plan_for_job(
    job: AnimationJob,
    phase_count: int,
    progress_callback: ProgressCallback | None,
) -> tuple[AnimationMotionPlan, str]:
    if job.phase_guidance:
        return _normalize_explicit_plan(job, phase_count), ""
    return generic_motion_plan(job.motion_prompt, phase_count), ""


def _default_frame_generator(
    prompt: str,
    seed: int,
    output_path: Path,
    width: int,
    height: int,
    steps: int,
    reference_image_paths: list[Path],
    reference_image_labels: list[str],
    progress_callback: ProgressCallback | None,
) -> Path:
    from pipeline.generation import FLUX_REFERENCE_BACKEND_TYPES, generate_preview_to_file
    from pipeline.model_lifecycle import runtime_config as load_global_config

    config = load_global_config()
    if config.image_backend.type not in FLUX_REFERENCE_BACKEND_TYPES:
        raise RuntimeError(
            "Animate requires a FLUX.2 Klein image backend because it creates reference-anchored keyframes. "
            "Select Low or High image quality in Models, then try again."
        )
    return generate_preview_to_file(
        prompt,
        seed,
        output_path,
        width=width,
        height=height,
        steps=steps,
        reference_image_paths=reference_image_paths,
        reference_image_labels=reference_image_labels,
        progress_callback=progress_callback,
    )


def _flow_confidence(flow_forward, flow_backward, grid_x, grid_y):
    import cv2
    import numpy as np

    destination_x = grid_x + flow_forward[..., 0]
    destination_y = grid_y + flow_forward[..., 1]
    backward_x = cv2.remap(
        flow_backward[..., 0],
        destination_x,
        destination_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    backward_y = cv2.remap(
        flow_backward[..., 1],
        destination_x,
        destination_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    error = np.sqrt(
        (flow_forward[..., 0] + backward_x) ** 2 + (flow_forward[..., 1] + backward_y) ** 2
    )
    magnitude = np.sqrt(flow_forward[..., 0] ** 2 + flow_forward[..., 1] ** 2)
    tolerance = 1.5 + magnitude * 0.05
    confidence = np.exp(-error / tolerance)
    valid = (
        (destination_x >= 0)
        & (destination_x <= grid_x.shape[1] - 1)
        & (destination_y >= 0)
        & (destination_y <= grid_y.shape[0] - 1)
    )
    return (confidence * valid).astype(np.float32)


def _prepare_optical_flow_pair(left: Image.Image, right: Image.Image):
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Mood animation needs the CPU optical-flow dependency. Restart Napkin Art once so its managed "
            "environment can install opencv-python-headless."
        ) from exc

    left_array = np.asarray(left.convert("RGBA"), dtype=np.float32)
    right_array = np.asarray(right.convert("RGBA"), dtype=np.float32)
    left_gray = cv2.cvtColor(left_array[..., :3].astype(np.uint8), cv2.COLOR_RGB2GRAY)
    right_gray = cv2.cvtColor(right_array[..., :3].astype(np.uint8), cv2.COLOR_RGB2GRAY)
    flow_left_right = cv2.calcOpticalFlowFarneback(
        left_gray,
        right_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=21,
        iterations=3,
        poly_n=7,
        poly_sigma=1.5,
        flags=0,
    )
    flow_right_left = cv2.calcOpticalFlowFarneback(
        right_gray,
        left_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=21,
        iterations=3,
        poly_n=7,
        poly_sigma=1.5,
        flags=0,
    )
    height, width = left_gray.shape
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    left_confidence = _flow_confidence(flow_left_right, flow_right_left, grid_x, grid_y)
    right_confidence = _flow_confidence(flow_right_left, flow_left_right, grid_x, grid_y)
    return (
        cv2,
        np,
        left_array,
        right_array,
        flow_left_right,
        flow_right_left,
        left_confidence,
        right_confidence,
        grid_x,
        grid_y,
    )


def _render_optical_flow_pair(prepared, blend: float) -> Image.Image:
    (
        cv2,
        np,
        left_array,
        right_array,
        flow_left_right,
        flow_right_left,
        left_confidence,
        right_confidence,
        grid_x,
        grid_y,
    ) = prepared

    left_map_x = grid_x - float(blend) * flow_left_right[..., 0]
    left_map_y = grid_y - float(blend) * flow_left_right[..., 1]
    right_map_x = grid_x - float(1.0 - blend) * flow_right_left[..., 0]
    right_map_y = grid_y - float(1.0 - blend) * flow_right_left[..., 1]

    def remap(array, map_x, map_y):
        return cv2.remap(
            array,
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    warped_left = remap(left_array, left_map_x, left_map_y)
    warped_right = remap(right_array, right_map_x, right_map_y)
    warped_left_confidence = remap(left_confidence, left_map_x, left_map_y)
    warped_right_confidence = remap(right_confidence, right_map_x, right_map_y)
    left_weight = (1.0 - blend) * warped_left_confidence
    right_weight = blend * warped_right_confidence
    weight_sum = left_weight + right_weight
    flow_blend = (
        warped_left * left_weight[..., None] + warped_right * right_weight[..., None]
    ) / np.maximum(weight_sum[..., None], 1e-6)
    fallback = left_array * (1.0 - blend) + right_array * blend
    combined_confidence = np.clip(
        warped_left_confidence * (1.0 - blend) + warped_right_confidence * blend,
        0.0,
        1.0,
    )
    result = flow_blend * combined_confidence[..., None] + fallback * (1.0 - combined_confidence[..., None])
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8), mode="RGBA")


def _optical_flow_pair(left: Image.Image, right: Image.Image, blend: float) -> Image.Image:
    if blend <= 0.0:
        return left.copy()
    if blend >= 1.0:
        return right.copy()
    return _render_optical_flow_pair(_prepare_optical_flow_pair(left, right), blend)


def _interpolated_frames(
    keyframes: list[Image.Image],
    frame_count: int,
    progress_callback: ProgressCallback | None = None,
) -> list[Image.Image]:
    if not keyframes:
        raise ValueError("At least one animation keyframe is required")
    if frame_count <= 0:
        raise ValueError("Animation frame count must be positive")
    if len(keyframes) == 1:
        return [keyframes[0].copy() for _ in range(frame_count)]

    loop_keyframes = [frame.convert("RGBA") for frame in keyframes]
    loop_keyframes.append(loop_keyframes[0])
    segment_count = len(loop_keyframes) - 1
    frames: list[Image.Image] = []
    base_frames, extra_frames = divmod(frame_count, segment_count)
    for segment_index in range(segment_count):
        frames_in_segment = base_frames + (1 if segment_index < extra_frames else 0)
        left = loop_keyframes[segment_index]
        right = loop_keyframes[segment_index + 1]
        prepared_flow = None
        for frame_in_segment in range(frames_in_segment):
            blend = frame_in_segment / frames_in_segment
            if blend <= 0.0:
                frames.append(left.copy())
            else:
                if prepared_flow is None:
                    prepared_flow = _prepare_optical_flow_pair(left, right)
                frames.append(_render_optical_flow_pair(prepared_flow, blend))
            emit_image_progress(
                progress_callback,
                "animation_interpolate",
                "Applying CPU optical flow",
                current=len(frames),
                total=frame_count,
            )
    return frames


def _atomic_save_apng(frames: list[Image.Image], output_path: Path, fps: int) -> None:
    if not frames:
        raise ValueError("Animation has no frames to save")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f"{output_path.stem}.tmp-{uuid.uuid4().hex}{output_path.suffix}")
    frame_duration_ms = max(1, round(1000 / fps))
    try:
        frames[0].save(
            temp_path,
            format="PNG",
            save_all=True,
            append_images=frames[1:],
            duration=frame_duration_ms,
            loop=0,
            disposal=0,
            blend=0,
            optimize=False,
        )
        try:
            temp_path.replace(output_path)
        except OSError:
            shutil.copy2(temp_path, output_path)
            temp_path.unlink(missing_ok=True)
    finally:
        temp_path.unlink(missing_ok=True)


def generate_animation(
    job: AnimationJob,
    *,
    frame_generator: FrameGenerator | None = None,
    progress_callback: ProgressCallback | None = None,
) -> AnimationResult:
    source_path = Path(job.source_image_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Animation source image was not found: {source_path}")

    duration = clamp_animation_duration(job.duration_seconds)
    fps = clamp_animation_fps(job.fps)
    frame_count = duration * fps
    generated_keyframe_count = animation_generated_keyframe_count(duration)
    motion_plan, guidance_note = _motion_plan_for_job(job, generated_keyframe_count, progress_callback)
    generator = frame_generator or _default_frame_generator
    Path(job.output_path).parent.mkdir(parents=True, exist_ok=True)

    emit_image_progress(progress_callback, "animation_prepare", "Preparing animation", current=0, total=generated_keyframe_count)
    with Image.open(source_path) as source:
        source_frame = source.convert("RGBA")
    width, height = animation_frame_size(source_frame.size)
    source_frame = source_frame.resize((width, height), Image.Resampling.LANCZOS)
    identity_references: list[tuple[str, Path]] = []
    for index, raw_path in enumerate(job.identity_reference_paths):
        path = Path(raw_path)
        if not path.is_file():
            continue
        label = (
            job.identity_reference_labels[index]
            if index < len(job.identity_reference_labels) and job.identity_reference_labels[index].strip()
            else f"character {index + 1} identity reference portrait"
        )
        identity_references.append((label, path))

    # The source still is a generation anchor, not an animation frame. Keeping
    # it off the timeline prevents its unanimated lighting/mood from flashing
    # at the loop boundary.
    keyframes: list[Image.Image] = []
    with tempfile.TemporaryDirectory(prefix="napkin-art-animation-", dir=Path(job.output_path).parent) as temp_dir:
        temp_root = Path(temp_dir)
        reference_path = temp_root / "source.png"
        source_frame.convert("RGB").save(reference_path)
        for keyframe_index in range(1, generated_keyframe_count + 1):
            output_path = temp_root / f"keyframe_{keyframe_index:02d}.png"
            prompt = animation_keyframe_prompt(
                job.scene_prompt,
                job.motion_prompt,
                keyframe_index,
                generated_keyframe_count,
                phase_instruction=motion_plan.phases[keyframe_index - 1],
                locked_elements=motion_plan.locked_elements,
            )

            def keyframe_progress(progress: ImageProgress, index: int = keyframe_index) -> None:
                if progress.current is not None and progress.total:
                    current = (index - 1) * progress.total + progress.current
                    total = generated_keyframe_count * progress.total
                else:
                    current = index - 1
                    total = generated_keyframe_count
                emit_image_progress(
                    progress_callback,
                    "animation_keyframe",
                    f"Keyframe {index}/{generated_keyframe_count}: {progress.label}",
                    current=current,
                    total=total,
                    detail=progress.detail,
                )

            generator(
                prompt,
                max(1, int(job.seed)),
                output_path,
                width,
                height,
                max(1, int(job.steps)),
                [reference_path, *(path for _, path in identity_references)],
                [
                    "the original animation scene and composition anchor",
                    *(label for label, _ in identity_references),
                ],
                keyframe_progress,
            )
            with Image.open(output_path) as generated:
                keyframes.append(generated.convert("RGBA").resize((width, height), Image.Resampling.LANCZOS))
            emit_image_progress(
                progress_callback,
                "animation_keyframe",
                f"Generated keyframe {keyframe_index}/{generated_keyframe_count}",
                current=keyframe_index,
                total=generated_keyframe_count,
            )

    # A palindromic timeline closes subtle mood motion reliably without asking
    # the image model to rediscover the exact source frame at the loop boundary.
    keyframes.extend(frame.copy() for frame in reversed(keyframes[1:-1]))
    visual_keyframe_count = len(keyframes)

    emit_image_progress(progress_callback, "animation_interpolate", "Interpolating animation", current=0, total=frame_count)
    frames = _interpolated_frames(keyframes, frame_count, progress_callback=progress_callback)
    emit_image_progress(
        progress_callback,
        "animation_save",
        f"Saving {frame_count} frames",
        current=frame_count,
        total=frame_count,
    )
    _atomic_save_apng(frames, Path(job.output_path), fps)
    emit_image_progress(progress_callback, "animation_done", "Animation saved", current=frame_count, total=frame_count)
    return AnimationResult(
        chapter_num=job.chapter_num,
        chapter_folder=job.chapter_folder,
        vignette_index=job.vignette_index,
        output_path=Path(job.output_path),
        duration_seconds=duration,
        fps=fps,
        frame_count=frame_count,
        generated_keyframes=generated_keyframe_count,
        visual_keyframes=visual_keyframe_count,
        guidance_source=motion_plan.source,
        guidance_note=guidance_note,
        motion_plan=motion_plan.phases,
        animation_prompt=motion_plan.summary,
    )
