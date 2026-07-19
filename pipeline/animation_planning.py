from __future__ import annotations

from dataclasses import dataclass
from typing import Any


DEFAULT_LOCKED_ELEMENTS = (
    "camera and framing",
    "identity and every unrequested facial feature",
    "head position, eyes, eyebrows, and gaze unless explicitly requested",
    "hands and held props unless the requested motion explicitly moves them",
    "feet, ground contact, and overall body placement",
    "clothing design and silhouette",
    "global exposure, palette, and art style",
)


MOTION_PLAN_SYSTEM = """
You are a motion director writing cumulative still-image edit instructions for FLUX.

The images form only the outward half of a loop. Playback reverses them for the return half. Each phase must
describe the complete visible state at that instant, not merely say that something is moving. Spread every
requested articulated action across multiple phases: early, middle, and peak states. A hand, limb, head, or prop
must never jump directly to its final position. Keep unrequested anatomy and props fixed. Favor a few coherent,
observable changes over many vague ones.

Every phase is sent to the image model by itself. Make each phase fully self-contained: repeat the exact screen
direction, position, amplitude limit, and locked elements that matter. Never rely on words such as "continues,"
"further," "more," "remains," or "gradually" without restating the concrete absolute state. The summary must
preserve every explicit direction, amplitude limit, and important lock from the user request.

Describe static visual evidence that an image editor can render. For breathing, use cumulative chest rise and
expansion plus minimal mouth opening: progress from chest low and mouth closed, through chest rising and lips
parting, to chest high with lips only slightly parted at the peak. Never request a wide or fully open mouth unless
the user explicitly asks for that exact expression. Keep the eyes, eyebrows, head, pelvis, hands, and props fixed. Do not
describe clothing or fabric deformation unless the user explicitly requests it. For wind, specify the direction
and progressively displaced hair, fabric edges, foliage, smoke, or rain. Lighting may
shift locally when requested, but global exposure and color grade must remain stable. Do not request cuts, new
objects, camera motion, or a scene redesign unless the user explicitly asks for that camera motion.
""".strip()


@dataclass(frozen=True)
class AnimationMotionPlan:
    summary: str
    locked_elements: tuple[str, ...]
    phases: tuple[str, ...]
    source: str = "generic"


def _clean_text(value: object, max_words: int = 80) -> str:
    cleaned = " ".join(str(value or "").strip().split())
    words = cleaned.split()
    if len(words) > max_words:
        cleaned = " ".join(words[:max_words]).rstrip(" ,;:")
    return cleaned


def _phase_count(value: int) -> int:
    try:
        return max(1, min(8, int(value)))
    except (TypeError, ValueError):
        return 1


def generic_motion_plan(motion_direction: str, phase_count: int) -> AnimationMotionPlan:
    total = _phase_count(phase_count)
    direction = _clean_text(motion_direction, 120) or "Subtle secondary mood motion"
    phases = []
    for index in range(1, total + 1):
        percentage = round(index * 100 / total)
        phases.append(
            f"Requested motion: {direction}. Cumulative outward state at about {percentage}% of the requested "
            "peak motion. Advance every "
            "requested moving detail only to this fraction of its final displacement, with a visibly continuous "
            "trajectory from the preceding state. Hold every unrequested subject part and object at its original "
            "position."
        )
    return AnimationMotionPlan(
        summary=direction,
        locked_elements=DEFAULT_LOCKED_ELEMENTS,
        phases=tuple(phases),
        source="generic",
    )


def explicit_motion_plan(
    motion_direction: str,
    phases: list[str] | tuple[str, ...],
    *,
    locked_elements: list[str] | tuple[str, ...] = DEFAULT_LOCKED_ELEMENTS,
    source: str = "manual",
) -> AnimationMotionPlan:
    cleaned_phases = tuple(_clean_text(phase) for phase in phases if _clean_text(phase))
    if not cleaned_phases:
        raise ValueError("A guided animation plan needs at least one phase")
    cleaned_locks = tuple(dict.fromkeys(_clean_text(item, 24) for item in locked_elements if _clean_text(item, 24)))
    return AnimationMotionPlan(
        summary=_clean_text(motion_direction, 120) or "Guided mood motion",
        locked_elements=cleaned_locks or DEFAULT_LOCKED_ELEMENTS,
        phases=cleaned_phases,
        source=source,
    )


def _coerce_llm_phases(payload: dict[str, Any], phase_count: int) -> tuple[str, ...]:
    total = _phase_count(phase_count)
    indexed: dict[int, str] = {}
    raw_phases = payload.get("phases")
    if isinstance(raw_phases, list):
        for fallback_index, item in enumerate(raw_phases, start=1):
            if isinstance(item, dict):
                try:
                    index = int(item.get("index", fallback_index))
                except (TypeError, ValueError):
                    index = fallback_index
                instruction = _clean_text(
                    item.get("visible_state") or item.get("instruction") or item.get("state"),
                    90,
                )
            else:
                index = fallback_index
                instruction = _clean_text(item, 90)
            if 1 <= index <= total and instruction:
                indexed[index] = instruction
    if not indexed:
        raise ValueError("The prompt-writing LLM did not return any usable animation phases")

    fallback = generic_motion_plan(str(payload.get("summary") or ""), total)
    return tuple(indexed.get(index, fallback.phases[index - 1]) for index in range(1, total + 1))


def motion_plan_with_llm(
    scene_prompt: str,
    motion_direction: str,
    phase_count: int,
    *,
    llm: object | None = None,
) -> AnimationMotionPlan:
    total = _phase_count(phase_count)
    if llm is None:
        from pipeline.llm import cached_text_llm
        from pipeline.model_lifecycle import runtime_config as load_global_config

        llm = cached_text_llm(load_global_config().llm)

    schema = {
        "summary": "one concise sentence describing the complete outward-half motion",
        "locked_elements": ["short descriptions of scene elements that must remain fixed"],
        "phases": [
            {
                "index": 1,
                "visible_state": "cumulative still-image state for this numbered phase",
            }
        ],
    }
    prompt = (
        f"Scene:\n{_clean_text(scene_prompt, 220)}\n\n"
        f"User motion direction:\n{_clean_text(motion_direction, 160)}\n\n"
        f"Write exactly {total} cumulative outward-half keyframe states. Phase 1 must be a small but visible "
        f"departure from the source; phase {total} is the peak. Distribute articulated movement across at least "
        "three states whenever possible. Write every phase as if no other motion prompt will be visible. Every "
        "phase must repeat the relevant fixed-body constraints, exact screen direction, and where each moving "
        "detail is now."
    )
    complete_json = getattr(llm, "complete_json", None)
    if not callable(complete_json):
        raise TypeError("Animation planning requires an LLM with complete_json support")
    payload = complete_json(
        prompt=prompt,
        system_prompt=MOTION_PLAN_SYSTEM,
        schema=schema,
        max_tokens=max(700, total * 180),
    )
    if not isinstance(payload, dict):
        raise ValueError("The prompt-writing LLM returned an invalid animation plan")

    phases = _coerce_llm_phases(payload, total)
    raw_locks = payload.get("locked_elements")
    llm_locks = []
    if isinstance(raw_locks, list):
        llm_locks = [_clean_text(item, 24) for item in raw_locks]
    locks = tuple(dict.fromkeys([*DEFAULT_LOCKED_ELEMENTS, *(item for item in llm_locks if item)]))
    return AnimationMotionPlan(
        summary=_clean_text(payload.get("summary"), 120) or _clean_text(motion_direction, 120),
        locked_elements=locks,
        phases=phases,
        source="llm",
    )
