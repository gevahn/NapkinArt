from __future__ import annotations

import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bible.bible import Bible, Character, Location, WorldSetting
from bible.lora_registry import LoraEntry, compute_sha256, save_registry
from bible.project import init_project_folder
from models.config import (
    SHARED_FLUX2_QWEN_IMAGE_BACKEND,
    SHARED_FLUX2_QWEN_LLM_BACKEND,
    GlobalConfig,
    ImageBackendConfig,
    LlmConfig,
)
from pipeline import llm as llm_module
from pipeline.preview_pipeline import (
    PreviewTextBatchRequest,
    _coerce_batch_scene_payloads,
    _format_text_eta,
    _text_progress_metrics_suffix,
    bible_context_for_scene,
    bible_prompt_terms,
    blurb_to_fallback_prompt,
    image_generation_requires_text_llm_release,
    is_usable_image_prompt,
    is_usable_scene_blurb,
    is_preservable_scene_blurb,
    merge_prompt_with_bible_context,
    normalize_negative_prompt,
    normalize_image_prompt,
    normalize_flux_prompt_prose,
    prepare_preview_text_batch,
    prompt_llm_requires_image_backend_release,
    preview_llm_cache_is_loaded,
    remove_desired_terms_from_negative_prompt,
    run_preview_pipeline,
    scene_continuity_prose,
    scene_aspect_ratio_from_prompt,
    scene_resolution_for_aspect,
    strengthen_prompt_style,
    style_anchor_terms,
    style_contract_prose,
    synthesize_preview_text_batch_with_llm,
    synthesize_negative_prompt_with_llm,
    synthesize_prompt_with_llm,
)


class BlurbTranslationTests(unittest.TestCase):
    def test_scene_payload_flattens_list_fields_before_flux_prompting(self) -> None:
        payloads = _coerce_batch_scene_payloads(
            {
                "scenes": [
                    {
                        "index": 0,
                        "aspect_ratio": "portrait",
                        "blurb": ["Victor bends over the workbench.", "The apparatus begins to glow."],
                        "positive_prompt": [
                            "Victor bends over a crowded workbench",
                            "blue electrical light silhouettes his hands",
                        ],
                        "animation_prompt": ["Keep the camera fixed", "pulse the blue light gently"],
                    }
                ]
            }
        )

        result = payloads[0]
        self.assertIn("Victor bends over the workbench", result["blurb"])
        self.assertIn("blue electrical light", result["positive_prompt"])
        self.assertNotIn("[", result["positive_prompt"])
        self.assertNotIn("'", result["positive_prompt"])
        self.assertIn("pulse the blue light gently", result["animation_prompt"])

    def test_text_progress_metrics_include_rate_and_upper_bound_eta(self) -> None:
        self.assertEqual(_format_text_eta(75.2), "1m 16s")
        self.assertEqual(
            _text_progress_metrics_suffix(240, 10.0, 120),
            " - 24.0 tok/s - ETA up to 5s",
        )
        self.assertEqual(_text_progress_metrics_suffix(0, 10.0, 120), "")

    def test_paired_shared_qwen_never_requires_text_image_eviction(self) -> None:
        llm = LlmConfig(
            backend=SHARED_FLUX2_QWEN_LLM_BACKEND,
            model_path="shared-components",
        )
        image = ImageBackendConfig(
            type=SHARED_FLUX2_QWEN_IMAGE_BACKEND,
            model_path="base-model",
            transformer_path="shared-components",
        )

        self.assertFalse(prompt_llm_requires_image_backend_release(llm, image))
        self.assertFalse(image_generation_requires_text_llm_release(llm, image))

    def _frankenstein_bible(self) -> Bible:
        return Bible(
            world_setting=WorldSetting(
                prose_card="A literary European family chronicle.",
                period="early nineteenth-century Europe",
                geography="Geneva, Naples, Lake of Como",
                visual_tone="painterly, humane, composed",
                art_style="painterly literary illustration style",
                palette="muted greens, lake blues, warm candlelit browns",
            ),
            locations={
                "naples": Location(
                    id="naples",
                    display_name="Naples",
                    type="city",
                    physical="Victor's birthplace during the family's travels.",
                    prompt_tokens="Naples, warm Italian city, infancy, family travel",
                )
            },
        )

    def test_preserved_blurb_drives_prompt_synthesis(self) -> None:
        passage = "A woman stands in the hallway."
        edited_blurb = "She looks tense in a dusky hallway with one hand on the doorframe."

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "preview.png"
            with (
                patch("pipeline.preview_pipeline.generate_preview_to_file") as generate,
                patch("pipeline.preview_pipeline.synthesize_blurb_with_llm") as synthesize_blurb,
                patch(
                    "pipeline.preview_pipeline.synthesize_prompt_with_llm",
                    return_value=(
                        "tense woman in a dusk hallway, painterly literary illustration, "
                        "soft natural light, historical clothing"
                    ),
                ) as synthesize_prompt,
                patch(
                    "pipeline.preview_pipeline.synthesize_negative_prompt_with_llm",
                    return_value="bright daylight, empty hallway",
                ) as synthesize_negative,
            ):
                _, prompt, blurb, negative_prompt = run_preview_pipeline(
                    passage=passage,
                    fallback_prompt="woman in hallway, painterly illustration, soft light",
                    seed=1,
                    output_path=output_path,
                    use_llm=True,
                    scene_blurb=edited_blurb,
                )

        synthesize_blurb.assert_not_called()
        synthesize_prompt.assert_called_once()
        synthesize_negative.assert_not_called()
        self.assertEqual(blurb, edited_blurb)
        self.assertIn("dusk hallway", prompt)
        self.assertEqual(negative_prompt, "")
        self.assertEqual(generate.call_args.kwargs["negative_prompt"], "")

    def test_preview_llm_cache_reports_shared_text_llm_residency(self) -> None:
        class FakeLoadedLLM:
            is_loaded = True

            def unload(self) -> None:
                pass

        config = LlmConfig(backend="llama_cpp", model_path="model-a.gguf", n_ctx=4096, n_gpu_layers=-1)
        other = LlmConfig(backend="llama_cpp", model_path="model-b.gguf", n_ctx=4096, n_gpu_layers=-1)
        old_llm = llm_module._CACHED_TEXT_LLM
        old_signature = llm_module._CACHED_TEXT_LLM_SIGNATURE
        try:
            llm_module._CACHED_TEXT_LLM = FakeLoadedLLM()  # type: ignore[assignment]
            llm_module._CACHED_TEXT_LLM_SIGNATURE = llm_module.llm_signature(config)

            self.assertTrue(preview_llm_cache_is_loaded())
            self.assertTrue(preview_llm_cache_is_loaded(config))
            self.assertFalse(preview_llm_cache_is_loaded(other))
        finally:
            llm_module._CACHED_TEXT_LLM = old_llm
            llm_module._CACHED_TEXT_LLM_SIGNATURE = old_signature

    def test_bible_context_reaches_llm_prompt_and_final_prompt(self) -> None:
        passage = "I was born at Naples, and as an infant accompanied my parents in their rambles."
        bible = self._frankenstein_bible()

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "preview.png"
            with (
                patch("pipeline.preview_pipeline.generate_preview_to_file"),
                patch(
                    "pipeline.preview_pipeline.synthesize_prompt_with_llm",
                    return_value=(
                        "smiling family stroll, modern city street, denim jacket, warm sunlight, "
                        "tender embrace, gentle composition"
                    ),
                ) as synthesize_prompt,
                patch("pipeline.preview_pipeline.synthesize_negative_prompt_with_llm", return_value="modern clothing"),
            ):
                _, prompt, _, _ = run_preview_pipeline(
                    passage=passage,
                    fallback_prompt="child with parents, warm sunlight, family stroll",
                    seed=1,
                    output_path=output_path,
                    use_llm=True,
                    scene_blurb="A child is carried by affectionate parents in Italy.",
                    bible=bible,
                )

        bible_context = synthesize_prompt.call_args.kwargs.get("bible_context") or synthesize_prompt.call_args.args[2]
        self.assertIn("early nineteenth-century Europe", bible_context)
        self.assertIn("Naples", bible_context)
        self.assertIn("early nineteenth-century Europe", prompt)
        self.assertIn("Naples", prompt)
        self.assertIn("faithful to early nineteenth-century Europe", prompt)
        self.assertNotIn("modern city street", prompt)
        self.assertNotIn("denim jacket", prompt)

    def test_prompt_synthesis_requests_active_scene_direction(self) -> None:
        class FakeLLM:
            def __init__(self) -> None:
                self.prompt = ""
                self.system_prompt = ""
                self.max_tokens = 0
                self.temperature = 0.0

            def complete(
                self,
                prompt: str,
                system_prompt: str = "",
                max_tokens: int = 512,
                temperature: float = 0.2,
            ) -> str:
                self.prompt = prompt
                self.system_prompt = system_prompt
                self.max_tokens = max_tokens
                self.temperature = temperature
                return (
                    "Victor leans over a candlelit worktable arranging brass instruments, "
                    "one hand gripping a notebook, tense posture, early nineteenth-century Geneva study, "
                    "period waistcoat and rolled sleeves, storm light at the window, painterly framing"
                )

        llm = FakeLLM()

        prompt = synthesize_prompt_with_llm(
            passage="He pursued nature to her hiding places.",
            scene_blurb="Victor works feverishly in his study while a storm gathers outside.",
            bible_context="World: early nineteenth-century Europe; palette: warm candlelit browns",
            llm=llm,
            illustration_directions="Focus on action and the physical strain in Victor's posture.",
        )

        self.assertIn("leans over", prompt)
        self.assertIn("roughly 120 words", llm.system_prompt)
        self.assertIn("canonical subject", llm.system_prompt)
        self.assertIn("Open with the main visible subject and active verb", llm.prompt)
        self.assertIn("portrait-oriented 3:4 canvas", llm.prompt)
        self.assertIn("landscape-oriented 4:3 canvas", llm.prompt)
        self.assertIn("canonical subject name", llm.prompt)
        self.assertIn("Do not inventory every limb", llm.prompt)
        self.assertIn("Omit generic anatomy safeguards", llm.prompt)
        self.assertIn("Use period context to choose concrete clothing", llm.prompt)
        self.assertIn("Do not state the project art style, global palette, or visual tone", llm.prompt)
        self.assertIn("Do not restate the project art style, global palette, visual tone, or period label", llm.system_prompt)
        self.assertNotIn("text-bearing object is present", llm.prompt)
        self.assertNotIn("assign every limb to its owner", llm.prompt)
        self.assertIn("Optional illustration directions (emphasis only)", llm.prompt)
        self.assertIn("Focus on action and the physical strain", llm.prompt)
        self.assertLessEqual(llm.max_tokens, 360)
        self.assertGreater(llm.temperature, 0.15)

    def test_prompt_synthesis_only_mentions_blank_surfaces_for_text_bearing_scenes(self) -> None:
        class FakeLLM:
            def __init__(self) -> None:
                self.prompts: list[str] = []

            def complete(self, prompt: str, **_kwargs) -> str:
                self.prompts.append(prompt)
                return '{"positive_prompt":"A concise painterly scene with warm light.","animation_prompt":""}'

        llm = FakeLLM()
        synthesize_prompt_with_llm("Sophie crosses the empty courtyard.", llm=llm)
        synthesize_prompt_with_llm("Sophie opens the letter beside the window.", llm=llm)

        self.assertNotIn("text-bearing object is present", llm.prompts[0])
        self.assertIn("text-bearing object is present", llm.prompts[1])
        self.assertIn("blank, decorative, or unreadable", llm.prompts[1])

    def test_negative_prompt_synthesis_requests_scene_contradictions(self) -> None:
        class FakeLLM:
            def __init__(self) -> None:
                self.prompt = ""
                self.system_prompt = ""

            def complete(
                self,
                prompt: str,
                system_prompt: str = "",
                max_tokens: int = 512,
                temperature: float = 0.2,
            ) -> str:
                self.prompt = prompt
                self.system_prompt = system_prompt
                return "standing, walking, modern clothing, watermark, blurry"

        llm = FakeLLM()

        negative = synthesize_negative_prompt_with_llm(
            passage="She sat beside the fire.",
            positive_prompt="woman sitting beside the hearth, folded hands, candlelit room",
            scene_blurb="A woman sits beside the hearth with folded hands.",
            bible_context="World: early nineteenth-century Europe",
            llm=llm,
        )

        self.assertIn("standing", negative)
        self.assertIn("walking", negative)
        self.assertIn("modern clothing", negative)
        self.assertNotIn("watermark", negative)
        self.assertNotIn("blurry", negative)
        self.assertIn("wrong pose", llm.system_prompt)
        self.assertIn("incorrect limb ownership", llm.system_prompt)
        self.assertIn("three to six concrete malformed-body", llm.prompt)
        self.assertIn("for a seated subject, standing or walking may be useful", llm.prompt)

    def test_single_scene_llm_emits_image_and_animation_prompts_together(self) -> None:
        class FakeLLM:
            calls = 0

            def complete(self, **_kwargs) -> str:
                self.calls += 1
                return (
                    '{"positive_prompt":"A woman listens beside a candlelit door in profile.",'
                    '"animation_prompt":"Keep her head and hand fixed; move only the flame a few pixels '
                    'toward screen-right and let its local light shift faintly across the door."}'
                )

        llm = FakeLLM()
        prompt = synthesize_prompt_with_llm(
            "She listened beside the door.",
            scene_blurb="A woman listens beside a candlelit door.",
            llm=llm,
        )

        self.assertEqual(llm.calls, 1)
        self.assertIn("woman listens", prompt.lower())
        self.assertIn("head and hand fixed", prompt.animation_prompt)

    def test_batch_scene_text_synthesis_requests_all_scene_fields(self) -> None:
        class FakeLLM:
            def __init__(self) -> None:
                self.prompt = ""
                self.system_prompt = ""
                self.max_tokens = 0
                self.temperature = 0.0

            def complete(
                self,
                prompt: str,
                system_prompt: str = "",
                max_tokens: int = 512,
                temperature: float = 0.2,
            ) -> str:
                self.prompt = prompt
                self.system_prompt = system_prompt
                self.max_tokens = max_tokens
                self.temperature = temperature
                return (
                    '{"scenes": ['
                    '{"index": 0, "blurb": "A woman waits by a candlelit door.", '
                    '"positive_prompt": "woman waiting by a candlelit door, one hand on the latch, '
                    'historical dress, tense posture, soft window light, painterly literary illustration", '
                    '"animation_prompt": "Keep her hand and head fixed; move only the candle flame slightly '
                    'toward screen-right and let its local light drift faintly across the door.", '
                    '"negative_prompt": "empty hallway, modern clothing"}'
                    "]}"
                )

        llm = FakeLLM()
        requests = [
            PreviewTextBatchRequest(
                index=0,
                passage="She stood beside the door and listened.",
                fallback_prompt="woman by door, painterly illustration",
                illustration_directions="Focus on mood and the narrow setting.",
            )
        ]

        payloads = synthesize_preview_text_batch_with_llm(requests, bible=self._frankenstein_bible(), llm=llm)

        self.assertIn(0, payloads)
        self.assertIn("woman waiting", payloads[0]["positive_prompt"])
        self.assertIn("hand and head fixed", payloads[0]["animation_prompt"])
        self.assertEqual(payloads[0]["negative_prompt"], "")
        self.assertIn("Silently analyze each scene", llm.system_prompt)
        self.assertIn("Never append generic anatomy safeguards", llm.system_prompt)
        self.assertIn("canonical subject", llm.system_prompt)
        self.assertIn("two or three coherent low-amplitude motion channels", llm.system_prompt)
        self.assertIn("Return one complete entry for every exact input index", llm.prompt)
        self.assertIn("Scene index: 0", llm.prompt)
        self.assertIn("positive_prompt", llm.prompt)
        self.assertIn("aspect_ratio", llm.prompt)
        self.assertIn("exactly portrait or landscape", llm.prompt)
        self.assertIn("Scene Bible continuity", llm.prompt)
        self.assertIn("Optional illustration directions (emphasis only", llm.prompt)
        self.assertIn("Focus on mood and the narrow setting.", llm.prompt)
        self.assertEqual(llm.max_tokens, 384)

    def test_batch_scene_text_renders_once_with_required_setting_and_blocking(self) -> None:
        class PlanningLLM:
            def __init__(self) -> None:
                self.calls = 0
                self.prompts: list[str] = []
                self.system_prompts: list[str] = []

            def complete(
                self,
                prompt: str,
                system_prompt: str = "",
                max_tokens: int = 512,
                temperature: float = 0.2,
            ) -> str:
                self.calls += 1
                self.prompts.append(prompt)
                self.system_prompts.append(system_prompt)
                return (
                    '{"scenes":[{"index":0,"aspect_ratio":"portrait",'
                    '"blurb":"A tense woman reaches for a door in a narrow stone hallway of a Geneva townhouse.",'
                    '"positive_prompt":"A tense woman reaches for a door in a narrow stone hallway of a Geneva '
                    'townhouse, seen from a shoulder-height three-quarter view in a medium side shot. She stands in the right '
                    'midground facing left while the doorframe fills the left foreground; her left hand grips the '
                    'latch and her right hand hangs at her side.","animation_prompt":"The candle flame leans a few '
                    'pixels screen-right while its local light shifts faintly across the door."}]}'
                )

        llm = PlanningLLM()
        payloads = synthesize_preview_text_batch_with_llm(
            [
                PreviewTextBatchRequest(
                    index=0,
                    passage="She stood beside the door and listened.",
                    fallback_prompt="woman by door, painterly illustration",
                )
            ],
            bible=self._frankenstein_bible(),
            llm=llm,
        )

        self.assertEqual(llm.calls, 1)
        self.assertIn("never emit the analysis", llm.system_prompts[0])
        self.assertIn("Scene Bible continuity", llm.prompts[0])
        self.assertNotIn("art style:", llm.prompts[0])
        self.assertNotIn("palette:", llm.prompts[0])
        self.assertIn("Geneva townhouse", payloads[0]["positive_prompt"])
        self.assertIn("stone hallway", payloads[0]["positive_prompt"])
        self.assertIn("Geneva townhouse", payloads[0]["blurb"])
        self.assertEqual(payloads[0]["aspect_ratio"], "portrait")
        self.assertIn("portrait-oriented 3:4 canvas", payloads[0]["positive_prompt"])
        self.assertIn("three-quarter view", payloads[0]["positive_prompt"])
        self.assertIn("right midground", payloads[0]["positive_prompt"])
        self.assertIn("left foreground", payloads[0]["positive_prompt"])

    def test_scene_aspect_uses_clean_scaled_flux_buckets(self) -> None:
        portrait = scene_resolution_for_aspect(512, 512, "portrait")
        landscape = scene_resolution_for_aspect(512, 512, "landscape")

        self.assertEqual(portrait, (480, 640))
        self.assertEqual(landscape, (640, 480))
        self.assertEqual(scene_resolution_for_aspect(512, 512, "square"), (512, 512))
        self.assertEqual(scene_aspect_ratio_from_prompt("A figure on a portrait-oriented 3:4 canvas."), "portrait")

    def test_preview_pipeline_sends_llm_orientation_as_flux_dimensions(self) -> None:
        prompt = (
            "A lone woman stands in a narrow hall in full-body view on a portrait-oriented 3:4 canvas. "
            "Her left hand touches the wall while her right hand rests at her side, painterly light and composition."
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch("pipeline.preview_pipeline.prepare_preview_text") as prepare,
                patch("pipeline.preview_pipeline.generate_preview_to_file") as generate,
                patch("pipeline.preview_pipeline.image_generation_requires_text_llm_release", return_value=False),
                patch("pipeline.portrait.missing_character_portraits", return_value=[]),
                patch("pipeline.portrait.resolve_character_portraits", return_value=[]),
            ):
                from pipeline.preview_pipeline import PreviewText

                prepare.return_value = PreviewText(prompt, "A woman stands in a hall.", "", [], "portrait")
                run_preview_pipeline(
                    passage="She waited in the hall.",
                    fallback_prompt="woman in hall, painterly illustration",
                    seed=1,
                    output_path=Path(temp_dir) / "preview.png",
                    width=512,
                    height=512,
                )

        self.assertEqual(generate.call_args.kwargs["width"], 480)
        self.assertEqual(generate.call_args.kwargs["height"], 640)

    def test_batch_scene_text_rejects_copied_schema_placeholders(self) -> None:
        class FakeLLM:
            def complete(
                self,
                prompt: str,
                system_prompt: str = "",
                max_tokens: int = 512,
                temperature: float = 0.2,
            ) -> str:
                return (
                    '{"scenes": [{"index": 0, '
                    '"blurb": "One or two natural prose sentences describing the visible illustrated moment.", '
                    '"positive_prompt": "Cohesive prose describing subject, exact pose and limb placement, '
                    'spatial relationships, setting, light, composition, and art style", '
                    '"negative_prompt": "wrong pose, wrong period, wrong setting"}]}'
                )

        payloads = synthesize_preview_text_batch_with_llm(
            [
                PreviewTextBatchRequest(
                    index=0,
                    passage="She stood beside the door and listened.",
                    fallback_prompt="woman by door, painterly illustration",
                )
            ],
            llm=FakeLLM(),
        )

        self.assertEqual(payloads, {})

    def test_prepare_preview_text_batch_uses_one_llm_call_for_multiple_scenes(self) -> None:
        class FakeLLM:
            def __init__(self) -> None:
                self.calls = 0

            def complete(
                self,
                prompt: str,
                system_prompt: str = "",
                max_tokens: int = 512,
                temperature: float = 0.2,
                progress_callback=None,
            ) -> str:
                self.calls += 1
                if progress_callback is not None:
                    progress_callback(0, max_tokens)
                    progress_callback(max_tokens // 2, max_tokens)
                return (
                    '{"scenes": ['
                    '{"index": 0, "blurb": "Victor bends over brass instruments in his Geneva study.", '
                    '"positive_prompt": "Victor bending over brass instruments, tense hands arranging glassware, '
                    'young scholar in period waistcoat, Geneva study interior, candlelit desk, painterly illustration", '
                    '"negative_prompt": "outdoor scene, modern lab coat"},'
                    '{"index": 1, "blurb": "Elizabeth sits near a window with sewing in her lap.", '
                    '"positive_prompt": "Elizabeth sitting near a tall window, needlework resting in her lap, '
                    'calm face turned toward the light, nineteenth-century dress, domestic room, painterly illustration", '
                    '"negative_prompt": "standing, modern clothing"}'
                    "]}"
                )

        requests = [
            PreviewTextBatchRequest(
                index=0,
                passage="Victor worked late among instruments in Geneva.",
                fallback_prompt="Victor in study, painterly illustration",
            ),
            PreviewTextBatchRequest(
                index=1,
                passage="Elizabeth sat by the window with her work.",
                fallback_prompt="Elizabeth by window, painterly illustration",
            ),
        ]

        fake_llm = FakeLLM()
        progress_events: list[tuple[int, str, str, int | None, int | None]] = []
        with patch(
            "pipeline.preview_pipeline.load_global_config",
            return_value=GlobalConfig(image_backend=ImageBackendConfig(type="sd_local")),
        ):
            texts = prepare_preview_text_batch(
                requests,
                bible=self._frankenstein_bible(),
                llm=fake_llm,
                progress_callback=lambda index, progress: progress_events.append(
                    (index, progress.phase, progress.label, progress.current, progress.total)
                ),
            )

        self.assertEqual(sorted(texts), [0, 1])
        self.assertEqual(fake_llm.calls, 1)
        self.assertIn("Victor bending over brass instruments", texts[0].prompt)
        self.assertIn("Elizabeth sitting near a tall window", texts[1].prompt)
        self.assertIn("early nineteenth-century Europe", texts[0].prompt)
        self.assertEqual(texts[1].negative_prompt, "")
        self.assertTrue(
            any(
                phase == "llm_render"
                and "256/512 tokens" in label
                and current == 52
                and total == 100
                for _index, phase, label, current, total in progress_events
            )
        )
        self.assertTrue(any(phase == "text_done" and current == 100 for _, phase, _, current, _ in progress_events))

    def test_multichunk_text_progress_stays_live_until_real_finalization(self) -> None:
        class FakeParallelLLM:
            supports_parallel_completions = True

            @staticmethod
            def _output(prompt: str) -> str:
                match = re.search(r"Scene index:\s*(\d+)", prompt)
                index = int(match.group(1)) if match else 0
                return (
                    '{"scenes":[{"index":' + str(index) + ','
                    '"aspect_ratio":"landscape",'
                    '"blurb":"A traveler crosses the old stone bridge beneath pale winter dawn light.",'
                    '"positive_prompt":"A traveler crosses an old stone bridge beneath pale winter dawn light. '
                    'Their full body leans into the wind while one hand holds a brass key. Snow covers the '
                    'riverbanks and distant trees in a cinematic painterly book illustration.",'
                    '"animation_prompt":"Snow drifts slowly across the bridge."}]}'
                )

            def complete_batch(self, prompts: list[str], *, max_tokens: int, progress_callback=None, **_kwargs):
                budget = max_tokens * len(prompts)
                if progress_callback is not None:
                    progress_callback(budget // 2, budget)
                    progress_callback(budget, budget)
                return [self._output(prompt) for prompt in prompts]

            def complete(self, prompt: str, *, max_tokens: int, progress_callback=None, **_kwargs) -> str:
                if progress_callback is not None:
                    progress_callback(max_tokens // 2, max_tokens)
                    progress_callback(max_tokens, max_tokens)
                return self._output(prompt)

        requests = [
            PreviewTextBatchRequest(
                index=index,
                passage=f"Traveler {index} crossed the bridge with a key.",
                fallback_prompt=f"Traveler {index} on a bridge, painterly illustration",
            )
            for index in range(5)
        ]
        progress_events: list[tuple[int, str, str, int | None]] = []
        config = GlobalConfig(
            llm=LlmConfig(n_ctx=4096),
            image_backend=ImageBackendConfig(type="sd_local"),
        )
        with patch("pipeline.preview_pipeline.load_global_config", return_value=config):
            results = prepare_preview_text_batch(
                requests,
                bible=self._frankenstein_bible(),
                llm=FakeParallelLLM(),
                progress_callback=lambda index, progress: progress_events.append(
                    (index, progress.phase, progress.label, progress.current)
                ),
            )

        self.assertEqual(sorted(results), list(range(5)))
        first_scene_events = [event for event in progress_events if event[0] == 0]
        self.assertTrue(any("Writing scenes 5-5 of 5" in event[2] for event in first_scene_events))
        finalization_position = next(
            position for position, event in enumerate(first_scene_events) if event[1] == "llm_finalize"
        )
        last_render_position = max(
            position
            for position, event in enumerate(first_scene_events)
            if event[1] in {"llm_render", "llm_render_done"}
        )
        self.assertGreater(finalization_position, last_render_position)
        self.assertIn("1/5", first_scene_events[finalization_position][2])
        tracked_progress = [
            int(event[3])
            for event in first_scene_events
            if event[3] is not None
            and event[1] in {"llm_render", "llm_render_done", "llm_finalize", "text_done"}
        ]
        self.assertEqual(tracked_progress, sorted(tracked_progress))

    def test_shared_scene_text_uses_one_parallel_sequence_per_scene(self) -> None:
        class FakeParallelLLM:
            supports_parallel_completions = True

            def __init__(self) -> None:
                self.calls = 0
                self.prompts: list[str] = []

            def complete_batch(
                self,
                prompts: list[str],
                *,
                system_prompt: str = "",
                max_tokens: int = 512,
                temperature: float = 0.2,
                progress_callback=None,
            ) -> list[str]:
                self.calls += 1
                self.prompts = prompts
                if progress_callback is not None:
                    progress_callback(max_tokens, max_tokens * len(prompts))
                return [
                    '{"scenes":[{"index":0,"aspect_ratio":"portrait",'
                    '"blurb":"Victor adjusts brass instruments in his Geneva study.",'
                    '"positive_prompt":"Victor adjusts brass instruments in his Geneva study from a low '
                    'three-quarter portrait view, his left hand steadying the glassware and his right hand '
                    'turning a copper dial.","animation_prompt":"The dial turns slightly clockwise."}]}',
                    '{"scenes":[{"index":1,"aspect_ratio":"landscape",'
                    '"blurb":"Elizabeth sews beside the tall parlor window.",'
                    '"positive_prompt":"Elizabeth sews beside the tall parlor window in a landscape view, '
                    'her left hand holding the cloth while her right guides the needle.",'
                    '"animation_prompt":"The curtain edge shifts gently screen-left."}]}',
                ]

        requests = [
            PreviewTextBatchRequest(
                index=0,
                passage="Victor worked late among instruments in Geneva.",
                fallback_prompt="Victor in study, painterly illustration",
            ),
            PreviewTextBatchRequest(
                index=1,
                passage="Elizabeth sat by the window with her work.",
                fallback_prompt="Elizabeth by window, painterly illustration",
            ),
        ]
        llm = FakeParallelLLM()

        with patch(
            "pipeline.preview_pipeline.load_global_config",
            return_value=GlobalConfig(image_backend=ImageBackendConfig(type="sd_local")),
        ):
            texts = prepare_preview_text_batch(requests, bible=self._frankenstein_bible(), llm=llm)

        self.assertEqual(llm.calls, 1)
        self.assertEqual(len(llm.prompts), 2)
        self.assertIn("Scene index: 0", llm.prompts[0])
        self.assertNotIn("Scene index: 1", llm.prompts[0])
        self.assertIn("Scene index: 1", llm.prompts[1])
        self.assertNotIn("Scene index: 0", llm.prompts[1])
        self.assertEqual(sorted(texts), [0, 1])
        self.assertIn("Victor adjusts brass instruments", texts[0].prompt)
        self.assertIn("Elizabeth sews beside", texts[1].prompt)

    def test_parallel_scene_text_retries_only_the_malformed_sequence(self) -> None:
        class PartiallyFailingParallelLLM:
            supports_parallel_completions = True

            def __init__(self) -> None:
                self.batch_calls = 0
                self.single_calls = 0

            def complete_batch(self, prompts: list[str], **_kwargs) -> list[str]:
                self.batch_calls += 1
                return [
                    '{"scenes":[{"index":0,"aspect_ratio":"landscape",'
                    '"blurb":"Victor works at the study table.",'
                    '"positive_prompt":"Victor works at the study table in a landscape-oriented 4:3 canvas.",'
                    '"animation_prompt":"The lamp flame shifts slightly."}]}',
                    "not valid JSON",
                ]

            def complete(self, prompt: str, **_kwargs) -> str:
                self.single_calls += 1
                self.assert_prompt = prompt
                return (
                    '{"scenes":[{"index":1,"aspect_ratio":"portrait",'
                    '"blurb":"Elizabeth sews beside the window.",'
                    '"positive_prompt":"Elizabeth sews beside the window in a portrait-oriented 3:4 canvas.",'
                    '"animation_prompt":"The curtain edge moves screen-left."}]}'
                )

        llm = PartiallyFailingParallelLLM()
        requests = [
            PreviewTextBatchRequest(index=0, passage="Victor worked at the table.", fallback_prompt="Victor."),
            PreviewTextBatchRequest(index=1, passage="Elizabeth sewed by the window.", fallback_prompt="Elizabeth."),
        ]

        with patch(
            "pipeline.preview_pipeline.load_global_config",
            return_value=GlobalConfig(image_backend=ImageBackendConfig(type="sd_local")),
        ):
            texts = prepare_preview_text_batch(requests, bible=self._frankenstein_bible(), llm=llm)

        self.assertEqual(llm.batch_calls, 1)
        self.assertEqual(llm.single_calls, 1)
        self.assertIn("Scene index: 1", llm.assert_prompt)
        self.assertEqual(sorted(texts), [0, 1])

    def test_manual_prompt_batch_skips_llm_even_without_animation_prompt(self) -> None:
        class FailingLLM:
            def complete(self, **_kwargs) -> str:
                raise AssertionError("manual image prompts must not reach the text model")

        request = PreviewTextBatchRequest(
            index=0,
            passage="She stood beside the door and listened.",
            fallback_prompt="Keep this exact hand-edited prompt.",
            scene_blurb="A woman listens beside a door.",
            preserve_prompt=True,
            scene_animation_prompt="",
        )

        with (
            patch(
                "pipeline.preview_pipeline.load_global_config",
                return_value=GlobalConfig(image_backend=ImageBackendConfig(type="flux2_klein_layerwise_fp8_local")),
            ),
            patch("pipeline.preview_pipeline.backend_cache_is_loaded", return_value=True),
            patch("pipeline.preview_pipeline.reset_backend_cache") as reset_backend,
        ):
            texts = prepare_preview_text_batch([request], bible=self._frankenstein_bible(), llm=FailingLLM())

        self.assertEqual(texts[0].prompt, "Keep this exact hand-edited prompt.")
        self.assertTrue(texts[0].animation_prompt)
        reset_backend.assert_not_called()

    def test_refresh_text_replaces_old_generated_blurb_prompt_and_motion(self) -> None:
        class RefreshLLM:
            def __init__(self) -> None:
                self.prompt = ""

            def complete(
                self,
                prompt: str,
                system_prompt: str = "",
                max_tokens: int = 512,
                temperature: float = 0.2,
            ) -> str:
                self.prompt = prompt
                return (
                    '{"scenes":[{"index":0,"aspect_ratio":"landscape",'
                    '"blurb":"A newly parsed woman opens the study door.",'
                    '"positive_prompt":"A newly parsed woman opens the study door from a shoulder-height '
                    'three-quarter view in a landscape-oriented 4:3 canvas. Her left hand meets the brass latch '
                    'while her right hand steadies the frame.",'
                    '"animation_prompt":"The curtain shifts four pixels screen-right while local window light '
                    'moves faintly across the door."}]}'
                )

        request = PreviewTextBatchRequest(
            index=0,
            passage="She opened the study door.",
            fallback_prompt="OLD GENERATED PROMPT THAT MUST BE CLEARED",
            scene_blurb="OLD GENERATED BLURB THAT MUST BE CLEARED.",
            scene_animation_prompt="OLD GENERATED MOTION THAT MUST BE CLEARED.",
            refresh_text=True,
        )
        llm = RefreshLLM()

        with patch(
            "pipeline.preview_pipeline.load_global_config",
            return_value=GlobalConfig(image_backend=ImageBackendConfig(type="sd_local")),
        ):
            texts = prepare_preview_text_batch([request], bible=self._frankenstein_bible(), llm=llm)

        self.assertIn("newly parsed woman", texts[0].blurb.lower())
        self.assertIn("newly parsed woman", texts[0].prompt.lower())
        self.assertIn("curtain shifts", texts[0].animation_prompt.lower())
        self.assertNotIn("OLD GENERATED", llm.prompt)

    def test_refresh_text_preserves_manual_prompt_but_replaces_generated_blurb(self) -> None:
        class RefreshLLM:
            def __init__(self) -> None:
                self.prompt = ""

            def complete(self, prompt: str, **_kwargs) -> str:
                self.prompt = prompt
                return (
                    '{"scenes":[{"index":0,"aspect_ratio":"portrait",'
                    '"blurb":"A newly parsed figure pauses beside the window.",'
                    '"positive_prompt":"A replacement prompt the manual editor must not receive.",'
                    '"animation_prompt":"The curtain edge shifts three pixels screen-left."}]}'
                )

        manual_prompt = "Keep this hand-authored camera and composition exactly."
        llm = RefreshLLM()
        request = PreviewTextBatchRequest(
            index=0,
            passage="The figure paused beside the window.",
            fallback_prompt=manual_prompt,
            scene_blurb="OLD BLURB MUST BE CLEARED.",
            preserve_prompt=True,
            refresh_text=True,
            aspect_ratio="landscape",
        )

        with patch(
            "pipeline.preview_pipeline.load_global_config",
            return_value=GlobalConfig(image_backend=ImageBackendConfig(type="sd_local")),
        ):
            texts = prepare_preview_text_batch([request], bible=self._frankenstein_bible(), llm=llm)

        self.assertEqual(texts[0].prompt, manual_prompt)
        self.assertIn("newly parsed figure", texts[0].blurb.lower())
        self.assertEqual(texts[0].aspect_ratio, "landscape")
        self.assertNotIn("OLD BLURB", llm.prompt)
        self.assertIn(manual_prompt.rstrip("."), llm.prompt)

    def test_normalize_negative_prompt_strips_prose_and_generic_terms(self) -> None:
        negative = normalize_negative_prompt(
            "Avoid: no standing, do not include walking, lowres, watermark, captions, signage"
        )

        self.assertEqual(negative, "standing, walking")

    def test_negative_prompt_drops_desired_pose_period_and_repeated_terms(self) -> None:
        negative = remove_desired_terms_from_negative_prompt(
            "standing, kneeling, modern clothing, warm bedside lamp, empty room, wrong pose",
            (
                "A woman kneels on the right side of the bed. Her left hand rests on a warm bedside lamp "
                "while her right hand holds the sheet."
            ),
            "A contemporary bedroom interior.",
        )

        self.assertEqual(negative, "standing, empty room")

    def test_context_merge_keeps_full_scene_direction_before_style_anchors(self) -> None:
        prompt = (
            "A woman braces herself against the wall in a medium side view, "
            "her left palm flat on the plaster, her right arm relaxed by her side, "
            "her feet staggered beneath her and her gaze turned toward the doorway"
        )

        merged = merge_prompt_with_bible_context(
            prompt,
            "contemporary interior, realistic book illustration, warm muted palette",
            max_phrases=6,
        )

        self.assertIn("left palm flat on the plaster", merged)
        self.assertIn("right arm relaxed by her side", merged)
        self.assertLess(merged.index("right arm relaxed by her side"), merged.index("contemporary interior"))

    def test_bible_context_enriches_non_llm_fallback_prompt(self) -> None:
        passage = "I was born at Naples, and as an infant accompanied my parents in their rambles."
        bible = self._frankenstein_bible()

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "preview.png"
            with patch("pipeline.preview_pipeline.generate_preview_to_file"):
                _, prompt, _, _ = run_preview_pipeline(
                    passage=passage,
                    fallback_prompt="child with parents, family stroll, gentle composition",
                    seed=1,
                    output_path=output_path,
                    use_llm=False,
                    scene_blurb="",
                    bible=bible,
                )

        self.assertIn("early nineteenth-century Europe", prompt)
        self.assertIn("Naples", prompt)
        self.assertIn("faithful to early nineteenth-century Europe", prompt)

    def test_run_preview_pipeline_accepts_and_preserves_scene_animation_prompt(self) -> None:
        animation_prompt = "Keep the camera still and move only the candle flame slightly."

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "preview.png"
            with patch("pipeline.preview_pipeline.generate_preview_to_file"):
                result = run_preview_pipeline(
                    passage="A woman reads beside a candle.",
                    fallback_prompt="woman reading beside a candle, realistic book illustration",
                    seed=1,
                    output_path=output_path,
                    use_llm=False,
                    scene_animation_prompt=animation_prompt,
                )

        self.assertEqual(result.animation_prompt, animation_prompt)

    def test_preserved_prompt_is_not_enriched_with_bible_context_or_lora_trigger(self) -> None:
        import torch
        from safetensors.torch import save_file

        passage = "I was born at Naples."
        bible = self._frankenstein_bible()

        with tempfile.TemporaryDirectory() as temp_dir:
            project = Path(temp_dir) / "project"
            library = Path(temp_dir) / "lora_library"
            library.mkdir()
            init_project_folder(project)
            path = library / "style.safetensors"
            save_file(
                {
                    "diffusion_model.double_blocks.0.img_attn.proj.lora_A.weight": torch.ones((1, 1)),
                    "diffusion_model.double_blocks.0.img_attn.proj.lora_B.weight": torch.ones((1, 1)),
                },
                str(path),
                metadata={"ss_base_model_version": "flux2_klein_9b"},
            )
            save_registry(
                {
                    "style": LoraEntry(
                        id="style",
                        display_name="Style",
                        sha256=compute_sha256(path),
                        scope="style",
                        trigger_word="secret_style_token",
                    )
                },
                project,
            )
            output_path = Path(temp_dir) / "preview.png"
            with (
                patch("pipeline.preview_pipeline.generate_preview_to_file") as generate,
                patch(
                    "pipeline.preview_pipeline.load_global_config",
                    return_value=GlobalConfig(image_backend=ImageBackendConfig(type="flux2_klein_layerwise_fp8_local")),
                ),
                patch("bible.lora_registry.default_lora_library_path", return_value=library),
            ):
                _, prompt, _, _ = run_preview_pipeline(
                    passage=passage,
                    fallback_prompt="my exact prompt, candlelit desk",
                    seed=1,
                    output_path=output_path,
                    use_llm=True,
                    scene_blurb="A small study scene.",
                    bible=bible,
                    project_folder=project,
                    loras_enabled=["style"],
                    preserve_prompt=True,
                )

        generate.assert_called_once()
        self.assertEqual(prompt, "my exact prompt, candlelit desk")
        self.assertEqual(generate.call_args.kwargs["prompt"], "my exact prompt, candlelit desk")
        self.assertNotIn("Naples", prompt)
        self.assertNotIn("early nineteenth-century Europe", prompt)
        self.assertNotIn("secret_style_token", prompt)

    def test_llm_prompt_pass_releases_loaded_image_backend_cache(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "preview.png"
            with (
                patch(
                    "pipeline.preview_pipeline.load_global_config",
                    return_value=GlobalConfig(
                        image_backend=ImageBackendConfig(type="flux2_klein_layerwise_fp8_local")
                    ),
                ),
                patch("pipeline.preview_pipeline.backend_cache_is_loaded", return_value=True),
                patch("pipeline.preview_pipeline.reset_backend_cache") as reset_backend,
                patch("pipeline.preview_pipeline._preview_llm", return_value=object()),
                patch("pipeline.preview_pipeline.generate_preview_to_file"),
                patch(
                    "pipeline.preview_pipeline.synthesize_prompt_with_llm",
                    return_value="woman in hallway, painterly illustration, historical clothing, soft light",
                ),
                patch("pipeline.preview_pipeline.synthesize_negative_prompt_with_llm", return_value="outdoor scene"),
            ):
                run_preview_pipeline(
                    passage="A woman stands in the hallway.",
                    fallback_prompt="woman in hallway, painterly illustration, soft light",
                    seed=1,
                    output_path=output_path,
                    use_llm=True,
                    scene_blurb="She stands in a dim hallway with one hand on the doorframe.",
                )

        reset_backend.assert_called_once()

    def test_loaded_flux_backend_is_released_before_llm_prompt_pass(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "preview.png"
            with (
                patch(
                    "pipeline.preview_pipeline.load_global_config",
                    return_value=GlobalConfig(image_backend=ImageBackendConfig(type="flux_local")),
                ),
                patch("pipeline.preview_pipeline.backend_cache_is_loaded", return_value=True),
                patch("pipeline.preview_pipeline.reset_backend_cache") as reset_backend,
                patch("pipeline.preview_pipeline._preview_llm", return_value=object()),
                patch("pipeline.preview_pipeline.generate_preview_to_file"),
                patch(
                    "pipeline.preview_pipeline.synthesize_blurb_with_llm",
                    return_value="A woman pauses in a dim hallway with one hand against the old doorframe.",
                ) as synthesize_blurb,
                patch(
                    "pipeline.preview_pipeline.synthesize_prompt_with_llm",
                    return_value=(
                        "A woman pauses in a dim hallway in a painterly illustration. "
                        "Soft light reveals her historical clothing and tense posture."
                    ),
                ) as synthesize_prompt,
            ):
                _, prompt, blurb, _ = run_preview_pipeline(
                    passage="A woman stands in the hallway.",
                    fallback_prompt="woman in hallway, painterly illustration, soft light",
                    seed=1,
                    output_path=output_path,
                    use_llm=True,
                    scene_blurb="",
                )

        reset_backend.assert_called_once()
        synthesize_blurb.assert_called_once()
        synthesize_prompt.assert_called_once()
        self.assertIn("dim hallway", prompt)
        self.assertTrue(blurb)

    def test_loaded_flux_backend_still_uses_cpu_llm_prompt_pass(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "preview.png"
            config = GlobalConfig(
                llm=LlmConfig(
                    backend="llama_cpp",
                    model_path="cpu-llm.gguf",
                    n_ctx=4096,
                    n_gpu_layers=0,
                ),
                image_backend=ImageBackendConfig(type="flux_local"),
            )
            with (
                patch("pipeline.preview_pipeline.load_global_config", return_value=config),
                patch("pipeline.preview_pipeline.backend_cache_is_loaded", return_value=True),
                patch("pipeline.preview_pipeline._preview_llm", return_value=object()),
                patch("pipeline.preview_pipeline.reset_preview_llm_cache") as reset_llm,
                patch("pipeline.preview_pipeline.preview_llm_cache_is_loaded", return_value=True),
                patch("pipeline.preview_pipeline.generate_preview_to_file"),
                patch(
                    "pipeline.preview_pipeline.synthesize_prompt_with_llm",
                    return_value=(
                        "woman reaches for the hallway door, tense posture, painterly illustration, "
                        "historical clothing, soft side light"
                    ),
                ) as synthesize_prompt,
                patch(
                    "pipeline.preview_pipeline.synthesize_negative_prompt_with_llm",
                    return_value="standing calmly, empty hallway",
                ) as synthesize_negative,
            ):
                _, prompt, _, negative_prompt = run_preview_pipeline(
                    passage="A woman stands in the hallway.",
                    fallback_prompt="woman in hallway, painterly illustration, soft light",
                    seed=1,
                    output_path=output_path,
                    use_llm=True,
                    scene_blurb="She stands in a dim hallway with one hand on the doorframe.",
                )

        synthesize_prompt.assert_called_once()
        synthesize_negative.assert_not_called()
        reset_llm.assert_called_once()
        self.assertIn("reaches for the hallway door", prompt)
        self.assertEqual(negative_prompt, "")

    def test_loaded_flux_4b_backend_releases_llm_before_image_generation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "preview.png"
            config = GlobalConfig(
                llm=LlmConfig(
                    backend="llama_cpp",
                    model_path="gpu-llm.gguf",
                    n_ctx=4096,
                    n_gpu_layers=-1,
                ),
                image_backend=ImageBackendConfig(type="flux2_klein_4b_int8_local"),
            )
            with (
                patch("pipeline.preview_pipeline.load_global_config", return_value=config),
                patch("pipeline.preview_pipeline.backend_cache_is_loaded", return_value=True),
                patch("pipeline.preview_pipeline._preview_llm", return_value=object()),
                patch("pipeline.preview_pipeline.generate_preview_to_file"),
                patch("pipeline.preview_pipeline.reset_preview_llm_cache") as reset_llm,
                patch("pipeline.preview_pipeline.preview_llm_cache_is_loaded", return_value=True),
                patch(
                    "pipeline.preview_pipeline.synthesize_prompt_with_llm",
                    return_value=(
                        "woman reaches for the hallway door, tense posture, painterly illustration, "
                        "historical clothing, soft side light"
                    ),
                ) as synthesize_prompt,
                patch("pipeline.preview_pipeline.synthesize_negative_prompt_with_llm", return_value="standing calmly"),
            ):
                _, prompt, _, _ = run_preview_pipeline(
                    passage="A woman stands in the hallway.",
                    fallback_prompt="woman in hallway, painterly illustration, soft light",
                    seed=1,
                    output_path=output_path,
                    use_llm=True,
                    scene_blurb="She stands in a dim hallway with one hand on the doorframe.",
                )

        synthesize_prompt.assert_called_once()
        reset_llm.assert_called_once()
        self.assertIn("reaches for the hallway door", prompt)

    def test_loaded_flux2_layerwise_int8_stack_does_not_keep_parser_resident(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "preview.png"
            model_path = Path(temp_dir) / "small-parser.gguf"
            model_path.write_bytes(b"small parser placeholder")
            config = GlobalConfig(
                llm=LlmConfig(
                    backend="llama_cpp",
                    model_path=str(model_path),
                    n_ctx=4096,
                    n_gpu_layers=-1,
                ),
                image_backend=ImageBackendConfig(type="flux2_klein_layerwise_fp8_local"),
            )
            with (
                patch("pipeline.preview_pipeline.load_global_config", return_value=config),
                patch("pipeline.preview_pipeline.backend_cache_is_loaded", return_value=True),
                patch("pipeline.preview_pipeline._preview_llm", return_value=object()),
                patch("pipeline.preview_pipeline.generate_preview_to_file"),
                patch("pipeline.preview_pipeline.reset_preview_llm_cache") as reset_llm,
                patch("pipeline.preview_pipeline.preview_llm_cache_is_loaded", return_value=True),
                patch.dict(os.environ, {}, clear=False),
                patch(
                    "pipeline.preview_pipeline.synthesize_prompt_with_llm",
                    return_value=(
                        "woman reaches for the hallway door, tense posture, painterly illustration, "
                        "historical clothing, soft side light"
                    ),
                ) as synthesize_prompt,
                patch("pipeline.preview_pipeline.synthesize_negative_prompt_with_llm", return_value="standing calmly"),
            ):
                os.environ.pop("NAPKIN_ART_FLUX2_QWEN_QUANT", None)
                _, prompt, _, _ = run_preview_pipeline(
                    passage="A woman stands in the hallway.",
                    fallback_prompt="woman in hallway, painterly illustration, soft light",
                    seed=1,
                    output_path=output_path,
                    use_llm=True,
                    scene_blurb="She stands in a dim hallway with one hand on the doorframe.",
                )

        synthesize_prompt.assert_called_once()
        reset_llm.assert_called_once()
        self.assertIn("reaches for the hallway door", prompt)

    def test_loaded_flux2_layerwise_bf16_stack_releases_both_models_in_order(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "preview.png"
            model_path = Path(temp_dir) / "small-parser.gguf"
            model_path.write_bytes(b"small parser placeholder")
            config = GlobalConfig(
                llm=LlmConfig(
                    backend="llama_cpp",
                    model_path=str(model_path),
                    n_ctx=4096,
                    n_gpu_layers=-1,
                ),
                image_backend=ImageBackendConfig(type="flux2_klein_layerwise_fp8_local"),
            )
            with (
                patch("pipeline.preview_pipeline.load_global_config", return_value=config),
                patch("pipeline.preview_pipeline.backend_cache_is_loaded", return_value=True),
                patch("pipeline.preview_pipeline.reset_backend_cache") as reset_backend,
                patch("pipeline.preview_pipeline._preview_llm", return_value=object()),
                patch("pipeline.preview_pipeline.reset_preview_llm_cache") as reset_llm,
                patch("pipeline.preview_pipeline.preview_llm_cache_is_loaded", return_value=True),
                patch("pipeline.preview_pipeline.generate_preview_to_file"),
                patch.dict(os.environ, {"NAPKIN_ART_FLUX2_QWEN_QUANT": "bf16"}, clear=False),
                patch(
                    "pipeline.preview_pipeline.synthesize_prompt_with_llm",
                    return_value=(
                        "A woman pauses in a dim hallway in a painterly illustration. "
                        "Soft light reveals her historical clothing and tense posture."
                    ),
                ),
            ):
                _, prompt, _, _ = run_preview_pipeline(
                    passage="A woman stands in the hallway.",
                    fallback_prompt="woman in hallway, painterly illustration, soft light",
                    seed=1,
                    output_path=output_path,
                    use_llm=True,
                    scene_blurb="She stands in a dim hallway with one hand on the doorframe.",
                )

        reset_backend.assert_called_once()
        reset_llm.assert_called_once()
        self.assertIn("dim hallway", prompt)

    def test_flux_generation_releases_gpu_llm_before_image_generation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "preview.png"
            config = GlobalConfig(
                llm=LlmConfig(
                    backend="transformers",
                    model_path="gpu-llm",
                    n_ctx=4096,
                    n_gpu_layers=0,
                ),
                image_backend=ImageBackendConfig(type="flux2_klein_4b_int8_local"),
            )
            events: list[tuple[str, str, str]] = []
            with (
                patch("pipeline.preview_pipeline.load_global_config", return_value=config),
                patch("pipeline.preview_pipeline._preview_llm", return_value=object()),
                patch("pipeline.preview_pipeline.generate_preview_to_file"),
                patch("pipeline.preview_pipeline.reset_preview_llm_cache") as reset_llm,
                patch("pipeline.preview_pipeline.preview_llm_cache_is_loaded", return_value=True),
                patch(
                    "pipeline.preview_pipeline.synthesize_prompt_with_llm",
                    return_value=(
                        "woman reaches for the hallway door, tense posture, painterly illustration, "
                        "historical clothing, soft side light"
                    ),
                ),
                patch("pipeline.preview_pipeline.synthesize_negative_prompt_with_llm", return_value="standing calmly"),
            ):
                run_preview_pipeline(
                    passage="A woman stands in the hallway.",
                    fallback_prompt="woman in hallway, painterly illustration, soft light",
                    seed=1,
                    output_path=output_path,
                    use_llm=True,
                    scene_blurb="She stands in a dim hallway with one hand on the doorframe.",
                    progress_callback=lambda progress: events.append(
                        (progress.phase, progress.label, progress.detail)
                    ),
                )

        reset_llm.assert_called_once()
        self.assertIn(("llm_release", "Releasing parser LLM before image generation", ""), events)

    def test_forced_bf16_lora_generation_releases_parser_llm_before_image_backend(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "preview.png"
            project = Path(temp_dir) / "project"
            project.mkdir()
            config = GlobalConfig(
                llm=LlmConfig(
                    backend="llama_cpp",
                    model_path="gpu-llm.gguf",
                    n_ctx=4096,
                    n_gpu_layers=-1,
                ),
                image_backend=ImageBackendConfig(type="flux2_klein_layerwise_fp8_local"),
            )
            loras_active = [
                {
                    "id": "style",
                    "path": str(Path(temp_dir) / "style.safetensors"),
                    "weight": 0.8,
                    "adapter_type": "lora",
                }
            ]
            events: list[tuple[str, str]] = []

            with (
                patch("pipeline.preview_pipeline.load_global_config", return_value=config),
                patch("bible.lora_registry.active_loras_for_scene", return_value=(loras_active, [])),
                patch("pipeline.preview_pipeline.generate_preview_to_file"),
                patch("pipeline.preview_pipeline.reset_preview_llm_cache") as reset_llm,
                patch("pipeline.preview_pipeline.preview_llm_cache_is_loaded", return_value=True),
                patch.dict(os.environ, {"NAPKIN_ART_FORCE_BF16_LORA": "1"}, clear=False),
            ):
                _, prompt, _, _ = run_preview_pipeline(
                    passage="A figure stands in a study.",
                    fallback_prompt="figure in study, candlelit room, illustration",
                    seed=1,
                    output_path=output_path,
                    use_llm=False,
                    project_folder=project,
                    loras_enabled=["style"],
                    progress_callback=lambda progress: events.append((progress.phase, progress.label)),
                )

        self.assertIn("figure in study", prompt)
        self.assertIn(("llm_release", "Releasing parser LLM before image generation"), events)
        reset_llm.assert_called_once()

    def test_fp8_lora_policy_always_releases_parser_llm(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "small-parser.gguf"
            model_path.write_bytes(b"small parser placeholder")
            llm_config = LlmConfig(
                backend="llama_cpp",
                model_path=str(model_path),
                n_ctx=4096,
                n_gpu_layers=-1,
            )
            image_config = ImageBackendConfig(type="flux2_klein_layerwise_fp8_local")
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("NAPKIN_ART_FORCE_BF16_LORA", None)
                os.environ.pop("NAPKIN_ART_FLUX2_QWEN_QUANT", None)
                self.assertTrue(
                    image_generation_requires_text_llm_release(
                        llm_config,
                        image_config,
                        [{"id": "style", "adapter_type": "lora"}],
                    )
                )

    def test_llm_prompt_pass_reports_progress_before_image_generation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "preview.png"
            events: list[tuple[str, str]] = []
            with (
                patch(
                    "pipeline.preview_pipeline.load_global_config",
                    return_value=GlobalConfig(image_backend=ImageBackendConfig(type="sd_local")),
                ),
                patch("pipeline.preview_pipeline._preview_llm", return_value=object()),
                patch("pipeline.preview_pipeline.generate_preview_to_file") as generate,
                patch(
                    "pipeline.preview_pipeline.synthesize_blurb_with_llm",
                    return_value=(
                        "A tense woman reaches toward a candlelit hallway door in historical dress."
                    ),
                ),
                patch(
                    "pipeline.preview_pipeline.synthesize_prompt_with_llm",
                    return_value=(
                        "woman reaching toward a candlelit hallway door, tense posture, "
                        "historical dress, painterly illustration, soft natural light"
                    ),
                ),
                patch(
                    "pipeline.preview_pipeline.synthesize_negative_prompt_with_llm",
                    return_value="empty hallway, modern clothing",
                ),
            ):
                run_preview_pipeline(
                    passage="A woman stands in the hallway.",
                    fallback_prompt="woman in hallway, painterly illustration, soft light",
                    seed=1,
                    output_path=output_path,
                    use_llm=True,
                    scene_blurb="",
                    progress_callback=lambda progress: events.append(
                        (progress.phase, progress.label, progress.detail)
                    ),
                )

        self.assertIn(("llm_load", "Loading LLM prompt model", ""), events)
        self.assertIn(("llm_blurb", "Writing scene blurb", ""), events)
        self.assertIn(
            (
                "llm_blurb_done",
                "Scene blurb ready",
                "A tense woman reaches toward a candlelit hallway door in historical dress.",
            ),
            events,
        )
        self.assertIn(("llm_prompt", "Writing image prompt", ""), events)
        self.assertIn(("prompt_done", "FLUX prompt ready", ""), events)
        self.assertIn(("image_start", "Starting image generation", ""), events)
        event_phases = [phase for phase, _label, _detail in events]
        self.assertLess(event_phases.index("llm_blurb"), event_phases.index("llm_prompt"))
        self.assertLess(event_phases.index("llm_prompt"), event_phases.index("prompt_done"))
        self.assertLess(event_phases.index("prompt_done"), event_phases.index("image_start"))
        self.assertIsNotNone(generate.call_args.kwargs.get("progress_callback"))

    def test_llm_positive_prompt_keeps_richer_character_and_action_details(self) -> None:
        rich_prompt = (
            "elderly magistrate gripping a folded letter beside a walnut desk, "
            "silver hair and lined face, formal black coat and waistcoat, "
            "left hand braced on carved chair, narrowed eyes fixed on the visitor, "
            "visitor half turned in the doorway, messenger cap held against chest, "
            "sealed envelope on the desk, brass inkwell and blank loose papers, "
            "Geneva civic office interior, tall mullioned window behind the desk, "
            "shelves of ledgers in the background, foreground chair casting long shadow, "
            "early nineteenth-century European furnishings, restrained public authority, "
            "muted green and umber palette, soft window light across the letter, "
            "three-quarter storybook composition, painterly literary illustration, natural human proportions"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "preview.png"
            with (
                patch(
                    "pipeline.preview_pipeline.load_global_config",
                    return_value=GlobalConfig(image_backend=ImageBackendConfig(type="sd_local")),
                ),
                patch("pipeline.preview_pipeline._preview_llm", return_value=object()),
                patch("pipeline.preview_pipeline.generate_preview_to_file") as generate,
                patch("pipeline.preview_pipeline.synthesize_prompt_with_llm", return_value=rich_prompt),
                patch("pipeline.preview_pipeline.synthesize_negative_prompt_with_llm", return_value="empty office"),
            ):
                _, prompt, _, _ = run_preview_pipeline(
                    passage="The magistrate received the letter in his office.",
                    fallback_prompt="magistrate receiving letter, office interior, painterly illustration",
                    seed=1,
                    output_path=output_path,
                    use_llm=True,
                    scene_blurb="An elderly magistrate receives a sealed letter in a Geneva civic office.",
                )

        generate.assert_called_once()
        self.assertIn("silver hair and lined face", prompt)
        self.assertIn("left hand braced on carved chair", prompt)
        self.assertIn("tall mullioned window behind the desk", prompt)
        self.assertLessEqual(len(prompt.split()), 200)

    def test_bible_context_selects_relevant_location(self) -> None:
        passage = "I was born at Naples."
        bible = self._frankenstein_bible()

        self.assertIn("Naples", bible_context_for_scene(bible, passage))
        self.assertIn("Naples", bible_prompt_terms(bible, passage))

    def test_bible_context_treats_named_character_and_generic_blurb_as_one_subject(self) -> None:
        bible = self._frankenstein_bible()
        bible.characters["sophie"] = Character(
            id="sophie",
            display_name="Sophie",
            blurb="A young woman who serves as the household physician.",
            approximate_age="young adult",
            hair="dark braided hair",
        )

        context = bible_context_for_scene(bible, "The physician enters.", ["sophie"])

        self.assertIn("Sophie (canonical name)", context)
        self.assertIn("dark braided hair", context)
        self.assertNotIn("A young woman", context)
        self.assertEqual(context.count("Sophie"), 1)

    def test_body_traits_are_a_separate_scene_continuity_constraint(self) -> None:
        bible = self._frankenstein_bible()
        bible.characters["sophie"] = Character(
            id="sophie",
            display_name="Sophie",
            approximate_age="young adult",
            body_build="slim",
            body_features="hooked left hand, muscular legs",
            hair="dark braided hair",
        )

        continuity = scene_continuity_prose(
            bible,
            "Sophie crosses the courtyard.",
            ["sophie"],
            scene_prompt="Sophie crosses a moonlit courtyard.",
        )

        self.assertIn("Sophie has slim build, hooked left hand, muscular legs.", continuity)
        self.assertIn("dark braided hair", continuity)
        self.assertNotIn("hooked left hand", bible.characters["sophie"].appearance_prompt(include_body=False))

    def test_style_anchor_terms_are_one_canonical_project_contract(self) -> None:
        anchor = style_anchor_terms(self._frankenstein_bible())

        self.assertTrue(anchor.startswith("Render in painterly literary illustration style"))
        self.assertEqual(anchor, style_contract_prose(self._frankenstein_bible()))
        self.assertEqual(anchor.count("Render in"), 1)
        self.assertIn("visual tone humane, composed", anchor)
        self.assertEqual(anchor.lower().count("painterly"), 1)
        self.assertIn("muted greens", anchor)
        self.assertIn("faithful to early nineteenth-century Europe", anchor)
        self.assertNotIn("scene-appropriate light", anchor)

    def test_strengthen_prompt_style_appends_one_project_contract(self) -> None:
        prompt = strengthen_prompt_style("Victor bends over glass instruments, Geneva study", self._frankenstein_bible())

        self.assertTrue(prompt.startswith("Victor bends over glass instruments"))
        self.assertEqual(prompt.count("Render in painterly literary illustration style"), 1)
        self.assertIn("faithful to early nineteenth-century Europe", prompt)
        self.assertNotIn("scene-appropriate light", prompt)

    def test_strengthen_prompt_style_reserves_room_after_comma_heavy_scene(self) -> None:
        scene = ", ".join(f"scene-specific blocking detail {index}" for index in range(32))
        bible = self._frankenstein_bible()

        prompt = strengthen_prompt_style(scene, bible)

        self.assertTrue(prompt.startswith("scene-specific blocking detail 0"))
        self.assertNotIn("Also show", prompt)
        self.assertEqual(prompt.count("Render in painterly literary illustration style"), 1)
        self.assertIn("muted greens", prompt)
        self.assertIn("warm candlelit browns", prompt)
        self.assertLessEqual(len(prompt.split()), 200)

    def test_style_contract_uses_complete_thoughts_from_long_bible_fields(self) -> None:
        bible = Bible(
            world_setting=WorldSetting(
                art_style=(
                    "Realistic with a focus on texture and atmosphere. "
                    "The lighting is often dramatic, with stark contrasts between light and shadow."
                ),
                visual_tone=(
                    "Cold, stark, and haunting. "
                    "The imagery is dominated by snow, ice, and an indifferent sky."
                ),
                palette=(
                    "Cool tones of white, blue, and gray, with occasional warm firelight. "
                    "The color palette reflects emotional coldness."
                ),
            )
        )

        contract = style_contract_prose(bible)

        self.assertIn("texture and atmosphere", contract)
        self.assertIn("visual tone cold, stark, and haunting", contract)
        self.assertIn("cool tones of white, blue, and gray", contract)
        self.assertNotIn("The lighting is often", contract)
        self.assertNotIn("The imagery is dominated", contract)

    def test_large_prompt_cap_drops_a_trailing_sentence_instead_of_cutting_it(self) -> None:
        first_sentence = " ".join(["scene"] * 120) + "."
        trailing_sentence = " ".join(["location"] * 100) + "."

        prompt = normalize_flux_prompt_prose(f"{first_sentence} {trailing_sentence}", max_words=200)

        self.assertEqual(len(prompt.split()), 120)
        self.assertNotIn("location", prompt)

    def test_comma_heavy_named_character_is_not_split_into_a_second_subject(self) -> None:
        prompt = normalize_flux_prompt_prose(
            "Sophie, a young woman, dark braided hair, blue walking dress, crossing a stone courtyard"
        )

        self.assertTrue(prompt.startswith("Sophie, a young woman"))
        self.assertNotIn("Show Sophie", prompt)
        self.assertNotIn("Also show a young woman", prompt)

    def test_run_preview_pipeline_sends_strengthened_style_prompt(self) -> None:
        bible = self._frankenstein_bible()
        bible.characters["victor"] = Character(id="victor", display_name="Victor")
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "preview.png"
            with (
                patch(
                    "pipeline.preview_pipeline.load_global_config",
                    return_value=GlobalConfig(image_backend=ImageBackendConfig(type="flux2_klein_4b_int8_local")),
                ),
                patch("pipeline.preview_pipeline.generate_preview_to_file") as generate,
                patch(
                    "pipeline.preview_pipeline.synthesize_prompt_with_llm",
                    return_value="Victor reads a letter at a desk, Geneva study, candlelight",
                ),
                patch("pipeline.preview_pipeline.synthesize_negative_prompt_with_llm", return_value="modern desk"),
            ):
                _, prompt, _, _ = run_preview_pipeline(
                    passage="Victor studies in Geneva.",
                    fallback_prompt="Victor at a desk, Geneva study, candlelight",
                    seed=1,
                    output_path=output_path,
                    use_llm=True,
                    scene_blurb="Victor leans over a candlelit desk in Geneva.",
                    bible=bible,
                )

        generate.assert_called_once()
        sent_prompt = generate.call_args.kwargs["prompt"]
        self.assertEqual(sent_prompt, prompt)
        self.assertEqual(sent_prompt.count("Render in painterly literary illustration style"), 1)
        self.assertIn("muted greens", sent_prompt)
        self.assertNotIn("distinct complete bodies", sent_prompt)
        self.assertNotIn("every limb correctly connected to its owner", sent_prompt)
        self.assertLessEqual(len(sent_prompt.split()), 200)

    def test_prompt_fallback_uses_preserved_blurb(self) -> None:
        blurb = "She looks tense in a dusky hallway with one hand on the doorframe."

        prompt = blurb_to_fallback_prompt(blurb, "fallback, painterly illustration, soft light")

        self.assertEqual(prompt, blurb)
        self.assertNotIn("visible body language", prompt)
        self.assertNotIn("book illustration composition", prompt)

    def test_generic_fallback_prompt_uses_scene_blurb_before_generation(self) -> None:
        generic_prompt = (
            "source-text scene with visible character action, setting inferred only from the passage, "
            "clothing, props, architecture, and era grounded in the source text, "
            "visible body language and narrative action, painterly literary illustration, "
            "cohesive muted palette, soft window light, storybook composition"
        )
        scene_blurb = (
            "An elderly sailor grips a wet rope on a crowded harbor quay while lantern light "
            "catches his coat and the ship masts behind him."
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "preview.png"
            with patch("pipeline.preview_pipeline.generate_preview_to_file") as generate:
                _, prompt, _, _ = run_preview_pipeline(
                    passage="The old sailor seized the rope as the ship strained at the quay.",
                    fallback_prompt=generic_prompt,
                    seed=1,
                    output_path=output_path,
                    use_llm=False,
                    scene_blurb=scene_blurb,
                )

        generate.assert_called_once()
        self.assertIn("elderly sailor grips a wet rope", prompt)
        self.assertIn("ship masts", prompt)
        self.assertNotIn("source-text scene", prompt)
        self.assertNotIn("setting inferred only", prompt)

    def test_generic_fallback_prompt_without_real_blurb_fails_before_generation(self) -> None:
        generic_prompt = (
            "source-text scene with visible character action, setting inferred only from the passage, "
            "clothing, props, architecture, and era grounded in the source text, "
            "visible body language and narrative action, painterly literary illustration, "
            "cohesive muted palette, soft window light, storybook composition"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "preview.png"
            with patch("pipeline.preview_pipeline.generate_preview_to_file") as generate:
                with self.assertRaises(ValueError) as error:
                    run_preview_pipeline(
                        passage="The event happened.",
                        fallback_prompt=generic_prompt,
                        seed=1,
                        output_path=output_path,
                        use_llm=False,
                        scene_blurb="",
                    )

        generate.assert_not_called()
        self.assertIn("remained generic", str(error.exception))

    def test_pending_blurb_is_not_preserved(self) -> None:
        self.assertFalse(
            is_preservable_scene_blurb(
                "Scene summary will be generated with the preview.",
                "A woman stands in the hallway.",
            )
        )
        self.assertFalse(
            is_preservable_scene_blurb(
                "One or two natural prose sentences describing the visible illustrated moment.",
                "A woman stands in the hallway.",
            )
        )
        self.assertFalse(
            is_usable_scene_blurb(
                "One or two natural prose sentences describing the visible illustrated moment.",
                "A woman stands in the hallway.",
            )
        )

    def test_empty_prompt_uses_visual_scene_blurb_before_generation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "preview.png"
            with patch("pipeline.preview_pipeline.generate_preview_to_file") as generate:
                _, prompt, blurb, _ = run_preview_pipeline(
                    passage="",
                    fallback_prompt="",
                    seed=1,
                    output_path=output_path,
                    use_llm=False,
                    scene_blurb="",
                )

        generate.assert_called_once()
        self.assertIn("Render in a source-grounded book-illustration treatment", prompt)
        self.assertTrue(blurb)

    def test_prompt_visual_terms_do_not_match_inside_words(self) -> None:
        prompt = "twilight years, quiet reflection, solemn mood"

        self.assertFalse(is_usable_image_prompt(prompt, "twilight years and quiet reflection"))

    def test_generic_source_text_fallback_prompt_is_not_usable(self) -> None:
        prompt = (
            "source-text scene with visible character action, setting inferred only from the passage, "
            "clothing, props, architecture, and era grounded in the source text, "
            "visible body language and narrative action, painterly literary illustration, "
            "cohesive muted palette, soft window light, storybook composition"
        )

        self.assertFalse(
            is_usable_image_prompt(
                prompt,
                "The old sailor seized the rope as the ship strained at the quay.",
            )
        )

    def test_prompt_normalization_truncates_at_phrase_boundaries(self) -> None:
        prompt = normalize_image_prompt(
            "alpha beta gamma, delta epsilon zeta, eta theta iota",
            max_words=6,
        )

        self.assertEqual(prompt, "alpha beta gamma, delta epsilon zeta")

    def test_action_rich_prompt_can_be_longer_than_static_tag_list(self) -> None:
        prompt = (
            "Victor bends over a cluttered oak table adjusting glass instruments with both hands, "
            "assistant recoils in the doorway, tense posture and visible hesitation, candle smoke curling upward, "
            "early nineteenth-century Geneva study, period waistcoat, brass tools, rain-streaked window, "
            "warm candlelit browns, painterly framing, dramatic side light"
        )

        self.assertTrue(is_usable_image_prompt(prompt, "He pursued nature to her hiding places."))


if __name__ == "__main__":
    unittest.main()
