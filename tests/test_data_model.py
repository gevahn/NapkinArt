from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from bible._json import read_json, utc_now, write_json
from bible.bible import (
    Bible,
    BibleDiff,
    Character,
    CharacterHistoryEntry,
    Location,
    StoryObject,
    WorldSetting,
    append_bible_history,
    load_bible,
    load_bible_history,
    save_bible,
)
from bible.lora_registry import (
    LoraCompatibilityError,
    LoraEntry,
    active_loras_for_scene,
    backend_lora_family,
    compute_lora_source_sha256,
    compute_sha256,
    inspect_lora_file,
    load_registry,
    lora_compatibility_message,
    register_lora_file,
    require_safetensors,
    resolve_lora_weight_path,
    save_registry,
    validate_lora_strength,
)
from bible.project import (
    DEFAULT_TARGET_VIGNETTES_PER_CHAPTER,
    GENERIC_NEGATIVE_PROMPT,
    Project,
    RecentProject,
    add_recent_project,
    get_chapter_path,
    get_images_path,
    get_loras_path,
    init_project_folder,
    is_napkin_art_project,
    load_project,
    load_recent_projects,
    remove_recent_project,
    save_project,
    save_recent_projects,
    summarize_project,
)
from bible.snapshot import load_snapshot, save_snapshot, snapshot_exists
from bible.vignette import (
    LoraActive,
    LoraSuggestion,
    Vignette,
    VignetteLayers,
    VignetteStatus,
    VignetteVersion,
    list_versions,
    load_version,
    load_vignettes,
    mark_chapter_dirty,
    mark_clean,
    mark_project_dirty,
    save_vignettes,
)
from models.config import (
    GENERATION_PIPELINE_PRESETS,
    IMAGE_MODEL_PRESETS,
    IMAGE_QUALITY_PRESETS,
    LLM_MODEL_PRESETS,
    SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND,
    SHARED_FLUX2_QWEN_IMAGE_BACKEND,
    SHARED_FLUX2_QWEN_LLM_BACKEND,
    GlobalConfig,
    ImageBackendConfig,
    LlmConfig,
    find_image_model_preset,
    find_image_quality_preset,
    find_generation_pipeline_preset,
    find_llm_preset,
    get_image_model_preset,
    generation_pipeline_configs,
    load_global_config,
    save_global_config,
    uses_shared_flux2_qwen,
)
from pipeline.versions import current_image_path, replace_current_image


ROOT = Path(__file__).resolve().parents[1]


class DataModelTests(unittest.TestCase):
    def test_write_json_replaces_existing_file_without_temp_leak(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "state.json"

            write_json(path, {"version": 1})
            write_json(path, {"version": 2})

            self.assertEqual(read_json(path, default={}), {"version": 2})
            self.assertEqual(list(Path(temp_dir).glob(".state.json.*.tmp")), [])

    def test_project_init_and_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "The Vasquez House"
            project = init_project_folder(folder, mode="illustrate")

            self.assertTrue(is_napkin_art_project(folder))
            self.assertEqual(project.name, "The Vasquez House")
            self.assertTrue((folder / "bible.json").is_file())
            self.assertTrue((folder / "input.txt").is_file())
            self.assertTrue((folder / "chapters").is_dir())
            self.assertTrue((folder / "export").is_dir())
            self.assertTrue((folder / "loras" / "registry.json").is_file())
            self.assertEqual(get_chapter_path(folder, 1), folder / "chapters" / "ch01")
            self.assertEqual(get_images_path(folder, 2), folder / "chapters" / "ch02" / "images")
            self.assertEqual(get_loras_path(folder), folder / "loras")

            project.loras_enabled.append("watercolor_style")
            project.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project, folder)
            loaded = load_project(folder)

            self.assertEqual(loaded.name, project.name)
            self.assertEqual(loaded.loras_enabled, ["watercolor_style"])
            self.assertEqual(loaded.chapter_map[0]["folder"], "ch01")
            self.assertEqual(
                loaded.mode_options["illustrate"]["target_vignettes_per_chapter"],
                DEFAULT_TARGET_VIGNETTES_PER_CHAPTER,
            )

    def test_project_mode_options_merge_segmentation_defaults(self) -> None:
        project = Project.from_dict(
            {
                "project_name": "Legacy Project",
                "mode_options": {
                    "illustrate": {"chapter_detection": "manual"},
                    "storyboard": {"source_url": "https://example.test/script"},
                },
            }
        )

        self.assertEqual(project.mode_options["illustrate"]["chapter_detection"], "manual")
        self.assertEqual(
            project.mode_options["illustrate"]["target_vignettes_per_chapter"],
            DEFAULT_TARGET_VIGNETTES_PER_CHAPTER,
        )
        self.assertEqual(project.mode_options["storyboard"]["input_format"], "fountain")
        self.assertEqual(project.mode_options["storyboard"]["source_url"], "https://example.test/script")

    def test_project_init_persists_selected_visual_style(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "Styled Project"

            project = init_project_folder(
                folder,
                mode="illustrate",
                visual_style="  cinematic graphic novel illustration, dramatic ink  ",
            )
            saved_project = load_project(folder)
            saved_bible = load_bible(folder)

        expected = "cinematic graphic novel illustration, dramatic ink"
        self.assertEqual(project.style.suffix, expected)
        self.assertEqual(saved_project.style.suffix, expected)
        self.assertEqual(saved_bible.world_setting.art_style, expected)
        self.assertNotIn("anime", GENERIC_NEGATIVE_PROMPT)

    def test_project_init_can_seed_starter_text_without_overwriting(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "Starter"

            init_project_folder(folder, starter_text="Chapter 1\n\nYour text here.\n")
            self.assertEqual((folder / "input.txt").read_text(encoding="utf-8"), "Chapter 1\n\nYour text here.\n")
            self.assertTrue((folder / "chapters" / "ch01" / "images").is_dir())

            init_project_folder(folder, starter_text="Replacement")
            self.assertEqual((folder / "input.txt").read_text(encoding="utf-8"), "Chapter 1\n\nYour text here.\n")

    def test_recent_projects_persist_project_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            old_home = os.environ.get("NAPKIN_ART_HOME")
            os.environ["NAPKIN_ART_HOME"] = str(Path(temp_dir) / "home")
            try:
                folder = Path(temp_dir) / "Recent Story"
                project = init_project_folder(folder, mode="illustrate")
                project.chapter_map = [{"chapter": 1, "title": "Chapter 1", "folder": "ch01"}]
                save_project(project, folder)
                save_vignettes(
                    [
                        Vignette(id="ch01_v001", chapter=1, index=1),
                        Vignette(id="ch01_v002", chapter=1, index=2),
                    ],
                    get_chapter_path(folder, 1),
                )

                summary = add_recent_project(folder)
                recent = load_recent_projects()

                self.assertEqual(summary.name, "Recent Story")
                self.assertEqual(summary.chapter_count, 1)
                self.assertEqual(summary.vignette_count, 2)
                self.assertEqual(len(recent), 1)
                self.assertEqual(recent[0].path, summary.path)
                self.assertTrue((Path(os.environ["NAPKIN_ART_HOME"]) / "recent_projects.json").is_file())
            finally:
                if old_home is None:
                    os.environ.pop("NAPKIN_ART_HOME", None)
                else:
                    os.environ["NAPKIN_ART_HOME"] = old_home

    def test_recent_projects_are_deduped_limited_and_removable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            old_home = os.environ.get("NAPKIN_ART_HOME")
            os.environ["NAPKIN_ART_HOME"] = str(Path(temp_dir) / "home")
            try:
                items = [
                    RecentProject(
                        path=str(Path(temp_dir) / f"project_{index}"),
                        last_opened=f"2026-01-{index + 1:02d}T00:00:00Z",
                    )
                    for index in range(12)
                ]
                save_recent_projects(items)

                loaded = load_recent_projects()
                self.assertEqual(len(loaded), 10)

                remove_recent_project(Path(temp_dir) / "project_3")
                remaining = load_recent_projects()
                self.assertNotIn(str(Path(temp_dir) / "project_3"), [item.path for item in remaining])
            finally:
                if old_home is None:
                    os.environ.pop("NAPKIN_ART_HOME", None)
                else:
                    os.environ["NAPKIN_ART_HOME"] = old_home

    def test_bible_round_trip_and_history(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            bible = Bible(
                world_setting=WorldSetting(
                    prose_card="Salt air and old stone.",
                    period="1815",
                    geography="Marseille",
                    register="Working port",
                    visual_tone="Worn Mediterranean grandeur",
                    art_style="ink-and-watercolor book plates",
                    palette="Ochre and blue",
                    notes="Post-empire fatigue",
                ),
                characters={
                    "elena": Character(
                        id="elena",
                        display_name="Elena",
                        blurb="A central architect.",
                        prompt_tokens="silver-streaked hair",
                        approximate_age="early 40s",
                        race_or_ethnicity="Mediterranean",
                        skin_tone="warm olive skin",
                        body_build="wide",
                        body_features="powerful legs, hooked left hand",
                        hair="black wavy bob with a silver temple streak",
                        eye_color="dark hazel",
                        facial_features="long oval face, heavy brows, aquiline nose",
                        face_lora="f2",
                        portrait_path="characters/elena.png",
                        first_appears="Chapter 1",
                        appearance_history=[CharacterHistoryEntry(chapter=3, change="No ring.")],
                    )
                },
                locations={
                    "home": Location(
                        id="home",
                        display_name="Home",
                        type="Interior",
                        physical="Narrow hallway.",
                        prompt_tokens="Victorian hallway",
                    )
                },
                objects={
                    "clock": StoryObject(
                        id="clock",
                        display_name="Grandfather Clock",
                        description="Tall mahogany clock.",
                        prompt_tokens="mahogany grandfather clock",
                    )
                },
            )

            save_bible(bible, folder)
            loaded = load_bible(folder)

            self.assertEqual(loaded.world_setting.period, "1815")
            self.assertEqual(loaded.world_setting.art_style, "ink-and-watercolor book plates")
            self.assertEqual(loaded.characters["elena"].appearance_history[0].change, "No ring.")
            self.assertEqual(loaded.characters["elena"].approximate_age, "early 40s")
            self.assertEqual(loaded.characters["elena"].body_build, "wide")
            self.assertEqual(loaded.characters["elena"].body_features, "powerful legs, hooked left hand")
            self.assertIn("broad build", loaded.characters["elena"].appearance_prompt())
            self.assertIn("hooked left hand", loaded.characters["elena"].appearance_prompt())
            self.assertNotIn("hooked left hand", loaded.characters["elena"].appearance_prompt(include_body=False))
            self.assertIn("dark hazel eyes", loaded.characters["elena"].appearance_prompt())
            self.assertIn("aquiline nose", loaded.characters["elena"].appearance_prompt())
            self.assertEqual(loaded.locations["home"].type, "Interior")
            self.assertEqual(loaded.objects["clock"].prompt_tokens, "mahogany grandfather clock")

            diff = BibleDiff(
                entity_type="character",
                entity_id="elena",
                field="appearance",
                old_value="ring",
                new_value="no ring",
                chapter=3,
                note="Removed after chapter 3.",
            )
            append_bible_history(diff, folder)
            history = load_bible_history(folder)
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0].entity_id, "elena")

    def test_character_load_repairs_legacy_stringified_visual_lists(self) -> None:
        character = Character.from_dict(
            {
                "id": "elena",
                "display_name": "Elena",
                "hair": '["black hair", "shoulder-length waves"]',
                "facial_features": "['angular face', 'small cheek scar']",
                "prompt_tokens": '["direct gaze", "silver earrings"]',
            }
        )

        self.assertEqual(character.hair, "black hair, shoulder-length waves")
        self.assertEqual(character.facial_features, "angular face, small cheek scar")
        self.assertEqual(character.prompt_tokens, "direct gaze, silver earrings")
        self.assertNotIn("[", character.appearance_prompt())

    def test_vignettes_round_trip_dirty_and_versions(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            chapter = folder / "chapters" / "ch01"
            vignette = Vignette(
                id="ch01_v001",
                chapter=1,
                index=1,
                source_text="Elena stood in the doorway.",
                paragraph_range=(14, 18),
                entities_present=["elena", "home"],
                blurb="Elena stands in the dim hallway.",
                layers=VignetteLayers(
                    setting="Victorian Bristol",
                    location="Narrow hall",
                    character="Elena, tired",
                    action="Standing in doorway",
                ),
                image_prompt="Victorian hall, Elena in doorway",
                last_applied_illustration_directions="Focus on action.",
                animation_prompt="Locked camera; Elena breathes faintly as window light shifts across the wall.",
                negative_prompt="text, watermark",
                last_generated_prompt="Victorian hall, Elena in doorway",
                last_generated_negative_prompt="text, watermark",
                aspect_ratio="landscape",
                loras_active=[LoraActive(id="watercolor", weight=0.7, sha256="abc")],
                lora_suggestions=[
                    LoraSuggestion(
                        reason="Hands are prominent.",
                        suggested_type="subject",
                        suggested_tags=["hands"],
                        search_hint="hands Flux LoRA",
                    )
                ],
                seed=123,
                status=VignetteStatus.PREVIEW,
            )
            locked = Vignette(id="ch01_v002", chapter=1, index=2, locked=True)

            save_vignettes([vignette, locked], chapter)
            loaded = load_vignettes(chapter)
            self.assertEqual(loaded[0].paragraph_range, (14, 18))
            self.assertEqual(loaded[0].layers.character, "Elena, tired")
            self.assertEqual(loaded[0].status, VignetteStatus.PREVIEW)
            self.assertEqual(loaded[0].aspect_ratio, "landscape")
            self.assertEqual(loaded[0].lora_suggestions[0].suggested_tags, ["hands"])
            self.assertEqual(loaded[0].last_generated_prompt, "Victorian hall, Elena in doorway")
            self.assertEqual(loaded[0].last_generated_negative_prompt, "text, watermark")
            self.assertEqual(loaded[0].last_applied_illustration_directions, "Focus on action.")
            self.assertEqual(
                loaded[0].animation_prompt,
                "Locked camera; Elena breathes faintly as window light shifts across the wall.",
            )

            mark_chapter_dirty(folder, 1)
            dirty = load_vignettes(chapter)
            self.assertTrue(dirty[0].dirty)
            self.assertFalse(dirty[1].dirty)

            mark_clean(dirty[0])
            self.assertFalse(dirty[0].dirty)

            save_vignettes(dirty, chapter)
            mark_project_dirty(folder, skip_locked=False)
            dirty = load_vignettes(chapter)
            self.assertTrue(dirty[0].dirty)
            self.assertTrue(dirty[1].dirty)

            version = VignetteVersion(
                version=1,
                timestamp=utc_now(),
                blurb="Original blurb.",
                layers=vignette.layers,
                image_prompt=vignette.image_prompt,
                negative_prompt=vignette.negative_prompt,
                seed=123,
                steps=8,
                resolution=(256, 256),
                aspect_ratio="portrait",
                loras_active=vignette.loras_active,
                is_preview=True,
            )
            version_dir = chapter / "images" / "v001_versions"
            write_json(version_dir / "v1_prompt.json", version.to_dict())
            write_json(version_dir / "v3_prompt.json", {**version.to_dict(), "version": 3})

            self.assertEqual(list_versions(chapter, 1), [1, 3])
            self.assertEqual(load_version(chapter, 1, 1).resolution, (256, 256))
            self.assertEqual(load_version(chapter, 1, 1).aspect_ratio, "portrait")
            self.assertIsNone(load_version(chapter, 1, 2))

    def test_replace_current_image_does_not_create_numbered_version(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            chapter = Path(temp_dir) / "chapters" / "ch01"
            vignette = Vignette(id="v001", chapter=1, index=1, source_text="Scene.", next_version=4)

            current_path = replace_current_image(
                vignette,
                Image.new("RGB", (16, 16), (120, 40, 60)),
                chapter,
                is_preview=True,
                steps=12,
            )

            self.assertEqual(current_path, current_image_path(vignette, chapter, is_preview=True))
            self.assertTrue(current_path.exists())
            self.assertEqual(vignette.status, VignetteStatus.PREVIEW)
            self.assertEqual(vignette.current_version, 0)
            self.assertEqual(vignette.next_version, 4)
            self.assertEqual(list_versions(chapter, 1), [])
            self.assertIsNone(load_version(chapter, 1, 1))

    def test_snapshot_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            chapter = Path(temp_dir) / "chapters" / "ch01"
            bible = Bible(
                world_setting=WorldSetting(prose_card="A wet city."),
                characters={"elena": Character(id="elena", display_name="Elena")},
            )

            self.assertFalse(snapshot_exists(chapter))
            saved = save_snapshot(bible, chapter)
            self.assertTrue(snapshot_exists(chapter))
            loaded = load_snapshot(chapter)

            self.assertEqual(loaded.generated_at, saved.generated_at)
            self.assertEqual(loaded.world_setting.prose_card, "A wet city.")
            self.assertIn("elena", loaded.characters)

    def test_lora_registry_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            registry = {
                "watercolor": LoraEntry(
                    id="watercolor",
                    display_name="Watercolor",
                    sha256="abc",
                    scope="style",
                    trigger_word="watercolor illustration",
                    best_for=["landscapes"],
                    negative_additions=["sharp edges"],
                    conflicts_with=["noir"],
                    civitai_url="https://example.test/model",
                )
            }
            save_registry(registry, folder)
            loaded = load_registry(folder)

            self.assertEqual(loaded["watercolor"].recommended_weight, 0.8)
            self.assertEqual(loaded["watercolor"].best_for, ["landscapes"])
            self.assertEqual(loaded["watercolor"].conflicts_with, ["noir"])

    def test_lora_strength_validation_uses_backend_safe_ui_range(self) -> None:
        self.assertEqual(validate_lora_strength(0.0), 0.0)
        self.assertEqual(validate_lora_strength(2.0), 2.0)
        with self.assertRaises(ValueError):
            validate_lora_strength(-0.01)
        with self.assertRaises(ValueError):
            validate_lora_strength(2.01)

    def test_lora_backend_family_includes_all_flux2_backends(self) -> None:
        self.assertEqual(backend_lora_family("flux2_klein_local"), "flux2_klein")
        self.assertEqual(backend_lora_family("flux2_klein_base_local"), "flux2_klein")
        self.assertEqual(backend_lora_family(SHARED_FLUX2_QWEN_IMAGE_BACKEND), "flux2_klein")
        self.assertEqual(backend_lora_family("flux2_klein_layerwise_fp8_local"), "flux2_klein")
        self.assertEqual(backend_lora_family("flux2_klein_fp8_local"), "flux2_klein")
        self.assertEqual(backend_lora_family("flux2_klein_kv_fp8_local"), "flux2_klein")
        self.assertEqual(backend_lora_family("flux2_klein_qint8_local"), "flux2_klein")
        self.assertEqual(backend_lora_family("flux2_klein_4b_int8_local"), "flux2_klein")
        self.assertEqual(backend_lora_family(SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND), "flux2_klein")

    def test_lora_registration_requires_safetensors_and_hashes_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "project"
            init_project_folder(folder)
            lora_path = Path(temp_dir) / "elena.safetensors"
            lora_path.write_bytes(b"fake lora bytes")
            bad_path = Path(temp_dir) / "elena.ckpt"
            bad_path.write_bytes(b"unsafe")

            with self.assertRaises(ValueError):
                require_safetensors(bad_path)

            entry = register_lora_file(
                folder,
                lora_path,
                scope="character",
                display_name="Elena Character",
                trigger_word="elena_person",
                character_bible_id="elena",
            )
            loaded = load_registry(folder)

            self.assertEqual(entry.sha256, compute_sha256(lora_path))
            self.assertIn("elena_character", loaded)
            self.assertEqual(loaded["elena_character"].trigger_word, "elena_person")

    def test_lora_registration_accepts_peft_adapter_folder(self) -> None:
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            folder = root / "project"
            library = root / "lora_library"
            source = root / "period_peft"
            source.mkdir()
            init_project_folder(folder)
            write_json(
                source / "adapter_config.json",
                {
                    "peft_type": "LORA",
                    "base_model_name_or_path": "black-forest-labs/FLUX.2-klein-9B",
                    "target_modules": ["proj"],
                },
            )
            save_file(
                {
                    "base_model.model.diffusion_model.double_blocks.0.img_attn.proj.lora_A.weight": torch.ones((1, 1)),
                    "base_model.model.diffusion_model.double_blocks.0.img_attn.proj.lora_B.weight": torch.ones((1, 1)),
                },
                str(source / "adapter_model.safetensors"),
            )

            entry = register_lora_file(
                folder,
                source,
                scope="style",
                display_name="Period PEFT",
                trigger_word="period_style",
                copy_to=library,
            )
            resolved = resolve_lora_weight_path(entry, library)
            self.assertIsNotNone(resolved)
            assert resolved is not None
            inspection = inspect_lora_file(resolved)
            active, errors = active_loras_for_scene(
                folder,
                [entry.id],
                backend_type="flux2_klein_layerwise_fp8_local",
                lora_library=library,
            )
            resolved_is_dir = resolved.is_dir()
            resolved_hash = compute_lora_source_sha256(resolved)
            resolved_path = str(resolved)

        self.assertTrue(resolved_is_dir)
        self.assertEqual(entry.sha256, resolved_hash)
        self.assertEqual(inspection.adapter_type, "lora")
        self.assertEqual(inspection.target_family, "flux2_klein")
        self.assertIn("PEFT", inspection.message)
        self.assertEqual(errors, [])
        self.assertEqual(active[0]["path"], resolved_path)
        self.assertEqual(active[0]["adapter_type"], "lora")

    def test_lora_registration_rejects_incomplete_peft_folder(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "project"
            source = Path(temp_dir) / "broken_peft"
            source.mkdir()
            init_project_folder(folder)
            write_json(source / "adapter_config.json", {"peft_type": "LORA"})

            with self.assertRaises(ValueError) as error:
                register_lora_file(folder, source, scope="style")

        self.assertIn("missing adapter_model.safetensors or adapter_model.bin", str(error.exception))

    def test_lora_registration_rejects_unknown_scope(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "project"
            init_project_folder(folder)
            lora_path = Path(temp_dir) / "elena.safetensors"
            lora_path.write_bytes(b"fake lora bytes")

            with self.assertRaises(ValueError):
                register_lora_file(folder, lora_path, scope="misc")

    def test_lora_inspection_accepts_flux2_lokr_for_napkin_art_loader(self) -> None:
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "style.safetensors"
            save_file(
                {
                    "diffusion_model.double_blocks.0.img_attn.proj.lokr_w1": torch.ones((1, 1)),
                    "diffusion_model.double_blocks.0.img_attn.proj.lokr_w2": torch.ones((1, 1)),
                },
                str(path),
                metadata={"ss_base_model_version": "flux2_klein_9b"},
            )

            inspection = inspect_lora_file(path)
            compatible, message = lora_compatibility_message(inspection, "flux2_klein_layerwise_fp8_local")

        self.assertEqual(inspection.adapter_type, "lokr")
        self.assertEqual(inspection.target_family, "flux2_klein")
        self.assertFalse(inspection.supported_by_diffusers)
        self.assertTrue(compatible)
        self.assertIn("Napkin Art LoKR", message)

    def test_lora_compatibility_accepts_sdxl_backend(self) -> None:
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sdxl_style.safetensors"
            save_file(
                {
                    "lora_unet_down_blocks_0_attentions_0_proj_in.lora_down.weight": torch.ones((1, 1)),
                    "lora_unet_down_blocks_0_attentions_0_proj_in.lora_up.weight": torch.ones((1, 1)),
                },
                str(path),
                metadata={"ss_base_model_version": "sdxl_base_v1-0"},
            )

            inspection = inspect_lora_file(path)
            compatible, message = lora_compatibility_message(inspection, "sdxl_local")

        self.assertEqual(inspection.target_family, "sdxl")
        self.assertTrue(compatible)
        self.assertIn("Stable Diffusion", message)

    def test_lora_inspection_recognizes_metadata_light_flux2_kohya_keys(self) -> None:
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "flux2_kohya.safetensors"
            save_file(
                {
                    "lora_unet_double_blocks_0_img_attn_proj.lora_down.weight": torch.ones((1, 1)),
                    "lora_unet_double_blocks_0_img_attn_proj.lora_up.weight": torch.ones((1, 1)),
                },
                str(path),
            )

            inspection = inspect_lora_file(path)
            compatible, message = lora_compatibility_message(inspection, "flux2_klein_layerwise_fp8_local")

        self.assertEqual(inspection.adapter_type, "lora")
        self.assertEqual(inspection.target_family, "flux2_klein")
        self.assertTrue(compatible)
        self.assertIn("FLUX.2 Klein", message)

    def test_lora_inspection_recognizes_sai_flux2_metadata(self) -> None:
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "natural_beauty.safetensors"
            save_file(
                {
                    "lora_unet_double_blocks_0_img_attn_proj.lora_down.weight": torch.ones((1, 1)),
                    "lora_unet_double_blocks_0_img_attn_proj.lora_up.weight": torch.ones((1, 1)),
                },
                str(path),
                metadata={
                    "modelspec.architecture": "Flux.2-klein-9b/lora",
                    "ss_base_model_version": "flux_2_klein_9b",
                    "ss_sd_model_name": "flux-2-klein-base-9b.safetensors",
                },
            )

            inspection = inspect_lora_file(path)
            compatible, _message = lora_compatibility_message(inspection, "flux2_klein_layerwise_fp8_local")

        self.assertEqual(inspection.target_family, "flux2_klein")
        self.assertTrue(compatible)

    def test_active_loras_for_scene_resolves_and_validates_ordinary_flux2_lora(self) -> None:
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            folder = root / "project"
            library = root / "lora_library"
            library.mkdir()
            init_project_folder(folder)
            path = library / "period_style.safetensors"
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
                    "period_style": LoraEntry(
                        id="period_style",
                        display_name="Period Style",
                        sha256=compute_sha256(path),
                        scope="style",
                        trigger_word="period_style",
                        recommended_weight=0.65,
                    )
                },
                folder,
            )

            active, errors = active_loras_for_scene(
                folder,
                ["period_style"],
                backend_type="flux2_klein_layerwise_fp8_local",
                lora_library=library,
            )

        self.assertEqual(errors, [])
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["id"], "period_style")
        self.assertEqual(active[0]["weight"], 0.65)
        self.assertEqual(active[0]["trigger_word"], "period_style")

    def test_active_loras_for_scene_applies_same_weight_file_once(self) -> None:
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            folder = root / "project"
            library = root / "lora_library"
            library.mkdir()
            init_project_folder(folder)
            path = library / "period_style.safetensors"
            save_file(
                {
                    "diffusion_model.double_blocks.0.img_attn.proj.lora_A.weight": torch.ones((1, 1)),
                    "diffusion_model.double_blocks.0.img_attn.proj.lora_B.weight": torch.ones((1, 1)),
                },
                str(path),
                metadata={"ss_base_model_version": "flux2_klein_9b"},
            )
            digest = compute_sha256(path)
            save_registry(
                {
                    "period_style": LoraEntry(
                        id="period_style",
                        display_name="Period Style",
                        sha256=digest,
                        scope="style",
                    ),
                    "period_style_copy": LoraEntry(
                        id="period_style_copy",
                        display_name="Period Style Copy",
                        sha256=digest,
                        scope="style",
                        trigger_word="period_style",
                    ),
                },
                folder,
            )

            active, errors = active_loras_for_scene(
                folder,
                ["period_style", "period_style_copy"],
                backend_type="flux2_klein_layerwise_fp8_local",
                lora_library=library,
            )

        self.assertEqual(errors, [])
        self.assertEqual([item["id"] for item in active], ["period_style"])

    def test_active_loras_for_scene_fails_fast_for_enabled_incompatible_lora(self) -> None:
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            folder = root / "project"
            library = root / "lora_library"
            library.mkdir()
            init_project_folder(folder)
            path = library / "style.safetensors"
            save_file(
                {
                    "diffusion_model.double_blocks.0.img_attn.proj.lokr_w1": torch.ones((1, 1)),
                    "diffusion_model.double_blocks.0.img_attn.proj.lokr_w2": torch.ones((1, 1)),
                },
                str(path),
                metadata={"ss_base_model_version": "krea2"},
            )
            save_registry(
                {
                    "style": LoraEntry(
                        id="style",
                        display_name="Style",
                        sha256=compute_sha256(path),
                        scope="style",
                    )
                },
                folder,
            )

            with self.assertRaises(LoraCompatibilityError) as error:
                active_loras_for_scene(
                    folder,
                    ["style"],
                    backend_type="flux2_klein_layerwise_fp8_local",
                    lora_library=library,
                )

        self.assertIn("targets krea2", str(error.exception))

    def test_global_config_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            old_home = os.environ.get("NAPKIN_ART_HOME")
            os.environ["NAPKIN_ART_HOME"] = temp_dir
            try:
                default_config = load_global_config()
                self.assertEqual(default_config.llm.backend, SHARED_FLUX2_QWEN_LLM_BACKEND)
                self.assertEqual(default_config.llm.n_ctx, 16384)
                self.assertEqual(default_config.image_backend.type, SHARED_FLUX2_QWEN_IMAGE_BACKEND)
                self.assertTrue(uses_shared_flux2_qwen(default_config.llm, default_config.image_backend))
                self.assertEqual(default_config.ui.text_scale, 1.0)

                config = GlobalConfig(
                    llm=LlmConfig(
                        backend="transformers",
                        model_path="C:/models/qwen",
                        n_ctx=4096,
                        n_gpu_layers=12,
                    ),
                    image_backend=ImageBackendConfig(
                        type="api",
                        model_path="C:/models/flux",
                        transformer_path="C:/models/flux-transformer-qint8",
                        endpoint_url="https://api.example.test",
                        api_key="sk-test",
                    ),
                )
                config.ui.text_scale = 1.25
                save_global_config(config)
                loaded = load_global_config()

                self.assertEqual(loaded.llm.backend, "transformers")
                self.assertEqual(loaded.llm.model_path, "C:/models/qwen")
                self.assertEqual(loaded.image_backend.type, "api")
                self.assertEqual(loaded.image_backend.transformer_path, "C:/models/flux-transformer-qint8")
                self.assertEqual(loaded.image_backend.endpoint_url, "https://api.example.test")
                self.assertIsNone(loaded.pipeline_key)
                self.assertEqual(loaded.ui.text_scale, 1.25)
            finally:
                if old_home is None:
                    os.environ.pop("NAPKIN_ART_HOME", None)
                else:
                    os.environ["NAPKIN_ART_HOME"] = old_home

    def test_model_presets_match_expanded_config_paths(self) -> None:
        llm_preset = next(preset for preset in LLM_MODEL_PRESETS if preset.key == "qwen2.5-7b-hf")
        image_preset = next(preset for preset in IMAGE_MODEL_PRESETS if preset.key == "flux2-klein-layerwise-fp8")

        llm_config = llm_preset.to_config()
        llm_config.model_path = str(Path(llm_config.model_path).expanduser())
        image_config = image_preset.to_config()
        image_config.model_path = str(Path(image_config.model_path or "").expanduser())

        self.assertEqual(find_llm_preset(llm_config), llm_preset)
        self.assertEqual(find_image_model_preset(image_config), image_preset)

    def test_high_quality_uses_resident_undistilled_flux2_base_for_loras(self) -> None:
        high = next(preset for preset in IMAGE_QUALITY_PRESETS if preset.key == "high")
        image_preset = get_image_model_preset(high.model_preset_key)

        self.assertIsNotNone(image_preset)
        self.assertEqual(image_preset.key, "flux2-klein-base-9b-shared-qwen")
        self.assertEqual(image_preset.backend_type, SHARED_FLUX2_QWEN_IMAGE_BACKEND)
        self.assertIn("flux2-klein-base-9b-fp8", image_preset.model_path)
        self.assertIn("flux2-klein-9b", image_preset.transformer_path)

    def test_generation_pipeline_presets_resolve_to_complete_shared_pairs(self) -> None:
        self.assertEqual({preset.quality_key for preset in GENERATION_PIPELINE_PRESETS}, {"low", "high"})
        for preset in GENERATION_PIPELINE_PRESETS:
            llm, image = generation_pipeline_configs(preset)

            self.assertTrue(uses_shared_flux2_qwen(llm, image))
            self.assertEqual(find_generation_pipeline_preset(llm, image), preset)
            self.assertTrue(preset.capabilities)
            self.assertGreater(preset.health_test_steps, 0)

    def test_shared_qwen_default_presets_pair_the_same_component_folder(self) -> None:
        llm_preset = next(preset for preset in LLM_MODEL_PRESETS if preset.key == "flux2-qwen3-8b-shared")
        image_preset = next(
            preset for preset in IMAGE_MODEL_PRESETS if preset.key == "flux2-klein-base-9b-shared-qwen"
        )

        self.assertEqual(llm_preset.backend, SHARED_FLUX2_QWEN_LLM_BACKEND)
        self.assertEqual(image_preset.backend_type, SHARED_FLUX2_QWEN_IMAGE_BACKEND)
        self.assertIn("base-9b-fp8", image_preset.model_path)
        self.assertTrue(uses_shared_flux2_qwen(llm_preset.to_config(), image_preset.to_config()))

    def test_low_quality_pairs_distilled_4b_with_its_int8_qwen(self) -> None:
        low = next(preset for preset in IMAGE_QUALITY_PRESETS if preset.key == "low")
        image_preset = get_image_model_preset(low.model_preset_key)
        llm_preset = next(preset for preset in LLM_MODEL_PRESETS if preset.key == "flux2-qwen3-4b-shared-int8")

        self.assertIsNotNone(image_preset)
        self.assertEqual(image_preset.backend_type, SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND)
        self.assertEqual(llm_preset.n_ctx, 4096)
        self.assertEqual(llm_preset.model_path, image_preset.model_path)
        self.assertTrue(uses_shared_flux2_qwen(llm_preset.to_config(), image_preset.to_config()))

    def test_shared_qwen_pair_rejects_different_component_paths(self) -> None:
        self.assertFalse(
            uses_shared_flux2_qwen(
                LlmConfig(backend=SHARED_FLUX2_QWEN_LLM_BACKEND, model_path="qwen-a"),
                ImageBackendConfig(
                    type=SHARED_FLUX2_QWEN_IMAGE_BACKEND,
                    model_path="base",
                    transformer_path="qwen-b",
                ),
            )
        )

    def test_illustrious_sdxl_preset_matches_config(self) -> None:
        image_preset = next(preset for preset in IMAGE_MODEL_PRESETS if preset.key == "illustrious-xl-v2")
        image_config = image_preset.to_config()
        image_config.model_path = str(Path(image_config.model_path or "").expanduser())

        self.assertEqual(image_preset.backend_type, "sdxl_local")
        self.assertIn("Illustrious-XL-v2.0.safetensors", image_preset.model_path)
        self.assertEqual(find_image_model_preset(image_config), image_preset)

    def test_gpu_llm_preset_uses_same_model_with_full_offload(self) -> None:
        cpu_preset = next(preset for preset in LLM_MODEL_PRESETS if preset.key == "qwen2.5-3b-q4_k_m")
        gpu_preset = next(preset for preset in LLM_MODEL_PRESETS if preset.key == "qwen2.5-3b-q4_k_m-gpu")

        self.assertEqual(cpu_preset.model_path, gpu_preset.model_path)
        self.assertEqual(cpu_preset.n_gpu_layers, 0)
        self.assertEqual(gpu_preset.n_gpu_layers, -1)
        self.assertEqual(find_llm_preset(gpu_preset.to_config()), gpu_preset)

    def test_qwen3_moe_preset_uses_32k_context_and_full_gpu_offload(self) -> None:
        preset = next(preset for preset in LLM_MODEL_PRESETS if preset.key == "qwen3-30b-a3b-q4_k_m-gpu")

        self.assertIn("Qwen3-30B-A3B-Q4_K_M.gguf", preset.model_path)
        self.assertEqual(preset.n_ctx, 32768)
        self.assertEqual(preset.n_gpu_layers, -1)
        self.assertEqual(find_llm_preset(preset.to_config()), preset)

    def test_image_quality_presets_resolve_to_model_presets(self) -> None:
        keys = {preset.key for preset in IMAGE_QUALITY_PRESETS}

        self.assertEqual(keys, {"low", "high"})
        for quality in IMAGE_QUALITY_PRESETS:
            image_preset = get_image_model_preset(quality.model_preset_key)
            self.assertIsNotNone(image_preset)
            self.assertEqual(find_image_quality_preset(image_preset.to_config()), quality)

        tiny_sd = next(preset for preset in IMAGE_MODEL_PRESETS if preset.key == "sd-tiny")
        self.assertIsNone(find_image_quality_preset(tiny_sd.to_config()))

    def test_missing_optional_fields_load_defaults(self) -> None:
        project = Project.from_dict({"project_name": "Sparse"})
        self.assertEqual(project.mode, "illustrate")
        self.assertTrue(project.image_gen.suppress_explicit)
        self.assertEqual(project.image_gen.resolution, (512, 512))
        self.assertEqual(project.illustration_directions, "")
        self.assertEqual(project.style.negative_base, GENERIC_NEGATIVE_PROMPT)
        self.assertIn("bad hands", project.style.negative_base)

        bible = Bible.from_dict({"characters": {"x": {"id": "x", "display_name": "X"}}})
        self.assertEqual(bible.characters["x"].face_lora, None)
        self.assertEqual(bible.world_setting.prose_card, "")
        self.assertEqual(Bible.from_dict({"world_setting": {"style": "noir comics"}}).world_setting.art_style, "noir comics")

        vignette = Vignette.from_dict({"id": "v1", "chapter": 1, "index": 1})
        self.assertEqual(vignette.status, VignetteStatus.PENDING)
        self.assertEqual(vignette.next_version, 1)

    def test_project_migrates_legacy_chapter_illustration_directions(self) -> None:
        project = Project.from_dict(
            {
                "project_name": "Legacy directions",
                "chapter_map": [
                    {
                        "chapter": 1,
                        "title": "Chapter 1",
                        "folder": "ch01",
                        "illustration_directions": "Focus on quiet environmental storytelling.",
                    }
                ],
            }
        )

        self.assertEqual(
            project.illustration_directions,
            "Focus on quiet environmental storytelling.",
        )
        self.assertEqual(
            project.to_dict()["illustration_directions"],
            "Focus on quiet environmental storytelling.",
        )

    def test_frankenstein_fixture_and_sample_project_load(self) -> None:
        fixture_path = ROOT / "tests" / "fixtures" / "frankenstein_ch1.txt"
        sample_project = ROOT / "samples" / "frankenstein_ch1"

        self.assertTrue(fixture_path.is_file())
        chapter_text = fixture_path.read_text(encoding="utf-8")
        self.assertTrue(chapter_text.startswith("Chapter 1"))
        self.assertIn("Geneva", chapter_text)
        self.assertGreater(len(chapter_text.split()), 1500)

        self.assertTrue(is_napkin_art_project(sample_project))
        project = load_project(sample_project)
        self.assertEqual(project.name, "Frankenstein Full Text")
        self.assertEqual(project.chapter_map, [])
        self.assertEqual(project.loras_enabled, [])
        sample_text = (sample_project / "input.txt").read_text(encoding="utf-8")
        self.assertIn("Chapter 24", sample_text)
        self.assertGreater(len(sample_text.split()), 70000)
        summary = summarize_project(sample_project)
        self.assertEqual(summary.chapter_count, 24)
        self.assertFalse((sample_project / "bible.json").exists())
        self.assertFalse((sample_project / "chapters").exists())

    def test_storyboard_sample_project_counts_screenplay_panels(self) -> None:
        sample_project = ROOT / "samples" / "night_of_living_dead_storyboard"

        self.assertTrue(is_napkin_art_project(sample_project))
        project = load_project(sample_project)
        self.assertEqual(project.name, "Night of the Living Dead Storyboard Sample")
        self.assertEqual(project.mode, "storyboard")
        self.assertEqual(project.mode_options["storyboard"]["input_format"], "fountain")
        self.assertIn("wikisource.org", project.mode_options["storyboard"]["source_url"])

        sample_text = (sample_project / "input.txt").read_text(encoding="utf-8")
        self.assertIn("EXT. CEMETERY ROAD - DAY", sample_text)
        self.assertIn("[WIDE - rural road", sample_text)

        summary = summarize_project(sample_project)
        self.assertEqual(summary.chapter_count, 4)
        self.assertEqual(summary.vignette_count, 10)


if __name__ == "__main__":
    unittest.main()
