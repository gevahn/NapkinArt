# Napkin Art — Tiered Implementation Plan

This document breaks the full Napkin Art design into discrete implementation tiers.
Each tier produces a testable, runnable state. No tier assumes the next one exists.
The design document (`napkin_art_design.md`) is the authoritative reference for all
implementation details — this document tells the agent what to build and in what
order, not how to build it.

Each tier ends with a explicit **done when** checklist. Do not proceed to the next
tier until every item is checked. If a checklist item reveals a design gap, consult
the design doc. If the design doc doesn't cover it, make the minimal reasonable
decision and note it in a `DECISIONS.md` file in the repo root.

---

## Tier 0 — Developer Environment

**Goal:** A working Python environment on the developer's machine that can run
Napkin Art's dependencies. No UI, no models, no pipeline. Just a confirmed working
environment.

**Tasks**

1. Create repo structure:
   ```
   napkin/
     main.py
     pipeline/
     bible/
     ui/
     models/
     export/
     launcher/
     requirements/
       mac-arm64.txt
       windows-nvidia.txt
       windows-amd.txt
       windows-cpu.txt
     DECISIONS.md
     BUILD.md
   ```

2. Write `requirements/mac-arm64.txt` with pinned versions:
   - torch (MPS backend)
   - diffusers (from source)
   - llama-cpp-python (Metal backend)
   - huggingface-hub
   - imgui-bundle
   - Pillow
   - reportlab

3. Write `BUILD.md` covering:
   - Mac: uv + pip install from requirements file
   - Windows NVIDIA: CUDA wheel index
   - Windows AMD: ROCm HIP SDK + PyTorch source build steps
   - Developer run: `python main.py`

4. Write a minimal `main.py` that imports all major dependencies and prints
   their versions. This confirms the environment works end to end.

5. Write `DECISIONS.md` with initial architectural decisions and rationale.

**Done when:**
- [ ] `python main.py` runs without import errors on the developer machine
- [ ] All dependency versions are pinned in requirements files
- [ ] BUILD.md covers all three platform paths
- [ ] DECISIONS.md exists and is seeded

---

## Tier 1 — Data Model

**Goal:** All project data structures defined, serializable, and unit tested.
No AI, no UI, no pipeline. Pure Python data layer.

**Tasks**

1. **Project schema** (`bible/project.py`):
   - `Project` dataclass: name, napkin_art_version, mode, mode_options, image_gen
     settings, style config, loras_enabled list
   - `load_project(folder: Path) -> Project`
   - `save_project(project: Project, folder: Path)`
   - `is_napkin_art_project(folder: Path) -> bool`

2. **Bible schema** (`bible/bible.py`):
   - `WorldSetting`: prose_card + structured fields
   - `Character`: id, display_name, blurb, prompt_tokens, face_lora (str | None),
     first_appears, appearance_history
   - `face_lora` is either a bundled face ID ("m1"-"f3") or a user LoRA ID from
     the project registry, or None
   - `Location`: id, display_name, physical, prompt_tokens
   - `Bible`: world_setting, characters, locations
   - `load_bible(folder: Path) -> Bible`
   - `save_bible(bible: Bible, folder: Path)`
   - `load_bible_history(folder: Path) -> list[BibleDiff]`
   - `append_bible_history(diff: BibleDiff, folder: Path)`

3. **Vignette schema** (`bible/vignette.py`):
   - `VignetteLayers`: setting, location, character, action
   - `LoraActive`: id, weight, sha256
   - `LoraSuggestion`: reason, suggested_type, suggested_tags, search_hint,
     dismissed
   - `VignetteVersion`: version, timestamp, blurb, layers, image_prompt,
     negative_prompt, seed, steps, resolution, loras_active, is_preview
   - `Vignette`: all fields per design doc including blurb, preview_path,
     image_path, current_version, next_version, status enum
     (pending/preview/rendered/failed), dirty, locked, loras_active,
     lora_suggestions, temporal_note, narrative_weight, aspect_ratio, seed
   - `load_vignettes(chapter_path: Path) -> list[Vignette]`
   - `save_vignettes(vignettes: list[Vignette], chapter_path: Path)`
   - Version helpers:
     - `get_versions_dir(chapter_path, vignette_index) -> Path`
     - `load_version(chapter_path, vignette_index, version_num) -> VignetteVersion | None`
     - `list_versions(chapter_path, vignette_index) -> list[int]`
   - Dirty helpers:
     - `mark_chapter_dirty(project_folder, chapter_num, skip_locked=True)`
     - `mark_project_dirty(project_folder, skip_locked=True)`
     - `mark_clean(vignette: Vignette)`

4. **Bible snapshot schema** (`bible/snapshot.py`):
   - `BibleSnapshot`: generated_at, napkin_art_version, world_setting, characters,
     locations — identical to Bible but with timestamp metadata
   - `save_snapshot(bible: Bible, chapter_path: Path)`
   - `load_snapshot(chapter_path: Path) -> BibleSnapshot`
   - `snapshot_exists(chapter_path: Path) -> bool`

4. **LoRA registry schema** (`bible/lora_registry.py`):
   - `LoraEntry`: id, display_name, sha256, scope, trigger_word,
     character_bible_id, description, best_for, recommended_weight,
     negative_additions, conflicts_with, civitai_url, huggingface_repo,
     trained_locally
   - `load_registry(project_folder: Path) -> dict[str, LoraEntry]`
   - `save_registry(registry: dict, project_folder: Path)`

5. **Global config schema** (`models/config.py`):
   - `LlmConfig`: model_path, n_ctx, n_gpu_layers
   - `ImageBackendConfig`: type, model_path, endpoint_url, api_key
   - `GlobalConfig`: llm, image_backend
   - `load_global_config() -> GlobalConfig`
   - `save_global_config(config: GlobalConfig)`
   - Path: `~/.napkin-art/models.json`

6. **Project folder layout helpers** (`bible/project.py`):
   - `get_chapter_path(folder, chapter_num) -> Path`
   - `get_images_path(folder, chapter_num) -> Path`
   - `get_loras_path(folder) -> Path`
   - `init_project_folder(folder, mode) -> Project`

7. **Unit tests** (`tests/test_data_model.py`):
   - Round-trip serialize/deserialize for all schemas
   - `init_project_folder` creates correct directory structure
   - `is_napkin_art_project` returns True/False correctly
   - Missing optional fields load with correct defaults
   - Version field present after save

**Done when:**
- [ ] All dataclasses defined with correct field types
- [ ] Load/save round-trips pass for all schemas
- [ ] `init_project_folder` creates correct directory tree
- [ ] All unit tests pass
- [ ] No AI dependencies imported anywhere in this tier

---

## Tier 2 — LLM Wrapper

**Goal:** A working llama-cpp-python wrapper that can load a model, run
completions with grammar-constrained JSON output, and unload cleanly.
Tested against a small local model (3B is fine for this tier).

**Tasks**

1. **LLM wrapper** (`pipeline/llm.py`):
   - `LLM` class:
     - `load(model_path, n_ctx, n_gpu_layers)`
     - `unload()`
     - `complete(prompt, system_prompt, grammar_schema=None, thinking=False) -> str`
     - `complete_json(prompt, system_prompt, schema: dict) -> dict`
   - Grammar compiled from JSON schema via `LlamaGrammar.from_json_schema`
   - Thinking mode toggled via Qwen3 `/think` tag injection
   - Context assembly helper: `assemble_context(system, bible_entries, source_text,
     output_instruction) -> str`

2. **Smoke test** (`tests/test_llm.py`):
   - Load a 3B GGUF model
   - Run a simple JSON extraction (extract a name and age from a sentence)
   - Verify grammar-constrained output is valid JSON matching the schema
   - Unload and confirm memory is released

**Done when:**
- [ ] LLM loads and unloads without error
- [ ] `complete_json` returns schema-valid JSON for a simple extraction
- [ ] Grammar constraint prevents invalid JSON output
- [ ] Unload releases GPU memory (verify via torch/system memory before/after)
- [ ] Thinking mode injects correct tag and returns parseable output

---

## Tier 3 — Text Pipeline (Illustrate Mode)

**Goal:** Full text pipeline for illustrate mode. Input: manuscript text.
Output: populated `bible.json` and `vignettes.json` with four-layer prompts
and seeds. No UI, no images. Run from command line against a sample chapter.

Use a 3B-7B model for development. The pipeline logic must work correctly
at any model size — quality improves with larger models but correctness
(valid JSON, correct structure) must hold at 3B.

**Tasks**

1. **Chapter detection pass** (`pipeline/passes/pass_chapter_detect.py`):
   - `detect_chapters(llm, text: str) -> list[ChapterBoundary] | None`
   - `ChapterBoundary`: chapter, start_paragraph, title
   - Returns None if no boundaries found
   - `auto_split_chapters(llm, text: str) -> list[ChapterBoundary]`
   - Used when user chooses "Split automatically"
   - Word count threshold: < 5000 words → skip, return single chapter
   - `chapter_detection` field written to project.json on completion

2. **Chapter detection UI** (`ui/chapter_detection.py`):
   - Confirmation screen: chapter list with titles and opening line previews
   - No-chapters screen: two-button choice
   - Both screens: [Continue] and [Process as one section]
   - Read-only — no editing of detected breaks

3. **Pass 0 — World setting** (`pipeline/passes/pass0_world_setting.py`):
   - `extract_world_setting(llm, author_note: str | None, manuscript_excerpt: str) -> WorldSetting`
   - Author note path: inject note as input
   - Inferred path: inject first 2000 words of manuscript
   - Both paths produce identical output schema
   - Re-synthesis: `resynthesize_world_setting(llm, prose_card: str) -> WorldSetting`
     (for when user edits the prose card)

2. **Pass 1 — Character extraction** (`pipeline/passes/pass1_characters.py`):
   - `extract_characters(llm, chapter_text: str, existing: dict) -> dict[str, Character]`
   - Merges new characters into existing bible
   - Flags updated descriptions for review rather than overwriting

3. **Pass 2 — Location extraction** (`pipeline/passes/pass2_locations.py`):
   - `extract_locations(llm, chapter_text: str, existing: dict) -> dict[str, Location]`
   - Same merge pattern as Pass 1

4. **Pass 3 — Vignette segmentation** (`pipeline/passes/pass3_segmentation.py`):
   - `segment_vignettes(llm, chapter_text: str, bible: Bible) -> list[Vignette]`
   - Output: list of Vignette objects with paragraph_range, entities_present,
     temporal_note, narrative_weight populated. Layers empty at this stage.

5. **Pass 4a — Layer extraction** (`pipeline/passes/pass4a_layer_extraction.py`):
   - `extract_layers(llm, vignette: Vignette, bible: Bible) -> VignetteLayers`
   - Per-vignette, non-thinking mode
   - Populates location_id, entities_present, action, temporal_note, aspect_ratio

6. **Pass 4b — Layer synthesis** (`pipeline/passes/pass4b_layer_synthesis.py`):
   - `synthesize_layers(llm, vignette: Vignette, bible: Bible) -> VignetteLayers`
   - Per-vignette, thinking mode
   - Populates setting_layer, location_layer, character_layer, action_layer
   - Flashback handling: reconstructs character appearance from history

7. **Pass 5 — Prompt synthesis** (`pipeline/passes/pass5_prompt_synthesis.py`):
   - `synthesize_prompt(llm, vignette: Vignette, lora_registry: dict,
     loras_enabled: list, style_config: dict) -> tuple[str, str, list[LoraActive], list[LoraSuggestion]]`
   - Returns: image_prompt, negative_prompt, loras_active, lora_suggestions
   - LoRA selection logic per design doc (scope rules, hierarchy from blurb,
     weight budget 1.8)
   - Weakness vocabulary for suggestions
   - Seeds assigned randomly here and stored in vignette

8. **Pass 6 — Bible mutation** (`pipeline/passes/pass6_bible_mutation.py`):
   - `detect_mutations(llm, chapter_text: str, bible: Bible) -> list[BibleDiff]`
   - Returns diff list for user review, does not apply automatically

9. **Pipeline orchestrator** (`pipeline/illustrate_pipeline.py`):
   - `run_text_pipeline(project_folder: Path, chapter_num: int, llm: LLM) -> None`
   - Writes `ch{n}/bible_snapshot.json` at the start of processing each chapter
     (before any passes run — records the input bible state)
   - Runs passes 0-6 in sequence
   - Saves after each pass (resumable)
   - Skips Pass 0 if `bible.world_setting` already exists

10. **CLI runner** (`scripts/run_pipeline.py`):
    - `python scripts/run_pipeline.py --project /path/to/project --chapter 1`
    - Loads project, runs text pipeline, prints summary
    - Used for development testing without UI

11. **Sample chapter** (`tests/fixtures/frankenstein_ch1.txt`):
    - First chapter of Frankenstein (public domain)
    - Used as the standard test input throughout development

12. **Pipeline tests** (`tests/test_illustrate_pipeline.py`):
    - Run full pipeline against sample chapter with a 3B model
    - Verify: bible populated with at least 1 character and 1 location
    - Verify: vignettes segmented (at least 3 for a full chapter)
    - Verify: all vignettes have valid four-layer prompts
    - Verify: all seeds are set
    - Verify: prompts are under 200 tokens

**Done when:**
- [ ] Chapter detection correctly identifies explicit markers in a sample with chapters
- [ ] Auto-split produces 8-15 reasonable sections on unstructured long text
- [ ] Short text (< 5000 words) skips detection without question
- [ ] chapter_map written to project.json correctly for all three paths
- [ ] All 7 pipeline passes run without error against the sample chapter
- [ ] Output bible has characters, locations, and world setting
- [ ] All vignettes have populated four-layer prompts and seeds
- [ ] Pipeline is resumable (re-running skips completed passes)
- [ ] Pipeline tests pass with a 3B model
- [ ] CLI runner works from command line

---

## Tier 4 — Text Pipeline (Storyboard Mode)

**Goal:** Storyboard mode text pipeline. Input: Fountain or plain-text screenplay.
Output: scene/panel hierarchy with four-layer prompts. Shares character/location
extraction and prompt synthesis from Tier 3.

**Tasks**

1. **Screenplay parser** (`pipeline/screenplay_parser.py`):
   - `parse_fountain(text: str) -> list[ScreenplayScene]`
   - `parse_plain(text: str) -> list[ScreenplayScene]`
   - `ScreenplayScene`: heading, location, time_of_day, interior, action_lines,
     dialogue, shot_notes
   - Shot annotations parsed from `[WIDE - establishing]` syntax in action lines
   - Scene headings: `INT./EXT. LOCATION - TIME`

2. **Storyboard pipeline** (`pipeline/storyboard_pipeline.py`):
   - `run_text_pipeline(project_folder: Path, llm: LLM) -> None`
   - Shares Pass 1, 2, 5 from illustrate mode
   - Replaces Pass 3 with parser-based segmentation
   - Replaces Pass 4 with action-line synthesis (no inference needed for
     structure — action lines are already visual)
   - Shot notes injected verbatim as composition tokens

3. **Sample screenplay** (`tests/fixtures/sample_scene.fountain`):
   - A short 2-scene Fountain format sample for testing

4. **Parser tests** (`tests/test_screenplay_parser.py`):
   - Correct scene boundary detection
   - Shot note extraction from `[...]` syntax
   - INT/EXT and time-of-day parsing
   - Dialogue extraction

**Done when:**
- [ ] Parser handles Fountain format correctly
- [ ] Shot notes pass through to prompts verbatim
- [ ] Storyboard pipeline produces vignettes with scene/panel hierarchy
- [ ] Shared passes (1, 2, 5) work identically in both modes
- [ ] Parser tests pass

---

## Tier 5 — Image Pipeline

**Goal:** Working image generation. Input: vignette with prompt, seed, and
loras_active. Output: preview PNG and (on demand) full-res PNG. No UI yet —
called from CLI.

**Tasks**

1. **ImageBackend interface** (`pipeline/image_backend.py`):
   - `ImageRequest` dataclass
   - `ImageBackend` abstract base class: `load()`, `unload()`, `generate(request) -> Image`

2. **FluxLocalBackend** (`pipeline/backends/flux_local.py`):
   - Loads Flux.1-dev via diffusers
   - MPS / CUDA / HIP device selection from global config
   - LoRA fusing strategy per design doc
   - `generate()` implements two-pass: preview and render
   - SHA256 verification of loaded LoRA files against registry
   - Bundled face LoRAs loaded from `~/.napkin-art/lora_library/` by face ID
     ("m1"-"f3") — same loading path as user LoRAs, distinguished only by
     `scope: "bundled_face"` in the registry entry

3. **Portrait thumbnail generation** (`pipeline/portrait.py`):
   - `generate_portrait(lora_id: str, trigger_word: str, backend: ImageBackend) -> PIL.Image`
   - Generates a 96×96 neutral face portrait using the LoRA
   - Called once when a user adds a character LoRA, cached as
     `loras/previews/{id}_portrait.png`
   - Bundled faces have pre-generated portraits bundled with Napkin Art

4. **Image reference conditioning** (`pipeline/image_backend.py`):
   - Add `reference_images: list[tuple[PIL.Image, float]]` to `ImageRequest`
     — list of (image, conditioning_strength) pairs
   - `FluxLocalBackend.generate()`: when reference_images present, use Flux
     Kontext if available, fall back to Flux Redux, fall back to no reference
   - Per-character reference resolution in `image_pipeline.py`:
     for each character in `entities_present`, if `portrait_path` exists
     and file is present, include as reference at strength 0.65 (tunable)

3. **ApiBackend** (`pipeline/backends/api_backend.py`):
   - HTTP POST to configured endpoint
   - API key from global config only
   - LoRA handling: per-provider, noted in config

4. **VRAM manager** (`pipeline/vram_manager.py`):
   - `unload_llm()` — releases LLM from VRAM
   - `unload_image_pipeline()` — releases Flux pipeline from VRAM
   - Called by orchestrator between text and image phases

5. **Version manager** (`pipeline/versions.py`):
   - `save_version(vignette: Vignette, image: PIL.Image, chapter_path: Path,
     is_preview: bool) -> int`
     - Saves image as `v{next_version}_preview.png` or `v{next_version}.png`
     - Saves `v{next_version}_prompt.json` with full generation metadata
     - Copies to current files (`v003_preview.png` / `v003.png`)
     - Increments `current_version` and `next_version` in vignette
     - Returns new version number
   - `make_current(vignette: Vignette, version_num: int, chapter_path: Path)`
     - Copies version files to current position
     - Updates `current_version` in vignette
   - `delete_version(vignette: Vignette, version_num: int, chapter_path: Path)`
     - Removes version image and prompt files
     - Cannot delete current version — raises error if attempted
   - `clear_vignette(vignette: Vignette, chapter_path: Path)`
     - Removes all version files, resets counters, sets status to pending
   - `list_versions(vignette: Vignette, chapter_path: Path) -> list[int]`
     - Returns sorted list of existing version numbers (gaps allowed)

6. **Image pipeline orchestrator** (`pipeline/image_pipeline.py`):
   - `run_preview_pass(project_folder: Path, chapter_num: int, backend: ImageBackend)`
     — generates all previews sequentially
   - `render_vignette(vignette: Vignette, backend: ImageBackend)`
     — renders single vignette at full resolution
   - Both update vignette status and save after each image

6. **CLI runner extension** (`scripts/run_pipeline.py`):
   - Add `--images preview` and `--images render` flags
   - Run text pipeline then image pipeline in sequence

7. **Image pipeline tests** (`tests/test_image_pipeline.py`):
   - Generate one preview from a hardcoded prompt and seed
   - Verify output file exists and is a valid PNG
   - Verify same seed + same prompt produces identical image (determinism)
   - Verify preview is 256×256
   - Benchmark: subject LoRA fuse/unfuse vs unfused — log result to DECISIONS.md

**Done when:**
- [ ] FluxLocalBackend generates a preview image from a test prompt
- [ ] MPS backend verified on Mac (if available)
- [ ] ROCm/HIP backend verified on AMD (if available)
- [ ] Same seed produces identical image on consecutive runs
- [ ] Preview is exactly 256×256
- [ ] LoRA fusing benchmark completed and result documented in DECISIONS.md
- [ ] LLM → image pipeline VRAM handoff works without OOM

---

## Tier 6 — Minimal UI Shell

**Goal:** A working ImGui application window with the icon bar, overview mode,
and iteration mode. No AI calls yet — hardcoded test data. Confirms the UI
framework works and the layout is correct before wiring up the pipeline.

**Tasks**

1. **ImGui application** (`ui/app.py`):
   - Single window, icon bar on far left (~40px)
   - Overview mode: vignette grid with status icons
   - Iteration mode: text left, image top-right, blurb bottom-right
   - Toggle between modes: double-click vignette in overview → iteration,
     back arrow or Escape → overview

2. **Icon bar** (`ui/icon_bar.py`):
   - Three icons: ≡ Chapters, ✦ Assistant, ⚙ Settings
   - Click icon → slide in panel over content, click again → close
   - Only one panel open at a time
   - Chapters panel: chapter/vignette tree with status icons
   - Settings panel: placeholder for now
   - Assistant panel: placeholder for now

3. **Overview mode** (`ui/overview.py`):
   - Grid of vignette preview thumbnails
   - Status icon overlay per thumbnail
   - Chapter label above each chapter group
   - [ Generate all previews ] / [ Render all ] / [ Export ] buttons
   - Double-click → enter iteration mode

4. **Iteration mode** (`ui/iteration.py`):
   - Left: current vignette source text, preceding/following vignette text
     at reduced opacity above and below
   - Navigation strip at bottom of text panel: chapter label, vignette counter,
     ◀ ▶ arrows. Arrow keys navigate.
   - Top right: image display (texture or shimmer placeholder)
   - Bottom right: blurb text area (editable multiline), [ Re-roll ] [ Regen ]
   - Back arrow at top left returns to overview

5. **OpenGL texture upload** (`ui/texture.py`):
   - `upload_pil_image(image: PIL.Image) -> int`
   - `display_texture(texture_id, width, height)`
   - `display_texture_dirty(texture_id, width, height)` — renders at 60% opacity
     with desaturated overlay for dirty vignettes
   - Shimmer placeholder animation while pending

6. **Dirty overlay & lock icon** (`ui/overview.py`, `ui/iteration.py`):
   - Overview: dirty thumbnails use `display_texture_dirty`, locked use full opacity
   - Iteration: dirty image shows subtle fade + "outdated" pill in corner
   - Lock icon (🔒) in corner of image in both views — click to toggle
   - Locked vignettes always full opacity regardless of dirty flag
   - Toggle saves `vignette.locked` to vignettes.json immediately

7. **Blurb display** (`ui/iteration.py`):
   - Multiline editable text area showing vignette.blurb
   - Natural prose font, not monospace
   - Changes tracked but not saved until [ Regen ] is pressed
   - Read-only when browsing a non-current version

8. **Version navigation** (`ui/version_nav.py`):
   - Version indicator below image: "v3 of 3  ◀  ▶"
   - Browsing non-current: adds [ Make current ] and [ Delete ] buttons
   - Loading a version: swap displayed texture from disk, no network/AI call
   - Blurb shows that version's blurb read-only when browsing history

9. **Hardcoded test fixture** (`tests/fixtures/test_project/`):
   - Minimal project: project.json, bible.json, one chapter of vignettes.json
     with dirty/locked flags set on some vignettes, sample blurbs, version history

**Done when:**
- [ ] App launches and shows overview mode with test fixture data
- [ ] Vignette grid shows status icons and thumbnails
- [ ] Double-click enters iteration mode
- [ ] Iteration mode shows text left, image right, blurb below image
- [ ] Preceding/following vignette text visible at reduced opacity
- [ ] Navigation arrows and keyboard navigation work
- [ ] Icon bar opens/closes panels correctly
- [ ] Escape returns from iteration to overview
- [ ] Dirty vignettes render faded in overview and iteration mode
- [ ] Locked vignettes always render at full opacity
- [ ] Lock icon toggles and persists correctly
- [ ] Version navigation shows correct count and switches images on arrow click
- [ ] Make current updates current files and vignette metadata
- [ ] Delete removes version files, gaps in numbering handled correctly
- [ ] Current version cannot be deleted
- [ ] Blurb is read-only when browsing non-current versions
- [ ] App closes without error

---

## Tier 7 — Pipeline Wiring

**Goal:** The full pipeline runs from within the UI. User opens a project,
pastes a manuscript, clicks Generate, watches previews appear. The first
end-to-end experience.

**Tasks**

1. **Worker thread** (`pipeline/worker.py`):
   - Single background thread owning all AI inference
   - `Task` dataclass: type, payload
   - `Result` dataclass: type, payload, vignette_id
   - Input queue: `queue.Queue[Task]`
   - Result queue: `queue.Queue[Result]`
   - Worker processes tasks sequentially
   - Main loop drains result queue each frame

2. **Progress display** (`ui/progress.py`):
   - Status bar at bottom of overview during background tasks
   - "Analyzing characters..." / "Generating image 4 of 12..." / idle
   - Background regen: "⟳ Regenerating Chapter 1 — 4 of 12  [ Pause ]  [ Cancel ]"
   - Pause suspends after current vignette completes
   - Cancel stops immediately, leaves completed ones clean

3. **Priority queue** (`pipeline/worker.py` update):
   - Add `TaskPriority` enum: IMMEDIATE=0, CHAPTER=1, PROJECT=2
   - Manual single-vignette regen always priority 0 — jumps queue
   - Background chapter/project regens at lower priority

4. **Generate & regen button wiring** (`ui/overview.py`, `ui/iteration.py`):
   - [ Process Text ] → enqueue text pipeline task
   - [ Generate all previews ] → enqueue preview pass for all pending vignettes
   - [ Regen ] (iteration) → immediate priority 0 foreground regen
   - [ Regen chapter ] (overview chapter header) → priority 1 background,
     skips locked vignettes, skips clean vignettes
   - [ Regen all ] (overview) → priority 2 background, skips locked and clean

5. **Dirty marking** (`pipeline/dirty.py`):
   - `mark_chapter_dirty(project_folder, chapter_num)` — sets dirty=True on all
     unlocked vignettes in chapter, saves vignettes.json
   - `mark_project_dirty(project_folder)` — same across all chapters
   - `mark_clean(vignette)` — called when generation completes successfully
   - Called from settings save hooks whenever bible, style, or LoRA changes

6. **Result handling** (`ui/app.py`):
   - On preview/render complete: upload texture, lift dirty flag, update overview
   - On blurb translation complete: update blurb field, proceed to image gen
   - On error: show LLM-generated error explanation (stub — fill in Tier 9)

7. **Snapshot viewer** (`ui/snapshot_viewer.py`):
   - Chapters panel shows "Bible" link per chapter
   - Opens snapshot rendered as prose by LLM in Settings panel
   - Labeled as chapter snapshot
   - Editable — save triggers re-synthesis of prompt tokens
   - [ Re-process Chapter N ] marks all chapter vignettes dirty and queues
     background regen using snapshot bible rather than current bible.json

5. **Blurb translation pass** (`pipeline/passes/pass_blurb_translate.py`):
   - `translate_blurb_edit(llm, original_layers, edited_blurb) -> tuple[VignetteLayers, str]`
   - Returns updated layers and revised blurb
   - Fast non-thinking call — writer is waiting
   - Called when writer edits blurb and hits Regen
   - On complete: update layers, re-run Pass 5 for new prompt, then queue image gen

6. **Blurb synthesis** (`pipeline/passes/pass_blurb_synth.py`):
   - `synthesize_blurb(llm, layers: VignetteLayers) -> str`
   - Called after Pass 4b to generate initial blurb from layers
   - Called after blurb translation to update blurb from revised layers

7. **Chapter detection screen** (`ui/chapter_detection.py`):
   - Shown after manuscript load, before cover page
   - Confirmation screen for found chapters (title + opening line per chapter)
   - No-chapters screen for long unstructured text
   - Worker thread runs detection pass, shows loading indicator while running
   - On complete: show appropriate screen, user chooses, then advance to cover page

8. **Manuscript input** (`ui/manuscript_input.py`):
   - Multiline text area for paste
   - File drop zone accepting .txt files
   - Mode selector: Prose Fiction / Screenplay

9. **Cover page screen** (`ui/cover_page.py`):
   - Full-panel world setting prompt (illustrate mode only)
   - Two-button flow: infer / author note
   - Prose card confirmation and edit
   - Shown after manuscript is loaded, before processing begins

10. **Pre-generation sanity check** (`pipeline/sanity_check.py`):
    - `check_pipeline_output(bible: Bible, vignettes: list[Vignette]) -> list[SanityFlag]`
    - Checks: no named characters, all transitional, too few vignettes for word count
    - `SanityFlag`: message, question, can_continue
    - Shown as a modal before image gen begins

11. **Clear and regenerate** (`ui/iteration.py`):
    - "Reset vignette" option in ⚙ Settings panel for current vignette
    - Single confirmation dialog ("This will delete all versions. Continue?")
    - Calls `version_manager.clear_vignette()`, sets status to pending,
      updates overview grid status icon

**Done when:**
- [ ] Chapter detection runs after manuscript load, correct screen shown for each case
- [ ] Auto-split confirmation screen shows chapter titles and opening lines
- [ ] Short text skips detection and goes straight to cover page
- [ ] Paste manuscript → click Process Text → vignettes appear in tree
- [ ] Click Generate Images → previews appear progressively as they complete
- [ ] Cover page screen shows for new projects
- [ ] Sanity check modal appears when issues detected
- [ ] Vignette status icons update correctly throughout
- [ ] Editing blurb and hitting Regen triggers translation pass then image gen
- [ ] Translation pass updates layers correctly without touching unmentioned layers
- [ ] Blurb shows plain prose, not image gen prompt syntax
- [ ] Re-roll generates new seed with same blurb
- [ ] Chapter regen skips locked vignettes and skips clean ones
- [ ] Project regen runs at lower priority than manual single regen
- [ ] Dirty flag set when bible/style/LoRA saved, cleared when generation completes
- [ ] Snapshot written at start of each chapter processing
- [ ] Snapshot viewer renders bible as prose, Re-process triggers background regen
- [ ] Each generation saves a versioned copy before overwriting current files
- [ ] Version prompt.json contains complete generation metadata
- [ ] Clear and regenerate requires confirmation and resets to pending
- [ ] Errors show ⚠ status without crashing the app

---

## Tier 8 — Bible Editor & LoRA Library

**Goal:** The Settings panel is functional. Users can read and edit character
blurbs, view the world setting card, manage LoRAs. Changes persist and affect
subsequent generation. Bible lives inside the Settings panel (⚙ icon bar),
not a separate right panel.

**Tasks**

1. **Bible editor** (`ui/bible_editor.py`):
   - Lives inside the Settings panel under a "Bible" section
   - World Setting: prose card display, edit mode, save → re-synthesis
   - Characters: dropdown list, blurb text area, change history (collapsed),
     prompt tokens (collapsed, advanced)
   - **Portrait section**: approved portrait display with [ Regenerate ] and
     [ Change ] buttons; bundled gallery (M1-F3 thumbnails) below; user LoRAs
     alongside; [ None ] option
   - Napkin Art framing line: "This is a rough visual reference for beta readers."
     — always visible
   - Locations: same pattern, no portrait section
   - [Save Changes] triggers prompt token re-synthesis via worker thread
   - [+ New Character] / [+ New Location] adds blank card

2. **Portrait studio modal** (`ui/portrait_studio.py`):
   - 4-portrait grid, same prompt different seeds
   - "What to change" free text field → LLM refines portrait prompt
   - [ Generate 4 more ] → new batch with refined prompt
   - Click portrait to select, [ Use this one ] → saves as
     `characters/{character_id}_portrait.png`, updates `portrait_path` in bible
   - No version history — overwrite on approve
   - [ Skip — use bundled face instead ] → closes without saving portrait

3. **Portrait prompt synthesis** (`pipeline/passes/pass_portrait_synth.py`):
   - `synthesize_portrait_prompt(llm, blurb: str) -> str`
   - Physical appearance only, no setting/action/props
   - `refine_portrait_prompt(llm, current_prompt: str, change_desc: str) -> str`
   - Called when writer describes what to change

4. **Portrait generation** (`pipeline/portrait.py`):
   - `generate_portraits(backend, prompt: str, n: int = 4) -> list[PIL.Image]`
   - 768×768, 25 steps, no style LoRA, character LoRA active if assigned
   - `generate_lora_thumbnail(backend, lora_id, trigger_word) -> PIL.Image`
   - 96×96 neutral face, cached as `loras/previews/{id}_portrait.png`

5. **Prompted portrait session** (`ui/portrait_session.py`):
   - Shown after text pipeline completes, before image generation
   - Lists characters with main/minor pre-classification from blurb
   - [ Generate portrait ] opens studio for that character
   - [ Skip ] / [ Do this later ] paths
   - Napkin Art pre-classifies: blurb-implied central characters → main,
     others → minor (pre-set to Skip, writer can change)

2. **Bible diff review modal** (`ui/bible_diff.py`):
   - Shown after Pass 6 completes
   - Per-change: field, old value, new value, note
   - [Accept All] / [Review Each] / [Skip]
   - Review Each: step through changes one at a time

3. **LoRA library panel** (`ui/lora_panel.py`):
   - Collapsible "LoRAs" section in left panel settings
   - List grouped by scope with enable/disable checkboxes
   - Weight file status: ✓ in library / ✗ missing (with resolution link)
   - [+ Add LoRA]: file picker → safetensors only → paste description → extraction
   - [Import from project]: folder picker → show that project's registry → copy

4. **LoRA onboarding flow** (`ui/lora_onboarding.py`):
   - File picker (safetensors only — reject other formats with plain message)
   - Description paste area
   - LLM extraction call via worker thread
   - Pre-filled card for review and edit
   - Save writes to project registry and copies file to `~/.napkin-art/lora_library/`

5. **Security enforcement** (`pipeline/lora_registry.py`):
   - File extension check: reject anything not `.safetensors` or `.gguf`
   - SHA256 computed on add, stored in registry entry
   - SHA256 verified on load against registry

**Done when:**
- [ ] Character blurbs editable and saved correctly
- [ ] Portrait studio opens, generates 4 portraits in parallel
- [ ] "What to change" refines portrait prompt and generates new batch
- [ ] Approving a portrait saves to `characters/` and updates `portrait_path`
- [ ] Approved portrait shown in character card above bundled gallery
- [ ] Bundled gallery shows M1-F3 thumbnails, click assigns `face_lora`
- [ ] User LoRAs appear in gallery after being added to library
- [ ] Prompted portrait session appears after text pipeline, pre-classifies characters
- [ ] Napkin Art framing line always visible
- [ ] Portrait path travels with project (included in archive export)
- [ ] Bible diff review modal appears after chapter processing
- [ ] Accepting a diff updates bible.json
- [ ] LoRA panel shows correct library state
- [ ] Adding a LoRA: file copy, extraction, registry write all work
- [ ] Non-safetensors files rejected with plain-language message
- [ ] SHA256 computed and stored on add

---

## Tier 9 — Assistant & Error Handling

**Goal:** LLM-generated error explanations and the assistant panel. Errors
are no longer generic — they explain what went wrong in context.

**Tasks**

1. **Error context assembly** (`pipeline/error_context.py`):
   - `ErrorContext` dataclass per design doc
   - `build_error_context(error_type, vignette, loras_active, ...) -> ErrorContext`
   - Prompt templates per error type: OOM, LoRA conflict, LLM timeout, bad prompt

2. **Error explanation generation** (`pipeline/error_explainer.py`):
   - `explain_error(llm: LLM, context: ErrorContext) -> ErrorExplanation`
   - `ErrorExplanation`: message (1-2 sentences), suggested_action, action_type
   - Small focused LLM call: ~200 tokens in, ~100 tokens out
   - Runs immediately after failure while context is fresh

3. **Error display** (`ui/error_card.py`):
   - Replaces generic ⚠ state in vignette view
   - LLM explanation text
   - Contextual action buttons per error type
   - Collapsed "Technical details" section

4. **Static hint system** (`ui/hints.py`):
   - `HINTS: dict[str, str]` — pre-written hint text keyed by UI element ID
   - Small ? icon renders next to UI elements with registered hints
   - Click expands a tooltip with the hint text
   - No LLM call, instant

5. **Assistant panel** (`ui/assistant.py`):
   - Floating panel, opened by ✦ icon in lower-right corner
   - Conversation history (current session only, not persisted)
   - Context assembly per design doc (vignette, bible snapshot, recent errors)
   - LLM call via worker thread
   - Response display with offered actions
   - Dimmed during active image generation

6. **Assistant system prompt** (`pipeline/assistant.py`):
   - System prompt per design doc
   - Action parsing: detect when response offers an action, extract action type
   - Action execution: apply prompt edit, adjust LoRA weight, queue regeneration

7. **Pre-generation sanity check LLM integration**:
   - Connect `sanity_check.py` to LLM for natural language flag generation
   - Previously stubbed in Tier 7

**Done when:**
- [ ] Failed vignettes show LLM-generated explanation, not generic error
- [ ] OOM error identifies likely cause and suggests one specific fix
- [ ] Action buttons on error cards execute correctly
- [ ] ? icons appear on UI elements with registered hints
- [ ] Assistant panel opens and responds to questions
- [ ] Assistant response references current vignette and bible state
- [ ] Assistant is dimmed during image generation
- [ ] Pre-generation sanity check uses LLM for natural language flags

---

## Tier 10 — Export

**Goal:** All three export formats working. Project archive, illustrated PDF/HTML,
storyboard PDF.

**Tasks**

1. **Project archive** (`export/archive.py`):
   - `export_project_archive(project_folder: Path, mode: ArchiveMode, output: Path)`
   - `ArchiveMode`: project_only, project_with_previews, project_with_loras
   - Preview inclusion: copies `*_preview.png` files only
   - LoRA inclusion: copies weight files from `~/.napkin-art/lora_library/` into
     archive `loras/weights/` subfolder
   - Size estimate before export: `estimate_archive_size(folder, mode) -> int`
   - Output: standard zip file

2. **Illustrated manuscript PDF** (`export/manuscript_pdf.py`):
   - reportlab layout: image above text per vignette, chapter breaks, page numbers
   - Uses full-res renders where available, previews as fallback
   - Prompt to render before export if full renders are missing

3. **Illustrated manuscript HTML** (`export/manuscript_html.py`):
   - Single self-contained HTML file, base64-embedded images
   - Two-column layout (desktop), single column (narrow/mobile)
   - Dark mode via CSS media query

4. **Storyboard PDF** (`export/storyboard_pdf.py`):
   - Landscape A4/Letter
   - 4-panel 2×2 grid per page
   - Per panel: image, scene number, shot type, action line caption

5. **Export UI** (`ui/export_panel.py`):
   - Export section in left panel
   - Archive mode selector with size estimate
   - Output format buttons
   - "Render before export?" prompt when full renders missing

**Done when:**
- [ ] Project archive exports as valid zip with correct contents for all three modes
- [ ] Size estimate is accurate (within 10%)
- [ ] Illustrated PDF opens correctly in a PDF viewer
- [ ] Illustrated HTML renders correctly in Safari and Chrome
- [ ] Storyboard PDF has correct 4-panel grid layout
- [ ] Export section visible and functional in left panel

---

## Tier 11 — Consistency Check & Project Launcher Polish

**Goal:** The project launcher and consistency check work correctly for all
real-world scenarios: clean open, missing models, missing LoRAs with and
without source URLs, schema version mismatch, missing images.

**Tasks**

1. **Consistency checker** (`bible/consistency_check.py`):
   - `check_project(folder: Path) -> ConsistencyReport`
   - `ConsistencyReport`: schema_ok, models, loras (list of LoraCheckResult),
     images
   - `LoraCheckResult`: id, status (ok/hash_mismatch/missing_url/missing_no_url),
     civitai_url, huggingface_repo
   - Clean open: all checks pass → skip summary screen
   - Any issue: show summary screen

2. **Consistency summary UI** (`ui/consistency_screen.py`):
   - Per-issue display with resolution actions
   - [Download] for LoRAs with source URL
   - [Locate file] for LoRAs without source URL → file picker
   - [Download model] for missing base model
   - [Open anyway] always available

3. **Recent projects persistence** (`bible/project.py`):
   - `~/.napkin-art/recent_projects.json` — list of recently opened paths
   - `add_recent_project(folder: Path)`
   - `load_recent_projects() -> list[RecentProject]`
   - `RecentProject`: path, last_opened, mode, chapter_count, vignette_count
   - Max 10 entries, oldest dropped

4. **Project launcher polish** (`ui/launcher.py`):
   - Recent list shows summary lines with chapter/vignette counts and age
   - Missing folder entries greyed with remove option
   - Sample project copied correctly to Documents/Napkin Art Projects/

**Done when:**
- [ ] Clean open skips summary screen
- [ ] Missing LoRA with civitai_url shows download link
- [ ] Missing LoRA without URL shows locate picker
- [ ] Missing base model shows download option
- [ ] Schema version mismatch shows warning
- [ ] Recent projects list persists across launches
- [ ] Sample project opens correctly as a copy

---

## Tier 12 — Cutout Pipeline

**Goal:** The optional cutout wrap feature for illustrated manuscript HTML export.
LLM flags eligible vignettes, image gen uses green screen LoRA, CorridorKey
extracts the alpha, shape-outside CSS is generated.

**Tasks**

1. **Cutout eligibility detection** (extend Pass 4a):
   - Detect single-figure portrait-aspect vignettes
   - Set `layout_hint: "cutout_wrap"` and `cutout_side: "left"|"right"` in
     vignette metadata

2. **Green screen prompt modification** (extend Pass 5):
   - When `layout_hint == "cutout_wrap"`: activate chroma key system LoRA,
     reduce style LoRA weight, add white/green background instructions to prompt

3. **CorridorKey integration** (`pipeline/cutout.py`):
   - `extract_cutout(image: PIL.Image) -> PIL.Image | None`
   - Returns RGBA image with alpha channel, or None if quality check fails
   - Quality check: edge pixel alpha gradient threshold
   - Fallback to rembg if CorridorKey fails

4. **Cutout pipeline step** (extend image pipeline):
   - After generating a cutout-flagged image, run extraction
   - Save as `v001_cutout.png` alongside regular image
   - Update vignette metadata with cutout_path

5. **HTML export extension** (`export/manuscript_html.py`):
   - For vignettes with cutout_path: use `shape-outside: url(cutout.png)` CSS
   - Float direction from `cutout_side`
   - Fallback to rectangular layout if no cutout available

6. **Fallback notification**:
   - If extraction quality check fails: vignette gets `cutout_fallback: true`
   - No UI notification by default — just uses rectangular layout silently
   - Optional: small indicator in vignette view "cutout quality insufficient"

**Done when:**
- [ ] Single-figure portrait vignettes correctly flagged as cutout_wrap
- [ ] Green screen LoRA activates for flagged vignettes
- [ ] CorridorKey runs and produces RGBA output
- [ ] Quality check accepts clean cutouts and rejects poor ones
- [ ] HTML export uses shape-outside for accepted cutouts
- [ ] Fallback to rectangular layout is silent and correct

---

## Tier 13 — Animation Pipeline

**Goal:** Per-vignette atmospheric animation. The Animate button generates a
short looping MP4 from the static image using LTX-Video I2V.

**Tasks**

1. **Pass 4b animation suggestion** (extend Pass 4b output schema):
   - Add `animation_suggestion` field: worth_animating, motion_type,
     description, reason
   - LLM flags scenes with static atmospheric elements (rain, fire, fog,
     candlelight, water, leaves, snow)
   - Excludes: action scenes, dialogue scenes, close character moments
   - ≈ indicator in overview for suggested vignettes

2. **LTX-Video integration** (`pipeline/animation.py`):
   - `animate_vignette(image: PIL.Image, motion_prompt: str, duration: int) -> Path`
   - Returns path to source MP4 in `chapters/ch0N/images/v00N_anim.mp4`
   - Loads LTX-Video I2V on demand, unloads after — cannot run alongside
     image gen pipeline
   - VRAM management: animation pipeline explicitly unloads image gen first

3. **APNG conversion** (`pipeline/animation.py`):
   - `mp4_to_apng(mp4_path: Path, output_path: Path, fps: int = 24) -> Path`
   - Uses ffmpeg subprocess: full color, no dithering, loops forever
   - Output: `chapters/ch0N/images/v00N.apng`
   - Keeps source MP4 alongside for quality reference
   - ffmpeg added to requirements files as a system dependency

4. **Animation UI** (`ui/iteration.py`):
   - Animation section below image, always visible for rendered vignettes
   - Checkbox: pre-populated from `animation_suggestion.worth_animating`
   - Description field: pre-populated from `animation_suggestion.description`,
     user-editable
   - [ Generate animation ] / [ Clear ]
   - Progress indicator during generation
   - On complete: display APNG inline via ImGui image (APNG frames loaded
     as texture sequence, animated in main loop)
   - Batch button in overview: "[ Animate suggested scenes ] (N scenes)"

5. **Animation export** (extend Tier 10 export):
   - HTML: `<video autoplay loop muted playsinline>` from MP4 source,
     static PNG fallback if video fails
   - EPUB: linked APNG (not base64-embedded — keeps EPUB file size manageable)
   - PDF: first frame of APNG as static PNG
   - Project archive: includes APNG and source MP4 in "project + everything"
     mode only; static PNG used in all other archive modes

**Done when:**
- [ ] Pass 4b produces animation_suggestion field with reasonable suggestions
- [ ] ≈ indicator appears on suggested vignettes in overview
- [ ] Animation checkbox pre-populated from suggestion, user-editable
- [ ] LTX-Video generates MP4 from static test image
- [ ] ffmpeg converts MP4 to APNG correctly — full color, loops forever
- [ ] APNG displays as animation in iteration mode
- [ ] Batch animation queues all checked vignettes
- [ ] HTML export uses `<video>` tag with MP4 source
- [ ] EPUB export links APNG correctly
- [ ] PDF export uses static first frame
- [ ] VRAM handoff between image gen and animation pipelines works cleanly

---

## Tier 14 — Launcher & Distribution

**Goal:** The Rust launcher, platform-specific environment bootstrap, and
installer packages. The user experience from download to first launch.

**Tasks**

1. **Rust launcher** (`launcher/src/main.rs`):
   - GPU detection (Mac: Apple Silicon check, Windows: DXGI vendor query)
   - Env existence check: `~/.napkin-art/env/napkin_art_version`
   - Version comparison: installed vs current
   - Bootstrap: run bundled uv to install Python + requirements
   - Update: run uv upgrade if version mismatch
   - Handoff: `exec` Python process (replaces launcher process)
   - AMD Windows: detect AMD GPU, show 30-60 min build warning,
     run PyTorch source build script

2. **Bootstrap script** (`launcher/bootstrap.py`):
   - Called by launcher before Python environment exists
   - Selects correct requirements file based on detected GPU
   - Runs uv commands to create venv and install deps
   - Writes `napkin_art_version` file on success

3. **First-run model download** (`ui/model_download.py`):
   - Setup screen showing: Text understanding ~20GB, Image generation ~24GB,
     Character faces ~1.8GB, Total ~46GB
   - "Character faces" is the user-facing label for the six bundled face LoRAs
   - Flux Kontext model downloaded alongside Flux.1-dev — shown as part of
     "Image generation" total, not a separate line item (same family, same use)
   - Sequential download: LLM → Flux → Flux Kontext → chroma key LoRA →
     M1 → M2 → M3 → F1 → F2 → F3
   - Each file SHA256 verified after download
   - On complete: register all six faces in `~/.napkin-art/lora_library/`

4. **Mac DMG** (`dist/mac/`):
   - `Napkin Art.app` bundle with launcher binary + uv
   - `create-dmg` script producing `NapkinArt.dmg`
   - Code signing with Apple Developer ID (documented in BUILD.md)

5. **Windows installer** (`dist/windows/`):
   - Inno Setup script producing `NapkinArtSetup.exe`
   - User-scope install to `%LOCALAPPDATA%\Napkin Art\`
   - Start Menu entry, optional desktop shortcut
   - No admin rights required

**Done when:**
- [ ] Launcher detects GPU correctly on Mac and Windows
- [ ] First launch bootstraps Python environment silently
- [ ] AMD GPU shows honest build time warning
- [ ] Version mismatch triggers silent update
- [ ] Exec handoff produces single Python process at runtime
- [ ] Model download screen shows, downloads are resumable
- [ ] SHA256 verification passes for all downloaded models
- [ ] Mac DMG drag-to-Applications works
- [ ] Windows installer installs without admin rights
- [ ] App launches from Start Menu / Applications without error

---

## Tier 15 — Polish & Sample Project

**Goal:** The sample project is complete and bundled. Error recovery is
comprehensive. The app is ready for external users.

**Tasks**

1. **Sample project generation**:
   - Run full pipeline on Frankenstein chapter 1 with a good style LoRA
   - Curate the best 8-12 vignettes
   - Bundle pre-generated previews (no generation required on first open)
   - Include sample LoRA registry entries (no weights bundled)
   - Package into app bundle at `Resources/sample/`

2. **Error recovery**:
   - Crash recovery: on next launch, detect incomplete batch and offer to resume
   - OOM recovery: automatic retry at lower resolution (1024→768) with notification
   - Network error on model download: clear retry button, honest error message
   - Corrupted model file: detect on validation, offer to re-download

3. **Model update notices**:
   - Check HuggingFace for newer pinned model versions at startup (once per day)
   - Quiet notice in left panel: "A newer text model is available. [Update]"
   - Update downloads in background, switches on next launch

4. **Accessibility**:
   - Text size preference (small/medium/large) applied to vignette text panel
   - High contrast mode toggle
   - Full keyboard navigation: arrow keys through vignettes, Enter to render,
     Tab between panels

5. **Long manuscript navigation**:
   - Chapter search: type to filter chapter list
   - Jump to chapter: input field
   - Vignette count badge per chapter

6. **Style re-render batch operation**:
   - In project settings: [Change art style] — updates style suffix and LoRA
   - Prompts: "This will queue all vignettes for regeneration. Continue?"
   - Queues all vignettes as preview-pass regeneration, not full renders

7. **Final BUILD.md**:
   - Complete developer setup for all three platforms
   - Release build instructions
   - Code signing instructions (Mac)

**Done when:**
- [ ] Sample project opens and shows pre-generated illustrations immediately
- [ ] Crash recovery resumes correctly from last completed vignette
- [ ] OOM retry at lower resolution works and notifies user
- [ ] Model update notice appears and update works
- [ ] Text size preference persists across launches
- [ ] Keyboard navigation is complete
- [ ] Style re-render queues all vignettes correctly
- [ ] BUILD.md covers all platforms end to end
- [ ] App tested on a clean machine (no pre-installed dependencies)

---

## Tier 16 — Inspiration Board

**Goal:** Writers can drop reference images onto a project-level inspo board.
VLM tags each image for style tokens. LLM synthesizes a coherent style summary.
Style tokens inject into vignette prompts. Images pass as Kontext reference
conditioning alongside portraits. A distinct pre-generation creative session,
not a mid-generation tool.

**Tasks**

1. **Inspo data model** (`bible/inspo.py`):
   - `InspoImage`: filename, vlm_description, added_at
   - `InspoBoard`: images (list of InspoImage), style_summary (str),
     style_tokens (str)
   - `load_inspo(project_folder: Path) -> InspoBoard`
   - `save_inspo(board: InspoBoard, project_folder: Path)`
   - Inspo folder: `project/inspo/` — images copied here on drop
   - `inspo_tags.json` — VLM descriptions keyed by filename
   - `style_summary.txt` — cached synthesis output

2. **VLM wrapper** (`pipeline/vlm.py`):
   - `VLM` class wrapping Qwen3-VL via llama-cpp-python (or similar)
   - `load()`, `unload()`, `describe_style(image: PIL.Image) -> str`
   - Loads on demand when images are dropped, unloads after batch completes
   - System prompt: style-focused description, no subject/narrative content
   - Called once per image; results cached in inspo_tags.json

3. **Style synthesis pass** (`pipeline/passes/pass_inspo_synth.py`):
   - `synthesize_style(llm, descriptions: list[str]) -> tuple[str, str]`
   - Returns (style_tokens, human_readable_summary)
   - Runs after VLM batch completes or when any image is removed
   - Writes result to `style_summary.txt`

4. **Inspo session screen** (`ui/inspo_session.py`):
   - Full-panel screen in pre-generation flow after portrait session
   - Image drop zone (accepts jpg, png, webp)
   - On drop: copy to `inspo/`, queue VLM processing, show shimmer
   - Batch progress: "Processing 4 of 8..."
   - Thumbnail grid: hover shows VLM description + × to remove
   - Style read shown below grid (human-readable synthesis)
   - [ Skip ] / [ Continue → ] buttons
   - Privacy note: "Reference images are used locally only."

5. **Vignette-level inspo drop** (`ui/iteration.py`):
   - Small drop zone below the blurb in iteration mode
   - Drops a single reference image for this vignette only
   - Runs VLM tag pass immediately, queues regen
   - Stored as `vignette.inspo_image_path`
   - Shown as a small thumbnail below blurb with × to remove

6. **Prompt injection** (extend Pass 5):
   - After LoRA selection, append inspo style tokens to prompt
   - Vignette-level tokens take precedence over project-level
   - If both present: vignette tokens first, then project tokens
   - Token budget: cap inspo contribution at 30 tokens to avoid
     crowding out scene-specific content

7. **Kontext reference injection** (extend image pipeline):
   - When inspo board has images, pass up to 3 as additional Kontext
     references alongside portrait references
   - Conditioning strength for inspo: 0.4 (lighter than portrait at 0.65 —
     style influence should be subtle, not compositionally dominant)
   - Select 3 most visually distinct images from board (LLM picks on
     board synthesis pass, stored in inspo_tags.json)

8. **Archive export** (extend Tier 10 export):
   - Inspo images excluded from all archive modes by default
   - "Project + everything" option includes `inspo/` folder
   - Quiet note in export UI: "Inspiration images not included."

**Done when:**
- [ ] Dropping images copies them to `inspo/` and queues VLM processing
- [ ] VLM loads once for batch, produces style descriptions per image
- [ ] Batch progress shows, thumbnails resolve as each completes
- [ ] Style synthesis runs after batch, updates style read display
- [ ] Removing an image triggers re-synthesis
- [ ] Style tokens injected into vignette prompts correctly
- [ ] Vignette-level drop queues immediate regen with that image's tokens
- [ ] Inspo images passed as Kontext references at correct strength
- [ ] Inspo excluded from default archive, included in "everything" option
- [ ] Skip path works — board is empty, no tokens injected

---

## Summary Table

| Tier | Name | Testable output | Approx effort |
|------|------|-----------------|---------------|
| 0 | Developer environment | `python main.py` prints versions | Small |
| 1 | Data model | Unit tests pass | Small |
| 2 | LLM wrapper | JSON extraction test | Small |
| 3 | Text pipeline (Illustrate) | CLI: chapter → vignettes.json | Medium |
| 4 | Text pipeline (Storyboard) | CLI: screenplay → panels | Small |
| 5 | Image pipeline | CLI: prompt → preview PNG | Medium |
| 6 | Minimal UI shell | App opens, shows hardcoded data | Medium |
| 7 | Pipeline wiring | End-to-end: paste → previews appear | Large |
| 8 | Bible editor & LoRA library | Edit bible, portrait studio | Medium |
| 9 | Assistant & error handling | Errors explain themselves | Medium |
| 10 | Export | PDF, HTML, storyboard, archive | Medium |
| 11 | Consistency check & launcher | Open shared project correctly | Small |
| 12 | Cutout pipeline | HTML with shape-outside wrapping | Medium |
| 13 | Animation pipeline | Animate button produces MP4 | Medium |
| 14 | Launcher & distribution | DMG and EXE installer | Large |
| 15 | Polish & sample project | App ready for external users | Large |
| 16 | Inspiration board | Style from dropped images | Medium |

**MVP** (Tiers 0–11) covers: full text and image pipeline, working UI, bible
editor, LoRA library, portrait studio, export formats, project sharing, and
first-run experience.

**Full product** adds: cutout wrapping (12), animation (13), native distribution
(14), polish (15), and inspiration board (16).

**Inspo board is Tier 16** — after polish and distribution — because it requires
the VLM (an additional model), adds VRAM complexity to an already constrained
budget, and is a bonus enhancement rather than core functionality. Writers get
excellent results from Tiers 0-15 without it.

---

## Cross-Tier Notes

**The design doc is the spec.** When this plan says "per design doc," the
agent should read `napkin_art_design.md` for the full specification. This plan
defines order and scope; the design doc defines behavior.

**Test with small models first.** Tiers 3-5 should be developed and tested
with a 3B model. Switch to Qwen3-32B only when testing output quality,
not pipeline correctness.

**DECISIONS.md tracks deviations.** If a design decision is ambiguous or
the agent makes a reasonable choice not covered by either document, it goes
in `DECISIONS.md` with brief rationale.

**Each tier is independently committable.** The repo should be in a working
state at the end of every tier. No half-implemented features across tier
boundaries.

**Storyboard mode can lag Illustrate mode by one tier.** If a tier has both
modes and storyboard is complex, implement illustrate first, then storyboard.
The done-when checklist covers both.
