# Napkin Art TODO

Source documents:
- `napkin_art_design.md` is the behavior and schema authority.
- `napkin_art_implementation_plan.md` is the build order authority.

## Public Repository Readiness - 2026-07-14
- [x] Replace the VBScript entry point with a native, branded Windows launcher and keep the console launcher for diagnostics.
- [x] Add a public-facing README and contribution guidance.
- [x] Ignore numbered local projects, environments, caches, credentials, logs, and platform metadata.
- [x] Scan tracked files and commit history for common credential formats.
- [x] Choose and add the MIT project license.
- [x] Add continuous integration for the test suite and native launcher build.
- [x] Add an Authenticode signing and verification workflow for release launchers.
- [ ] Configure a trusted code-signing certificate and publish signed builds for end users.

## Hardening Review - 2026-07-03
- [x] Ignore local artifacts, models, ROCm folders, and sample/user project folders so commits cannot accidentally capture generated state or partial downloads.
- [x] Make workflow buttons explicit: `Parse` no longer starts Bible analysis, and `Image Gen` no longer runs text preparation.
- [x] Separate text-prep selection from image-missing selection so prompt/blurb generation queues the scenes that need prompt text, not only scenes missing images.
- [x] Prevent LLM-disabled parse from silently queueing image generation.
- [x] Block parse/image generation on obviously stale over-segmented chapters and direct the user back to `Segment`.
- [x] Replace boolean text-prep follow-up flags with `TextPrepFollowup` so parse-only and parse-then-image paths are explicit API states.
- [x] Remove unconditional model cache resets from text preparation while preserving explicit release when Flux and the prompt LLM cannot safely coexist.
- [x] Bound segmentation input size and target-count behavior so large manuscripts cannot freeze the UI or GPU driver.
- [x] Expand regression tests around large-text segmentation and malformed LLM segmentation outputs.
- [x] Harden SDXL single-file loading so local config validation and tests do not depend on Diffusers lazy-import internals.
- [x] Run the app/test verification suite after hardening and commit the final reviewed state.

## Tier 0 - Developer Environment
- [x] Create repo structure: `main.py`, `pipeline/`, `bible/`, `ui/`, `models/`, `export/`, `launcher/`, `requirements/`, `BUILD.md`, `DECISIONS.md`.
- [x] Pin dependency requirements for Mac ARM64, Windows NVIDIA, Windows AMD, and Windows CPU.
- [x] Document Mac setup with uv and pip.
- [x] Document Windows NVIDIA setup with CUDA wheel index.
- [x] Document Windows AMD setup with ROCm HIP SDK and PyTorch source build path.
- [x] Document developer run with `python main.py`.
- [x] Add dependency smoke-test `main.py`.
- [x] Seed architectural decisions.
- [ ] Verify `python main.py` after dependencies are installed.

## Tier 1 - Data Model
- [x] Implement `bible/project.py` project schema and folder helpers.
- [x] Implement `bible/bible.py` bible, world setting, character, location, object, and diff schemas.
- [x] Implement `bible/vignette.py` vignette, version, dirty, lock, and version lookup helpers.
- [x] Implement `bible/snapshot.py` chapter bible snapshots.
- [x] Implement `bible/lora_registry.py` project LoRA registry schema.
- [x] Implement `models/config.py` global model config at `~/.napkin-art/models.json`.
- [x] Add data-model unit tests for load/save round trips, defaults, project init, and version helpers.
- [x] Verify the data tier imports no AI/image/UI runtime dependencies.

## Tier 2 - LLM Wrapper
- [ ] Implement `pipeline/llm.py` load/unload/completion wrapper.
- [ ] Add grammar-constrained `complete_json`.
- [ ] Add Qwen thinking-mode tag injection.
- [ ] Add context assembly helper.
- [ ] Add smoke test against a local 3B GGUF model.
- [ ] Verify memory release after unload.

## Tier 3 - Text Pipeline: Illustrate Mode
- [ ] Implement chapter detection and auto-split.
- [ ] Implement chapter detection UI.
- [ ] Implement Pass 0 world setting extraction and re-synthesis.
- [ ] Implement Pass 1 character extraction.
- [ ] Implement Pass 2 location extraction.
- [ ] Implement Pass 3 vignette segmentation.
- [ ] Implement Pass 4a layer extraction.
- [ ] Implement Pass 4b layer synthesis.
- [ ] Implement Pass 5 prompt synthesis and LoRA suggestions.
- [ ] Implement Pass 6 bible mutation diff detection.
- [ ] Implement illustrate pipeline orchestrator with resumable saves.
- [ ] Add CLI runner for text pipeline.
- [x] Add public-domain Frankenstein fixture.
- [ ] Add pipeline tests with a small local model.

## Tier 4 - Text Pipeline: Storyboard Mode
- [ ] Implement Fountain parser.
- [ ] Implement plain-text screenplay parser.
- [ ] Parse scene headings, action, dialogue, and shot notes.
- [ ] Implement storyboard text pipeline.
- [ ] Add sample screenplay fixture.
- [ ] Add parser tests.

## Tier 5 - Image Pipeline
- [x] Implement `ImageBackend` interface and `ImageRequest`.
- [x] CPU smoke path: tiny GGUF LLM + tiny Diffusers model generates one preview file.
- [ ] Replace temporary CPU PyTorch with ROCm PyTorch on supported Windows AMD hardware.
- [ ] Run `scripts/check_rocm.py` before enabling local SD/Flux generation.
- [ ] Implement `FluxLocalBackend`.
- [ ] Implement portrait thumbnail generation.
- [ ] Add image reference conditioning.
- [ ] Implement API backend.
- [ ] Implement VRAM manager.
- [x] Implement version manager.
- [ ] Implement preview and render orchestrator.
- [ ] Extend CLI runner with image flags.
- [ ] Add image pipeline tests and LoRA fusing benchmark.

## Tier 6 - Minimal UI Shell
- [x] Implement ImGui app shell.
- [x] Implement far-left icon bar.
- [x] Implement overview grid.
- [x] Implement iteration mode.
- [x] Implement OpenGL texture helpers.
- [x] Implement dirty overlay and lock icon behavior.
- [x] Implement blurb display/edit behavior.
- [x] Implement version navigation.
- [x] Add hardcoded UI test fixture project.

## Tier 7 - Pipeline Wiring
- [x] Implement worker thread and task/result dataclasses.
- [x] Implement progress display.
- [x] Add priority queue.
- [x] Wire generate and regen buttons.
- [x] Implement dirty marking.
- [x] Implement result handling.
- [x] Implement snapshot viewer.
- [x] Implement blurb translation pass.
- [x] Implement blurb synthesis.
- [x] Implement manuscript input.
- [x] Implement cover page screen.
- [x] Implement pre-generation sanity check.
- [x] Implement clear-and-regenerate flow.

## Tier 8 - Bible Editor and LoRA Library
- [ ] Implement bible editor.
- [ ] Implement portrait studio modal.
- [ ] Implement portrait prompt synthesis.
- [ ] Implement portrait generation.
- [ ] Implement prompted portrait session.
- [ ] Implement bible diff review modal.
- [x] Implement LoRA library panel.
- [ ] Implement LoRA onboarding flow.
- [x] Enforce `.safetensors` only.
- [x] Compute and store SHA256 on LoRA add.

## Tier 9 - Assistant and Error Handling
- [x] Implement error context assembly.
- [x] Implement error explanation generation.
- [x] Implement error display cards.
- [x] Implement static hint system.
- [x] Implement assistant panel.
- [x] Implement assistant system prompt.
- [ ] Integrate LLM pre-generation sanity check.

## Tier 10 - Export
- [x] Implement project archive export.
- [ ] Implement illustrated manuscript PDF export.
- [ ] Implement illustrated manuscript HTML export.
- [ ] Implement storyboard PDF export.
- [ ] Implement export UI.

## Tier 11 - Consistency Check and Project Launcher Polish
- [ ] Implement consistency checker.
- [ ] Implement consistency summary UI.
- [ ] Implement recent projects persistence.
- [ ] Polish project launcher.
- [ ] Support missing model and missing LoRA resolution paths.
- [ ] Support schema version warnings.
- [ ] Support sample project copy/open.

## Tier 12 - Cutout Pipeline (Deferred)
- [ ] Extend Pass 4a with cutout eligibility detection.
- [ ] Extend Pass 5 with green-screen prompt modification.
- [ ] Integrate CorridorKey.
- [ ] Extend image pipeline with cutout step.
- [ ] Extend HTML export with `shape-outside`.
- [ ] Add silent fallback to rectangular layout.

## Tier 13 - Animation Pipeline
- [ ] Extend Pass 4b with animation suggestions.
- [ ] Integrate LTX-Video.
- [ ] Implement APNG conversion.
- [ ] Add animation UI controls.
- [ ] Extend export for MP4/APNG/static PDF behavior.
- [ ] Verify VRAM handoff between image and animation pipelines.

## Tier 14 - Launcher and Distribution
- [ ] Implement Rust launcher.
- [x] Replace the Windows source-tree VBScript with a native launcher.
- [x] Implement bootstrap script.
- [ ] Implement first-run model download screen.
- [ ] Build Mac DMG.
- [ ] Build Windows installer.
- [ ] Verify clean app launch from Start Menu and Applications.

## Tier 15 - Polish and Sample Project
- [ ] Generate bundled sample project.
- [ ] Implement crash recovery.
- [ ] Implement OOM retry at lower resolution.
- [ ] Implement model update notices.
- [ ] Add text size preference.
- [ ] Complete keyboard navigation.
- [ ] Add style re-render batch operation.
- [ ] Finalize platform-complete `BUILD.md`.
- [ ] Test on a clean machine.

## Tier 16 - Inspiration Board
- [ ] Implement inspo data model.
- [ ] Implement VLM wrapper.
- [ ] Implement style synthesis pass.
- [ ] Implement inspo session screen.
- [ ] Support vignette-level inspo drop.
- [ ] Inject inspo tokens into prompts.
- [ ] Pass Kontext references into image pipeline.
- [ ] Extend archive export options for inspo assets.
