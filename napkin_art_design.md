# Napkin Art — Implementation Design Document

## Overview

Napkin Art is a local desktop application that produces illustrated visual output from text.
All AI inference runs locally: a large language model handles text understanding and prompt
synthesis; a diffusion model handles image generation. No network connection is required
after initial model download.

The name reflects the scope: napkin scratch rendering. Output is first-pass illustration,
not production art. The tool surfaces a story visually without requiring artistic competency.

Napkin Art imposes no visual style. The style suffix, LoRA choices, and inspo board images
drive the aesthetic — painterly watercolor, hyper-realistic photography, graphic novel
ink, architectural rendering, whatever serves the writer's vision. Someone illustrating
a gritty crime novel might want something that looks like crime scene photography.
Someone illustrating a children's fantasy might want something that looks like Quentin
Blake. The tool serves both equally.

### Two Modes

Napkin Art has two distinct entry points, selected at project creation. They share the same
AI engine, bible system, image pipeline, and UI shell. What differs is the input contract,
the text pipeline, and the export format.

**Illustrate Mode**
- Input: prose fiction (short story, novella, novel chapters)
- Target user: a writer who wants to see their story visualized
- Text pipeline: LLM-driven — infers visual content from literary prose
- Output: illustrated manuscript (PDF or HTML), text beside image per vignette
- Tone: creative tool for writers, no filmmaker vocabulary

**Storyboard Mode**
- Input: annotated screenplay (.fountain, .fdx, or plain text with INT./EXT. headings)
- Target user: a director or screenwriter doing pre-production scratch work
- Text pipeline: parser-driven — scene headings and action lines are already visual;
  writer-supplied shot annotations ([WIDE], [CLOSE], [OTS]) pass through directly
- Output: storyboard PDF (4-panel grid, landscape, caption per panel)
- Tone: production tool, uses filmmaker vocabulary (shot type, scene heading, etc.)

Mode is set once at project creation and cannot be changed mid-project. The project file
records the mode and the UI adapts accordingly.

### Image Backend Modularity & Ethics

The image generation backend is intentionally modular. Napkin Art defines an abstract
`ImageBackend` interface — anything that accepts a prompt and returns an image. The
default implementation uses Flux.1-dev running locally via diffusers. Other backends
can be added without architectural changes.

This modularity exists for two reasons:

**Practical:** users have different hardware, preferences, and workflows. Some may want
to use a cloud API for speed or quality. Some may want to run a different local model.
The backend should be a config choice, not a constraint baked into the architecture.

**Ethical:** the training data provenance of major image generation models — including
Flux.1-dev — is not fully transparent. Most open-weight models were trained on
internet-scale datasets assembled without explicit consent from creators. This is a
genuine and unresolved ethical concern raised by artists and illustrators, and it is
not dismissed here.

Napkin Art takes no position on which backend a user should choose. What it does is:
- Make the choice explicit and swappable rather than hidden
- Not market itself as "ethical AI" without qualification
- Enable users to adopt cleaner models as they become available

As of mid-2026, no high-quality open-weight image model with fully consented training
data exists for local use. Certified options (Fairly Trained, BRIA AI) are commercial
and API-based. Adobe Firefly has clean provenance but is cloud-only. This situation is
likely to improve; the modular backend is how Napkin Art stays current when it does.

Artists who are uncomfortable with the current model landscape are right to be. The
companion LoRA training app (separate product) lets artists train on their own work
locally — but that LoRA sits on top of whatever base model the user has chosen, which
does not resolve the underlying provenance question. Users should make this choice
with clear information rather than marketing language.

---

## Architecture

### Process Model

A single Python process owns everything. There is no local HTTP server, no sidecar, no IPC
layer. The UI is rendered via imgui-bundle (ImGui + GLFW + OpenGL backend). All AI inference
runs in background threads; the UI thread polls a result queue each frame.

```
main.py
├── ui/                      ImGui application loop
│   ├── mode_select.py       New project mode picker (Illustrate / Storyboard)
│   ├── illustrate_ui.py     Illustrate mode panels
│   └── storyboard_ui.py     Storyboard mode panels
├── pipeline/                Orchestration of text and image passes
│   ├── illustrate_passes.py LLM-driven passes for prose fiction
│   ├── storyboard_passes.py Parser + LLM passes for screenplays
│   ├── image_passes.py      Diffusion pipeline (shared by both modes)
│   └── worker.py            Background thread, result queue (shared)
├── bible/                   Bible schema, mutation, persistence (shared)
├── export/
│   ├── manuscript.py        Illustrated manuscript PDF + HTML
│   └── storyboard.py        Storyboard PDF (4-panel grid)
└── models/                  Model loading, unloading, VRAM management (shared)
```

### Threading Model

Python 3.13t (free-threaded) is the runtime. The UI runs on the main thread. A single
persistent worker thread owns all AI inference. Communication is one-directional:

- Main thread posts `Task` objects to an `input_queue`
- Worker thread posts `Result` objects to a `result_queue`
- Main thread drains `result_queue` each frame and updates UI state

The LLM and diffusion pipeline are never loaded simultaneously. The worker runs all text
passes to completion, explicitly unloads the LLM (del model, torch.cuda.empty_cache /
torch.hip.empty_cache), then loads the diffusion pipeline and runs image generation. VRAM
is treated as a single resource owned by whichever model is currently active.

### Dependencies

```
llama-cpp-python       LLM inference (Vulkan or HIP backend)
diffusers              Diffusion pipeline
torch (ROCm build)     GPU backend for diffusers
Pillow                 Image handling before texture upload
imgui-bundle           UI (ImGui + GLFW + OpenGL, includes texture upload)
reportlab              PDF export
```

PyTorch is built from source against ROCm HIP SDK targeting gfx1201 (RX 9700 / Navi48).
llama-cpp-python is built with Vulkan or HIP backend. Both are documented in
`BUILD.md` with step-by-step instructions.

---

## Data Model

### Project

A project is a folder on disk. Opening a folder in Napkin Art is opening a project —
there is no import, no export format, no project database. The folder IS the project.

Napkin Art identifies a project folder by the presence of `project.json`. A folder
without it is offered initialization as a new project. A folder with it is loaded
directly.

**Project folder structure**

```
The Vasquez House/
├── project.json            Settings, mode, style config, loras_enabled, chapter_map
├── bible.json              Current bible state (world setting, characters, locations)
├── input.txt               Original manuscript or screenplay
├── loras/
│   └── registry.json       LoRA metadata (no weights — weights in ~/.napkin-art/lora_library/)
├── chapters/
│   └── ch01/
│       ├── bible_snapshot.json  Complete bible as it stood when ch01 was processed
│       ├── vignettes.json       Segmented vignettes with four-layer prompts, seeds,
│       │                        dirty/locked flags, version counters
│       └── images/
│           ├── v001_preview.png         Current preview (256×256, ~80KB)
│           ├── v001.png                 Current full render (~2-4MB, if rendered)
│           ├── v001.mp4                 Animation (optional)
│           └── v001_versions/
│               ├── v1_preview.png       All historical versions
│               ├── v1_prompt.json       Generation metadata per version
│               ├── v2_preview.png
│               └── v2_prompt.json
└── export/
    ├── illustrated.pdf
    └── illustrated.html
```

`bible_history.json` is not used — the per-chapter snapshot system replaces it.

**What travels with the project folder**

The project folder contains everything needed to understand and collaborate on
the project — but not everything needed to regenerate images from scratch:

Travels (text only, tiny):
- Bible, setting card, character blurbs, location cards
- All vignette text, four-layer prompts, seeds, metadata
- LoRA registry metadata (descriptions, trigger words, source URLs — no weights)
- Project settings and style config
- Preview images (~80KB each — a 12-vignette chapter adds ~1MB)

Stays on the machine (large, resolved on open):
- Base models (~44GB, universal, in `~/.napkin-art/models/`)
- LoRA weights (~50-500MB each, in `~/.napkin-art/lora_library/`)
- Full-resolution renders (regenerable from prompts + seeds)

A typical single-chapter project with previews is under 2MB. A short story
of 3-4 chapters is under 5MB. Both are email-attachable.

**LoRA registry in the project**

The project's `loras/registry.json` carries metadata for every LoRA the project
uses. Weights live in `~/.napkin-art/lora_library/` and are matched by ID and SHA256.
The registry includes source URLs so missing LoRAs can be resolved in one click:

```json
{
  "elena_character": {
    "id": "elena_character",
    "display_name": "Elena Vasquez",
    "sha256": "abc123...",
    "scope": "character",
    "trigger_word": "elena_vzq",
    "description": "Character LoRA for Elena. Central protagonist, full weight priority.",
    "recommended_weight": 0.9,
    "civitai_url": null,
    "huggingface_repo": null,
    "trained_locally": true
  },
  "watercolor_style": {
    "id": "watercolor_style",
    "display_name": "Watercolor Illustration Style",
    "sha256": "def456...",
    "scope": "style",
    "trigger_word": "watercolor illustration",
    "description": "Loose watercolor aesthetic, visible brushstrokes, soft edges.",
    "recommended_weight": 0.8,
    "civitai_url": "https://civitai.com/models/716860",
    "huggingface_repo": null,
    "trained_locally": false
  }
}
```

When a project is opened on a machine that doesn't have a LoRA in its local
library, the registry entry tells Napkin Art exactly where to send the user to get it.

---

### Opening a Project — Consistency Check

Every time a project folder is opened, Napkin Art audits what the project needs
against what is available locally. This happens before the main UI appears.
It takes under a second for most projects.

**What is checked**

1. **Schema version** — does `project.json` carry a version the current Napkin Art
   understands? If the project was made with a newer Napkin Art, warn rather than
   silently misinterpret fields.

2. **Base models** — are the model paths in `~/.napkin-art/models.json` pointing at
   files that exist? For local backends, verify presence and format. For API
   backends, verify the key is set.

3. **LoRAs** — for every ID in `project.json`'s `loras_enabled`, check whether
   a matching file exists in `~/.napkin-art/lora_library/` by ID and SHA256:
   - File present, hash matches → ✓
   - File present, hash differs → ⚠ updated since images were generated
   - File absent, source URL known → ✗ with download link
   - File absent, no source URL → ✗ with locate option

4. **Vignette images** — are preview and render paths in `vignettes.json`
   pointing at files that exist? Missing images are shown as pending, not errors.

**The summary screen**

Results are collected and shown as a single summary before opening:

```
┌─────────────────────────────────────────────────────┐
│   Opening: The Vasquez House                        │
│                                                     │
│   ✓  Project loaded (1 chapter, 12 vignettes)       │
│   ✓  Text model ready                               │
│   ⚠  Image model not found                         │
│      [ Download Flux.1-dev ]                        │
│                                                     │
│   LoRAs                                             │
│   ✓  watercolor_style                               │
│   ✗  elena_character — not in your library         │
│      Trained locally — no download source available │
│      [ Locate file ]  [ Skip ]                      │
│                                                     │
│   Images                                            │
│   ✓  12 previews                                    │
│   ○  0 full renders                                 │
│                                                     │
│   [ Resolve issues ]    [ Open anyway ]             │
└─────────────────────────────────────────────────────┘
```

"Open anyway" always works. Missing image model means no new generation.
Missing LoRA means regenerated images may drift from existing previews.
Neither prevents reading, editing the bible, or exporting existing output.

Vignettes generated with a now-missing LoRA carry a small indicator:
"⚠ generated with unavailable LoRA — regeneration may differ."

**Clean open (no issues)**

If everything checks out, the summary is skipped entirely and the project
opens directly into the main UI. No confirmation screen for a clean open.

---

### First Screen — Project Launcher

The first thing a user sees when opening Napkin Art. No splash screen, no branding
animation — just a clean project picker.

```
┌─────────────────────────────────────────────────────┐
│                    Napkin Art                       │
│                                                     │
│   [ Open folder ]                                   │
│                                                     │
│   Recent                                            │
│   ──────────────────────────────────────────────    │
│   ~/Documents/Writing/The Vasquez House             │
│        1 chapter · 12 vignettes · 2 days ago       │
│                                                     │
│   ~/Documents/Writing/Monte Cristo Draft            │
│        4 chapters · 48 vignettes · 1 week ago      │
│                                                     │
│   ~/Desktop/Screenplay Test                         │
│        Storyboard · 6 scenes · 3 weeks ago         │
│                                                     │
│   ──────────────────────────────────────────────    │
│   New to Napkin Art?  [ Open sample project ]       │
│                                                     │
└─────────────────────────────────────────────────────┘
```

Recent entries show a brief summary line — mode, chapter/scene count, last opened.
If a recent folder no longer exists at that path it shows greyed with "folder moved
or deleted" and a remove option. No other project management — no rename, no delete,
no tags. The filesystem is the project manager.

**Opening a new folder**

Native OS folder picker. If the selected folder contains `project.json` → run
consistency check → open. If not:

```
┌─────────────────────────────────────────────────────┐
│                                                     │
│   This folder doesn't contain a Napkin Art project.│
│   Start a new one here?                             │
│                                                     │
│   [ Illustrate — prose fiction    ]                 │
│   [ Storyboard — screenplay       ]                 │
│   [ Cancel                        ]                 │
│                                                     │
└─────────────────────────────────────────────────────┘
```

Mode selection happens here, at the moment it's needed, not as an abstract
upfront choice. Selecting a mode creates `project.json` and `bible.json` in
the folder and opens the main UI.

**Sample project**

Ships inside the app bundle. "Open sample project" copies it to
`~/Documents/Napkin Art Projects/Sample Project/` and opens it. The sample is a fully
illustrated public domain excerpt (Frankenstein opening) with:
- Complete world setting card
- 3 characters in the bible
- 12 vignettes with prompts and seeds
- Pre-generated preview images (bundled, no generation required)
- A style LoRA pre-loaded in the project registry

The user sees a complete illustrated chapter immediately. They can browse
vignettes, inspect the bible, read the setting card, and understand the tool
before touching their own work. The sample is a copy — they can edit and
break it freely.

---

### Export

Export options are available from the left panel at any time. The output goes
to the project's `export/` subfolder by default, with an option to choose
a different location.

```
┌─────────────────────────────────────────────────────┐
│   Export                                            │
│                                                     │
│   Share this project                                │
│   ○  Project + previews    ~2MB  ← default         │
│      Illustrated at preview quality.                │
│      Recipient can view and give feedback.          │
│      Needs models + LoRAs to regenerate.            │
│                                                     │
│   ○  Project only          ~200KB                   │
│      Text and metadata only. Smallest option.       │
│      Good for long novels where previews add up.    │
│                                                     │
│   ○  Project + LoRAs       ~800MB                   │
│      Adds LoRA weights. Fully self-contained.       │
│      Good for archiving or trusted handoff.         │
│                                                     │
│   Estimated size: 2.1MB                             │
│   [ Export project archive ]                        │
│                                                     │
│   ────────────────────────────────────────────      │
│   Output formats                                    │
│   [ Illustrated PDF    ]                            │
│   [ Illustrated HTML   ]                            │
│   [ Storyboard PDF     ]  (storyboard mode only)   │
│                                                     │
└─────────────────────────────────────────────────────┘
```

**Project + previews** is the default. For a 12-vignette chapter (~2MB total)
this is well within email limits. For longer works the size estimate nudges
the user toward "project only" naturally — no hard limit enforced, just honest
numbers shown before export.

The project archive is a standard zip file. The recipient unzips it, opens the
folder in Napkin Art, and sees the consistency check. Preview images load immediately
with no models required. Missing LoRAs show their source URLs for one-click
resolution.

### Bible Schema

```json
{
  "world_setting": {
    "prose_card": "Post-Napoleonic France, 1815. The story moves between the sun-baked port of Marseille and the grim island fortress of Château d'If. Think faded Mediterranean grandeur — ochre walls, dusty blue shutters, salt air, the exhausted aftermath of empire. Warm but worn: candlelight in dark rooms, harsh sun outside, weathered stone everywhere.",
    "period": "Post-Napoleonic France, 1815",
    "geography": "Mediterranean coast, southern France; island fortress",
    "register": "Working class maritime, Catholic, post-revolutionary",
    "visual_tone": "Faded grandeur, salt and stone, exhausted empire",
    "palette": "Ochre, dusty blue, weathered wood, candlelight and harsh sun",
    "notes": "Revolutionary tension still present beneath surface calm"
  },
  "characters": {
    "elena_vasquez": {
      "id": "elena_vasquez",
      "display_name": "Elena Vasquez",
      "blurb": "Elena is the heart of the story — she appears in almost every scene and her face needs to stay consistent throughout. Late 40s, silver-streaked dark hair in a loose bun, sharp cheekbones, olive skin, usually in practical linen. Widowed architect, estranged from her daughter. No longer wearing her wedding ring after chapter 3.",
      "prompt_tokens": "woman, late 40s, silver-streaked dark hair bun, sharp cheekbones, olive skin, linen clothing",
      "face_lora": "f2",
      "portrait_path": "characters/elena_vasquez_portrait.png",
      "first_appears": "Chapter 1",
      "history": [
        { "chapter": 3, "change": "No longer wearing wedding ring." }
      ]
    },
    "henderson_butcher": {
      "id": "henderson_butcher",
      "display_name": "Henderson the Butcher",
      "blurb": "A minor shopkeeper Elena visits twice in chapter 2. Heavyset, ruddy face, white apron. Not important enough to need a consistent face across scenes.",
      "prompt_tokens": "heavyset middle-aged man, ruddy complexion, white butcher apron",
      "first_appears": "Chapter 2",
      "history": []
    }
  },
  "locations": {
    "vasquez_home": {
      "id": "vasquez_home",
      "display_name": "The Vasquez Family Home",
      "type": "Interior",
      "physical": "Victorian terraced house, Bristol. Narrow hallways, original cornicing, creaking wooden floors. Bay window overlooking an overgrown garden. Grandfather clock in the hall.",
      "prompt_tokens": "Victorian terraced house interior, narrow hallway, wooden floors, bay window, dim lighting, overgrown garden visible"
    }
  },
  "objects": {
    "grandfather_clock": {
      "id": "grandfather_clock",
      "display_name": "The Grandfather Clock",
      "description": "Tall mahogany longcase clock, always slightly wrong.",
      "prompt_tokens": "tall mahogany grandfather clock, antique"
    }
  }
}
```

`blurb` is the author's free prose description of the character — appearance, narrative
role, and anything else relevant. It intentionally combines what separate fields (appearance,
status, importance) would have captured. The LLM reads the blurb to infer visual description,
narrative importance, and LoRA weight priority. A blurb that says "heart of the story,
appears in almost every scene" signals protagonist-level LoRA priority without an explicit
field. A blurb that says "minor shopkeeper, appears twice" signals that this character's
LoRA should yield to more important characters in shared scenes.

`prompt_tokens` is synthesized from the blurb by the LLM and used for image prompt
injection. It is regenerated whenever the blurb is saved. Advanced users can edit it
directly via the collapsed prompt tokens field in the character card UI.

### Vignette Schema

```json
{
  "id": "ch01_v003",
  "chapter": 1,
  "index": 3,
  "source_text": "Elena stood in the doorway of the old shop...",
  "paragraph_range": [14, 18],
  "temporal_note": null,
  "narrative_weight": "significant",
  "entities_present": ["elena_vasquez", "vasquez_home", "grandfather_clock"],
  "blurb": "Elena stands in the dim hallway doorway of her childhood home, hand resting on the frame, steeling herself. Dusk light filters through dust motes. The grandfather clock is visible at the far end of the hall.",
  "layers": {
    "setting": "Victorian Bristol, 1990s, working-class residential street, terrace houses of dark brick, overcast English light, quiet weekday afternoon",
    "location": "Interior hallway of a narrow Victorian terrace, wooden floors, original cornicing, dim light from a single overhead bulb, grandfather clock visible at the far end",
    "character": "Elena Vasquez, late 40s, silver-streaked dark hair in a loose bun, olive skin, linen jacket, standing still in the doorway, hand resting on the frame, expression of exhausted recognition",
    "action": "Elena stands motionless in the open doorway, not yet crossing the threshold, dust motes caught in the grey light behind her"
  },
  "image_prompt": "woman late 40s silver-streaked dark hair bun olive skin linen jacket, standing in Victorian hallway doorway, dim overhead light dust motes, mahogany grandfather clock at end of hall, dark brick terrace exterior visible behind her, painterly illustration muted palette",
  "negative_prompt": "nudity, explicit, nsfw, modern decor, bright colours, cartoon",
  "aspect_ratio": "landscape",
  "shot_type": null,
  "loras_active": [
    { "id": "watercolor_style", "weight": 0.7, "sha256": "def456..." }
  ],
  "seed": 2847391,
  "current_version": 3,
  "next_version": 4,
  "preview_path": "chapters/ch01/images/v003_preview.png",
  "image_path": "chapters/ch01/images/v003.png",
  "animation_path": null,
  "status": "preview",
  "dirty": false,
  "locked": false,
  "lora_suggestions": [],
  "suggestion_dismissed": false
}
```

`current_version` is the version number whose files are in `preview_path` and
`image_path`. `next_version` is the number to use for the next generation —
monotonically increasing, never reused, never renumbered after deletion.

Each layer is stored separately so the user can inspect and edit individual layers
without regenerating the whole prompt. Editing any layer triggers Pass 5 only —
prompt re-synthesis from the updated layers — without re-running the heavier Pass 4b.

`temporal_note` carries the displaced time period for flashbacks so Pass 4b can
reconstruct character appearances from `appearance_history`. `shot_type` is used
in screenplay mode only. `narrative_weight` guides Pass 4b on how much visual
detail to infer and supply.

---

### Image Version System

Every image generation — preview or render — saves a versioned copy before
overwriting the current files. No generation ever permanently overwrites previous
work.

**Folder structure per vignette:**

```
chapters/ch01/images/
  v003_preview.png           current preview (copy of current version)
  v003.png                   current render (copy of current version, if rendered)
  v003_versions/
    v1_preview.png
    v1_prompt.json
    v2_preview.png
    v2.png                   (v2 was also rendered)
    v2_prompt.json
    v3_preview.png           current version files also stored here
    v3_prompt.json
```

Current files (`v003_preview.png`, `v003.png`) are always copies of the current
version's files in `v003_versions/`. They exist for convenient access by the
rest of the pipeline — nothing in the image backend or export needs to understand
the version system.

**Version metadata** (`v{n}_prompt.json`):

```json
{
  "version": 3,
  "timestamp": "2025-10-14T14:23:11",
  "blurb": "Elena stands in the dim hallway doorway...",
  "layers": {
    "setting": "...",
    "location": "...",
    "character": "...",
    "action": "..."
  },
  "image_prompt": "...",
  "negative_prompt": "...",
  "seed": 2847391,
  "steps": 8,
  "resolution": [256, 256],
  "loras_active": [{"id": "watercolor_style", "weight": 0.7, "sha256": "def456..."}],
  "is_preview": true
}
```

This is a complete reproduction recipe — every parameter needed to regenerate
this exact image is stored. The version is both an archive and a record of intent.

**Generation sequence:**

```
1. New generation begins
2. Save outgoing current files as v{next_version}_* in versions folder
3. Increment next_version in vignettes.json
4. Generate new image
5. Save as v{next_version}_* in versions folder
6. Copy to current files (v003_preview.png / v003.png)
7. Update current_version in vignettes.json
8. Increment next_version
```

Wait — simplified: save what exists (if anything), generate, save result,
update current pointer. Two saves per generation at most.

**Version navigation UI** (iteration mode, below image):

```
┌──────────────────────────────────────────────────────┐
│                                                      │
│              Generated image                         │
│              (v3 — current)                          │
│                                                      │
├──────────────────────────────────────────────────────┤
│  v3 of 3  ◀  ▶                                       │
│                                                      │
│  Blurb (editable)...                                 │
│  [ Re-roll ]  [ Regen ]                              │
└──────────────────────────────────────────────────────┘
```

When browsing a non-current version:

```
┌──────────────────────────────────────────────────────┐
│                                                      │
│              Generated image                         │
│              (v1 — older version)                    │
│                                                      │
├──────────────────────────────────────────────────────┤
│  v1 of 3  ◀  ▶  [ Make current ]  [ Delete ]        │
│                                                      │
│  Blurb from v1 (read-only)...                        │
└──────────────────────────────────────────────────────┘
```

Browsing history is instant — images are already on disk, just swap the displayed
texture. No loading required.

**Make current:** copies the selected version's files to the current position
(`v003_preview.png` / `v003.png`), updates `current_version` in `vignettes.json`.
Does not delete any versions. The previously current version remains in the stack.

**Delete:** removes `v{n}_preview.png`, `v{n}.png` (if exists), and `v{n}_prompt.json`
from the versions folder. Remaining versions keep their original numbers — gaps
are valid (v1, v3, v4 is fine). No confirmation dialog — low-stakes action.

The current version cannot be deleted directly. To delete the current image,
first make a different version current, then delete the old one. This prevents
accidentally leaving a vignette with no image.

**Clear and regenerate:** distinct from version deletion. Resets the vignette
to pending — removes all version files, clears `preview_path` and `image_path`
from `vignettes.json`, resets `current_version` to 0 and `next_version` to 1,
sets status to pending. Available via a "Reset vignette" option in the ⚙ Settings
panel for the current vignette, not in the version navigation UI. Requires a
single confirmation ("This will delete all versions of this image. Continue?")
since it's more consequential than deleting a single version.

**Storage estimate:**

Preview images at 256×256 illustration style: ~50-100KB each.
Full renders at 1024×1344: ~1-3MB each.
A vignette with 5 preview iterations and 2 renders: ~750KB.
A 12-vignette chapter with 5 iterations per vignette: ~9MB.
A 50-chapter novel with aggressive iteration: ~375MB of version history.
Well within any modern laptop's storage. Storage is not a constraint.

---

### Bible Snapshots

Each chapter stores a complete copy of the bible as it stood when that chapter
was processed. Not a diff — a full standalone snapshot. The writer never needs
to reconstruct state by applying diffs; they just open the chapter's snapshot
and see exactly what Napkin Art knew at that moment.

**Snapshot location:**

```
chapters/
  ch01/
    bible_snapshot.json   ← complete bible at time ch01 was processed
    vignettes.json
    images/
  ch02/
    bible_snapshot.json   ← bible after ch01 mutations applied
    ...
```

**Snapshot schema:**

```json
{
  "generated_at": "2025-10-14T14:23:11",
  "napkin_art_version": "1.0.0",
  "world_setting": { ... },
  "characters": { ... },
  "locations": { ... }
}
```

Complete, self-contained, human-readable. `bible_history.json` is not used —
the snapshot system replaces it entirely.

**Snapshot timing:**

The snapshot for chapter N is written at the start of processing chapter N —
it records the input state, not the output state. After Pass 6 for chapter N
mutates the bible, the updated `bible.json` becomes the input for chapter N+1's
snapshot.

```
Start ch01 → write ch01/bible_snapshot.json (initial bible)
Process ch01 passes 0-6
Pass 6 mutations accepted → update bible.json
Start ch02 → write ch02/bible_snapshot.json (updated bible)
```

**Viewing a chapter snapshot**

In the Chapters panel (≡ icon bar), each chapter entry shows a "Bible" link.
Clicking opens the snapshot in the Settings panel bible editor, rendered as
readable prose by the LLM — not raw JSON. Labeled clearly as a chapter snapshot.

The LLM renders character entries as natural blurbs, locations as prose
descriptions, world setting as a flowing paragraph — the same format the writer
used when creating them. The writer reads and edits in natural language; saving
triggers re-synthesis back to structured JSON.

```
Chapter 1 Bible  (snapshot)
──────────────────────────────────────────────
This chapter takes place in 1815 Marseille,
working-class port district. Edmond is 19 here
— dark hair, full of hope before the betrayal.

Characters
  Edmond Dantès — Young sailor, 19, dark curly
  hair, travel-worn linen. Optimistic. This is
  before his imprisonment.

  Mercédès — His fiancée. Dark eyes, traditional
  dress. Brief appearance.

[ Re-process Chapter 1 with these changes ]
```

**Re-processing from a snapshot**

Editing a chapter snapshot and hitting Re-process triggers a background regen
pass using that snapshot's bible rather than the current `bible.json`. Passes
1-3 (extraction, segmentation) don't re-run — vignette boundaries are already
known. Only passes 4a/4b (layer synthesis), 5 (prompt synthesis), and blurb
synthesis re-run, which is fast.

All vignettes in that chapter are marked dirty immediately. They regenerate
progressively in the background. The current `bible.json` is untouched — this
is a chapter-local correction.

---

### Dirty State & Regeneration Scopes

**What marks vignettes dirty**

A vignette is dirty when something that affects its generation has changed since
the image was last produced. Dirty vignettes show a subtle fade overlay in both
overview and iteration mode — the image is still visible and usable, just visually
flagged as potentially stale.

Changes and their scope:

| Change | Scope |
|---|---|
| Bible snapshot edited and saved | Chapter |
| World setting card edited | Project |
| Style suffix or negative prompt changed | Project |
| LoRA added, removed, or weight changed | Project |
| Blurb translated and image generated | Vignette (now clean) |

Changes that do NOT mark dirty:
- Viewing a different version in history
- Browsing the bible without saving
- Bible mutation diff reviewed but not applied
- Viewing the snapshot without editing

Dirty state is stored per vignette in `vignettes.json`:

```json
{
  "dirty": true
}
```

Locked vignettes are never marked dirty regardless of what changes. See
Vignette Lock section below.

**Dirty appearance**

Overview: thumbnail shows at ~60% opacity with a subtle desaturated overlay.
Iteration: image shows slightly faded, a small "outdated" pill in the corner.
The image is still fully readable — the fade is informational, not obstructive.

```
Overview dirty vignettes:
┌──────┐  ┌──────┐  ┌──────┐  ┌──────┐
│  🔒  │  │faded │  │faded │  │  🔒  │
│[img] │  │[img] │  │[img] │  │[img] │
│  1   │  │  2   │  │  3   │  │  4   │
└──────┘  └──────┘  └──────┘  └──────┘
```

Locked vignettes (1 and 4) stay full opacity. Dirty vignettes (2 and 3) fade.
At a glance the writer knows which need regeneration and which are keepers.

**Three regeneration scopes**

```
[ Regen ]           Current vignette only. Foreground. Writer watches it happen.
[ Regen chapter ]   All dirty vignettes in current chapter. Background, deferred.
[ Regen all ]       All dirty vignettes in project. Background, deferred.
```

[ Regen ] (single) works as before — immediate, foreground, blurb translation
if the blurb was edited, image gen, done. The writer's explicit action, always
available regardless of lock state.

[ Regen chapter ] and [ Regen all ] are background tasks. They run through the
worker thread at low priority. If the writer manually regens a specific vignette
while a background regen is running, the manual regen jumps to the front of the
queue; background regen resumes after.

Regen chapter and Regen all skip locked vignettes silently. They also skip
clean (non-dirty) vignettes — no unnecessary regeneration.

**Background regen progress**

A status bar at the bottom of the overview when background work is running:

```
⟳  Regenerating Chapter 1 — 4 of 12 complete   [ Pause ]   [ Cancel ]
```

As each image completes, its fade lifts in the overview grid. The writer can
watch the chapter come back to life or ignore it and work elsewhere.

Pause suspends after the current vignette completes. Cancel stops immediately
and leaves completed vignettes clean, uncompleted ones still dirty. No rollback.

**Priority queue**

```python
class TaskPriority(IntEnum):
    IMMEDIATE = 0   # manual single vignette regen — always next
    CHAPTER   = 1   # chapter regen
    PROJECT   = 2   # full project regen
```

**Re-process chapter (from snapshot edit)**

Behaves like Regen chapter but re-runs synthesis passes using the edited
snapshot rather than the current bible. All ch01 vignettes marked dirty
immediately, background regen queued.

---

### Vignette Lock

A lock protects a vignette from the automatic regeneration cascade. It has
no effect on manual regeneration or version browsing — those are always the
writer's explicit choice.

**Lock semantics — what it does:**
- Dirty fade never appears, regardless of what changes in the bible or settings
- Regen chapter and Regen all skip this vignette silently
- The current image stays in place until the writer explicitly replaces it

**Lock semantics — what it does not do:**
- Does not prevent manual [ Regen ] — writer can always regenerate explicitly
- Does not prevent version browsing — history is always accessible
- Does not prevent blurb editing — the writer can edit without triggering gen

**Schema:**

```json
{
  "locked": true
}
```

One boolean field. No `locked_version` needed — the writer can always browse
version history to find what was current when they locked it.

**UI**

A small padlock icon in the corner of the image, in both overview and iteration
mode. Click to toggle. No confirmation — locking and unlocking are both trivially
reversible.

```
Iteration mode — locked:
┌──────────────────────────────────────┐
│                                 🔒   │
│         Generated image              │
│                                      │
└──────────────────────────────────────┘
  v3 of 3  ◀  ▶
  Blurb (editable)...
  [ Re-roll ]  [ Regen ]
```

The [ Regen ] button and blurb editor work normally on a locked vignette. The
padlock only tells the background regen system to leave it alone.

When the bible changes and dirty fades appear across the project, locked
vignettes stay full opacity — visually confirming they are protected. This
is the primary value of the lock: the writer can make sweeping bible changes
knowing their favorite images are safe from the cascade.

All text passes use the same loaded LLM instance. Passes run sequentially. The model is
loaded once before Pass 0 and unloaded after Pass 7.

### Model

Qwen3-32B-Q4_K_M (GGUF). Context window: 32,768 tokens native; YaRN extension to 131,072
available but not used by default due to VRAM/quality tradeoff. At ~750 words per 1000 tokens,
native context comfortably handles chapters of 5,000–20,000 words with room for bible and
output.

Thinking mode (Qwen3's `/think` tag) is enabled for Pass 0 (setting synthesis), Pass 4b
(layer synthesis), and Pass 7 (bible mutation). All other passes use non-thinking mode for
speed.

llama-cpp-python is configured with:
- `n_gpu_layers=-1` (full GPU offload)
- `n_ctx=32768`
- Grammar-based constrained decoding for all JSON output passes (via llama-cpp-python's
  `LlamaGrammar` from JSON schema)

### Four-Layer Prompt Model

Every image prompt is assembled from four distinct layers in fixed order. Each layer
constrains the next. The final prompt reads: Setting → Location → Character → Action → Style.

**Setting** — the inferred world context. Period, geography, culture, socioeconomic register,
visual palette. Mostly LLM knowledge rather than text-derived. Stable across the whole
work. Generated once in Pass 0, confirmed by the user, stored in the bible. This is the
layer that compensates for what authors leave implicit — Dumas doesn't describe what 1815
Marseille looks like because his readers already knew.

**Location** — the specific place within that setting. From the bible. The physical
container of the scene: architecture, permanent features, time of day. Mood and atmosphere
are excluded here — they are derived per vignette from scene context, not stored statically.

**Character** — who is present and their current state. Appearance from the bible (stable);
posture, expression, clothing state inferred from scene context. Only entities listed in
`entities_present` are included.

**Action** — the single visual moment being captured. What is literally happening in this
frame. Inferred from the vignette text. Proportional to narrative weight: a transitional
vignette gets a spare action line; a dramatically significant scene gets full treatment.

**Style** — global suffix from project settings plus active LoRA tokens. Applied identically
to every vignette in the project.

```
[Setting]    Post-Napoleonic France, 1815, Mediterranean port, ochre stone,
             salt air, faded grandeur, warm worn palette
[Location]   Dockside inn, ground floor, rough-hewn tables, tallow candles,
             shutter open to night air, evening
[Character]  Edmond Dantès, 19, dark curly hair, travel-worn linen shirt,
             gripping innkeeper's arm, urgent expression
[Action]     Leans urgently across table gripping innkeeper's arm, door
             still open behind him, candlelight from left
[Style]      painterly illustration, muted warm palette <lora:period_france:0.8>
```

---

### Pass 0 — World Setting (once per project, before chapter processing)

**Trigger:** Immediately after manuscript is loaded, before any other pass.
**Input:** Author's cover note (free prose) OR first 2,000 words of manuscript if skipped
**Mode:** Thinking
**Output:** Setting card prose + structured JSON (internal)

This pass runs once and its output is shown to the user for confirmation before proceeding.
It is the only pass with a mandatory user review gate — getting the setting right elevates
every vignette in the project.

The UI moment (see UI section) presents a full-panel text area asking the author to
describe their world in their own words — the note they'd write to an illustrator before
handing over the manuscript. If the author skips this, the LLM infers from the manuscript
opening instead.

System prompt (author note path):
```
You are reading a note from an author describing the world of their story, written as
they would brief an illustrator. Extract the following as a structured setting card:

- period: time period and approximate year or range
- geography: region, country, city or landscape type
- register: social class, cultural context, economic conditions
- visual_tone: descriptive phrases capturing the feel of the world
- palette: color and light vocabulary (warm/cool, saturated/muted, indoor/outdoor bias)
- notes: anything else visually distinctive the author mentioned

Then render the setting card back as a single flowing prose paragraph the author can
read and edit — not a form, not a list. Natural language that an illustrator would
recognize as a brief. Store the structured JSON internally.

Output JSON: { "prose_card": "...", "period": "...", "geography": "...",
               "register": "...", "visual_tone": "...", "palette": "...", "notes": "..." }
```

System prompt (inferred path, no author note):
```
You are reading the opening of a prose fiction manuscript. Infer the world setting
as you would if briefing an illustrator who has not read the book. Extract period,
geography, social register, visual tone, and palette from what the text implies as
much as what it states explicitly. Render as a prose setting card the author can
confirm or correct.

Output the same JSON schema.
```

The prose card is displayed to the user. They can edit it freely. Saving triggers a
small re-synthesis pass: edited prose → updated JSON fields. The user never touches
the JSON directly.

The setting card is stored in `bible.json` under a `world_setting` key and injected
into every subsequent pass that needs world context.

---

### Pass 1 — Character Extraction

**Input:** Full chapter text
**Mode:** Non-thinking
**Output:** JSON array of character entries

System prompt:
```
You are extracting character information from prose fiction to build an illustration bible.
For each named character who appears or is described in this text, write a brief prose
blurb that captures:
- Their physical appearance in visual terms (age, hair, build, skin, clothing)
- Their narrative role as implied by the text — are they central to the story, a recurring
  supporting character, or a minor figure who appears briefly?
- Any other visually relevant context (current emotional state, relationship to protagonist)

Write each blurb as 2-4 natural sentences, the way you'd describe the character to an
illustrator picking up the manuscript. Do not use labels like "protagonist" or "minor
character" — let the description imply it. Do not invent details not in the text.

Output ONLY valid JSON matching the provided schema. No preamble, no explanation.
```

Output is merged into `bible.json` characters. Existing entries are not overwritten —
new characters are appended. If a character already exists in the bible but new visual
details emerge in this chapter, the new information is flagged for user review via the
character card UI rather than silently overwriting.

---

### Pass 2 — Location Extraction

**Input:** Full chapter text
**Mode:** Non-thinking
**Output:** JSON array of location entries

System prompt:
```
You are extracting location information from prose fiction to build an illustration bible.
For each named or described location in this text, extract its physical characteristics
in precise, visual terms: type (interior/exterior), architectural style, period,
distinctive permanent features, typical lighting conditions.

Do NOT include mood, atmosphere, or emotional register — those are derived per scene
from context, not stored in the location card. Do NOT infer setting-level details
already captured in the world setting card — only location-specific physical facts.

Output ONLY valid JSON. No preamble.
```

Mood and atmosphere are intentionally excluded. The world setting card handles period
and cultural context globally; location cards handle only the specific physical space.

---

### Pass 3 — Vignette Segmentation

**Input:** Full chapter text + current bible (characters + locations JSON)
**Mode:** Non-thinking
**Output:** JSON array of vignette objects with paragraph ranges and entities present

System prompt:
```
You are segmenting prose fiction into visually distinct moments for illustration.

Rules:
- A vignette is a passage where what a camera would see does not significantly change.
- Location changes, time-of-day changes, or significant changes in which characters are
  present always start a new vignette.
- Dialogue-only passages with no visual action should be collapsed into the preceding
  or following vignette unless the dialogue occupies a distinct physical space.
- Internal monologue with no visual grounding should be collapsed, not given its own
  vignette.
- Target 150–500 words per vignette. Do not split single sentences across vignettes.
- If a passage is a flashback or non-linear time shift, set temporal_note to a brief
  description of the displaced time period (e.g. "1987, Elena as a child of 8").
- For each vignette, list the IDs of characters and locations from the bible that are
  present or visually implied.
- Assign a narrative_weight: "transitional" for scene changes and passages of little
  dramatic significance, "significant" for emotionally or dramatically important moments.
  Transitional vignettes receive sparser visual treatment in later passes.

Output ONLY valid JSON. No preamble.
```

`narrative_weight` guides Pass 4b — transitional vignettes get spare action lines and
minimal setting detail; significant vignettes get full four-layer treatment.

---

### Pass 4a — Layer Extraction (per vignette)

**Input:** Vignette source text + world setting card + bible entries for entities_present
**Mode:** Non-thinking
**Output:** JSON with the four layers as distinct fields

This pass identifies what belongs in each layer without yet synthesizing the final
description. Fast, structured, mechanical.

System prompt:
```
You are preparing the four visual layers for an illustration of this scene.
You have the world setting card, the relevant bible entries, and the scene text.

Extract:
- location_id: which bible location this scene takes place in (or null if unnamed)
- entities_present: list of character IDs visibly present (not merely mentioned)
- action: one or two sentences describing the single visual moment being captured —
  what is literally happening that a camera would see. Proportional to narrative
  weight: sparse for transitional scenes, detailed for significant ones.
- temporal_note: if this is a flashback or time shift, describe the displaced period.
  Otherwise null.
- aspect_ratio: "portrait" for close character moments, "landscape" for environments
  and wide shots, "square" for balanced two-character scenes.

Do not synthesize or embellish. Extract only. Output ONLY valid JSON.
```

---

### Pass 4b — Layer Synthesis (per vignette)

**Input:** Pass 4a output + world setting card + full bible entries for entities_present
**Mode:** Thinking
**Output:** JSON with assembled four-layer scene description

This is the most inference-heavy pass. The LLM assembles the full visual description
by filling each layer in order, inferring what the author left implicit from world
knowledge and setting context.

System prompt:
```
You are briefing an illustrator on a single scene. Assemble the four visual layers
in order: Setting, Location, Character, Action.

Setting: Draw on the world setting card. Add period-appropriate visual details the
author left implicit — architecture, street textures, sky conditions, background
figures appropriate to the social register. This is where you supply what a contemporary
reader of the author's time would have assumed. Do not invent narrative content — only
visual texture.

Location: Use the bible location entry. Describe only this specific space, not the
broader setting. Add time-of-day lighting and atmosphere derived from scene context —
not stored in the location card, inferred here from the text's emotional register and
any time references.

Character: Use bible appearance entries for all entities_present. Add current state
inferred from the scene: posture, expression, clothing condition. For flashbacks,
reconstruct appearance at the displaced time period from appearance_history.
Do not include characters not in entities_present.

Action: Use the action from Pass 4a, expanded proportionally to narrative_weight.
Translate emotional content into visual terms only — "dread" becomes harsh overhead
light and deep shadow, not the word "dread."

Rules for all layers:
- No readable text in the scene. Describe text-bearing objects by type only.
- No abstract emotional words. Visual equivalents only.
- Do not exceed what a single illustration can contain.

Output JSON: {
  "setting_layer": "...",
  "location_layer": "...",
  "character_layer": "...",
  "action_layer": "...",
  "aspect_ratio": "landscape"
}
```

---

### Pass 5 — Prompt Synthesis & LoRA Suggestion (per vignette)

**Input:** Four-layer JSON from Pass 4b + active LoRA registry entries + style config + known weakness vocabulary
**Mode:** Non-thinking
**Output:** JSON with image_prompt, negative_prompt, loras_active, lora_suggestions

Assembles the final Flux prompt in layer order, selects LoRAs from the enabled library,
and simultaneously flags scenes where the base model is likely to struggle and no
existing enabled LoRA addresses the weakness.

System prompt:
```
You are converting a four-layer scene description into a Flux image generation prompt,
selecting appropriate LoRAs, and flagging scenes that would benefit from LoRAs not
currently in the library.

PART 1 — PROMPT ASSEMBLY
Assemble in this order: setting tokens, location tokens, character tokens, action tokens,
style suffix, LoRA tokens.

Rules:
- Comma-separated descriptive phrases, not sentences.
- No abstract emotional words. Visual terms only.
- No readable text descriptions.
- Keep total prompt under 200 tokens.

PART 2 — LORA SELECTION
Select LoRAs from the available enabled library:
- character LoRAs: activate if their character is in character_layer.
- subject LoRAs: activate if scene content matches best_for tags.
- style LoRAs: at most one. Apply recommended_weight unless scene is tense/action
               (reduce by 0.1).
- Append <lora:filename:weight> tokens at end of prompt for each active LoRA.
- Include trigger words inline at the appropriate layer position.

CHARACTER LORA WEIGHT HIERARCHY
When multiple character LoRAs are active in the same scene, allocate weights based
on narrative importance as implied by each character's bible blurb. Do not look for
explicit labels — read the blurb and infer:

- A character described as central, appearing throughout, or as the heart of the
  story should receive full LoRA weight (recommended_weight, typically 0.9).
- A character described as important but secondary, a recurring supporting figure,
  or a close companion should receive reduced weight (0.6) when sharing a scene
  with a more central character.
- A character described as minor, appearing briefly, or incidental should have
  their LoRA reduced to 0.4 or dropped entirely when competing with more important
  characters. Prefer dropping over a very low weight — a low-weight character LoRA
  may interfere without contributing usefully.
- If two characters are described as equally central (dual protagonists, equal
  partners), split weight evenly rather than arbitrarily elevating one.

When a character LoRA is dropped due to hierarchy, still include the character's
prompt_tokens in the character layer — prose description remains even without the
LoRA. Face drift on minor characters is acceptable.

Total weight across all active character LoRAs should not exceed 1.8. If the sum
of intended weights exceeds this, scale all down proportionally before applying
hierarchy adjustments.

Subject LoRAs compose cleanly when covering different domains (equine anatomy does
not interfere with period architecture). Stack freely. Style LoRA is always at most
one.

PART 3 — LORA SUGGESTIONS
Check the scene against this list of known Flux base model weaknesses. For each
weakness present in the scene that is NOT already addressed by an enabled LoRA,
add a suggestion entry. Do not suggest if an active LoRA already covers it.
Do not suggest more than 2 items per vignette.

Known weaknesses:
- Horses, large animals, or complex animal anatomy in motion → subject LoRA
- Dance, acrobatics, aerial movement, non-standard human poses → subject LoRA
- Hands prominently featured or in complex interaction → subject LoRA
- Period-specific clothing pre-1800 or non-Western historical → subject LoRA
- Architectural styles underrepresented in Western training data → subject LoRA
- Cultural-specific objects, dress, or settings outside Western Europe/North America → subject LoRA
- Recurring named character present without an active character LoRA → character LoRA

For each suggestion include: reason (plain language), suggested_type, suggested_tags
(2-4 search terms), search_hint (a plain-language Civitai/HuggingFace search string).

Output JSON:
{
  "image_prompt": "...",
  "negative_prompt": "...",
  "loras_active": [{"id": "...", "weight": 0.8}],
  "lora_suggestions": [
    {
      "reason": "Scene contains a horse and rider in dynamic motion. Flux base model produces unreliable equine anatomy for this pose type.",
      "suggested_type": "subject",
      "suggested_tags": ["horse", "equine", "riding", "animal anatomy"],
      "search_hint": "Search Civitai: 'horse LoRA Flux' or 'equine anatomy Flux dev'"
    }
  ]
}

If no suggestions, return lora_suggestions as an empty array.
```

### LoRA Suggestion UI

**Per-vignette notice** (shown in center panel below the image):

```
⚑  Napkin Art suggests a LoRA for this scene
   Horse anatomy is a known Flux weakness for dynamic poses.
   Search Civitai: "horse LoRA Flux dev"
   [ Dismiss ]  [ Open Library ]
```

Dismiss suppresses the suggestion for that vignette permanently (stored in vignette JSON
as `suggestion_dismissed: true`). Open Library takes the user directly to the Add LoRA
flow with the search_hint pre-filled in the description paste area.

**Recurring character notice** (shown once per project, not per vignette):

If a named character appears in 3 or more vignettes without a character LoRA enabled,
and their blurb implies they are more than a minor figure, a single project-level
notice appears in the left panel:

```
⚑  Elena appears in 11 scenes without a character LoRA.
   Appearance may drift between illustrations.
   [ Open Library ]  [ Don't show again ]
```

This notice is suppressed for characters whose blurb clearly implies they are minor
or incidental — face drift is acceptable for background figures and the user shouldn't
be prompted to train a LoRA for every named character who appears twice.

**Pre-generation summary** (shown after all text passes complete, before image gen begins):

All pending suggestions are aggregated into a single review screen. The user handles
them in one trip rather than discovering them mid-generation:

```
┌─────────────────────────────────────────────────────────────┐
│  Before generating — a few suggestions                      │
│  ──────────────────────────────────────────────────────     │
│  ⚑  Horse scenes (ch2 v4, ch3 v2, ch5 v1)                 │
│     Equine anatomy is a Flux weakness for dynamic poses.   │
│     Search: "horse LoRA Flux dev"                          │
│                                                             │
│  ⚑  Elena in 11 scenes, no character LoRA                 │
│     Appearance may drift between illustrations.            │
│                                                             │
│  ⚑  Ottoman palace setting (ch4 v1, ch4 v3)               │
│     Islamic architecture underrepresented in training.     │
│     Search: "Ottoman architecture LoRA Flux"               │
│                                                             │
│  [ Open Library ]  [ Generate anyway ]  [ Dismiss all ]    │
└─────────────────────────────────────────────────────────────┘
```

"Generate anyway" proceeds without addressing suggestions. "Open Library" pauses and
opens the Library window; the user returns to this screen when done. "Dismiss all"
marks all current suggestions dismissed and proceeds.

This screen only appears if there are undismissed suggestions. If the user has already
handled or dismissed everything, generation starts immediately.

### Vignette Schema Addition

```json
{
  "lora_suggestions": [
    {
      "reason": "...",
      "suggested_type": "subject",
      "suggested_tags": ["horse", "equine"],
      "search_hint": "...",
      "dismissed": false
    }
  ]
}
```

Suggestions are stored per vignette so they persist across sessions and dismissal state
is remembered.

---

### Pass 6 — Bible Mutation (per chapter, after all vignettes)

**Input:** Full chapter text + current bible
**Mode:** Thinking
**Output:** JSON diff of bible changes

System prompt:
```
You are maintaining a continuity bible for an illustrated novel. You have just processed
a chapter. Review the chapter text and the current bible state.

Identify any changes to characters or locations that occurred in this chapter:
- Physical appearance changes (haircut, new clothing, injury, aging)
- Status changes (marriage, death, significant relationship change)
- Location changes (renovation, destruction, new details revealed)

Output a JSON diff:
{
  "characters": {
    "character_id": {
      "field": "appearance",
      "old_value": "...",
      "new_value": "...",
      "chapter": 1,
      "note": "Shaved moustache after the confrontation scene."
    }
  },
  "locations": {}
}

Only include entries where something genuinely changed. Output ONLY valid JSON.
```

The diff is shown to the user in a review modal before being applied to `bible.json`.
The change is also appended to `bible_history.json` with chapter and note for audit.

---

## Image Pipeline

Image generation begins only after all text passes complete and the LLM is unloaded.

### Backend Interface

All image generation goes through an abstract `ImageBackend` base class. The pipeline
orchestrator calls only this interface — it has no knowledge of which backend is active.

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass
from PIL import Image

@dataclass
class ImageRequest:
    prompt: str
    negative_prompt: str
    width: int
    height: int
    steps: int
    cfg_scale: float
    seed: int
    loras_active: list[dict]   # [{"id": "...", "weight": 0.8}, ...]

class ImageBackend(ABC):
    @abstractmethod
    def load(self) -> None:
        """Load model into VRAM. Called once before a generation batch."""

    @abstractmethod
    def unload(self) -> None:
        """Release VRAM. Called after batch completes."""

    @abstractmethod
    def generate(self, request: ImageRequest) -> Image.Image:
        """Generate and return a single PIL image."""
```

Backend is selected from `~/.napkin-art/models.json` and instantiated at startup. Switching
backends requires only a config change and app restart — no code changes.

### Backend Implementations

**FluxLocalBackend** (default)

Flux.1-dev via diffusers + PyTorch ROCm. The reference implementation.

```python
class FluxLocalBackend(ImageBackend):
    def load(self):
        self.pipe = FluxPipeline.from_pretrained(
            self.model_path, torch_dtype=torch.bfloat16
        ).to("hip")  # or "cuda"
        for lora in self.enabled_loras:
            self.pipe.load_lora_weights(lora.path)
        self.pipe.fuse_lora()

    def unload(self):
        del self.pipe
        torch.hip.empty_cache()

    def generate(self, request: ImageRequest) -> Image.Image:
        return self.pipe(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt,
            width=request.width,
            height=request.height,
            num_inference_steps=request.steps,
            guidance_scale=request.cfg_scale,
            generator=torch.Generator().manual_seed(request.seed),
        ).images[0]
```

**ApiBackend** (alternative)

For users who prefer a cloud API — Black Forest Labs, Replicate, fal.ai, or any
OpenAI-compatible image endpoint. Requires an API key stored in `~/.napkin-art/models.json`
(never in project files). No VRAM used; network latency replaces GPU wait.

```python
class ApiBackend(ImageBackend):
    def load(self): pass    # no-op, stateless HTTP
    def unload(self): pass  # no-op

    def generate(self, request: ImageRequest) -> Image.Image:
        response = requests.post(
            self.endpoint_url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "prompt": request.prompt,
                "negative_prompt": request.negative_prompt,
                "width": request.width,
                "height": request.height,
                "steps": request.steps,
                "seed": request.seed,
            }
        )
        return Image.open(BytesIO(response.content))
```

LoRA injection for API backends depends on the provider — some accept LoRA identifiers
in the request payload, others do not. The ApiBackend implementation handles this
per-provider; the pipeline orchestrator is unaffected.

**Future backends**

As the model ecosystem evolves, additional backends can be added without touching the
pipeline:
- `BriaApiBackend` — BRIA AI, licensed training data, commercial API
- `Flux2LocalBackend` — Flux.2-klein when ROCm support matures
- Any future open-weight model with clean provenance

### Global Config & LoRA Library

Model paths and API keys are global, stored in `~/.napkin-art/models.json`. LoRA
weights live in `~/.napkin-art/lora_library/`, shared across all projects on the
machine. The project folder carries only LoRA metadata (in `loras/registry.json`)
— weights are never duplicated per project unless the user explicitly exports
a self-contained archive.

```
~/.napkin-art/
  models.json            LLM and image backend config, API keys
  lora_library/          LoRA .safetensors weight files
    watercolor_style.safetensors
    elena_character.safetensors
    dancing_figures.safetensors
    flux_chroma_key_v1.safetensors   (system LoRA, downloaded at setup)
  models/
    llm/
      qwen3-32b-q4_k_m.gguf
    flux1-dev/
      ...safetensors files
```

**Adding a LoRA to the library**

The user adds a LoRA via the Library panel in any open project. Napkin Art copies
the `.safetensors` file into `~/.napkin-art/lora_library/`, runs the metadata
extraction pass on the pasted description, and writes the entry to both the
global library index and the current project's `loras/registry.json`.

**Cross-project reuse**

When a user opens a second project that references a LoRA already in
`~/.napkin-art/lora_library/`, the consistency check finds it by SHA256 hash
and marks it as available. No re-download, no re-copy. The weight file
is shared silently.

**"Import from another project"**

In the Library panel, alongside "Add LoRA," an "Import from project" option
opens a folder picker, reads that project's `loras/registry.json`, and lets
the user copy specific LoRA entries — metadata copied to current project
registry, weight file symlinked or copied from the source project's export
if present, otherwise flagged as missing with source URL shown.

### Two-Pass Generation: Preview and Render

Image generation runs in two distinct passes. The preview pass runs automatically after
all text passes complete. The render pass runs on demand per vignette or in batch.

**Preview pass (automatic)**
- Resolution: 256×256 regardless of aspect ratio
- Steps: 8
- LoRA stack: identical to render pass (same weights, same trigger words)
- Seed: same seed stored in vignette
- Runs immediately, fills the UI with compositions to review

**Render pass (on demand)**
- Resolution: full aspect ratio (768×1344, 1344×768, or 1024×1024)
- Steps: 25 (or project setting)
- LoRA stack: identical to preview pass
- Seed: same seed — deterministic upscale of the preview composition
- Triggered per-vignette via [ Render ] button, or batch via [ Render all ] / [ Render chapter ]

LoRA stack is kept identical between passes. A character LoRA affects composition and
face placement — a preview without it would show a different pose than the final render,
defeating the compositional check. The speedup comes entirely from resolution and steps,
not from LoRA shortcuts.

**Vignette status indicators**

```
○  pending       text passes not yet run
◌  preview       256×256 preview available
●  rendered      full resolution render complete
⚠  failed        last generation attempt failed, retry available
```

**UI expression**

Preview images display with a small pill overlay:

```
┌──────────────────────────────┐
│                              │
│                              │
│   [preview]                  │
│   [ Render full quality ]    │
└──────────────────────────────┘
```

Rendered images show resolution quietly with no button. The [ Render all previews ]
button in the left panel queues all unrendered vignettes. Export prompts if any
vignettes are still at preview quality:

```
3 vignettes are still preview quality.
[ Render now ]  [ Export previews ]  [ Cancel ]
```

---

### LoRA Fusing Strategy

Diffusers supports two LoRA application modes:

- **Unfused**: LoRA matrices multiplied into activations at inference time. Flexible —
  weights can be changed between calls without reloading. Small per-step overhead.
- **Fused**: LoRA weights baked permanently into base model weights via `pipe.fuse_lora()`.
  No per-step overhead. Requires `pipe.unfuse_lora()` to change weights, which modifies
  tensors in place and is not free.

The right fusing strategy differs by LoRA scope:

**Style LoRA — fuse at pipeline load, permanent for session**

One style LoRA, constant weight, applies to every image in the project without exception.
Fusing once at load gives free inference speedup across the entire session. No reason
not to.

```python
pipe.load_lora_weights(style_lora.path)
pipe.fuse_lora(lora_scale=style_lora.weight)
# Style is now baked in. Never unfused during the session.
```

**Subject/setting LoRAs — fuse per location context, benchmark first**

A Victorian architecture LoRA or equine anatomy LoRA applies to a run of consecutive
vignettes sharing a location or scene type. The bible already knows which vignettes
share a location — the pipeline can detect location transitions and fuse/unfuse at
scene boundaries.

```python
if vignette.location_id != previous_location_id:
    active_subject_loras = get_subject_loras_for_location(vignette.location_id)
    if previous_subject_loras:
        pipe.unfuse_lora()
        pipe.unload_lora_weights()
    if active_subject_loras:
        for lora in active_subject_loras:
            pipe.load_lora_weights(lora.path)
        pipe.fuse_lora(lora_scale=...)
```

**Caveat:** `fuse_lora` / `unfuse_lora` modifies base weight tensors in place and is
not free. Whether per-scene fusing saves time versus simply leaving subject LoRAs unfused
depends on how many vignettes share a location and how expensive the unfused overhead is.
**Benchmark before committing to per-scene fusing.** If the fuse/unfuse cycle costs more
than the inference savings across a typical scene, leave subject LoRAs unfused like
character LoRAs.

**Character LoRAs — never fuse**

Characters appear and disappear across vignettes, share scenes at varying weights
(inferred from narrative importance in blurbs), and may be suppressed during flashbacks.
The weight changes between vignettes make fusing impractical — the unfuse/reload cycle
would exceed any inference savings. Load and unload per vignette.

```python
# Per vignette
character_loras = select_character_loras(vignette, bible)
for lora in character_loras:
    pipe.load_lora_weights(lora.path, adapter_name=lora.id)
    # Apply at inferred weight during generation
image = pipe(prompt=..., cross_attention_kwargs={"scale": weights_dict}, ...)
pipe.unload_lora_weights()
```

**Action — no LoRA**

Action is handled entirely by prompt tokens. Nothing to fuse.

**Summary table**

```
Scope      Fuse strategy           When
─────────────────────────────────────────────────
Style      Always fuse             Pipeline load
Subject    Fuse per location       Scene boundary (benchmark first)
Character  Never fuse              Load/unload per vignette
Action     N/A                     Prompt tokens only
```

---

### Generation (per vignette)

```python
aspect_ratios = {
    "portrait":  (768, 1344),
    "landscape": (1344, 768),
    "square":    (1024, 1024),
}

preview_size = (256, 256)

def generate_vignette(vignette, render: bool = False):
    width, height = (
        aspect_ratios[vignette.aspect_ratio] if render
        else preview_size
    )
    steps = project.settings.steps if render else 8

    # Character LoRAs loaded unfused per vignette
    character_loras = select_character_loras(vignette, bible)
    weights_dict = build_weight_dict(character_loras, vignette, bible)
    for lora in character_loras:
        pipe.load_lora_weights(lora.path, adapter_name=lora.id)

    request = ImageRequest(
        prompt=vignette.image_prompt,
        negative_prompt=vignette.negative_prompt,
        width=width,
        height=height,
        steps=steps,
        cfg_scale=project.settings.cfg_scale,
        seed=vignette.seed,
        lora_weights=weights_dict,
    )

    image = backend.generate(request)

    pipe.unload_lora_weights()  # character LoRAs only; style remains fused

    path = vignette.preview_path if not render else vignette.image_path
    image.save(path)
    vignette.status = "rendered" if render else "preview"
```

Seeds are generated randomly per vignette before the batch begins and stored in
`vignette.seed`. Same seed + same prompt + same LoRA stack = same composition at
any resolution. This guarantee is what makes the preview a reliable compositional
check rather than a guess.

### Content Policy

The base negative prompt applied globally:

```
nudity, explicit, nsfw, sexual, pornographic
```

This is on by default. A single project-level boolean `suppress_explicit` (default True)
controls whether this block is included. If the user turns it off, it is removed from all
subsequent prompts. LoRA behavior beyond this is the user's responsibility.

Violence, horror, moral darkness, and mature themes are not suppressed. These are
legitimate literary content.

### Regeneration

Any vignette can be regenerated individually without re-running the text pipeline.
The stored `image_prompt`, `negative_prompt`, and `seed` are reused unless the user
has edited them. The UI provides an editable prompt field per vignette and a "re-roll
seed" option for variety.

---

## Animation Pipeline (Optional)

Animation is not part of the default pipeline. A per-vignette "Animate" button triggers
this pass independently, after the user has reviewed the static image.

### Model

LTX-Video (image-to-video mode). Loaded on demand, unloaded after the animation is saved.
Cannot run simultaneously with the diffusion pipeline.

### Input

The static vignette image (output of image pipeline) is used as the conditioning frame.
The user provides a short motion description in a text field, pre-seeded from the vignette's
atmosphere:

```
Default: [derived from vignette mood, e.g. "gentle rain, water running down glass, 
          leaves moving in wind, subtle ambient motion"]
User-editable: free text field
```

### Output

A 4–6 second looping MP4 saved as `v001.mp4` alongside the static image. The static
image is always preserved; the animation is additive.

### UI

A small panel appearing on the vignette:

```
[ Animate this scene ]

Motion description: [gentle rain, water on glass        ]
Loop:              [✓]
Duration:          [4s ▼]

[ Generate ]  [ Cancel ]
```

---

## UI Layout

### Cover Page — World Setting (Illustrate Mode Only)

After loading or pasting a manuscript, and before any processing begins, the user sees
a full-panel prompt for the world setting. This is the first thing that happens. It
should feel like sitting down to brief your illustrator — not filling in a form.

```
┌─────────────────────────────────────────────────────────────┐
│                                                             │
│   Before we begin, tell us about your world.               │
│                                                             │
│   What period is it set in? What does it feel like?        │
│   Write what you'd say to an illustrator picking up        │
│   your manuscript for the first time.                      │
│                                                             │
│   ┌─────────────────────────────────────────────────────┐  │
│   │                                                     │  │
│   │   This is a swashbuckling adventure set in         │  │
│   │   post-Napoleonic France, 1815...                  │  │
│   │                                                     │  │
│   │                                                     │  │
│   │                                                     │  │
│   └─────────────────────────────────────────────────────┘  │
│                                                             │
│   [ Let Napkin Art figure it out from the text ]           │
│   [ This is my world  → ]                                  │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

Two buttons with different character. "Let Napkin Art figure it out" is deferential — the
LLM infers from the manuscript opening. "This is my world" is confident — the author's
note becomes the setting card. Neither feels like a form field.

After the LLM processes the input (either path), the setting card is shown for
confirmation as editable prose:

```
┌─────────────────────────────────────────────────────────────┐
│   World Setting  ✎                                          │
│   ─────────────────────────────────────────────────────     │
│   Post-Napoleonic France, 1815. The story moves between     │
│   the sun-baked port of Marseille and the grim island       │
│   fortress of Château d'If. Faded Mediterranean grandeur    │
│   — ochre walls, dusty blue shutters, salt air, the         │
│   exhausted aftermath of empire. Warm but worn: candlelight │
│   indoors, harsh sun outside, weathered stone everywhere.   │
│                                                             │
│   [ Looks right, let's go → ]   [ Edit ]                   │
└─────────────────────────────────────────────────────────────┘
```

Editing opens the prose card in an inline text area. Saving triggers a re-synthesis
pass that updates the JSON fields from the edited prose. The user never touches JSON.

The setting card is also accessible later via the bible editor right panel, under a
"World Setting" tab alongside Characters and Locations.

---

### Chapter Detection (Illustrate Mode Only)

Chapter detection runs immediately after manuscript is loaded, before the cover page.
It is not shown for screenplays — scene headings provide structure directly.

**Flow**

```
Manuscript loaded
    ↓
Word count check
  < 5,000 words  → skip detection, treat as single chapter, go to cover page
  ≥ 5,000 words  → run LLM chapter detection pass
    ↓
Chapters found?
  Yes → show confirmation screen
  No  → show no-chapters screen
    ↓
Cover page (world setting)
```

**LLM detection pass**

A small, fast pass — a 3B model handles this reliably. Scans for explicit markers
(Chapter 1, Part II, III, a date heading, a location header, rows of asterisks,
triple blank lines) and structural signals (major scene transitions, POV shifts,
time jumps). The full manuscript is passed as input.

```
Read this manuscript and identify chapter or section boundaries.
A boundary is any point where the author clearly signals a new chapter,
part, scene, or major section — through explicit markers (Chapter 1,
Part II, III, a date heading, a location header) or through a
typographic break (three blank lines, a row of asterisks).

Return ONLY a JSON array:
[
  { "chapter": 1, "start_paragraph": 0,  "title": "Chapter 1" },
  { "chapter": 2, "start_paragraph": 47, "title": "The Morning After" }
]

Preserve the author's exact title text. If no clear boundaries exist,
return an empty array [].
```

Titles are whatever the author wrote — "PART TWO: THE RECKONING", "October 14th",
"III" — preserved verbatim. Napkin Art does not normalize or invent chapter titles.

**Confirmation screen (chapters found)**

```
┌──────────────────────────────────────────────────────┐
│                                                      │
│   Found 12 chapters                                  │
│                                                      │
│   Chapter 1      "It was a bright cold day..."      │
│   Chapter 2      "The clocks were striking..."      │
│   Chapter 3      "Outside, even through..."         │
│   Chapter 4      "It was almost normal..."          │
│   ...and 8 more                                     │
│                                                      │
│   [ Continue ]   [ Process as one section ]         │
│                                                      │
└──────────────────────────────────────────────────────┘
```

Each chapter shows its title and the first ~60 characters of its opening line
as a sanity-check preview. Read-only — no editing. Two choices only.

**No-chapters screen (long text, no markers found)**

```
┌──────────────────────────────────────────────────────┐
│                                                      │
│   No chapter breaks found (~42,000 words)            │
│                                                      │
│   [ Split automatically ]                            │
│      We'll find natural stopping points              │
│                                                      │
│   [ Process as one section ]                         │
│      Slower for long texts                           │
│                                                      │
└──────────────────────────────────────────────────────┘
```

**Auto-split pass**

When the user chooses "Split automatically," a second LLM pass finds narrative
boundaries in unstructured text:

```
This manuscript has no chapter markers. Divide it into 8-15 sections
of roughly equal narrative weight. Look for natural scene transitions,
time jumps, location changes, POV shifts, or thematic breaks. Prefer
paragraph boundaries. Do not split mid-paragraph.

Use generic titles: "Part 1", "Part 2" etc. Do not invent dramatic names
for sections the author did not title.

Return the same JSON array format.
```

Generic titles only — the author didn't write them, so Napkin Art doesn't invent them.

**"Process as one section" path**

Always available in both screens. Treats the entire manuscript as a single chapter.
Correct choice for short stories. Slower and uses more context for long texts —
noted in the button label but not blocked.

**chapter_map in project.json**

```json
{
  "chapter_map": [
    { "chapter": 1, "start_paragraph": 0,  "title": "Chapter 1" },
    { "chapter": 2, "start_paragraph": 47, "title": "The Morning After" }
  ],
  "chapter_detection": "llm_markers"
}
```

`chapter_detection` values: `"llm_markers"` (explicit markers found), `"llm_auto"`
(auto-split), `"single"` (processed as one section). Stored for audit and to skip
re-detection on subsequent opens.

---



When creating a new project, the user sees a simple two-option picker before anything else.
This is the only moment mode is chosen. Mode cannot be changed after project creation.

```
┌─────────────────────────────────────────────────────┐
│                    Napkin Art                       │
│              napkin scratch rendering               │
│                                                     │
│   ┌─────────────────────┐  ┌─────────────────────┐ │
│   │                     │  │                      │ │
│   │     Illustrate      │  │     Storyboard       │ │
│   │                     │  │                      │ │
│   │  Turn prose fiction │  │  Turn an annotated   │ │
│   │  into an illustrated│  │  screenplay into a   │ │
│   │  manuscript         │  │  scratch storyboard  │ │
│   │                     │  │                      │ │
│   └─────────────────────┘  └─────────────────────┘ │
│                                                     │
│   Project name: [                              ]    │
│                [ Create Project ]                   │
└─────────────────────────────────────────────────────┘
```

---

### Main UI Shell

The main UI has two views that the user moves between naturally:

**Overview** — chapter/vignette grid, status at a glance, jump anywhere.
**Iteration** — focused single-vignette workspace for reviewing and refining.

Double-clicking a vignette in overview enters iteration mode. A back arrow or
keyboard shortcut (Escape) returns to overview. Both views share the same
icon bar on the far left.

---

### Icon Bar (Far Left, Always Visible)

A narrow strip — ~40px wide — present in both views. Three icons only:

```
┌──┐
│≡ │  Chapters / Overview
│  │
│✦ │  Assistant
│  │
│⚙ │  Settings
│  │
│  │
│  │
└──┘
```

Clicking an icon opens a panel that slides in from the left, overlaying the
content area without resizing it. Clicking the same icon again or clicking
elsewhere closes it. Only one panel open at a time.

**≡ Chapters panel**

The chapter/vignette navigation tree. In overview mode this is redundant with
the grid — the panel is more useful in iteration mode for jumping to a different
vignette without returning to overview.

```
≡  Chapters
──────────────────────────────
Chapter 1                  ▼
  ◌ Vignette 1   "It was a bright..."
  ● Vignette 2   "Outside the wind..."
  ▶ Vignette 3   "Elena stood..."      ← current
  ○ Vignette 4   "The clock struck..."
Chapter 2                  ▼
  ○ Vignette 5   ...
```

**✦ Assistant panel**

The context-aware assistant. Same as described in the Assistant section.
Accessible from anywhere in the app.

**⚙ Settings panel**

Project settings: style, backend, LoRA library, export. Not frequently needed
during iteration — lives here out of the way.

---

### Overview Mode

Shows all vignettes as a grid of preview images with status indicators. Fast
way to see the whole project state, identify problems, and navigate.

```
┌──┬────────────────────────────────────────────────────┐
│≡ │  The Vasquez House  ·  Chapter 1  ·  12 vignettes  │
│✦ │                                                    │
│⚙ │  ┌─────┐  ┌─────┐  ┌─────┐  ┌─────┐             │
│  │  │  ◌  │  │  ●  │  │  ▶  │  │  ○  │             │
│  │  │[img]│  │[img]│  │[img]│  │ ... │             │
│  │  │  1  │  │  2  │  │  3  │  │  4  │             │
│  │  └─────┘  └─────┘  └─────┘  └─────┘             │
│  │                                                    │
│  │  ┌─────┐  ┌─────┐  ┌─────┐  ┌─────┐             │
│  │  │  ○  │  │  ○  │  │  ○  │  │  ○  │             │
│  │  │ ... │  │ ... │  │ ... │  │ ... │             │
│  │  │  5  │  │  6  │  │  7  │  │  8  │             │
│  │  └─────┘  └─────┘  └─────┘  └─────┘             │
│  │                                                    │
│  │  [ Generate all previews ]  [ Render all ]        │
│  │  [ Export ]                                       │
└──┴────────────────────────────────────────────────────┘
```

Double-click any vignette → enter iteration mode on that vignette.
Status icons same as before: ○ pending, ◌ preview, ● rendered, ⚠ failed.

---

### Iteration Mode

The focused workspace. This is where the writer spends most time — reviewing
a vignette, understanding why it looks the way it does, and refining it.

```
┌──┬─────────────────────────┬──────────────────────────┐
│  │                         │                          │
│≡ │   Nearby text           │   Generated image        │
│✦ │                         │   (preview or render)    │
│⚙ │   ...previous vignette  │                          │
│  │   text faded out...     │                          │
│  │                         │                          │
│  │   ▶ CURRENT VIGNETTE    │──────────────────────────│
│  │   Elena stood in the    │                          │
│  │   doorway of the old    │   Scene description      │
│  │   shop, her hand on     │   (editable prose blurb) │
│  │   the frame. The dust   │                          │
│  │   lay thick...          │   [ Re-roll ]  [ Regen ] │
│  │                         │                          │
│  │   ...next vignette      │   ◀  3 / 12  ▶           │
│  │   text faded out...     │                          │
└──┴─────────────────────────┴──────────────────────────┘
        ← Back to overview
```

**Left — Nearby text**

The current vignette's source text, with the preceding and following vignette
texts shown above and below at reduced opacity (~40%). This gives narrative
context: does this image make sense given what just happened and what comes
next? No scrolling needed — the current vignette is centered and readable,
adjacent vignettes are visible but clearly secondary.

Navigation strip at the very bottom of the text panel:
`◀  Chapter 1 · Vignette 3 of 12  ▶`
Arrow keys navigate. No chapter tree needed in this view.

**Right top — Generated image**

The preview or full render, filling the top-right area. Status pill in corner:
`[preview]` with [ Render ] button, or resolution quietly shown for renders.
During generation: shimmer placeholder with progress text.

**Right bottom — Scene description blurb**

A free-text area showing a human-readable prose description of what's in the
image. Not the image gen prompt — a natural language summary generated from
the four layers:

```
Elena stands in the dim hallway doorway of her childhood home,
travel-worn linen jacket, hand resting on the frame. Late
afternoon light filters through dust motes. The grandfather
clock is visible at the far end of the hall.
```

This is what the writer edits. It reads like a sentence a human wrote, because
it is — the LLM generated it from the four layers and it will be translated
back through the LLM on regen.

**Editing the blurb**

The writer edits freely in natural language:

*"She should look more tense — like she's steeling herself. And the light should
feel later, more like dusk than afternoon."*

Hitting [ Regen ]:
1. "Updating scene..." — fast LLM call (~1-2s) translates the edit into updated
   four layers. Updated blurb shown for confirmation.
2. If the translation looks right, image gen proceeds automatically.
3. If not, the writer can edit again before gen starts.

[ Re-roll ] generates a new seed with the current blurb unchanged — useful
for trying a different composition without changing the description.

**The translation pass**

The LLM receives the original four layers, the writer's edited blurb, and
instructions to update only the layers the edit touches:

```
The writer has edited the scene description for this vignette.
Original layers: [four layer JSON]
Writer's edit: "[edited blurb text]"

Identify which layers the writer's changes affect and update them.
Do not change layers the writer did not mention. Return the full
updated four-layer JSON and a revised prose blurb reflecting
all current layers.
```

This preserves the setting and location layers unless the writer explicitly
mentions them — a "make her look tense" edit only touches character_layer.

**Storyboard mode differences**

In storyboard mode the left panel shows action lines rather than prose text.
The blurb is shorter and more compositional — "Elena enters the butcher shop,
wary, scanning the room. Butcher behind counter, wide shot." The [ Animate ]
button is absent. Otherwise identical interaction pattern.

---

### Right Panel — Bible Editor

The bible editor lives in the ⚙ Settings panel, accessed from the icon bar.
Bible editing is a setup activity, not an iteration activity.

Within the Settings panel, a "Bible" section expands to show:
- World Setting card (prose, editable)
- Characters (dropdown, full character card per character including portrait studio)
- Locations (dropdown, description editor per location)

**Character card in Settings panel:**

```
Elena Vasquez
──────────────────────────────────────────────────────
Elena is the heart of the story — she appears in
almost every scene. Late 40s, silver-streaked dark
hair, olive skin, practical linen...

Consistent face
────────────────────────────────────────────────────
Generated portrait
┌──────────────────────┐
│                      │
│   Elena's portrait   │  [ Regenerate ]  [ Change ]
│   (approved ✓)       │
│                      │
└──────────────────────┘

Bundled fallback
┌────┐ ┌────┐ ┌────┐ ┌────┐ ┌────┐ ┌────┐
│ M1 │ │ M2 │ │ M3 │ │ F1 │ │ F2 │ │ F3 │
└────┘ └────┘ └────┘ └────┘ └────┘ └────┘

Your LoRAs
┌────┐
│ +  │   [ + Add character LoRA ]
└────┘

[ None — let the model decide ]

──────────────────────────────────────────────────────
This is a rough visual reference for beta readers.
```

The generated portrait — when present — is the primary face reference, sitting
above the bundled gallery. "Change" opens the portrait studio to iterate a new
one. "Regenerate" rerolls with the same description without entering the studio.
Bundled faces and user LoRAs serve as fallbacks or alternatives.

---

### Portrait Studio

The portrait studio is where the writer generates and approves a face for each
character. A focused modal that appears from the character card ("Change" button)
or as a prompted step after the text pipeline completes.

**The studio modal:**

```
┌──────────────────────────────────────────────────────────┐
│  Portrait for Elena Vasquez                              │
│                                                          │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐  │
│  │          │ │          │ │          │ │          │  │
│  │portrait 1│ │portrait 2│ │portrait 3│ │portrait 4│  │
│  │          │ │          │ │          │ │          │  │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘  │
│                                                          │
│  What to change:                                         │
│  [ She should look more tired, older around the eyes ]  │
│                                                          │
│  [ Generate 4 more ]                                     │
│                                                          │
│  [ Use this one → ]   (click a portrait first)          │
│                                                          │
│  [ Skip — use bundled face instead ]                     │
└──────────────────────────────────────────────────────────┘
```

Four portraits generated in parallel — same prompt, four different seeds. The
writer scans them, picks one, or describes what to change and generates four
more. The loop continues until the face feels right.

**Portrait prompt synthesis**

A focused LLM pass reads the character blurb and produces a portrait-specific
image prompt. Physical appearance only — no action, no setting, no props:

```
From this character description, write an image generation prompt
for a portrait of this character. Face and immediate presence only.
Plain neutral background. Front-facing or 3/4 view. No action,
no setting, no props. Extract only physical appearance details.

Character: [blurb]

Output a concise Flux-compatible prompt.
```

When the writer describes a change ("more tired, older around the eyes"),
the LLM refines the portrait prompt. The refined prompt generates the next
four portraits. Same translation pattern used for blurb editing.

**Portrait generation parameters**

768×768, 25 steps. No style LoRA active — clean base model face. If the
writer has a bundled face or character LoRA selected, that LoRA IS used
during portrait generation — the result is a face consistent with the LoRA
but shaped by the writer's blurb description.

**Approving a portrait**

Click a portrait to highlight it, then "Use this one" saves it as
`characters/{character_id}_portrait.png` and closes the studio. The approved
portrait appears in the character card above the bundled gallery. No version
history for portraits — they're cheap to regenerate and only the approved
one matters.

**How the approved portrait is used**

Passed as a reference image to Flux Kontext (or Redux as fallback) during
vignette generation for every vignette where this character appears. The
reference image conditioning anchors the face across all subsequent illustrations.

Combined with any active LoRA:
```
Portrait reference  → anchors this specific face from writer's session
LoRA (if active)    → provides training-based consistency on top
Blurb description   → adds current scene specifics (expression, clothing)
```

Without a LoRA, the portrait alone provides meaningful consistency — better
than the base model drifting freely, sufficient for most characters in most
novels.

**The prompted portrait session**

After the text pipeline completes and the bible is populated, Napkin Art offers
a portrait session before image generation begins:

```
┌──────────────────────────────────────────────────────────┐
│                                                          │
│   We found 3 characters in your manuscript.              │
│   Generating a portrait for each helps keep faces       │
│   consistent throughout your illustrations.              │
│                                                          │
│   Elena Vasquez      [ Generate portrait ]               │
│   Detective Harrow   [ Generate portrait ]               │
│   Henderson          [ Skip — minor character ]          │
│                                                          │
│   [ Do this later ]    [ Continue to illustration → ]   │
│                                                          │
└──────────────────────────────────────────────────────────┘
```

Napkin Art pre-classifies characters as main or minor based on blurb narrative
importance — minor characters are pre-set to Skip but the writer can change
any. "Do this later" skips the whole session; portrait studio remains
accessible from each character card.

**Project folder addition**

```
The Vasquez House/
  characters/
    elena_vasquez_portrait.png      ← approved portrait, reference image
    harrow_portrait.png
  loras/
    previews/
      elena_character_portrait.png  ← LoRA thumbnail (if LoRA added)
```

Portraits travel with the project (~200KB each). A collaborator opening the
project gets the same reference images the original writer used.

---

### Six Bundled Faces

```
M1   Young male         ~18-25    Generic, ethnically ambiguous
M2   Middle-aged male   ~40-55    Generic, ethnically ambiguous
M3   Elderly male       ~65+      Generic, ethnically ambiguous
F1   Young female       ~18-25    Generic, ethnically ambiguous
F2   Middle-aged female ~40-55    Generic, ethnically ambiguous
F3   Elderly female     ~65+      Generic, ethnically ambiguous
```

Each bundled face is a trained LoRA — a consistent fictional person, not a
real likeness. Trained on AI-generated reference images using Flux with
constrained prompts, so the aesthetic matches Napkin Art's output. Ethnically
ambiguous to serve a wide range of literary characters.

Bundled faces serve characters where the writer doesn't want portrait
iteration time — supporting cast, rarely-appearing characters, or any
situation where a consistent generic face is better than a drifting one.
They are a fallback, not the primary path.

**Bible Diff Review (modal):**

```
┌─────────────────────────────────────────┐
│  Bible changes detected in Chapter 3    │
│                                         │
│  Elena Vasquez — appearance             │
│  Was: ...wearing wedding ring...        │
│  Now: ...no longer wearing ring...      │
│  Note: "Removed ring after confrontation│
│         with daughter, chapter 3 p.4"  │
│                                         │
│  [ Accept All ]  [ Review Each ]  [Skip]│
└─────────────────────────────────────────┘
```

Accepting applies the diff to `bible.json`. Skip leaves the bible unchanged.
Review Each steps through changes individually.

---

### Vignette Blurb — Data Flow

The blurb the writer sees and edits is a first-class field in the vignette
schema, not derived on demand:

```json
{
  "blurb": "Elena stands in the dim hallway doorway, hand on the frame, steeling herself. Dusk light through dust motes. Grandfather clock at the far end.",
  "layers": {
    "setting": "...",
    "location": "...",
    "character": "...",
    "action": "..."
  },
  "image_prompt": "...",
  "seed": 2847391
}
```

On initial generation, Pass 4b generates the layers and the blurb is
synthesized from them. On edit, the translation pass updates both the
layers and the blurb atomically. The image_prompt is always re-synthesized
from layers in Pass 5 — never edited directly by the user.

**Blurb synthesis prompt** (called after Pass 4b, or after a translation pass):

```
Given these four visual layers for an illustrated scene, write a single
flowing paragraph describing what the image shows. Write it the way an
author would describe a scene to an illustrator — natural prose, present
tense, specific but not exhaustive. 2-4 sentences.

Setting: [setting_layer]
Location: [location_layer]
Character: [character_layer]
Action: [action_layer]
```

The blurb is what the writer reads and trusts. The layers and image_prompt
are what the pipeline uses. The writer never needs to know the difference.

---

## Global Settings & Style Config

Model paths and API keys are global, stored in `~/.napkin-art/models.json`. They are
set once at first-run setup and apply to all projects. API keys live here only —
never in project files, never included in exports or shared archives.

```json
// ~/.napkin-art/models.json
{
  "llm": {
    "model_path": "~/.napkin-art/models/llm/qwen3-32b-q4_k_m.gguf",
    "n_ctx": 32768,
    "n_gpu_layers": -1
  },
  "image_backend": {
    "type": "flux_local",
    "model_path": "~/.napkin-art/models/flux1-dev"
  }
}
```

For API backends:
```json
{
  "image_backend": {
    "type": "api",
    "endpoint_url": "https://api.us1.bfl.ai/v1/flux-pro-1.1",
    "api_key": "sk-..."
  }
}
```

Per-project settings live in the project folder's `project.json`:

```json
{
  "project_name": "The Vasquez House",
  "napkin_art_version": "1.0.0",
  "mode": "illustrate",
  "mode_options": {
    "illustrate": {
      "chapter_detection": "auto"
    },
    "storyboard": {
      "input_format": "fountain"
    }
  },
  "image_gen": {
    "steps": 25,
    "cfg_scale": 3.5,
    "suppress_explicit": true
  },
  "style": {
    "suffix": "painterly watercolor illustration, muted palette, soft linework, storybook aesthetic",
    "negative_base": "photorealistic, 3d render, anime, cartoon, text, watermark, signature"
  },
  "loras_enabled": ["watercolor_style", "dancing_figures", "elena_character"]
}
```

`napkin_art_version` is written at project creation and checked on open for schema
compatibility. `loras_enabled` references IDs defined in the project's own
`loras/registry.json` — weights are resolved from `~/.napkin-art/lora_library/`
by SHA256 hash. The project never references filesystem paths to LoRA files
directly, only IDs and hashes, so the project is portable across machines
regardless of where weights happen to be stored locally.

The complete negative prompt for a vignette is assembled as:
```
[vignette_specific_negatives], [style.negative_base], [lora_negative_additions], [explicit_tokens if enabled]
```

---

## LoRA Library

### Philosophy

LoRAs are precision tools, not just style filters. The base Flux model has statistical
weaknesses — specific anatomy (hands, horses, wings, dancing figures), period-accurate
detail, recurring character faces, culturally specific clothing and objects. A LoRA
trained on the right material fixes these reliably in a way that prompt engineering
alone cannot.

**Weight files** live on the machine in `~/.napkin-art/lora_library/`. They are shared
across all projects and never duplicated per project unless the user explicitly
exports a self-contained archive.

**Metadata** lives in the project folder at `loras/registry.json`. It travels with
the project — descriptions, trigger words, source URLs, SHA256 hashes. Tiny, text-only,
email-safe. A collaborator opening the project sees exactly which LoRAs it needs
and where to get them.

This split means a writer who always sets stories in Edwardian England adds the
period-detail LoRA weight once to their machine library. Every project they create
references it by ID — no re-download, no re-copy, no per-project weight storage.

### Registry Schema

The project's `loras/registry.json` (metadata only, travels with project):

```json
{
  "watercolor_style": {
    "id": "watercolor_style",
    "display_name": "Watercolor Illustration Style",
    "sha256": "def456...",
    "scope": "style",
    "trigger_word": "watercolor illustration",
    "description": "Loose watercolor aesthetic, visible brushstrokes, soft edges.",
    "best_for": ["landscapes", "emotional scenes", "establishing shots"],
    "recommended_weight": 0.8,
    "negative_additions": ["sharp edges", "crisp lines"],
    "conflicts_with": ["woodcut_style", "noir_style"],
    "civitai_url": "https://civitai.com/models/716860",
    "huggingface_repo": null,
    "trained_locally": false
  },
  "elena_character": {
    "id": "elena_character",
    "display_name": "Elena Vasquez (Character)",
    "sha256": "abc123...",
    "scope": "character",
    "trigger_word": "elena_vzq",
    "character_bible_id": "elena_vasquez",
    "description": "Character LoRA for Elena. Central protagonist — always full weight priority.",
    "best_for": ["any scene with Elena present"],
    "recommended_weight": 0.9,
    "negative_additions": [],
    "conflicts_with": [],
    "civitai_url": null,
    "huggingface_repo": null,
    "trained_locally": true
  }
}
```

`sha256` is the weight file hash — used to match the registry entry to the local
weight file in `~/.napkin-art/lora_library/`, and stored in `vignettes.json` per
generated image so the consistency check can detect LoRA updates.

`civitai_url` / `huggingface_repo` provide one-click resolution when a collaborator
opens the project and the weight is missing from their machine. For locally trained
LoRAs (`trained_locally: true`) no source URL exists — the consistency check notes
this and the collaborator must obtain the file directly from the author.

**Scope values and their selection logic:**

- `style` — affects overall aesthetic. At most one style LoRA active per vignette.
- `subject` — improves specific subject matter. Multiple subject LoRAs compose cleanly
  when covering different domains — stack freely.
- `character` — tied to a specific character via `character_bible_id`. Weight scaled
  by narrative importance inferred from the character's blurb. Suppressed during
  flashbacks where the character's age differs significantly.

### LoRA Onboarding Flow

When the user adds a new LoRA to the project library:

1. File picker selects the `.safetensors` file. Napkin Art copies it to
   `~/.napkin-art/lora_library/` and computes its SHA256.
2. A text area appears: "Paste the model description (from Civitai, HuggingFace,
   or your own notes)"
3. An LLM call extracts the registry entry from the pasted description.
4. The extracted card appears pre-filled for user review and confirmation.
5. On save, the entry is written to the project's `loras/registry.json`.

If the user has no description (self-trained LoRA), a free-text field accepts
informal description: "Makes everything look like a woodcut print, trigger word
is woodcut_style." The same extraction prompt handles informal prose reliably.

### LLM Prompt Synthesis with LoRA Library

Pass 5 receives the enabled and eligible LoRA subset from the project registry
as part of its context. The system prompt extension:

```
You have the following LoRAs available for this project. For each vignette, select
which to activate based on scene content. Append <lora:filename:weight> tokens at
the end of the prompt for each selected LoRA, and include trigger words inline.

Available LoRAs:
[injected from enabled registry entries: display_name, scope, trigger_word,
 description, best_for, recommended_weight]

Selection rules:
- character LoRAs: always activate when their character appears in the scene.
  Suppress if temporal_note indicates a flashback with significant age difference.
  Weight allocation: infer narrative importance from the character's bible blurb.
  Central characters get full weight; minor characters yield when sharing a scene.
- subject LoRAs: activate when scene content matches best_for tags.
  Adjust weight down (minimum 0.5) for peripheral subject matter.
- style LoRAs: at most one. Reduce by 0.1 for tense or action scenes.
- Stack subject LoRAs freely when covering different domains.
- Character LoRA total weight budget: 1.8 maximum across all active character LoRAs.

Output the loras_active array in the vignette JSON alongside the prompt.
```

The vignette schema stores active LoRAs with weights and hashes:
```json
{
  "loras_active": [
    { "id": "watercolor_style", "weight": 0.7, "sha256": "def456..." },
    { "id": "elena_character",  "weight": 0.9, "sha256": "abc123..." }
  ]
}
```

The SHA256 stored per vignette is what the consistency check uses on open to
detect whether a LoRA has been updated since the image was generated.

### Library UI

Accessible from the left panel as a collapsible "LoRAs" section within project
settings. Scoped to the open project — shows only LoRAs in this project's registry.

```
LoRAs for this project          [ + Add ]  [ Import from project ]
──────────────────────────────────────────────────────────────────
style
[✓] Watercolor Illustration Style    ✓ in library    [✎] [✕]
    "Loose watercolor aesthetic..."

subject
[✓] Dance & Movement Figures         ✓ in library    [✎] [✕]
[ ] Victorian Period Detail          ✗ not in library  [ Download ]

character
[✓] Elena Vasquez                    ✓ in library    [✎] [✕]
[ ] Detective Harrow                 ✗ not in library  [ Locate ]
```

Check to enable for this project, uncheck to disable. Missing weight files shown
inline with resolution action. The user never needs to manage a separate global
library view — the project panel is the whole story.

---

## Screenplay Mode

Activated by mode selector in setup. Expects input in one of:
- `.fountain` (Fountain format)
- `.fdx` (Final Draft XML)
- `.txt` with scene headings in standard format (INT./EXT. LOCATION - TIME)

### Parser

A lightweight parser (no LLM required) extracts structure:

```python
@dataclass
class ScreenplayScene:
    heading: str          # "INT. HENDERSON'S BUTCHER SHOP - DAY"
    location: str         # "HENDERSON'S BUTCHER SHOP"
    time_of_day: str      # "DAY"
    interior: bool        # True
    action_lines: list[str]
    dialogue: list[tuple[str, str]]   # [(character, line), ...]
    shot_notes: list[str]  # content of [...] annotations
```

Shot annotations are parsed from bracketed text within action lines:

```
[WIDE - establishing, cold morning light]
[CLOSE - Elena's face, suspicious]
[OTS - over Elena's shoulder toward the Butcher]
```

These are injected verbatim into the image prompt as composition directives. The LLM
does not infer shot type in screenplay mode — it honors what the writer specified.

### Screenplay Text Passes

Pass 1 and 2 (character and location extraction) run identically to prose mode.

Pass 3 (segmentation) is replaced by the parser — scene headings define vignette
boundaries automatically. Each action block within a scene that contains a shot note
becomes its own vignette. Action blocks without shot notes are collapsed to one vignette
per scene.

Pass 4 (scene synthesis) uses action lines directly rather than inferring visual content
from prose. The system prompt is adjusted:

```
You are translating screenplay action lines into image generation scene descriptions.
The writer has already specified visual intent. Your job is to integrate:
1. The action line content (what is happening)
2. The character appearances from the bible (how they look)
3. The location physical description from the bible (where it is set)
4. The shot note if present (camera framing)
5. The time of day from the scene heading (lighting baseline)

Do not add composition choices not implied by the action lines or shot notes.
Output the same JSON schema as prose mode.
```

Pass 5 (prompt synthesis) runs identically. Shot notes become the leading composition
tokens in the prompt (e.g. "wide establishing shot," "close-up face, suspicious
expression,").

### Storyboard Export

Screenplay mode adds a Storyboard PDF export option. Layout:
- Landscape A4/Letter
- 4 panels per page in a 2×2 grid
- Each panel: image top, scene number + location bottom-left, shot note bottom-right
- Action line below each panel in a caption area
- Dialogue (if any) below the caption

---

## Export

### Illustrated Manuscript — PDF

Uses reportlab. Layout:
- Portrait A4/Letter, 25mm margins
- Title page: project name, centered, large serif font
- Chapter breaks: new page, chapter title in heading font, 40% down the page
- Each vignette: image spanning full content width at top, source text below
  in 11pt serif body font, 1.5 line height
- Running header: project name left, chapter title right, light grey
- Page numbers centered in footer
- Static image only — no animation in PDF

### Illustrated Manuscript — HTML

Single self-contained HTML file with base64-embedded images and animations.
Layout:
- Two-column desktop: image left (~45% width), text right, vertically centered
- Single column narrow/mobile: image above text
- Clean sans-serif body font (system-ui stack), 18px, generous line height
- Chapter headings in larger weight, generous top margin
- Dark mode supported via CSS `prefers-color-scheme` media query
- Animated vignettes: `<video autoplay loop muted playsinline>` tag replaces
  static image. Falls back to static PNG if video fails to load.
- HTML is the richest export format — full quality images, animation, responsive
  layout. The document the writer shares with beta readers.

### Animation Format

Atmospheric animations are stored as APNG (Animated PNG) — full color, lossless
quality, loops natively in all modern browsers and Apple Books. No color limits,
no quality ceiling. Supports any visual style from painterly to photorealistic.

The source from LTX-Video is MP4. Conversion to APNG via ffmpeg:

```bash
ffmpeg -i source.mp4 \
  -vf "fps=24,scale=iw:ih:flags=lanczos" \
  -plays 0 \  # loop forever
  output.apng
```

File sizes: a 4-second atmospheric loop at 1024×768 is typically 2-8MB as APNG.
Acceptable for HTML export embedded as base64. For EPUB, linked rather than
embedded to keep file size manageable.

```
chapters/ch01/images/
  v003.png          static image (always present)
  v003_preview.png  256×256 preview
  v003.apng         animation (optional, only if animated)
  v003_anim.mp4     LTX-Video source (kept for quality, not exported)
```

The writer never sees format names. The UI says "Animate this scene." The output
format is an implementation detail that varies by export target:

| Export target | Format |
|---|---|
| HTML | `<video autoplay loop muted>` from MP4 source |
| EPUB | Linked APNG |
| PDF | Static PNG (first frame of animation) |
| Project archive | Both APNG and source MP4 |

### Animation Suggestions

Pass 4b flags vignettes suitable for atmospheric animation:

```json
{
  "animation_suggestion": {
    "worth_animating": true,
    "motion_type": "atmospheric",
    "description": "light rain on window, water running down glass",
    "reason": "Static exterior night scene — subtle weather adds mood without competing with narrative"
  }
}
```

Worth animating when: a static environmental element benefits from subtle motion
(rain, fire, water, leaves, fog, candlelight, snow), and the scene is atmospheric
rather than action-driven.

Not worth animating: dialogue scenes, action sequences, close character moments
where motion would compete with emotional content.

In the overview grid, animation-suggested vignettes show a small ≈ indicator.
In iteration mode, the animation section below the image:

```
Animate this scene
[✓] Light rain on window, water running down glass

[ Generate animation ]    [ Clear ]
```

Checkbox pre-populated from Pass 4b suggestion. Description pre-populated and
editable. Writer can override either — check an unchecked scene, uncheck a
checked one, refine the motion description.

A batch animation pass runs separately after all previews complete:
```
[ Animate suggested scenes ]   (4 scenes suggested)
```

The writer reviews which scenes are suggested in the overview before committing.

### Project Archive

```
[ Project + previews ]     ~2MB     default — email-friendly
[ Project only ]           ~200KB   text and metadata only
[ Project + LoRAs ]        ~800MB   adds LoRA weight files
[ Project + everything ]   varies   adds inspo images, source MP4s
```

Size estimate shown before export. Zip output. Inspo images and source MP4
files excluded from all modes except "everything."



---

## LLM Prompt Engineering Notes

### JSON Reliability

All structured output passes use llama-cpp-python's grammar-constrained decoding. A JSON
schema is compiled to a grammar via `LlamaGrammar.from_json_schema(schema_str)` and passed
as the `grammar` parameter to the completion call. This guarantees schema-valid output
regardless of model drift.

### Context Assembly Order

For all passes, context is assembled in this order:
1. System prompt
2. Bible entries (characters and/or locations relevant to this pass)
3. Source text (chapter or vignette)
4. Output instruction ("Output ONLY valid JSON:")

Bible entries are filtered to entities relevant to the current pass — the full bible is
never injected wholesale. For vignette passes, only `entities_present` entries are included.

### Avoiding Text in Images

The prompt synthesis system prompt explicitly instructs the model to describe text-bearing
objects by type only ("a shop front," "a handwritten letter") and never by content. This
sidesteps Flux's unreliable text rendering without manual intervention.

### Flashback Handling

When `temporal_note` is non-null on a vignette, the scene synthesis pass receives a
modified bible: character entries use the `appearance_history` to reconstruct the
character's state at the specified time. A brief instruction is prepended:

```
NOTE: This scene is a flashback to [temporal_note]. Use character appearances appropriate
to that time period, not their current state.
```

---

## Assistant & Error Handling

### Philosophy

The LLM is already running during text processing and available on demand at any other
time. Rather than generic error messages written at development time, Napkin Art uses the
LLM to explain what went wrong in context — in the same project, with the same bible,
with knowledge of which LoRAs are active and what was being attempted.

The assistant operates on the illustration layer only. It reasons about prompts, bible
entries, LoRA choices, style settings, and generation failures. It does not suggest
changes to the manuscript text, does not write story content, and does not act
unilaterally — it explains and offers, the user decides.

---

### Two Tiers of Help

**Static hints — ? icons**

Pre-written tooltip expansions on UI elements that users commonly misunderstand.
Fast, free, no LLM call required. Examples:

- Narrative weight: "Transitional scenes get a sparser image. Significant scenes get
  full visual treatment. Napkin Art infers this from the text."
- Aspect ratio: "Portrait for close character moments. Landscape for environments.
  Square for balanced two-character scenes."
- LoRA weight slider: "Higher weight means the style has more influence. If a character
  LoRA is making faces look wrong, try reducing it."

These are answers to "what does this mean?" — not errors, not problems.

**Dynamic error explanations — LLM generated**

When something goes wrong during generation, the LLM generates an explanation
immediately — not on demand, automatically, while the context is fresh. The
explanation appears in place of the generic error state.

The raw error is logged to `~/.napkin-art/logs/` for debugging but never shown to
the user unless they expand a collapsed "Technical details" section.

---

### Error Context Assembly

Each error type assembles a focused context for the explanation prompt:

```python
@dataclass
class ErrorContext:
    error_type: str          # "oom", "lora_conflict", "llm_timeout", "bad_prompt"
    vignette_id: str | None
    chapter: int | None
    loras_active: list[dict] # [{id, weight}]
    resolution: tuple | None
    steps: int | None
    last_action: str         # "generating preview", "rendering full", "running pass 4b"
    technical_detail: str    # raw exception, logged only
    bible_snapshot: dict     # relevant character/location entries
```

The explanation prompt is templated per error type, injecting only the relevant
fields. The LLM is asked for 1-2 plain-language sentences and one specific suggestion.

**OOM / memory error:**
```
A Napkin Art user ran out of GPU memory while [last_action] for vignette [id].
Active LoRAs: [list with weights]. Resolution: [w]×[h]. Steps: [n].

Explain what likely caused this in 1-2 plain sentences. Suggest one specific
thing to try. Address the user directly. Never say "VRAM", "GPU memory", or
"out of memory." Never suggest they "check their system."
```

**LoRA conflict (quality degraded):**
```
A Napkin Art user generated an image that looks wrong. The character [name]
should have [bible description] but the image shows something different.
Active LoRAs: [list]. [name]'s LoRA weight: [w]. Style LoRA weight: [w].

Explain the most likely cause and suggest one specific adjustment.
```

**LLM timeout / context overflow:**
```
A Napkin Art user's text processing timed out while [last_action].
Chapter length: [n] words. Context window: [n] tokens.

Explain why this might happen with a long chapter and suggest one thing
to try. Never mention tokens or context window size by name.
```

**Bad prompt (generation looks unrelated to scene):**
```
A Napkin Art user's generated image doesn't match the scene. The image prompt
was: "[prompt]". The vignette text was: "[text excerpt]".

Identify the most likely mismatch and suggest a specific prompt edit.
```

---

### Error Display

Replaces the ⚠ failed state in the vignette navigation tree and center panel:

```
┌──────────────────────────────────────────────────────┐
│  ⚠  Vignette 4 — generation failed                  │
│                                                      │
│  Three style references are active at once, which   │
│  can be too much for a complex wide scene. Try       │
│  turning off "Dance & Movement Figures" here —       │
│  it's not needed for this location anyway.           │
│                                                      │
│  [ Turn off for this vignette ]  [ Try anyway ]      │
│  [ Skip this vignette ]                              │
│                                                      │
│  ▸ Technical details                                 │
└──────────────────────────────────────────────────────┘
```

The action buttons are determined by error type, not by the LLM. The LLM
explains; the app offers the contextually correct fix options.

"Turn off for this vignette" disables the suggested LoRA only for this vignette's
`loras_active` — not globally. The project LoRA panel is unchanged.

"Technical details" expands to show the raw exception and full context for
developers or users who want to dig in.

---

### Pre-Generation Sanity Check

Before image generation begins, the LLM runs a brief audit of the text pipeline
output and flags silent failures that would produce bad results:

```
Checking before generating...

⚠  No named characters were found in chapter 1.
   Images may show generic figures with no consistency.
   [ Continue ]  [ Go back to manuscript ]

⚠  All 12 vignettes are marked transitional weight.
   This chapter may be mostly dialogue. Images will
   be sparse. Is this a dialogue-heavy chapter?
   [ Continue ]  [ Review vignettes ]
```

These are not errors — generation can proceed. They are "are you sure?" moments
for situations where the output will likely disappoint.

The audit prompt:
```
Review these vignette segmentation results for a prose fiction chapter.
Flag any of the following if present:
- Zero named characters found
- All vignettes marked transitional (chapter may be pure dialogue)
- Unusually few vignettes for the word count (segmentation may have failed)
- A world setting card that seems wrong for the genre/period implied by the text

For each flag, write one plain sentence explaining what the user might see
and one question to ask them. Output JSON array of flags, empty if none.
```

---

### The Assistant Panel

A persistent subtle icon in the lower-right corner of the main UI — not a
button, not labeled, just a small ✦ mark. Clicking it opens a floating panel.

```
┌─────────────────────────────────────────────┐
│  ✦  Assistant                           [×] │
│                                             │
│  Elena looks different in chapter 3         │
│  than in chapter 1.                         │
│                                             │
│ ─────────────────────────────────────────── │
│  Her bible entry was updated in chapter 2   │
│  — the wedding ring change. But the bigger  │
│  factor is probably that Harrow shares      │
│  several scenes with her in chapter 3,      │
│  which splits the character LoRA budget     │
│  and reduces her weight automatically.      │
│                                             │
│  Want me to check which vignettes she       │
│  looks most consistent in and lock those    │
│  seeds as reference for the rest?           │
│                                             │
│  [______________________________] [ Send ]  │
└─────────────────────────────────────────────┘
```

**What the assistant can do:**

- Explain why an image looks wrong given the current state
- Suggest specific prompt edits and offer to apply them
- Check vignette history for consistency patterns
- Explain any UI element or pipeline concept
- Help draft or refine the world setting card
- Diagnose LoRA conflicts by cross-referencing the scene and registry
- Queue a regeneration with specific parameter changes

**What the assistant will not do:**

- Suggest changes to the manuscript text
- Write new story content
- Act without the user confirming
- Give lists of things to try — one specific suggestion, then wait

**Context assembled per assistant turn:**

```python
assistant_context = {
    "current_vignette": vignette.to_dict() if vignette else None,
    "bible": {
        "world_setting": bible.world_setting.prose_card,
        "characters": {id: c.blurb for id, c in bible.characters.items()},
        "locations":  {id: l.physical for id, l in bible.locations.items()},
    },
    "loras_active": vignette.loras_active if vignette else [],
    "loras_available": [r.display_name for r in project.loras_enabled],
    "recent_errors": last_3_errors,
    "last_action": ui_state.last_action,
}
```

The full manuscript text is not injected — too long, not needed for illustration
questions. Bible entries and vignette text provide sufficient context.

**System prompt:**
```
You are a creative assistant inside Napkin Art, a tool that illustrates prose
fiction using local AI. You help writers understand and improve their
illustrated output.

You have access to the current project bible, the active vignette, and
the LoRA library. You operate only on the illustration layer — prompts,
bible descriptions, style settings, LoRA choices. You do not suggest
changes to the manuscript text and do not write story content.

Be direct and brief. Offer to take actions rather than explaining how
the user should do them manually. Give one specific suggestion and wait
for a response — not a list of options. When something went wrong, say
what likely caused it and what to try.

If you offer to do something, describe it precisely: "I can reduce
elena_character to 0.6 and add 'silver-streaked hair' explicitly to
the character layer for this vignette" not "you might want to adjust
the LoRA settings."
```

---

### Assistant Availability

The assistant is available at all times except during active image generation,
when the GPU is occupied. During generation the ✦ icon is dimmed. When generation
completes — or if a vignette fails — it becomes active again.

LLM calls for assistant responses and error explanations are small (200-400 tokens
in, 100-200 tokens out) and fast. On machines where VRAM is tight, the LLM is
already unloaded before image generation begins — the assistant reloads it briefly
for the call, which takes 2-5 seconds. This is acceptable given the user is idle
during this time.

On Apple Silicon with unified memory, the LLM stays resident alongside the image
pipeline without conflict. Assistant responses are near-instant.

---

## Error Handling & Recovery

- If an LLM pass fails for a vignette, the vignette is marked ⚠, an LLM-generated
  explanation is shown, and processing continues with the next vignette.
- If image generation fails, the vignette placeholder shows the LLM-generated
  error explanation with contextual action buttons. The stored prompt and seed
  allow exact retry when the user is ready.
- If the GPU backend is unavailable, diffusers falls back to CPU with a plain-language
  notice: "Your GPU isn't available right now — generation will be slower than usual."
- Project state is written to disk after each completed vignette. A crash mid-batch
  resumes from the last completed vignette on next open with no data loss.
- All raw errors are logged to `~/.napkin-art/logs/napkin.log` with full context.
  The log rotates at 10MB. Never surfaced to the user unless they expand
  "Technical details" on an error card.

---

## Build & Distribution

### Philosophy

Napkin Art ships as a small native installer — under 50MB. The installer's only job is to
place a launcher binary on the system. The launcher manages everything else: Python
environment bootstrap, dependency installation, model downloads, and finally starting
the single Napkin Art Python process. The user never sees Python, never runs pip, never
touches a terminal.

The Python environment is an implementation detail of the installer. It lives in
`~/.napkin-art/env/` and is managed entirely by the launcher. It is never mentioned in
the UI, never referred to in documentation as an "environment" or "venv." It simply
exists so Napkin Art can run.

The model download is a separate step — a first-run screen inside the running app,
not part of installation. Models live in `~/.napkin-art/models/`. At ~44GB they are the
only large download the user is asked about explicitly. The environment (~1-1.5GB)
downloads silently during the launcher's first-run bootstrap with a simple
"Setting up Napkin Art..." progress indicator.

---

### Installer Packages

**Mac: NapkinArt.dmg (~30MB)**

Standard macOS disk image. Contents:

```
NapkinArt.dmg
  └── Napkin Art.app/
        Contents/
          MacOS/
            napkin-art-launcher    (Rust binary, ~5MB)
          Resources/
            uv                 (bundled uv binary, ~15MB)
            bootstrap.py       (environment setup script)
            requirements/
              mac-arm64.txt    (MPS backend deps)
              mac-x86.txt      (CPU fallback deps)
          Info.plist
```

User drags Napkin Art.app to Applications. Done. No admin rights required.

**Windows: NapkinArtSetup.exe (~40MB)**

Standard Inno Setup installer. Installs to `%LOCALAPPDATA%\Napkin Art\` by default
(no admin rights required). Creates Start Menu entry and optional desktop shortcut.

```
NapkinArtSetup.exe extracts:
  napkin-art-launcher.exe      (Rust binary, ~5MB)
  uv.exe                   (bundled uv binary, ~15MB)
  bootstrap.py             (environment setup script)
  requirements/
    windows-nvidia.txt     (CUDA backend deps)
    windows-amd.txt        (ROCm backend deps, pre-built wheel if available)
    windows-cpu.txt        (CPU fallback deps)
```

---

### The Launcher (Rust)

The launcher is a small native binary (~5MB) written in Rust. It is the only native
code in Napkin Art. Its responsibilities:

1. **Detect GPU** — query available hardware and select the correct backend
2. **Bootstrap env** — if `~/.napkin-art/env/` doesn't exist, run environment setup
3. **Update env** — if `~/.napkin-art/env/napkin_art_version` doesn't match the current
   version, update dependencies silently
4. **Start Napkin Art** — exec the Python process from the managed environment

The launcher never appears as a separate window. On Mac it is the process that
macOS launches when the user opens Napkin Art.app. On Windows it is the process behind
the Start Menu entry. Everything it does before handing off to Python happens in a
splash screen or silently in the background.

**GPU detection**

```rust
enum GpuBackend {
    AppleSilicon,   // Metal / MPS
    NvidiaGpu,      // CUDA
    AmdGpu,         // ROCm (Windows) or ROCm (Linux)
    CpuOnly,        // fallback
}

fn detect_gpu() -> GpuBackend {
    // Mac: check for Apple Silicon via sysctl
    // Windows: query DXGI adapters, identify vendor
    // Linux: check /sys/class/drm
}
```

Backend detection happens before every launch — if the user puts in a new GPU,
Napkin Art adapts on next launch.

**Environment bootstrap (first run)**

```rust
fn bootstrap_env(backend: GpuBackend) {
    // 1. Show splash: "Setting up Napkin Art... (first run only)"
    // 2. Run bundled uv to install Python 3.12
    //    uv python install 3.12
    // 3. Create venv
    //    uv venv ~/.napkin-art/env
    // 4. Install requirements for detected backend
    //    uv pip install -r requirements/{platform}-{backend}.txt
    // 5. Write ~/.napkin-art/env/napkin_art_version
    // 6. Dismiss splash, continue to model download check
}
```

Total time: 2-5 minutes on a good connection (NVIDIA/Mac). AMD on Windows requires
a PyTorch source build — 30-60 minutes. AMD users see an honest message:

```
┌──────────────────────────────────────────────────────┐
│                                                      │
│   AMD GPU detected.                                  │
│                                                      │
│   Setting up Napkin Art for your GPU requires a      │
│   one-time compilation step that takes               │
│   30-60 minutes. This only happens once.             │
│                                                      │
│   Leave Napkin Art open and let it run.              │
│   You can continue using your computer normally.     │
│                                                      │
│   [ Start setup ]                                    │
│                                                      │
└──────────────────────────────────────────────────────┘
```

**Environment update (version mismatch)**

```rust
fn update_env_if_needed(backend: GpuBackend) {
    let installed = read_version("~/.napkin-art/env/napkin_art_version");
    let current   = env!("CARGO_PKG_VERSION");
    if installed != current {
        // Show: "Updating Napkin Art..."
        // uv pip install -r requirements/{platform}-{backend}.txt --upgrade
        // Write new version file
    }
}
```

Updates are silent for minor dependency changes. Major changes that require
rebuilding (e.g. new PyTorch version for a new ROCm target) show a brief
"Updating — this may take a few minutes" message.

**Handoff to Python**

```rust
fn launch_napkin() {
    let python = "~/.napkin-art/env/bin/python";  // or Scripts\python.exe on Windows
    let main   = get_app_resources_path("main.py");
    exec(python, [main]);  // replaces launcher process — single process at runtime
}
```

`exec` replaces the launcher process entirely. At runtime there is one Python
process. The launcher is gone. Memory, VRAM, and file handles all belong to the
Python app. This is the critical property — no process management complexity, no
IPC, no parent process keeping the launcher alive.

---

### Requirements Files

One requirements file per platform/backend combination. The launcher selects the
correct one at bootstrap time.

**mac-arm64.txt**
```
torch==2.x.x
diffusers @ git+https://github.com/huggingface/diffusers
llama-cpp-python -C cmake.args="-DGGML_METAL=on"
corridorkey
huggingface-hub
imgui-bundle
Pillow
reportlab
```

**windows-nvidia.txt**
```
torch==2.x.x --index-url https://download.pytorch.org/whl/cu128
diffusers @ git+https://github.com/huggingface/diffusers
llama-cpp-python -C cmake.args="-DGGML_CUDA=on"
corridorkey
huggingface-hub
imgui-bundle
Pillow
reportlab
```

**windows-amd.txt**
```
# PyTorch built from source against ROCm HIP SDK
# build script runs separately before pip installs
torch @ file://~/.napkin-art/build/torch-rocm/dist/torch-*.whl
diffusers @ git+https://github.com/huggingface/diffusers
llama-cpp-python -C cmake.args="-DGGML_HIP=on"
corridorkey
huggingface-hub
imgui-bundle
Pillow
reportlab
```

**windows-cpu.txt**
```
torch==2.x.x --index-url https://download.pytorch.org/whl/cpu
diffusers @ git+https://github.com/huggingface/diffusers
llama-cpp-python  # CPU only build
corridorkey
huggingface-hub
imgui-bundle
Pillow
reportlab
```

---

### Developer Build

Developers clone the repo and build manually. `BUILD.md` documents the full process:

**Mac**
```bash
# Python environment
uv python install 3.13  # 3.13t for free-threaded
uv venv .venv
uv pip install -r requirements/mac-arm64.txt

# Build launcher (requires Rust)
cd launcher && cargo build --release
```

**Windows (NVIDIA)**
```bash
uv python install 3.12
uv venv .venv
uv pip install -r requirements/windows-nvidia.txt
cd launcher && cargo build --release
```

**Windows (AMD)**
```bash
# Step 1: Install ROCm HIP SDK (targeting gfx1201 for RX 9700)
# Step 2: Build PyTorch from source
python setup.py develop --cmake -- -DUSE_ROCM=1 -DAMDGPU_TARGETS=gfx1201
# Step 3: Install remaining deps
uv pip install -r requirements/windows-amd.txt
cd launcher && cargo build --release
```

Developer builds use the repo's `main.py` directly via the built launcher,
or run `python main.py` from the activated venv for fast iteration.

---

### Environment Layout

```
~/.napkin-art/
  env/
    bin/python              (or Scripts\python.exe on Windows)
    bin/uv                  (copy of uv for future updates)
    lib/...                 (all Python dependencies)
    napkin_art_version          (installed version string)
  models/
    llm/
      qwen3-32b-q4_k_m.gguf
    flux1-dev/
      ...safetensors files
    loras/
      system/
        flux_chroma_key_v1.safetensors
  lora_library/             (user LoRAs, symlinked or copied)
  lora_registry.json
  models.json
  projects/                 (default project location)
```

The `~/.napkin-art/` directory is the single source of truth for everything Napkin Art
owns on the user's machine. Uninstalling Napkin Art means deleting the app bundle
and this directory. No registry entries on Windows (user-scope install), no
scattered system files.

---

## First-Run Model Download

Napkin Art ships without model weights. On first launch, a setup screen handles download
before the main UI appears. The experience is designed for non-technical users — no
model names, no file formats, no configuration required.

### Setup Screen

```
┌─────────────────────────────────────────────────────┐
│                    Napkin Art                       │
│                                                     │
│   Before we begin, Napkin Art needs to download     │
│   its AI models. This happens once.                 │
│                                                     │
│   Text understanding        ~20 GB                  │
│   Image generation          ~24 GB                  │
│   Character faces           ~1.8 GB                 │
│   ─────────────────────────────────                 │
│   Total                     ~46 GB                  │
│                                                     │
│   You'll need a good internet connection.           │
│   Downloads resume automatically if interrupted.   │
│                                                     │
│   Save to: ~/napkin/models/          [ Change ]     │
│                                                     │
│   [ Download & Continue ]                           │
│   [ I already have models → ]                       │
│                                                     │
└─────────────────────────────────────────────────────┘
```

"Character faces" is the user-facing label for the six bundled character LoRAs
(M1-F3). No mention of LoRAs. The download is ~300MB per face × 6 = ~1.8GB,
downloaded sequentially alongside the main models.

### Download Progress

```
Downloading text model...
████████████░░░░░░░░  8.3 GB / 20.1 GB  (41%)  ~12 min remaining

Downloading image model...
Waiting...
```

Downloads run sequentially. Progress shows real numbers and a time estimate.
The HuggingFace Hub library handles resumable downloads — if the connection drops,
the next launch picks up exactly where it left off.

### Download Implementation

```python
from huggingface_hub import hf_hub_download, snapshot_download
import hashlib

BUNDLED_MODELS = {
    "llm": {
        "repo":   "Qwen/Qwen3-32B-GGUF",
        "file":   "qwen3-32b-q4_k_m.gguf",
        "sha256": "..."
    },
    "flux": {
        "repo":   "black-forest-labs/FLUX.1-dev",
        "sha256": "..."
    },
    "chroma_key_lora": {
        "repo":   "civitai-mirror/flux-chroma-key",
        "file":   "flux_chroma_key_v1.safetensors",
        "sha256": "..."
    },
    # Bundled character faces — M1-F3
    "face_m1": {
        "repo":   "napkin-art-faces/m1-young-male",
        "file":   "m1_young_male.safetensors",
        "sha256": "...",
        "label":  "M1",
        "scope":  "bundled_face",
        "trigger_word": "napkin_art_m1"
    },
    "face_m2": {
        "repo":   "napkin-art-faces/m2-middle-aged-male",
        "file":   "m2_middle_aged_male.safetensors",
        "sha256": "...",
        "label":  "M2",
        "scope":  "bundled_face",
        "trigger_word": "napkin_art_m2"
    },
    "face_m3": { ... },  # elderly male
    "face_f1": { ... },  # young female
    "face_f2": { ... },  # middle-aged female
    "face_f3": { ... },  # elderly female
}
```

def verify_sha256(path: str, expected: str) -> bool:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest() == expected
```

SHA256 is verified after every download before the file is used. A hash mismatch
raises an error and deletes the file — the user is prompted to retry. This protects
against corrupted downloads and tampered files.

### "I Already Have Models" Path

Power users who already have Flux or a GGUF locally skip the download:

```
┌─────────────────────────────────────────────────────┐
│   Use your own models                               │
│                                                     │
│   Text model (.gguf):  [ Browse... ]               │
│   Image model (folder):[ Browse... ]               │
│                                                     │
│   [ Validate & Continue ]                           │
└─────────────────────────────────────────────────────┘
```

Validation loads each model briefly to confirm it works before proceeding. If
validation fails, a plain-language error explains what went wrong.

### Post-Download Validation

After all downloads complete:

```
Testing your setup...
✓  Text model loaded successfully
✓  Image model loaded successfully
✓  GPU detected (AMD RX 9700, 32GB)

Everything looks good.
[ Start Napkin Art → ]
```

If GPU detection fails, Napkin Art notes it will run on CPU — slower but functional.
No stack traces, no technical output.

### Model Updates

At startup Napkin Art checks whether newer recommended model versions exist. If so,
a quiet notice appears in the left panel — not a popup, not forced:

```
⚑  A newer text model is available.
   [ Update ]  [ Not now ]
```

Updates are optional and never automatic.

---

## Security

### The Only Rule: safetensors Files Only

Napkin Art accepts model files in `.safetensors` and `.gguf` formats only. These formats
encode model weights and nothing else — they cannot execute code when loaded.

Older model formats (`.pt`, `.bin`, `.ckpt`, `.pkl`) use Python's pickle serialization,
which can execute arbitrary code at load time. Malicious models in these formats have
been found on public repositories. Napkin Art does not load them.

This applies to:
- Built-in models downloaded at setup (Qwen3, Flux) — downloaded as safetensors/GGUF
- The system chroma key LoRA — downloaded as safetensors
- User-supplied LoRAs added to the library

If a user tries to add a LoRA in an unsupported format, Napkin Art rejects it clearly:

```
This file (.pt) cannot be loaded safely.
Please download the .safetensors version from the
model's page — most models offer both formats.
```

No technical explanation of why, just what to do instead.

### Pinned Downloads

Built-in model downloads are pinned to specific versions with known SHA256 hashes.
Hashes are verified after download. This protects against corrupted files and
ensures the app loads exactly the models it was built and tested against.

Hashes are updated at each Napkin Art release. Users on older versions continue using
their existing verified downloads.

### User-Supplied LoRAs

LoRAs sourced by the user from Civitai, HuggingFace, or trained locally are their
own responsibility. Napkin Art enforces the safetensors format requirement but does not
otherwise audit third-party LoRA content. The library UI notes this briefly:

```
Napkin Art accepts .safetensors files only.
Download LoRAs from trusted sources such as
Civitai and HuggingFace.
```

That is the full extent of Napkin Art's security guidance to users. No threat modeling
language, no warnings about malicious content — just the format requirement stated
plainly.

---

## Implementation Sequence (for Agent)

Implement in this order to enable incremental testing at each stage:

1. **Project data model** — `project.json`, `bible.json` (including `world_setting`),
   `vignette.json` schema with four-layer fields. Mode and `loras_enabled` first-class.
   Unit testable.

2. **Global config & LoRA library data model** — `~/.napkin-art/models.json` and
   `lora_registry.json` schema classes. Load/save, add/remove entries. Unit testable.

3. **LLM wrapper** — thin class around llama-cpp-python: load, unload, completion with
   grammar, context assembly helper. Unit testable.

4. **Pass 0 — World setting** — both author-note and inferred paths. Test against a
   short manuscript opening. Validate prose card output and JSON fields.

5. **Passes 1–2 — Character and location extraction** — test against a short prose
   sample. Validate JSON output merges correctly into bible.

6. **Pass 3 — Vignette segmentation** — test narrative_weight assignment and
   temporal_note detection. Validate paragraph ranges.

7. **Passes 4a/4b — Layer extraction and synthesis** — test four-layer output quality.
   Validate that setting layer infers implicit period details correctly. Test against
   several scene types: transitional, significant, flashback, dialogue-heavy.

8. **Pass 5 — Prompt synthesis** — test LoRA selection logic, layer assembly order,
   token count constraint. Validate loras_active output.

9. **Pass 6 — Bible mutation** — test against a chapter with known character changes.
   Validate diff structure.

10. **Storyboard mode — parser** — Fountain/.fdx parser, shot annotation extraction,
    scene/panel hierarchy. Unit testable independently.

11. **Storyboard mode — text passes** — character/location extraction (shared),
    panel synthesis using action lines and shot notes, prompt synthesis (shared).

12. **Image gen wrapper** — ImageBackend interface, FluxLocalBackend, ApiBackend.
    Implement two-pass generation (preview 256×256 at 8 steps, render full res at 25
    steps). Implement LoRA fusing strategy: style fused at load, subject fused per
    location boundary, character unfused per vignette. Verify ROCm and MPS backends.
    Benchmark subject LoRA fuse/unfuse cycle vs unfused to determine whether per-scene
    fusing is worth the overhead.

13. **Worker thread + queue** — background worker, task/result dataclasses, queue
    integration. Both modes.

14. **Cover page UI** — world setting prompt screen, two-button flow, prose card
    confirmation, inline edit with re-synthesis. Illustrate mode only.

15. **Project launcher screen** — folder picker, recent projects list with summary
    lines, greyed missing folders, sample project copy-and-open, mode selection
    on new folder initialization.

16. **Consistency check** — schema version, base model presence, LoRA resolution
    by SHA256 (found/hash-mismatch/missing-with-url/missing-no-url), image file
    presence. Summary screen with per-issue resolution actions. Clean open skips
    summary entirely.

15. **Mode selection screen** — new project picker, project name, creates directory.

16. **Minimal ImGui shell — Illustrate mode** — three panels, chapter/vignette tree,
    image display as OpenGL texture, four-layer display per vignette, source text.

17. **Minimal ImGui shell — Storyboard mode** — scene/panel tree, heading + shot
    labels, action line display.

18. **Wire UI to pipeline** — Generate button, worker queue, progressive image display.
    Both modes.

19. **LoRA suggestion UI** — per-vignette notice, recurring character notice,
    pre-generation summary screen. Dismissal state persistence.

19. **Bible editor UI** — World Setting tab, Characters, Locations. Editable prose
    cards, save → re-synthesis, diff review modal.

20. **LoRA library UI** — project-scoped LoRA panel, grouped by scope,
    paste-and-extract onboarding, SHA256 resolution on missing weights,
    source URL download links.

21. **Assistant & error handling** — error context assembly per error type,
    LLM-generated explanations replacing generic error states, contextual
    action buttons per error type, pre-generation sanity check, assistant
    panel with context-aware conversation, static ? hint icons on UI elements.

21. **Export — Illustrate PDF and HTML.**

22. **Export — Storyboard PDF** — 4-panel grid, captions, scene headings.

23. **Export — Project archive** — project + previews (default), project only,
    project + LoRAs. Size estimate shown before export. Zip output. LoRA weights
    copied from `~/.napkin-art/lora_library/` into archive when "project + LoRAs"
    is selected.

24. **Animation pipeline** — LTX-Video I2V, animate button (Illustrate mode only),
    loop export.

25. **Launcher (Rust)** — GPU detection, env bootstrap, env update, exec handoff.
    Builds for Mac (arm64) and Windows (x64). Per-platform requirements files.
    AMD Windows build script for PyTorch ROCm source build.
    Mac DMG and Windows Inno Setup installer packages.

26. **Polish** — error recovery, retry buttons, model update notices, BUILD.md,
    distribution bundle.

---

## Inspiration Board

The inspo board is a post-core feature — everything before it constitutes a
complete, shippable tool. The inspo board adds a visual reference layer that
meaningfully improves style coherence for writers who use it, without being
required for the core experience.

### Concept

A collection of reference images the writer assembles before generation —
mood, lighting, color palette, period atmosphere, composition preferences.
Not character faces (that's the portrait studio) — everything else. The
visual vocabulary of the book.

The board operates at two levels:
- **Project-level** — images that inform every vignette. The overall look and feel.
- **Vignette-level** — images dropped directly onto a specific scene in iteration mode.

### Workflow Position

The inspo board session slots after the portrait session in the pre-generation
brief sequence:

```
Chapter detection → Cover page → Portrait session → Inspo board → Generate
```

It is a distinct creative activity — the writer sits down with a folder of
reference images they've collected, drops them all at once, reviews what
Napkin Art extracted, removes anything that pulled the style wrong, then moves on.
Not something adjusted mid-generation.

### The Session Screen

A full-panel screen in the pre-generation flow:

```
┌──────────────────────────────────────────────────────────────┐
│                                                              │
│   Build your visual reference board                          │
│                                                              │
│   Drop images that capture the look and feel you're after   │
│   — film stills, paintings, photographs, sketches.          │
│   Napkin Art uses them as visual reference throughout your   │
│   illustrations.                                             │
│                                                              │
│   ┌────┐ ┌────┐ ┌────┐ ┌────┐ ┌────────────────────────┐  │
│   │img1│ │img2│ │img3│ │img4│ │                        │  │
│   │    │ │    │ │    │ │////│ │   Drop images here     │  │
│   └────┘ └────┘ └────┘ │ ⟳  │ │   or click to browse  │  │
│                         └────┘ └────────────────────────┘  │
│   Processing 4 of 5...                                      │
│                                                             │
│   Style read: warm amber lighting, high contrast shadows,   │
│   shallow depth of field, muted earth tones...              │
│                                                             │
│   Reference images are used locally only and never         │
│   uploaded or shared.                                       │
│                                                             │
│   [ Skip — use art style text only ]                        │
│   [ Continue to illustration → ]                            │
│                                                             │
└──────────────────────────────────────────────────────────────┘
```

### Batch Drop Behavior

Writer drops N images at once. The VLM (Qwen3-VL, already in the stack)
queues them and processes sequentially — loads once for the batch, unloads
when done. Each image shows a shimmer while processing, resolves to a
thumbnail when complete. Processing 8 images at ~3-5 seconds each: under
a minute while the writer is still looking at the board.

Hovering a thumbnail shows:
- The VLM's style description for that image
- A small × to remove it

Removing an image immediately triggers a re-synthesis of the style summary.

### VLM Tagging Pass

Per image, on drop:

```
Describe this image in terms useful for image generation.
Focus on: lighting (quality, direction, color temperature),
color palette (dominant colors, saturation, contrast),
compositional style (camera angle, framing, depth of field),
atmosphere and mood expressed through visual elements only.
Do not describe subject matter or narrative content.
Output as comma-separated style tokens.
```

Output example: `"warm golden backlight, high contrast, deep shadows,
dusty amber palette, shallow depth of field, 1970s film grain,
wide-angle lens distortion, handheld camera feel"`

The writer never sees raw tokens — the style read shown in the session
screen is a human-readable sentence synthesized from all tokens.

### LLM Style Synthesis Pass

After VLM tagging completes (or when any image is removed), a single LLM
call synthesizes a coherent style summary from all VLM descriptions:

```
Given these style descriptions extracted from reference images,
synthesize a coherent visual style summary for use in image
generation prompts. Where descriptions conflict, find the common
thread. Output as 20-30 comma-separated style tokens and a single
human-readable sentence summarizing the overall visual feel.

References: [list of VLM outputs]
```

Runs once per board change, result cached in `inspo/style_summary.txt`.
Not per-vignette — just whenever the board changes.

### Prompt Integration

The synthesized style tokens are injected into vignette prompts as an
additional style layer between the project style suffix and the LoRA tokens:

```
[setting + location + character + action layers]
+ [project style suffix from settings]
+ [inspo board style tokens]           ← injected here
+ [vignette-level inspo tokens if any]
+ [LoRA tokens]
```

Additionally, inspo images are passed as reference conditioning to Flux
Kontext alongside portrait references — the model sees the actual images
as visual context, not just tokens derived from them:

```
Kontext inputs:
  Portrait reference(s)     → character face anchors
  Inspo board images        → style/atmosphere anchors
```

### Vignette-Level Inspo

In iteration mode, a drop zone below the blurb:

```
Scene description (blurb)...

[ Regen ]  [ Re-roll ]

+ Drop a scene reference image
```

Dropping an image here runs the VLM tag pass for that image and immediately
queues a regen — the writer dropped it because they want to see the effect
now. Vignette-level inspo takes precedence over project-level for that
vignette. Stored in `vignette.inspo_image_path`.

### Project Folder

```
The Vasquez House/
  inspo/
    img1.jpg              original dropped images (copied on drop)
    img2.jpg
    img3.png
    inspo_tags.json       VLM description per image filename
    style_summary.txt     synthesized style tokens (cached)
```

Images are copied into the project `inspo/` folder on drop — the original
file location doesn't matter after that.

Inspo images are **excluded** from all project archive exports by default —
too large and the writer may not want to share their reference images. A
quiet note in the export UI: "Inspiration images not included." The project
+ everything export option includes them.

### Privacy Note

Reference images are used entirely locally — no uploading, no training data
contribution, no distribution. This is noted in the session screen and is
consistent with Napkin Art's overall privacy posture. Writers can use copyrighted
reference images as visual inspiration in the same way a filmmaker shows
reference images to a cinematographer — a private creative process.

---

## Stretch Goals (Post-MVP)

These are explicitly out of scope for the initial implementation. Design intent is
preserved here for future reference.

### Kinetic Novel — Ren'Py Export

Full-scene images used as backgrounds, no sprite layer (avoids alpha cutout complexity).
Requires a dialogue extraction LLM pass and a Ren'Py script generator. Exports a
ready-to-run project zip. Design is straightforward given the existing vignette data
model — the primary cost is the dialogue extraction pass and script templating.

### Comic / Storyboard Layout

Panel layout engine, talk bubble compositing, lettering pass. Requires solving the
generative page layout problem and post-processing text compositing. Artistically more
demanding than illustration mode; closer to a research problem than an engineering one
with current tooling.

### Character Sprite Generation

Per-character portrait set (neutral, happy, sad, angry, surprised) for Ren'Py or
VN-style overlays. Requires consistent character appearance across multiple generations
— best achieved with a character LoRA or Flux.2-klein's multi-reference feature.
Alpha matting (rembg / SAM) required for transparent PNG sprites.

### Flux.2-klein Integration

Flux.2-klein (4B, Apache 2.0) supports multi-reference image conditioning natively,
which could improve character consistency without requiring a LoRA. Worth revisiting
once the ecosystem matures and ROCm support stabilizes.
