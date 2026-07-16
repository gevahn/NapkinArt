# Napkin Art Decisions

## 2026-06-29 - Project Files Are the Source of Truth

Projects are folders, identified by `project.json`. There is no project database
or proprietary import/export format.

## 2026-06-29 - Data Layer Uses Only the Standard Library

Tier 1 modules avoid AI, image, UI, and model dependencies. This keeps project
schema work testable before the heavyweight runtime is installed.

## 2026-06-29 - `project_name` on Disk, `name` in Python

The design doc stores the project field as `project_name`. Python code exposes
the field as `name`, and loading accepts either `project_name` or `name`.

## 2026-06-29 - Chapter Snapshots Are Canonical History

The design doc supersedes `bible_history.json` with per-chapter snapshots. The
Tier 1 API still includes `load_bible_history` and `append_bible_history` for
early pipeline compatibility, but snapshots remain the canonical audit trail.

## 2026-06-29 - Fresh Projects Create Base Folders Only

`init_project_folder` creates `chapters/`, `loras/`, `export/`, and seed JSON
files. It does not create `chapters/ch01/` until manuscript processing or a
caller explicitly asks for chapter-specific paths.

## 2026-06-29 - CorridorKey Deferred to Tier 12

The design doc lists CorridorKey for the optional cutout pipeline, but the
public project is a direct Git dependency rather than a PyPI package and its
current manifest pins a larger Torch 2.8.0 stack. Checked upstream
`nikopueringer/CorridorKey` at HEAD `97e55a453060745bead1befd293f6e523c4b845c`.
Baseline Tier 0 requirements follow the tiered implementation plan and omit
CorridorKey until the cutout pipeline is implemented.

## 2026-06-29 - Windows AMD Requires Explicit ROCm Preflight

The local machine currently reports an AMD Radeon RX 6700 XT, no HIP SDK tools
on PATH, and the temporary Python environment has `torch==2.4.1+cpu`, not ROCm
PyTorch. AMD's current Windows ROCm PyTorch support matrix does not list RX
6700 XT, so Napkin Art must not silently treat this machine as GPU-ready. The
Windows AMD setup now starts with `scripts/check_rocm.py`; the path is only
ready when `torch.version.hip` is populated and `torch.cuda.is_available()`
returns true.

## 2026-06-29 - CPU Smoke Models Prioritize Pipeline Coverage

Until the Radeon AI PRO R9700 is installed, Napkin Art's model downloader defaults
to CPU smoke models rather than final-quality generation. The LLM default is
`Qwen/Qwen2.5-0.5B-Instruct-GGUF` with
`qwen2.5-0.5b-instruct-q2_k.gguf` for a small GGUF load test. The image default
is `segmind/tiny-sd`: larger than the internal Diffusers tiny test model, but
trained enough that generated images are not pure noise and can reveal real
pipeline bugs.

## 2026-06-29 - UI Can Use Passage-Derived Vignette Cards

Until the illustrate text pipeline writes real `vignettes.json` entries, the
native UI builds provisional vignette cards from manuscript passages. When saved
vignettes exist, their status, lock, dirty, blurb, prompt, seed, and image paths
take precedence. This keeps overview and iteration mode testable before the text
pipeline is complete.

## 2026-06-29 - Source-tree Double-click Launcher

The final design calls for a Rust launcher installed with the app. Until that
exists, the repo root has `NapkinArt.cmd`, which calls `launcher/bootstrap.py` to
create or reuse `~/.napkin-art/env` and then run `main.py`. This keeps the developer
entry point close to the product shape without treating the temporary script as
the distribution launcher.

## 2026-06-30 - Quiet Developer Launcher

Superseded on 2026-07-14 by the native Windows source-tree launcher below.

## 2026-07-14 - Native Windows Source-tree Launcher

`NapkinArt.exe` replaces the VBScript double-click entry point. It is a small
windowed .NET Framework executable built from checked-in C# source, so it does
not flash a console or depend on a Windows Script Host file association. It
shows restrained startup progress, redirects bootstrap output to
`artifacts/logs/launcher.log`, and presents a useful error path when bootstrap
fails. `NapkinArt.cmd` remains the visible diagnostic launcher.

## 2026-07-15 - Public Product Name Is Napkin Art

The app, launcher, internal identifiers, environment variables, schema keys,
and storage paths all use the Napkin Art name. The managed home is
`~/.napkin-art`, environment variables use `NAPKIN_ART_*`, and new projects use
`~/Documents/Napkin Art Projects`.
