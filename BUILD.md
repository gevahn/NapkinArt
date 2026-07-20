# Building Napkin Art

Napkin Art is a local-first Python application. Projects are plain folders on disk;
global model paths live in `~/.napkin-art/models.json`.

## Model Downloads

Napkin Art does not bundle or redistribute AI model weights. The MIT License applies
to Napkin Art's source code; every downloaded model remains subject to the license
and usage terms on its model page.

Run the model downloader after creating an environment and installing the
platform requirements. If `NapkinArt.exe` created the managed environment, close
the app and use that Python from the repository root before relaunching:

```powershell
& "$HOME\.napkin-art\env\Scripts\python.exe" .\scripts\download_models.py `
  --skip-llm `
  --image-backend flux2-klein-base-shared-qwen
```

That installs the recommended resident high-quality configuration:

- [FLUX.2 Klein Base 9B FP8](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9b-fp8),
  using the official pre-quantized undistilled transformer with configurable
  denoising steps and CFG.
- The Qwen3 8B encoder and shared components from
  [FLUX.2 Klein 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B).

The Base workflow is designed for LoRAs trained against the undistilled model.
The downloader converts the encoder's transformer projections once from BF16 to
Napkin Art's persisted native FP8 format, removes the temporary BF16 source, and
retains only the tokenizer, VAE, scheduler, transformer configuration, and FP8
Qwen files needed by the shared runtime. Distilled transformer weights are not
needed.

The Base loader streams the published FP8 tensors and scalar input/weight scales
directly into FP8 scaled-matrix-multiply layers; it does not reconstruct a BF16
transformer or pass scalar QKV scales through Diffusers' single-file converter.
Napkin Art eagerly loads the shared Qwen wrapper and complete FLUX pipeline at
application startup behind a responsive loading screen with a continuous
activity spinner and stage-weighted approximate percentage, then keeps them
resident across project switches. One native FP8 Qwen instance is shared by text
generation and `Flux2KleinPipeline`; text and image tasks never evict or replace
these process-owned caches. Application shutdown releases the shared model
objects. Changes made in **Settings > Generation pipeline** select a complete
registered text-and-image pair and are saved for the next launch, so buttons and
project switches cannot mutate model residency. The settings panel can health-test
the active resident pair with a structured text task and a real 512 x 512 image;
the test uses the normal serial inference worker and performs no model swap.

High's text context is capped at 16384 tokens so typical chapters can use a
single chapter-wide segmentation pass; Low remains capped at 4096 tokens. The
runtime still bounds Qwen's KV-cache growth by allocating power-of-two buckets
from each request's actual token count rather than reserving the full ceiling.
It captures the repeated single-token Qwen forward in a HIP/CUDA graph. Parsed
scene-text requests run in parallel batches of up to eight for High and four for
Low, after which their transient graph cache is released before FLUX inference
without unloading either model. Set
`NAPKIN_ART_QWEN_CUDAGRAPH=0`
before launch only when diagnosing the eager Transformers decode path.

The sigma schedule matches ComfyUI's `Flux2Scheduler`. The default
`res_multistep` sampler follows the ComfyUI-style residual multistep update;
Flow-match Euler remains selectable. Projects default to 25 steps and can use up
to 50 steps and roughly 2-megapixel outputs. A 32 GB-class GPU is recommended;
large contexts, batch decode, or high-resolution inference can push smaller GPUs
into system-memory spill.

For a lower-memory starting point:

```powershell
& "$HOME\.napkin-art\env\Scripts\python.exe" .\scripts\download_models.py `
  --skip-llm `
  --image-backend flux2-klein-4b-int8
```

This uses distilled
[FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) with
[INT8 transformer and matching Qwen3 weights](https://huggingface.co/aydin99/FLUX.2-klein-4B-int8).
The published quantized weights total about 8.3 GB. Napkin Art loads both once,
shares the 4B Qwen between text generation and image conditioning, caps its text
context at 4096 tokens, and keeps scene batches to four. A 16 GB GPU provides
useful activation headroom; 12 GB should use conservative 512-768 px outputs.
Run the following to see all built-in choices or download only one side of the
pipeline:

```powershell
& "$HOME\.napkin-art\env\Scripts\python.exe" .\scripts\download_models.py --help
& "$HOME\.napkin-art\env\Scripts\python.exe" .\scripts\download_models.py --skip-image --llm qwen3-30b-a3b-q4_k_m-gpu
& "$HOME\.napkin-art\env\Scripts\python.exe" .\scripts\download_models.py --skip-llm --image-backend flux2-klein-base
& "$HOME\.napkin-art\env\Scripts\python.exe" .\scripts\download_models.py --skip-llm --image-backend flux2-klein-4b-int8
```

Downloads are stored under `~/.napkin-art/models`; the downloader writes the active
paths and backend types to `~/.napkin-art/models.json`. Large downloads are resumable
through the Hugging Face cache. FLUX.2 Klein 9B is gated: visit its model page,
accept its terms, and authenticate in the same environment before downloading:

```powershell
& "$HOME\.napkin-art\env\Scripts\hf.exe" auth login
```

The settings UI exposes complete, registered generation pipelines rather than
independent component paths. A supported pipeline pairs a sufficiently capable
generative LLM with an image generator and defines their shared residency,
conditioning, quantization, capabilities, and health-test profile. Additional
families can be added behind pipeline adapters, but arbitrary checkpoints are not
assumed to be safe or behaviorally interchangeable with one member of a tested
pair. The component-oriented downloader switches remain available for backend
development and migration of older configurations.

## Windows Launch

Double-click `NapkinArt.exe` in the repo root. The native launcher shows startup
progress while it loads or creates the managed environment at `~/.napkin-art/env`,
installs the current requirements if needed, and starts the ImGui app through
`main.py`. Bootstrap output is written to `artifacts/logs/launcher.log`.

Use `NapkinArt.cmd` when you want a visible diagnostic console or need to pass
launcher options. The native launcher also forwards command-line options.

Useful launcher commands:

```powershell
.\NapkinArt.cmd --dry-run --no-launch
.\NapkinArt.cmd --smoke
.\NapkinArt.cmd --project samples\frankenstein_ch1
```

Set `NAPKIN_ART_BACKEND=windows-nvidia` or `NAPKIN_ART_BACKEND=windows-amd` before first
bootstrap to choose a different requirements file.

The checked-in `NapkinArt.exe` is built from
`launcher/windows/NapkinArtLauncher.cs`. To rebuild it on Windows:

```powershell
.\launcher\windows\build.ps1
```

The build uses the .NET Framework compiler included with Windows and embeds the
generated Napkin Art icon. No separate SDK is required.

### Signing release launchers

Public Windows builds should be Authenticode-signed with a trusted code-signing
certificate and an RFC 3161 timestamp:

```powershell
.\launcher\windows\sign.ps1 `
  -FilePath .\NapkinArt.exe `
  -CertificatePath C:\secure\napkin-art-signing.pfx
```

The `Signed Windows launcher` GitHub Actions workflow performs the same build,
sign, verify, and artifact-upload flow. Configure these secrets in the protected
`release` environment:

- `WINDOWS_SIGNING_CERTIFICATE_BASE64`: the PFX file encoded as base64.
- `WINDOWS_SIGNING_CERTIFICATE_PASSWORD`: the PFX password.

Never commit the PFX file or its password.

## Mac ARM64

```powershell
uv venv .venv --python 3.12
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements/mac-arm64.txt
.venv\Scripts\python main.py
```

On macOS shells, use `source .venv/bin/activate` and `python main.py` after the
same install step.

## Windows NVIDIA

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements/windows-nvidia.txt
.\.venv\Scripts\python main.py
```

The NVIDIA requirements file uses the CUDA 12.8 PyTorch wheel index.

## Windows AMD

Windows AMD support must use ROCm PyTorch, not the CPU PyTorch wheel.
Run the preflight first:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python scripts\check_rocm.py
```

For currently supported Windows Radeon GPUs, AMD documents ROCm 7.2.1 PyTorch
wheels for Python 3.12. Install them before the rest of the app stack:

```powershell
.\.venv\Scripts\python -m pip install --no-cache-dir `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm-7.2.1.tar.gz `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torchaudio-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torchvision-0.24.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl
.\.venv\Scripts\python -m pip install -r requirements/windows-amd.txt
.\.venv\Scripts\python main.py
```

The AMD requirements install the `llama-cpp-python` hip-radeon wheel so GGUF
text models can offload layers to the Radeon GPU.

Experimental source builds are tracked separately. They require HIP/ROCm
packages, MSVC 2022, CMake, Ninja, and PyTorch/ROCm build scripts; do not mark
the Windows AMD path done until `torch.version.hip` is non-empty and
`torch.cuda.is_available()` returns `True`.

## Windows CPU

CPU mode is for schema work, text-pipeline development, and UI testing. It is
not expected to be practical for full Flux image generation.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements/windows-cpu.txt
.\.venv\Scripts\python main.py
```

## Developer Run

```powershell
python main.py
python main.py --smoke
python -m unittest discover -s tests
python -m ui.app --project samples\frankenstein_ch1
python scripts\check_rocm.py
python scripts\download_models.py
python scripts\download_models.py --skip-llm --image-backend illustrious-xl-v2
python scripts\smoke_cpu_pipeline.py --passage 8
```

`main.py` launches the app. `main.py --smoke` runs the dependency import smoke
test. Data-model tests intentionally use only the Python standard library.
