<p align="center">
  <img src="ui/assets/branding/napkin-art-brand-mark.png" alt="Napkin Art" width="240">
</p>

# Napkin Art

Napkin Art is a local-first desktop app that turns prose and screenplays into visual
storyboards. It combines a local language model for story understanding with a
local image model for first-pass illustration, while keeping projects as plain
folders on your computer.

Napkin Art is currently pre-release software. The core workflow is usable, but the
setup path and hardware support are still being hardened for a broader audience.

## Models and hardware

> **No AI model weights are included with Napkin Art.** Cloning this repository or
> installing its Python dependencies does not install a language or image model.

After the first Windows launch creates `~/.napkin-art/env`, download the recommended
models from the repository root:

```powershell
& "$HOME\.napkin-art\env\Scripts\python.exe" .\scripts\download_models.py `
  --llm qwen3-30b-a3b-q4_k_m-gpu `
  --image-backend flux2-klein-base
```

This selects [Qwen3 30B-A3B GGUF](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF)
for story analysis and the undistilled
[FLUX.2 Klein Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B)
for high-quality image generation and LoRA use. Napkin Art runs Base with CFG and
a project-configurable denoise count (25 steps by default, up to 50), pre-encodes
the positive and empty-negative prompts, then frees Qwen
before loading the BF16 image model. The downloader reuses the tokenizer, Qwen,
VAE, scheduler, and transformer configuration from the distilled 9B component
folder, so it only adds the Base transformer checkpoint.

This path is intended for a 24 GB or larger GPU and favors LoRA fidelity over
latency. Napkin Art uses Diffusers' Flux2 empirical sigma schedule and Euler
stepper; it does not currently reproduce ComfyUI's `res_multistep` sampler.

This branch also includes an experimental no-swap configuration for GPUs with
enough headroom to keep both models resident:

```powershell
& "$HOME\.napkin-art\env\Scripts\python.exe" .\scripts\download_models.py `
  --skip-llm `
  --image-backend flux2-klein-base-shared-qwen
```

It converts the official FLUX.2 Qwen3 8B encoder once into Napkin Art's persisted
native FP8 format and uses that model as the text
LLM, keeps that one instance attached to the official FP8 Base image pipeline,
and eagerly loads the complete
paired pipeline behind a responsive, stage-labeled loading window with an
activity spinner and weighted approximate percentage when the app starts. It
stays resident while switching projects,
and text tasks use an 8192-token context. Text, image, portrait, animation, and
project-navigation actions reuse those same resident objects; cache replacement
is blocked until application shutdown. Model-setting changes are saved for the
next launch rather than changing GPU memory in the current process. This removes
the separate 30B model and the normal text/image eviction cycle. Shared-Qwen
single-token decode uses a reusable HIP/CUDA graph and bucketed static KV cache;
after parsing, independent scene blurbs, image prompts, and animation prompts run
as parallel batches of up to eight sequences. The transient batch graph is
released before image inference while both models remain resident. Set
`NAPKIN_ART_QWEN_CUDAGRAPH=0` before launch to use Transformers' eager decode
path for diagnostics. It is an
evaluation preset rather than the default: Qwen3 8B may be less reliable for
story analysis and structured JSON, and the resident FP8 Qwen, prequantized FP8 Base transformer,
VAE, inference activations, and text-generation KV cache require substantially
more than 24 GB of GPU memory at large resolutions or output lengths.

For a smaller, faster-to-download setup, use
[Qwen2.5 3B Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF)
and [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
with [int8 transformer weights](https://huggingface.co/aydin99/FLUX.2-klein-4B-int8):

```powershell
& "$HOME\.napkin-art\env\Scripts\python.exe" .\scripts\download_models.py `
  --llm qwen2.5-3b-q4_k_m-gpu `
  --image-backend flux2-klein-4b-int8
```

The downloader stores weights under `~/.napkin-art/models` and writes the selected
paths to `~/.napkin-art/models.json`. Napkin Art is not locked to these recommendations:
most compatible GGUF chat models, Transformers causal-language-model folders,
Diffusers-style FLUX or Stable Diffusion folders, and supported SDXL
`.safetensors` checkpoints can be selected in **Settings > Models**. A model
still has to match one of Napkin Art's implemented loaders; not every architecture,
quantization, or adapter combination has been tested.

Model weights retain their own licenses and usage terms. Napkin Art's MIT License
covers the application source, not separately downloaded models. See
[BUILD.md](BUILD.md#model-downloads) for authentication, storage, and additional
download details.

## What it does

- Breaks long-form text into editable visual moments.
- Builds a reusable story bible for characters, locations, and world details.
- Generates and versions preview images without sending project text to a
  hosted Napkin Art service.
- Supports prose illustration and screenplay/storyboard workflows.
- Keeps source text, metadata, prompts, and generated assets in a portable
  project directory.

The image backend is configurable. Local inference is the primary workflow;
optional API-compatible backends may have their own privacy terms.

## Quick start on Windows

You need Windows 10 or 11 and Python 3.10 or newer. Python 3.12 is recommended.

1. Clone or download this repository.
2. Choose a backend before the first launch if you want GPU acceleration:

   ```powershell
   $env:NAPKIN_ART_BACKEND = "windows-nvidia" # or windows-amd
   .\NapkinArt.exe
   ```

3. For the CPU setup, double-click `NapkinArt.exe` without setting a backend.

The first run creates a managed environment in `~/.napkin-art/env` and installs the
selected dependencies. That can take several minutes. Full image generation is
not practical in CPU mode; it is mainly useful for UI and text-pipeline work.
New projects default to `~/Documents/Napkin Art Projects`, outside the source tree.

If startup fails, use `NapkinArt.cmd` for a visible diagnostic run or inspect
`artifacts/logs/launcher.log`.

AMD on Windows requires the ROCm packages described in [BUILD.md](BUILD.md)
before selecting `windows-amd`.

## Development

Run the application directly from an environment with its dependencies:

```powershell
python main.py
python main.py --smoke
python -m unittest discover -s tests
```

Platform setup, model download commands, and launcher options are documented in
[BUILD.md](BUILD.md). Architecture and product decisions are recorded in
[DECISIONS.md](DECISIONS.md).

## Project status

Napkin Art is being developed in the open, but it is not yet distributed as a
signed installer. Expect model downloads to require substantial disk space and
GPU workflows to vary by driver and hardware combination.

Bug reports should include the operating system, GPU model, selected backend,
Python version, and the relevant error message. Do not attach private project
files or configuration containing API credentials.

## License

Napkin Art is available under the [MIT License](LICENSE).
