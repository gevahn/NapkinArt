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

After the first Windows launch creates `~/.napkin-art/env`, close the app, download
the recommended models from the repository root, and then relaunch:

```powershell
& "$HOME\.napkin-art\env\Scripts\python.exe" .\scripts\download_models.py `
  --skip-llm `
  --image-backend flux2-klein-base-shared-qwen
```

This is Napkin Art's primary local pipeline. It combines the undistilled
[FLUX.2 Klein Base 9B FP8](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9b-fp8)
transformer with the Qwen3 8B encoder from
[FLUX.2 Klein 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B).
The downloader converts Qwen's transformer projections once from BF16 to Napkin
Art's persisted native FP8 format and removes the temporary BF16 weights.

At startup, a stage-labeled loading window shows a spinner and approximate
percentage while the complete paired pipeline loads. One Qwen instance then
stays resident and serves both story/prompt generation and FLUX conditioning;
text, image, portrait, animation, and project-navigation actions do not swap
models in or out of GPU memory. Model-setting changes are saved for the next
launch, and shutdown is the normal model-unload boundary.

**Settings > Generation pipeline** selects the complete tested pair rather than
mixing independent text and image checkpoints. **Test Active Pipeline** runs a
small structured-reading check and a real 512 x 512 image through the already
resident models, reporting text speed and image time without changing model
residency.

The Base workflow favors image quality and LoRA/LoKR fidelity. Projects use CFG,
25 denoising steps by default (up to 50), resolutions up to roughly 2 megapixels,
and a ComfyUI-compatible `res_multistep` sampler by default; Flow-match Euler is
also available. High uses a 16384-token context so typical chapters can be
segmented in one chapter-wide pass; Low remains capped at 4096 tokens.
Shared-Qwen text generation uses a reusable HIP/CUDA graph and a bucketed static
KV cache. Independent scene blurbs,
image prompts, and animation prompts can decode in parallel batches of up to
eight on High and four on Low. Set `NAPKIN_ART_QWEN_CUDAGRAPH=0` before launch
only to diagnose the eager Transformers decode path.

The recommended target is a 32 GB-class GPU. Large text contexts, batch decode,
and high-resolution image generation increase the working set, so lower-memory
GPUs can still cross into system-memory spill.

For 12-16 GB consumer GPUs, Low uses the same resident architecture with
[FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) and
[INT8 transformer and Qwen3 weights](https://huggingface.co/aydin99/FLUX.2-klein-4B-int8):

```powershell
& "$HOME\.napkin-art\env\Scripts\python.exe" .\scripts\download_models.py `
  --skip-llm `
  --image-backend flux2-klein-4b-int8
```

The quantized transformer, matching Qwen3 encoder, and VAE total about 8.3 GB of
weights. That is not the peak VRAM requirement: Qwen's KV cache, FLUX and VAE
activations, reference images, LoRAs, and the GPU allocator also need headroom.
Napkin Art limits this pair to a 4096-token text context and batches up to four
scenes.

Practical starting limits for Low are:

| GPU VRAM | Starting resolution | Expected limits |
| --- | --- | --- |
| 16 GB | 768 x 768 to 1024 x 1024 | Comfortable target for the resident pair; larger outputs remain workload-dependent. |
| 12 GB | 512 x 512, cautiously up to 768 x 768 | Tight headroom; avoid roughly 2-megapixel outputs, large reference sets, and heavy adapter combinations. |

These are operating guidelines, not hard guarantees across GPU drivers. If GPU
memory spills into shared system memory, generation can become dramatically
slower even when it does not fail outright. The roughly 2-megapixel option is a
High/32 GB-class expectation, not a Low/12 GB target.

The downloader stores weights under `~/.napkin-art/models` and writes the selected
paths to `~/.napkin-art/models.json`. The app presents registered generation
pipelines: each one must provide both a capable generative LLM and a compatible
image generator through a tested Napkin Art adapter. This keeps model residency,
prompt behavior, conditioning, quantization, and adapter support coherent. New
families such as a Qwen-plus-Krea stack can be added as complete pipeline adapters;
an arbitrary standalone checkpoint is not treated as interchangeable with one
component of a supported pair.

Model weights retain their own licenses and usage terms. Napkin Art's MIT License
covers the application source, not separately downloaded models. See
[BUILD.md](BUILD.md#model-downloads) for authentication, storage, and additional
download details.

## What it does

- Detects explicit chapter headings and splits markerless manuscripts near
  paragraph boundaries using the resident model's tokenizer and context budget.
- Breaks each chapter into editable visual moments.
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
