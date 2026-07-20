from __future__ import annotations

import argparse
import fnmatch
import json
import shutil
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.config import (
    SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND,
    SHARED_FLUX2_QWEN_IMAGE_BACKEND,
    SHARED_FLUX2_QWEN_LLM_BACKEND,
    ImageBackendConfig,
    LlmConfig,
    find_generation_pipeline_preset,
    load_global_config,
    napkin_art_home,
    save_global_config,
)


LLM_MODELS = {
    "qwen2.5-0.5b-q2": {
        "backend": "llama_cpp",
        "repo": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "file": "qwen2.5-0.5b-instruct-q2_k.gguf",
        "n_ctx": 2048,
        "n_gpu_layers": 0,
    },
    "qwen2.5-1.5b-q4_k_m": {
        "backend": "llama_cpp",
        "repo": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "file": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "n_ctx": 4096,
        "n_gpu_layers": 0,
    },
    "qwen2.5-3b-q4_k_m": {
        "backend": "llama_cpp",
        "repo": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "file": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "n_ctx": 4096,
        "n_gpu_layers": 0,
    },
    "qwen2.5-3b-q4_k_m-gpu": {
        "backend": "llama_cpp",
        "repo": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "file": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "n_ctx": 4096,
        "n_gpu_layers": -1,
    },
    "qwen2.5-7b-q3_k_m": {
        "backend": "llama_cpp",
        "repo": "Qwen/Qwen2.5-7B-Instruct-GGUF",
        "file": "qwen2.5-7b-instruct-q3_k_m.gguf",
        "n_ctx": 4096,
        "n_gpu_layers": 0,
    },
    "qwen2.5-7b-hf": {
        "backend": "transformers",
        "repo": "Qwen/Qwen2.5-7B-Instruct",
        "folder": "qwen2.5-7b-instruct",
        "n_ctx": 4096,
        "n_gpu_layers": 0,
    },
    "qwen3-0.6b-q8": {
        "backend": "llama_cpp",
        "repo": "Qwen/Qwen3-0.6B-GGUF",
        "file": "Qwen3-0.6B-Q8_0.gguf",
        "n_ctx": 4096,
        "n_gpu_layers": 0,
    },
    "qwen3-30b-a3b-q4_k_m-gpu": {
        "backend": "llama_cpp",
        "repo": "Qwen/Qwen3-30B-A3B-GGUF",
        "file": "Qwen3-30B-A3B-Q4_K_M.gguf",
        "n_ctx": 32768,
        "n_gpu_layers": -1,
    },
}
SD_REPO = "segmind/tiny-sd"
FLUX_REPO = "black-forest-labs/FLUX.1-schnell"
FLUX_QINT8_TRANSFORMER_REPO = "cocktailpeanut/flux1-schnell-qint8"
FLUX2_KLEIN_REPO = "black-forest-labs/FLUX.2-klein-9B"
FLUX2_KLEIN_BASE_REPO = "black-forest-labs/FLUX.2-klein-base-9B"
FLUX2_KLEIN_BASE_FP8_REPO = "black-forest-labs/FLUX.2-klein-base-9b-fp8"
FLUX2_KLEIN_4B_REPO = "black-forest-labs/FLUX.2-klein-4B"
FLUX2_KLEIN_4B_INT8_REPO = "aydin99/FLUX.2-klein-4B-int8"
FLUX2_KLEIN_FP8_REPO = "black-forest-labs/FLUX.2-klein-9b-fp8"
FLUX2_KLEIN_KV_FP8_REPO = "black-forest-labs/FLUX.2-klein-9b-kv-fp8"
FLUX2_KLEIN_QINT8_REPO = "albex123/flux2-klein-kv-qint8-offload"
ILLUSTRIOUS_XL_REPO = "OnomaAIResearch/Illustrious-XL-v2.0"
ILLUSTRIOUS_XL_FILE = "Illustrious-XL-v2.0.safetensors"
SDXL_BASE_CONFIG_REPO = "stabilityai/stable-diffusion-xl-base-1.0"
SDXL_BASE_CONFIG_ALLOW_PATTERNS = ["**/*.json", "*.json", "*.txt", "**/*.txt", "**/*.model"]
FLUX_BASE_ALLOW_PATTERNS = [
    "model_index.json",
    "scheduler/*",
    "text_encoder/*",
    "text_encoder_2/*",
    "tokenizer/*",
    "tokenizer_2/*",
    "transformer/config.json",
    "vae/*",
    "README.md",
]
FLUX_FULL_ALLOW_PATTERNS = [*FLUX_BASE_ALLOW_PATTERNS, "transformer/*"]
FLUX_QINT8_TRANSFORMER_ALLOW_PATTERNS = [
    "config.json",
    "diffusion_pytorch_model*.safetensors",
    "diffusion_pytorch_model.safetensors.index.json",
    "quanto_qmap.json",
    "README.md",
]
FLUX2_KLEIN_ALLOW_PATTERNS = [
    "model_index.json",
    "scheduler/*",
    "text_encoder/*",
    "tokenizer/*",
    "transformer/*",
    "vae/*",
    "README.md",
    "LICENSE.md",
]
FLUX2_KLEIN_COMPONENT_ALLOW_PATTERNS = [
    "model_index.json",
    "scheduler/*",
    "text_encoder/*",
    "tokenizer/*",
    "transformer/config.json",
    "vae/*",
    "README.md",
    "LICENSE.md",
]
FLUX2_KLEIN_SHARED_COMPONENT_ALLOW_PATTERNS = [
    "model_index.json",
    "scheduler/*",
    "tokenizer/*",
    "transformer/config.json",
    "vae/*",
    "README.md",
    "LICENSE.md",
]
FLUX2_KLEIN_BASE_ALLOW_PATTERNS = [
    "flux-2-klein-base-9b.safetensors",
    "README.md",
    "LICENSE*",
    ".gitattributes",
]
FLUX2_KLEIN_BASE_FP8_ALLOW_PATTERNS = [
    "flux-2-klein-base-9b-fp8.safetensors",
    "README.md",
    "LICENSE*",
    ".gitattributes",
]
FLUX2_QWEN_BF16_ALLOW_PATTERNS = [
    "text_encoder/*",
]
FLUX2_KLEIN_FP8_ALLOW_PATTERNS = [
    "*.safetensors",
    "README.md",
    "LICENSE*",
    ".gitattributes",
]
FLUX2_KLEIN_QINT8_ALLOW_PATTERNS = [
    "model_index.json",
    "pipeline_flux2_klein_kv_offload.py",
    "scheduler/*",
    "text_encoder/*",
    "tokenizer/*",
    "transformer/*",
    "vae/*",
    "README.md",
]
FLUX2_KLEIN_4B_COMPONENT_ALLOW_PATTERNS = [
    "model_index.json",
    "scheduler/*",
    "README.md",
    "LICENSE*",
]
FLUX2_KLEIN_4B_INT8_ALLOW_PATTERNS = [
    "config.json",
    "diffusion_pytorch_model.safetensors",
    "quanto_qmap.json",
    "quantized_flux2.py",
    "text_encoder/*",
    "tokenizer/*",
    "vae/*",
    "README.md",
    "LICENSE*",
    ".gitattributes",
]
QUANTO_QINT8_CONFIG = {
    "quant_method": "quanto",
    "weights_dtype": "int8",
    "modules_to_not_convert": None,
}
TRANSFORMERS_LLM_ALLOW_PATTERNS = [
    "config.json",
    "generation_config.json",
    "model*.safetensors",
    "model.safetensors.index.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer*",
    "vocab.json",
    "README.md",
]


class ModelDownloadError(RuntimeError):
    pass


def is_gated_error(exc: Exception) -> bool:
    message = str(exc)
    return exc.__class__.__name__ == "GatedRepoError" or "gated repo" in message.lower()


def matching_repo_files(repo_id: str, allow_patterns: list[str]) -> list[str]:
    info = HfApi().model_info(repo_id, files_metadata=True)
    files = [
        sibling.rfilename
        for sibling in info.siblings
        if any(fnmatch.fnmatch(sibling.rfilename, pattern) for pattern in allow_patterns)
    ]
    return sorted(files)


def default_llm_path(home: Path, llm_name: str) -> Path:
    model = LLM_MODELS[llm_name]
    if "folder" in model:
        return home / "models" / "llm" / str(model["folder"])
    return home / "models" / "llm" / str(model["file"])


def download_llm(home: Path, llm_name: str, retries: int = 5) -> Path:
    model = LLM_MODELS[llm_name]
    llm_dir = home / "models" / "llm"
    llm_dir.mkdir(parents=True, exist_ok=True)
    if model["backend"] == "transformers":
        model_dir = default_llm_path(home, llm_name)
        model_dir.mkdir(parents=True, exist_ok=True)
        for attempt in range(1, retries + 1):
            try:
                snapshot_download(
                    repo_id=str(model["repo"]),
                    local_dir=model_dir,
                    allow_patterns=TRANSFORMERS_LLM_ALLOW_PATTERNS,
                )
                break
            except Exception as exc:
                if attempt >= retries:
                    raise
                wait_seconds = min(60, 5 * attempt)
                print(
                    f"LLM snapshot interrupted on attempt {attempt}/{retries}: {exc}. "
                    f"Retrying in {wait_seconds}s...",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(wait_seconds)
        return model_dir
    for attempt in range(1, retries + 1):
        try:
            return Path(
                hf_hub_download(
                    repo_id=str(model["repo"]),
                    filename=str(model["file"]),
                    local_dir=llm_dir,
                    etag_timeout=30,
                )
            )
        except Exception as exc:
            if attempt >= retries:
                raise
            wait_seconds = min(60, 5 * attempt)
            print(
                f"LLM file interrupted on attempt {attempt}/{retries}: {model['file']}: {exc}. "
                f"Retrying in {wait_seconds}s...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(wait_seconds)
    raise ModelDownloadError(f"Could not download LLM model: {llm_name}")


def default_image_path(home: Path, backend_name: str) -> Path:
    if backend_name == "flux":
        return home / "models" / "flux1-schnell"
    if backend_name == "flux2-klein":
        return home / "models" / "flux2-klein-9b"
    if backend_name == "flux2-klein-base":
        return home / "models" / "flux2-klein-base-9b"
    if backend_name == "flux2-klein-base-shared-qwen":
        return home / "models" / "flux2-klein-base-9b-fp8"
    if backend_name == "flux2-klein-4b-components":
        return home / "models" / "flux2-klein-4b-components"
    if backend_name == "flux2-klein-4b-int8":
        return home / "models" / "flux2-klein-4b-int8"
    if backend_name == "flux2-klein-layerwise-fp8":
        return home / "models" / "flux2-klein-9b"
    if backend_name == "flux2-klein-fp8":
        return home / "models" / "flux2-klein-9b-fp8"
    if backend_name == "flux2-klein-kv-fp8":
        return home / "models" / "flux2-klein-9b-kv-fp8"
    if backend_name == "flux2-klein-qint8":
        return home / "models" / "flux2-klein-kv-qint8-offload"
    if backend_name == "illustrious-xl-v2":
        return home / "models" / "sdxl" / ILLUSTRIOUS_XL_FILE
    return home / "models" / "sd" / "segmind-tiny-sd"


def default_flux_transformer_path(home: Path) -> Path:
    return home / "models" / "flux1-schnell-transformer-qint8"


def download_sd(home: Path) -> Path:
    sd_dir = default_image_path(home, "sd")
    sd_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=SD_REPO,
        local_dir=sd_dir,
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "text_encoder/*",
            "tokenizer/*",
            "unet/*",
            "vae/*",
            "README.md",
        ],
    )
    return sd_dir


def download_illustrious_xl(home: Path, retries: int = 5) -> Path:
    model_path = default_image_path(home, "illustrious-xl-v2")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    config_dir = model_path.parent / "sdxl-base-config"
    for attempt in range(1, retries + 1):
        try:
            snapshot_download(
                repo_id=SDXL_BASE_CONFIG_REPO,
                local_dir=config_dir,
                allow_patterns=SDXL_BASE_CONFIG_ALLOW_PATTERNS,
                local_dir_use_symlinks=False,
            )
            break
        except Exception as exc:
            if is_gated_error(exc):
                raise ModelDownloadError(
                    f"{SDXL_BASE_CONFIG_REPO} is gated on Hugging Face. Open "
                    f"https://huggingface.co/{SDXL_BASE_CONFIG_REPO}, accept the model terms, "
                    "then run `hf auth login` inside the Napkin Art env and rerun "
                    "`python scripts/download_models.py --skip-llm --image-backend illustrious-xl-v2`."
                ) from exc
            if attempt >= retries:
                raise
            wait_seconds = min(60, 5 * attempt)
            print(
                f"SDXL base config interrupted on attempt {attempt}/{retries}: {exc}. "
                f"Retrying in {wait_seconds}s...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(wait_seconds)
    for attempt in range(1, retries + 1):
        try:
            return Path(
                hf_hub_download(
                    repo_id=ILLUSTRIOUS_XL_REPO,
                    filename=ILLUSTRIOUS_XL_FILE,
                    local_dir=model_path.parent,
                    etag_timeout=30,
                )
            )
        except Exception as exc:
            if is_gated_error(exc):
                raise ModelDownloadError(
                    f"{ILLUSTRIOUS_XL_REPO} is gated on Hugging Face. Open "
                    f"https://huggingface.co/{ILLUSTRIOUS_XL_REPO}, accept the model terms, "
                    "then run `hf auth login` inside the Napkin Art env and rerun "
                    "`python scripts/download_models.py --skip-llm --image-backend illustrious-xl-v2`."
                ) from exc
            if attempt >= retries:
                raise
            wait_seconds = min(60, 5 * attempt)
            print(
                f"Illustrious XL checkpoint interrupted on attempt {attempt}/{retries}: {exc}. "
                f"Retrying in {wait_seconds}s...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(wait_seconds)
    raise ModelDownloadError("Could not download Illustrious XL checkpoint.")


def ensure_quanto_qint8_config(model_dir: Path) -> None:
    config_path = model_dir / "config.json"
    qmap_path = model_dir / "quanto_qmap.json"
    if not config_path.is_file() or not qmap_path.is_file():
        return

    with config_path.open("r", encoding="utf-8-sig") as handle:
        config = json.load(handle)
    if config.get("quantization_config") == QUANTO_QINT8_CONFIG:
        return
    config["quantization_config"] = QUANTO_QINT8_CONFIG
    with config_path.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def download_repo_files(repo_id: str, local_dir: Path, allow_patterns: list[str], label: str, retries: int) -> Path:
    local_dir.mkdir(parents=True, exist_ok=True)
    image_backend_hint = (
        "flux2-klein-qint8"
        if repo_id == FLUX2_KLEIN_QINT8_REPO
        else "flux2-klein-kv-fp8"
        if repo_id == FLUX2_KLEIN_KV_FP8_REPO
        else "flux2-klein-fp8"
        if repo_id == FLUX2_KLEIN_FP8_REPO
        else "flux2-klein-base"
        if repo_id == FLUX2_KLEIN_BASE_REPO
        else "flux2-klein"
        if repo_id == FLUX2_KLEIN_REPO
        else "flux2-klein-4b-int8"
        if repo_id == FLUX2_KLEIN_4B_REPO
        else "flux2-klein-4b-int8"
        if repo_id == FLUX2_KLEIN_4B_INT8_REPO
        else "flux"
    )
    try:
        files = matching_repo_files(repo_id, allow_patterns)
    except Exception as exc:
        if is_gated_error(exc):
            raise ModelDownloadError(
                f"{repo_id} is gated on Hugging Face. Open "
                f"https://huggingface.co/{repo_id}, accept the model terms, "
                "then run `hf auth login` inside the Napkin Art env and rerun "
                f"`python scripts/download_models.py --skip-llm --image-backend {image_backend_hint}`."
            ) from exc
        raise
    for index, filename in enumerate(files, start=1):
        for attempt in range(1, retries + 1):
            try:
                print(f"Downloading {label} file {index}/{len(files)}: {filename}", flush=True)
                hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    local_dir=local_dir,
                    etag_timeout=30,
                )
                break
            except Exception as exc:
                if is_gated_error(exc):
                    raise ModelDownloadError(
                        f"{repo_id} is gated on Hugging Face. Open "
                        f"https://huggingface.co/{repo_id}, accept the model terms, "
                        "then run `hf auth login` inside the Napkin Art env and rerun "
                        f"`python scripts/download_models.py --skip-llm --image-backend {image_backend_hint}`."
                    ) from exc
                if attempt >= retries:
                    raise
                wait_seconds = min(60, 5 * attempt)
                print(
                    f"{label} file interrupted on attempt {attempt}/{retries}: {filename}: {exc}. "
                    f"Retrying in {wait_seconds}s...",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(wait_seconds)
    return local_dir


def download_flux(home: Path, retries: int = 5, transformer: str = "qint8") -> tuple[Path, Path | None]:
    flux_dir = default_image_path(home, "flux")
    if transformer == "none":
        download_repo_files(FLUX_REPO, flux_dir, FLUX_FULL_ALLOW_PATTERNS, "Flux", retries)
        return flux_dir, None

    download_repo_files(FLUX_REPO, flux_dir, FLUX_BASE_ALLOW_PATTERNS, "Flux base", retries)
    transformer_dir = default_flux_transformer_path(home)
    download_repo_files(
        FLUX_QINT8_TRANSFORMER_REPO,
        transformer_dir,
        FLUX_QINT8_TRANSFORMER_ALLOW_PATTERNS,
        "Flux qint8 transformer",
        retries,
    )
    ensure_quanto_qint8_config(transformer_dir)
    return flux_dir, transformer_dir


def download_flux2_klein(home: Path, retries: int = 5) -> Path:
    model_dir = default_image_path(home, "flux2-klein")
    return download_repo_files(
        FLUX2_KLEIN_REPO,
        model_dir,
        FLUX2_KLEIN_ALLOW_PATTERNS,
        "FLUX.2 Klein",
        retries,
    )


def download_flux2_klein_base(home: Path, retries: int = 5) -> tuple[Path, Path]:
    # Base and distilled 9B share the non-transformer components. Reuse those
    # files and download only the undistilled transformer checkpoint.
    component_dir = default_image_path(home, "flux2-klein")
    download_repo_files(
        FLUX2_KLEIN_REPO,
        component_dir,
        FLUX2_KLEIN_COMPONENT_ALLOW_PATTERNS,
        "FLUX.2 Klein components",
        retries,
    )
    model_dir = default_image_path(home, "flux2-klein-base")
    download_repo_files(
        FLUX2_KLEIN_BASE_REPO,
        model_dir,
        FLUX2_KLEIN_BASE_ALLOW_PATTERNS,
        "FLUX.2 Klein Base",
        retries,
    )
    return model_dir, component_dir


def download_flux2_klein_base_shared_qwen(home: Path, retries: int = 5) -> tuple[Path, Path]:
    component_dir = default_image_path(home, "flux2-klein")
    download_repo_files(
        FLUX2_KLEIN_REPO,
        component_dir,
        FLUX2_KLEIN_SHARED_COMPONENT_ALLOW_PATTERNS,
        "FLUX.2 Klein shared components",
        retries,
    )
    download_repo_files(
        FLUX2_KLEIN_REPO,
        component_dir / "qwen_bf16",
        FLUX2_QWEN_BF16_ALLOW_PATTERNS,
        "FLUX.2 Qwen3 8B BF16 encoder",
        retries,
    )
    from pipeline.qwen_fp8_checkpoint import convert_qwen_bf16_to_native_fp8

    bf16_source = component_dir / "qwen_bf16" / "text_encoder"
    fp8_target = component_dir / "qwen_fp8_native" / "text_encoder"
    conversion = convert_qwen_bf16_to_native_fp8(bf16_source, fp8_target)
    print(
        "Converted shared Qwen to persisted native FP8: "
        f"{conversion.fp8_linears} linears, {conversion.output_bytes / 1024**3:.2f} GiB"
    )
    if (component_dir / "qwen_bf16").is_dir():
        shutil.rmtree(component_dir / "qwen_bf16")
    model_dir = default_image_path(home, "flux2-klein-base-shared-qwen")
    download_repo_files(
        FLUX2_KLEIN_BASE_FP8_REPO,
        model_dir,
        FLUX2_KLEIN_BASE_FP8_ALLOW_PATTERNS,
        "FLUX.2 Klein Base FP8",
        retries,
    )
    return model_dir, component_dir


def download_flux2_klein_fp8(home: Path, retries: int = 5, kv: bool = False) -> Path:
    backend_name = "flux2-klein-kv-fp8" if kv else "flux2-klein-fp8"
    repo_id = FLUX2_KLEIN_KV_FP8_REPO if kv else FLUX2_KLEIN_FP8_REPO
    component_dir = default_image_path(home, "flux2-klein")
    download_repo_files(
        FLUX2_KLEIN_REPO,
        component_dir,
        FLUX2_KLEIN_COMPONENT_ALLOW_PATTERNS,
        "FLUX.2 Klein components",
        retries,
    )
    model_dir = default_image_path(home, backend_name)
    return download_repo_files(
        repo_id,
        model_dir,
        FLUX2_KLEIN_FP8_ALLOW_PATTERNS,
        "FLUX.2 Klein KV FP8" if kv else "FLUX.2 Klein FP8",
        retries,
    )


def download_flux2_klein_qint8(home: Path, retries: int = 5) -> Path:
    model_dir = default_image_path(home, "flux2-klein-qint8")
    return download_repo_files(
        FLUX2_KLEIN_QINT8_REPO,
        model_dir,
        FLUX2_KLEIN_QINT8_ALLOW_PATTERNS,
        "FLUX.2 Klein qint8",
        retries,
    )


def download_flux2_klein_4b_int8(home: Path, retries: int = 5) -> tuple[Path, Path]:
    component_dir = default_image_path(home, "flux2-klein-4b-components")
    download_repo_files(
        FLUX2_KLEIN_4B_REPO,
        component_dir,
        FLUX2_KLEIN_4B_COMPONENT_ALLOW_PATTERNS,
        "FLUX.2 Klein 4B components",
        retries,
    )
    model_dir = default_image_path(home, "flux2-klein-4b-int8")
    download_repo_files(
        FLUX2_KLEIN_4B_INT8_REPO,
        model_dir,
        FLUX2_KLEIN_4B_INT8_ALLOW_PATTERNS,
        "FLUX.2 Klein 4B int8",
        retries,
    )
    return model_dir, component_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Download local models for Napkin Art.")
    parser.add_argument(
        "--llm",
        choices=sorted(LLM_MODELS),
        default="qwen2.5-0.5b-q2",
        help="Separate LLM to download and write into models.json; ignored by the default shared-Qwen backend.",
    )
    parser.add_argument(
        "--image-backend",
        choices=[
            "sd",
            "flux",
            "flux2-klein",
            "flux2-klein-base",
            "flux2-klein-base-shared-qwen",
            "flux2-klein-layerwise-fp8",
            "flux2-klein-fp8",
            "flux2-klein-kv-fp8",
            "flux2-klein-qint8",
            "flux2-klein-4b-int8",
            "illustrious-xl-v2",
        ],
        default="flux2-klein-base-shared-qwen",
        help="Image backend to download and write into models.json (default: resident shared-Qwen FLUX.2 Base FP8).",
    )
    parser.add_argument(
        "--flux-transformer",
        choices=["qint8", "none"],
        default="qint8",
        help="Flux transformer variant. qint8 is the practical local default; none downloads the full BF16 transformer.",
    )
    parser.add_argument("--skip-llm", action="store_true", help="Do not download the LLM.")
    parser.add_argument("--skip-image", action="store_true", help="Do not download the image model.")
    parser.add_argument("--skip-sd", action="store_true", help="Deprecated alias for --skip-image.")
    parser.add_argument("--retries", type=int, default=5, help="Retry count for large snapshot downloads.")
    args = parser.parse_args()

    home = napkin_art_home()
    home.mkdir(parents=True, exist_ok=True)
    config = load_global_config()
    llm_path = default_llm_path(home, args.llm)
    image_path = default_image_path(home, args.image_backend)
    flux_transformer_path: Path | None = default_flux_transformer_path(home) if args.image_backend == "flux" else None
    skip_image = args.skip_image or args.skip_sd
    shared_qwen_pipeline = args.image_backend in {
        "flux2-klein-base-shared-qwen",
        "flux2-klein-4b-int8",
    }

    try:
        if not args.skip_llm and not shared_qwen_pipeline:
            model = LLM_MODELS[args.llm]
            model_item = model.get("file", model.get("folder", "snapshot"))
            print(f"Downloading LLM: {model['repo']}/{model_item}")
            llm_path = download_llm(home, args.llm, retries=max(1, args.retries))
            print(f"LLM path: {llm_path}")

        if not skip_image:
            if args.image_backend == "flux":
                print(f"Downloading Flux model: {FLUX_REPO}")
                image_path, flux_transformer_path = download_flux(
                    home,
                    retries=max(1, args.retries),
                    transformer=args.flux_transformer,
                )
                print(f"Flux path: {image_path}")
                if flux_transformer_path is not None:
                    print(f"Flux qint8 transformer path: {flux_transformer_path}")
            elif args.image_backend == "flux2-klein":
                print(f"Downloading FLUX.2 Klein model: {FLUX2_KLEIN_REPO}")
                image_path = download_flux2_klein(home, retries=max(1, args.retries))
                flux_transformer_path = None
                print(f"FLUX.2 Klein path: {image_path}")
            elif args.image_backend == "flux2-klein-base-shared-qwen":
                print(f"Downloading FLUX.2 Klein Base FP8 model: {FLUX2_KLEIN_BASE_FP8_REPO}")
                print(f"Downloading official Qwen3 8B BF16 source for native FP8 conversion: {FLUX2_KLEIN_REPO}")
                image_path, flux_transformer_path = download_flux2_klein_base_shared_qwen(
                    home,
                    retries=max(1, args.retries),
                )
                print(f"FLUX.2 Klein Base FP8 path: {image_path}")
                print(f"FLUX.2 Klein component path: {flux_transformer_path}")
            elif args.image_backend == "flux2-klein-base":
                print(f"Downloading FLUX.2 Klein Base model: {FLUX2_KLEIN_BASE_REPO}")
                image_path, flux_transformer_path = download_flux2_klein_base(
                    home,
                    retries=max(1, args.retries),
                )
                print(f"FLUX.2 Klein Base path: {image_path}")
                print(f"FLUX.2 Klein component path: {flux_transformer_path}")
            elif args.image_backend == "flux2-klein-layerwise-fp8":
                print(f"Downloading FLUX.2 Klein model for layerwise FP8: {FLUX2_KLEIN_REPO}")
                image_path = download_flux2_klein(home, retries=max(1, args.retries))
                flux_transformer_path = None
                print(f"FLUX.2 Klein layerwise FP8 path: {image_path}")
            elif args.image_backend == "flux2-klein-fp8":
                print(f"Downloading FLUX.2 Klein FP8 model: {FLUX2_KLEIN_FP8_REPO}")
                image_path = download_flux2_klein_fp8(home, retries=max(1, args.retries), kv=False)
                flux_transformer_path = None
                print(f"FLUX.2 Klein FP8 path: {image_path}")
            elif args.image_backend == "flux2-klein-kv-fp8":
                print(f"Downloading FLUX.2 Klein KV FP8 model: {FLUX2_KLEIN_KV_FP8_REPO}")
                image_path = download_flux2_klein_fp8(home, retries=max(1, args.retries), kv=True)
                flux_transformer_path = None
                print(f"FLUX.2 Klein KV FP8 path: {image_path}")
            elif args.image_backend == "flux2-klein-qint8":
                print(f"Downloading FLUX.2 Klein qint8 model: {FLUX2_KLEIN_QINT8_REPO}")
                image_path = download_flux2_klein_qint8(home, retries=max(1, args.retries))
                flux_transformer_path = None
                print(f"FLUX.2 Klein qint8 path: {image_path}")
            elif args.image_backend == "flux2-klein-4b-int8":
                print(f"Downloading FLUX.2 Klein 4B int8 model: {FLUX2_KLEIN_4B_INT8_REPO}")
                image_path, flux_transformer_path = download_flux2_klein_4b_int8(
                    home,
                    retries=max(1, args.retries),
                )
                print(f"FLUX.2 Klein 4B int8 path: {image_path}")
                print(f"FLUX.2 Klein 4B component path: {flux_transformer_path}")
            elif args.image_backend == "illustrious-xl-v2":
                print(f"Downloading Illustrious XL model: {ILLUSTRIOUS_XL_REPO}/{ILLUSTRIOUS_XL_FILE}")
                image_path = download_illustrious_xl(home, retries=max(1, args.retries))
                flux_transformer_path = None
                print(f"Illustrious XL path: {image_path}")
            else:
                print(f"Downloading SD model: {SD_REPO}")
                image_path = download_sd(home)
                print(f"SD path: {image_path}")
    except ModelDownloadError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not args.skip_llm and not shared_qwen_pipeline:
        model = LLM_MODELS[args.llm]
        config.llm = LlmConfig(
            backend=str(model["backend"]),
            model_path=str(llm_path),
            n_ctx=int(model["n_ctx"]),
            n_gpu_layers=int(model["n_gpu_layers"]),
        )
    if not skip_image:
        backend_type = {
            "sd": "sd_local",
            "flux": "flux_local",
            "flux2-klein": "flux2_klein_local",
            "flux2-klein-base": "flux2_klein_base_local",
            "flux2-klein-base-shared-qwen": SHARED_FLUX2_QWEN_IMAGE_BACKEND,
            "flux2-klein-layerwise-fp8": "flux2_klein_layerwise_fp8_local",
            "flux2-klein-fp8": "flux2_klein_fp8_local",
            "flux2-klein-kv-fp8": "flux2_klein_kv_fp8_local",
            "flux2-klein-qint8": "flux2_klein_qint8_local",
            "flux2-klein-4b-int8": SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND,
            "illustrious-xl-v2": "sdxl_local",
        }[args.image_backend]
        config.image_backend = ImageBackendConfig(
            type=backend_type,
            model_path=str(image_path),
            transformer_path=str(flux_transformer_path)
            if args.image_backend in {
                "flux",
                "flux2-klein-base",
                "flux2-klein-base-shared-qwen",
                "flux2-klein-4b-int8",
            }
            and flux_transformer_path
            else None,
        )
        if shared_qwen_pipeline:
            qwen_component_path = (
                image_path if args.image_backend == "flux2-klein-4b-int8" else flux_transformer_path
            )
            if qwen_component_path is None:
                raise RuntimeError("Shared Qwen pipeline did not resolve its FLUX.2 Qwen component folder.")
            config.llm = LlmConfig(
                backend=SHARED_FLUX2_QWEN_LLM_BACKEND,
                model_path=str(qwen_component_path),
                n_ctx=4096 if args.image_backend == "flux2-klein-4b-int8" else 16384,
                n_gpu_layers=-1,
            )
    pipeline = find_generation_pipeline_preset(config.llm, config.image_backend)
    config.pipeline_key = pipeline.key if pipeline is not None else None
    save_global_config(config)
    print(f"Wrote config: {home / 'models.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
