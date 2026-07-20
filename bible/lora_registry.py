from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._json import read_json, write_json


ALLOWED_LORA_SCOPES = frozenset({"style", "subject", "character"})
PEFT_CONFIG_NAME = "adapter_config.json"
PEFT_WEIGHT_NAMES = ("adapter_model.safetensors", "adapter_model.bin")
FLUX2_BACKENDS = frozenset(
    {
        "flux2_klein_local",
        "flux2_klein_base_local",
        "flux2_klein_base_shared_qwen_local",
        "flux2_klein_layerwise_fp8_local",
        "flux2_klein_fp8_local",
        "flux2_klein_kv_fp8_local",
        "flux2_klein_qint8_local",
        "flux2_klein_4b_int8_local",
        "flux2_klein_4b_int8_shared_qwen_local",
    }
)
FLUX_BACKENDS = frozenset({"flux_local"})
SD_BACKENDS = frozenset({"sd_local", "sdxl_local"})
DEFAULT_LORA_STRENGTH = 0.8
MIN_LORA_STRENGTH = 0.0
MAX_LORA_STRENGTH = 2.0


class LoraCompatibilityError(ValueError):
    pass


def validate_lora_strength(value: float) -> float:
    strength = float(value)
    if not math.isfinite(strength) or not MIN_LORA_STRENGTH <= strength <= MAX_LORA_STRENGTH:
        raise ValueError(
            f"LoRA strength must be between {MIN_LORA_STRENGTH:.2f} and {MAX_LORA_STRENGTH:.2f}."
        )
    return strength


@dataclass
class LoraEntry:
    id: str
    display_name: str
    sha256: str
    scope: str
    trigger_word: str = ""
    character_bible_id: str | None = None
    description: str = ""
    best_for: list[str] = field(default_factory=list)
    recommended_weight: float = DEFAULT_LORA_STRENGTH
    negative_additions: list[str] = field(default_factory=list)
    conflicts_with: list[str] = field(default_factory=list)
    civitai_url: str | None = None
    huggingface_repo: str | None = None
    trained_locally: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoraEntry":
        return cls(
            id=str(data.get("id", "")),
            display_name=str(data.get("display_name", data.get("id", ""))),
            sha256=str(data.get("sha256", "")),
            scope=str(data.get("scope", "")),
            trigger_word=str(data.get("trigger_word", "")),
            character_bible_id=data.get("character_bible_id"),
            description=str(data.get("description", "")),
            best_for=list(data.get("best_for", [])),
            recommended_weight=float(data.get("recommended_weight", DEFAULT_LORA_STRENGTH)),
            negative_additions=list(data.get("negative_additions", [])),
            conflicts_with=list(data.get("conflicts_with", [])),
            civitai_url=data.get("civitai_url"),
            huggingface_repo=data.get("huggingface_repo"),
            trained_locally=bool(data.get("trained_locally", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "sha256": self.sha256,
            "scope": self.scope,
            "trigger_word": self.trigger_word,
            "character_bible_id": self.character_bible_id,
            "description": self.description,
            "best_for": self.best_for,
            "recommended_weight": self.recommended_weight,
            "negative_additions": self.negative_additions,
            "conflicts_with": self.conflicts_with,
            "civitai_url": self.civitai_url,
            "huggingface_repo": self.huggingface_repo,
            "trained_locally": self.trained_locally,
        }


@dataclass
class LoraInspection:
    path: str
    sha256: str
    tensor_count: int
    metadata: dict[str, str] = field(default_factory=dict)
    adapter_type: str = "unknown"
    target_family: str = "unknown"
    supported_by_diffusers: bool = False
    message: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoraInspection":
        return cls(
            path=str(data.get("path", "")),
            sha256=str(data.get("sha256", "")),
            tensor_count=int(data.get("tensor_count", 0)),
            metadata={str(key): str(value) for key, value in dict(data.get("metadata", {})).items()},
            adapter_type=str(data.get("adapter_type", "unknown")),
            target_family=str(data.get("target_family", "unknown")),
            supported_by_diffusers=bool(data.get("supported_by_diffusers", False)),
            message=str(data.get("message", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "tensor_count": self.tensor_count,
            "metadata": self.metadata,
            "adapter_type": self.adapter_type,
            "target_family": self.target_family,
            "supported_by_diffusers": self.supported_by_diffusers,
            "message": self.message,
        }


@dataclass(frozen=True)
class LoraSource:
    path: Path
    kind: str
    weight_path: Path
    config_path: Path | None = None


def registry_path(project_folder: Path) -> Path:
    return Path(project_folder) / "loras" / "registry.json"


def load_registry(project_folder: Path) -> dict[str, LoraEntry]:
    data = read_json(registry_path(project_folder), default={})
    return {key: LoraEntry.from_dict(value) for key, value in data.items()}


def save_registry(registry: dict[str, LoraEntry], project_folder: Path) -> None:
    payload = {
        key: value.to_dict() if isinstance(value, LoraEntry) else LoraEntry.from_dict(value).to_dict()
        for key, value in registry.items()
    }
    write_json(registry_path(project_folder), payload)


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_lora_library_path() -> Path:
    from models.config import napkin_art_home

    return napkin_art_home() / "lora_library"


def _same_path(left: Path, right: Path) -> bool:
    try:
        return left.resolve() == right.resolve()
    except OSError:
        return False


def _peft_weight_path(folder: Path) -> Path | None:
    for name in PEFT_WEIGHT_NAMES:
        path = folder / name
        if path.is_file():
            return path
    return None


def _is_peft_adapter_dir(path: Path) -> bool:
    return path.is_dir() and (path / PEFT_CONFIG_NAME).is_file()


def resolve_lora_source(path: Path) -> LoraSource:
    path = Path(path).expanduser()
    if path.is_dir():
        config_path = path / PEFT_CONFIG_NAME
        if not config_path.is_file():
            raise ValueError(f"LoRA folder is not a PEFT adapter: missing {PEFT_CONFIG_NAME} in {path}")
        weight_path = _peft_weight_path(path)
        if weight_path is None:
            names = " or ".join(PEFT_WEIGHT_NAMES)
            raise ValueError(f"PEFT LoRA folder is incomplete: {path} is missing {names}")
        return LoraSource(path=path, kind="peft", weight_path=weight_path, config_path=config_path)

    if path.suffix.lower() == ".safetensors":
        if not path.is_file():
            raise FileNotFoundError(f"LoRA file not found: {path}")
        return LoraSource(path=path, kind="safetensors", weight_path=path)

    if not path.exists():
        raise FileNotFoundError(f"LoRA source not found: {path}")
    raise ValueError("LoRA source must be a .safetensors file or a PEFT adapter folder")


def require_safetensors(path: Path) -> Path:
    path = Path(path)
    if path.suffix.lower() != ".safetensors":
        raise ValueError("LoRA files must use the .safetensors format")
    if not path.is_file():
        raise FileNotFoundError(f"LoRA file not found: {path}")
    return path


def _hash_file_into(digest: "hashlib._Hash", path: Path, label: str) -> None:
    digest.update(label.replace("\\", "/").encode("utf-8"))
    digest.update(b"\0")
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    digest.update(b"\0")


def compute_lora_source_sha256(path: Path) -> str:
    source = resolve_lora_source(path)
    if source.kind == "safetensors":
        return compute_sha256(source.weight_path)

    digest = hashlib.sha256()
    assert source.config_path is not None
    _hash_file_into(digest, source.config_path, PEFT_CONFIG_NAME)
    _hash_file_into(digest, source.weight_path, source.weight_path.name)
    return digest.hexdigest()


def _library_lora_candidates(library: Path) -> list[Path]:
    if not library.exists():
        return []
    candidates: list[Path] = []
    for path in library.iterdir():
        if path.is_file() and path.suffix.lower() == ".safetensors":
            candidates.append(path)
        elif _is_peft_adapter_dir(path):
            candidates.append(path)
    return candidates


def resolve_lora_weight_path(entry: LoraEntry, lora_library: Path | None = None) -> Path | None:
    library = Path(lora_library) if lora_library is not None else default_lora_library_path()
    if not library.exists():
        return None

    display_slug = entry.display_name.lower().replace(" ", "_")
    preferred_names = {
        entry.id,
        display_slug,
        f"{entry.id}.safetensors",
        f"{display_slug}.safetensors",
    }
    all_candidates = _library_lora_candidates(library)
    candidates = [path for path in all_candidates if path.name in preferred_names]
    candidates.extend(path for path in all_candidates if path not in candidates)
    for path in candidates:
        try:
            if compute_lora_source_sha256(path) == entry.sha256:
                return path
        except (OSError, ValueError):
            continue
    return None


def _json_metadata_value(metadata: dict[str, str], key: str) -> dict[str, Any]:
    value = metadata.get(key)
    if not value:
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _target_family_from_metadata(metadata: dict[str, str], keys: list[str]) -> str:
    base_hint = " ".join(
        str(part or "")
        for part in (
            metadata.get("ss_base_model_version"),
            metadata.get("base_model"),
            metadata.get("base_model_name"),
            metadata.get("base_model_name_or_path"),
            metadata.get("modelspec.architecture"),
            metadata.get("ss_network_module"),
            metadata.get("ss_sd_model_name"),
            metadata.get("model"),
            metadata.get("name"),
        )
    ).lower()
    software = _json_metadata_value(metadata, "software")
    software_hint = " ".join(str(value or "") for value in software.values()).lower()
    hints = f"{base_hint} {software_hint}"
    if (
        "flux2_klein" in hints
        or "flux_2_klein" in hints
        or "flux-2-klein" in hints
        or "flux.2" in hints
        or "flux 2" in hints
        or "flux2" in hints
        or "flux_2" in hints
        or "flux-2" in hints
    ):
        return "flux2_klein"
    if "krea2" in hints or "krea-2" in hints:
        return "krea2"
    if "sdxl" in hints or "stable-diffusion-xl" in hints:
        return "sdxl"
    if "sd15" in hints or "sd1.5" in hints or "stable-diffusion-v1" in hints:
        return "sd1"
    if "flux" in hints:
        return "flux"
    if any(
        key.startswith("lora_unet_double_blocks_")
        or key.startswith("lora_unet_single_blocks_")
        or key.startswith("base_model.model.diffusion_model.")
        for key in keys
    ):
        return "flux2_klein"
    if any(key.startswith("lora_unet_") or key.startswith("unet.") for key in keys):
        return "sd"
    if any(key.startswith("diffusion_model.") or key.startswith("transformer.") for key in keys):
        return "unknown"
    return "unknown"


def _adapter_type_from_keys(keys: list[str]) -> str:
    has_lora = any(
        marker in key
        for key in keys
        for marker in (".lora_down.", ".lora_up.", ".lora_A.", ".lora_B.", "lora_down", "lora_up", "lora_A", "lora_B")
    )
    has_lokr = any(".lokr_" in key or "lokr_" in key for key in keys)
    has_loha = any(".hada_" in key or "hada_" in key for key in keys)
    if has_lora:
        return "lora"
    if has_lokr:
        return "lokr"
    if has_loha:
        return "loha"
    return "unknown"


def _metadata_string(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True)
    return str(value)


def _read_safetensors_lora(path: Path) -> tuple[list[str], dict[str, str]]:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError("The safetensors package is required to inspect LoRA files.") from exc

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        raw_metadata = handle.metadata() or {}
    return keys, {str(key): str(value) for key, value in raw_metadata.items()}


def _read_torch_state_keys(path: Path) -> list[str]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to inspect PEFT adapter_model.bin files.") from exc

    try:
        state = torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(str(path), map_location="cpu")

    if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"PEFT adapter weights are not a state dict: {path}")
    return [str(key) for key in state.keys()]


def _read_peft_config(path: Path) -> dict[str, Any]:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"PEFT {PEFT_CONFIG_NAME} is not valid JSON: {path}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"PEFT {PEFT_CONFIG_NAME} must contain a JSON object: {path}")
    return parsed


def _inspect_peft_lora(source: LoraSource) -> LoraInspection:
    assert source.config_path is not None
    config = _read_peft_config(source.config_path)
    if source.weight_path.suffix.lower() == ".safetensors":
        keys, tensor_metadata = _read_safetensors_lora(source.weight_path)
    else:
        keys = _read_torch_state_keys(source.weight_path)
        tensor_metadata = {}
    if not keys:
        raise ValueError(f"PEFT adapter weights contain no tensors: {source.weight_path}")

    metadata = dict(tensor_metadata)
    metadata.update({str(key): _metadata_string(value) for key, value in config.items()})
    metadata["adapter_format"] = "peft"
    metadata["adapter_weight_file"] = source.weight_path.name

    peft_type = str(config.get("peft_type", "")).strip().lower()
    adapter_type = "lora" if peft_type == "lora" else _adapter_type_from_keys(keys)
    target_family = _target_family_from_metadata(metadata, keys)
    if adapter_type == "lora":
        supported = True
        message = "PEFT LoRA adapter folder"
    elif peft_type:
        supported = False
        message = f"PEFT adapter type '{peft_type}' is not currently supported"
    else:
        supported = False
        message = "PEFT folder does not declare a recognizable adapter type"

    return LoraInspection(
        path=str(source.path),
        sha256=compute_lora_source_sha256(source.path),
        tensor_count=len(keys),
        metadata=metadata,
        adapter_type=adapter_type,
        target_family=target_family,
        supported_by_diffusers=supported,
        message=message,
    )


def inspect_lora_file(path: Path) -> LoraInspection:
    source = resolve_lora_source(path)
    if source.kind == "peft":
        return _inspect_peft_lora(source)

    keys, metadata = _read_safetensors_lora(source.weight_path)
    adapter_type = _adapter_type_from_keys(keys)
    target_family = _target_family_from_metadata(metadata, keys)
    supported = adapter_type == "lora"
    if adapter_type == "lora":
        message = "ordinary LoRA tensors"
    elif adapter_type == "lokr":
        message = "LoKR tensors are not accepted by Diffusers' LoRA loader"
    elif adapter_type == "loha":
        message = "LoHA tensors are not accepted by Diffusers' LoRA loader"
    else:
        message = "no recognizable LoRA tensor pairs found"
    return LoraInspection(
        path=str(source.path),
        sha256=compute_sha256(source.weight_path),
        tensor_count=len(keys),
        metadata=metadata,
        adapter_type=adapter_type,
        target_family=target_family,
        supported_by_diffusers=supported,
        message=message,
    )


def backend_lora_family(backend_type: str) -> str:
    if backend_type in FLUX2_BACKENDS:
        return "flux2_klein"
    if backend_type in FLUX_BACKENDS:
        return "flux"
    if backend_type in SD_BACKENDS:
        return "sd"
    return "unknown"


def lora_compatibility_message(inspection: LoraInspection, backend_type: str) -> tuple[bool, str]:
    backend_family = backend_lora_family(backend_type)
    target = inspection.target_family
    if backend_family == "unknown":
        return False, f"image backend '{backend_type}' does not expose a known LoRA loader"
    if inspection.adapter_type == "lokr":
        if backend_family == "flux2_klein" and target == "flux2_klein":
            return True, "compatible with FLUX.2 Klein via Napkin Art LoKR loader"
        if target != "unknown" and target != backend_family:
            return False, f"targets {target}, but current backend is {backend_family}"
        return False, inspection.message
    if not inspection.supported_by_diffusers:
        return False, inspection.message

    if target == "unknown":
        return True, "format looks loadable; base model family is unknown, final check happens in Diffusers"
    if backend_family == "flux2_klein" and target == "flux2_klein":
        return True, "compatible with FLUX.2 Klein"
    if backend_family == "flux" and target == "flux":
        return True, "compatible with FLUX"
    if backend_family == "sd" and target in {"sd", "sdxl", "sd1"}:
        return True, "compatible with Stable Diffusion"
    return False, f"targets {target}, but current backend is {backend_family}"


def lora_applies_to_scene(entry: LoraEntry, entity_ids: list[str] | None) -> bool:
    """Return whether a registry entry can affect a scene with these entities."""
    if entry.scope != "character":
        return True
    if not entry.character_bible_id:
        return True
    return entry.character_bible_id in set(entity_ids or [])


def active_loras_for_scene(
    project_folder: Path,
    enabled_ids: list[str],
    entity_ids: list[str] | None = None,
    backend_type: str = "",
    lora_library: Path | None = None,
    strict: bool = True,
) -> tuple[list[dict[str, Any]], list[str]]:
    registry = load_registry(project_folder)
    active: list[dict[str, Any]] = []
    errors: list[str] = []
    seen: set[str] = set()
    seen_weight_hashes: set[str] = set()
    for entry_id in enabled_ids:
        if entry_id in seen:
            continue
        seen.add(entry_id)
        entry = registry.get(entry_id)
        if entry is None:
            errors.append(f"LoRA '{entry_id}' is enabled but missing from the project registry.")
            continue
        if not lora_applies_to_scene(entry, entity_ids):
            continue
        path = resolve_lora_weight_path(entry, lora_library=lora_library)
        if path is None:
            errors.append(f"LoRA '{entry.display_name}' weight file is missing from the local library.")
            continue
        try:
            inspection = inspect_lora_file(path)
        except Exception as exc:
            errors.append(f"LoRA '{entry.display_name}' could not be inspected: {exc}")
            continue
        if inspection.sha256 != entry.sha256:
            errors.append(f"LoRA '{entry.display_name}' hash changed; expected {entry.sha256[:12]}.")
            continue
        compatible, message = lora_compatibility_message(inspection, backend_type)
        if not compatible:
            errors.append(f"LoRA '{entry.display_name}' is not compatible: {message}.")
            continue
        if inspection.sha256 in seen_weight_hashes:
            continue
        seen_weight_hashes.add(inspection.sha256)
        active.append(
            {
                "id": entry.id,
                "display_name": entry.display_name,
                "path": str(path),
                "sha256": entry.sha256,
                "weight": entry.recommended_weight,
                "scope": entry.scope,
                "trigger_word": entry.trigger_word,
                "target_family": inspection.target_family,
                "adapter_type": inspection.adapter_type,
            }
        )

    if strict and errors:
        raise LoraCompatibilityError(" ".join(errors))
    return active, errors


def normalize_lora_scope(scope: str) -> str:
    normalized = str(scope or "").strip().lower()
    if normalized not in ALLOWED_LORA_SCOPES:
        allowed = ", ".join(sorted(ALLOWED_LORA_SCOPES))
        raise ValueError(f"LoRA scope must be one of: {allowed}")
    return normalized


def lora_entry_id(label: str, existing: set[str] | None = None) -> str:
    existing = existing or set()
    base = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_") or "lora"
    candidate = base
    suffix = 2
    while candidate in existing:
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


def register_lora_file(
    project_folder: Path,
    source_path: Path,
    scope: str,
    display_name: str | None = None,
    trigger_word: str = "",
    description: str = "",
    character_bible_id: str | None = None,
    copy_to: Path | None = None,
    recommended_weight: float = DEFAULT_LORA_STRENGTH,
) -> LoraEntry:
    source = resolve_lora_source(source_path)
    scope = normalize_lora_scope(scope)
    recommended_weight = validate_lora_strength(recommended_weight)
    registry = load_registry(project_folder)
    display = display_name or source.path.stem.replace("_", " ").strip().title()
    entry_id = lora_entry_id(display, set(registry))
    target_path = source.path
    if copy_to is not None:
        copy_to = Path(copy_to)
        copy_to.mkdir(parents=True, exist_ok=True)
        if source.kind == "peft":
            target_path = copy_to / entry_id
            suffix = 2
            while target_path.exists() and not _same_path(source.path, target_path):
                target_path = copy_to / f"{entry_id}_{suffix}"
                suffix += 1
            if not _same_path(source.path, target_path):
                shutil.copytree(source.path, target_path)
        else:
            target_path = copy_to / source.path.name
            if not _same_path(source.path, target_path):
                shutil.copy2(source.path, target_path)

    entry = LoraEntry(
        id=entry_id,
        display_name=display,
        sha256=compute_lora_source_sha256(target_path),
        scope=scope,
        trigger_word=trigger_word,
        character_bible_id=character_bible_id,
        description=description,
        recommended_weight=recommended_weight,
        trained_locally=True,
    )
    registry[entry_id] = entry
    save_registry(registry, project_folder)
    return entry
