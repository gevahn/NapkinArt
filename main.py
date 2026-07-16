from __future__ import annotations

import argparse
import importlib
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


DEPENDENCIES: tuple[tuple[str, str], ...] = (
    ("torch", "torch"),
    ("diffusers", "diffusers"),
    ("llama_cpp", "llama-cpp-python"),
    ("huggingface_hub", "huggingface-hub"),
    ("transformers", "transformers"),
    ("accelerate", "accelerate"),
    ("safetensors", "safetensors"),
    ("optimum.quanto", "optimum-quanto"),
    ("sentencepiece", "sentencepiece"),
    ("google.protobuf", "protobuf"),
    ("imgui_bundle", "imgui-bundle"),
    ("PIL", "Pillow"),
    ("reportlab", "reportlab"),
)


def _dependency_version(module_name: str, package_name: str) -> str:
    module = importlib.import_module(module_name)
    module_version = getattr(module, "__version__", None)
    if module_version:
        return str(module_version)
    try:
        return version(package_name)
    except PackageNotFoundError:
        return "installed, version unknown"


def run_smoke_test() -> int:
    missing: list[str] = []
    print("Napkin Art dependency smoke test")
    for module_name, package_name in DEPENDENCIES:
        try:
            dep_version = _dependency_version(module_name, package_name)
        except Exception as exc:  # pragma: no cover - depends on local environment
            missing.append(f"{package_name}: {exc}")
            print(f"- {package_name}: missing ({exc})")
        else:
            print(f"- {package_name}: {dep_version}")

    if missing:
        print()
        print("Install the platform requirements file listed in BUILD.md, then rerun.")
        return 1

    print()
    print("All major dependencies imported successfully.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch Napkin Art.")
    parser.add_argument("--project", type=Path, default=None, help="Project folder to open.")
    parser.add_argument("--smoke", action="store_true", help="Run dependency import smoke test and exit.")
    args = parser.parse_args(argv)

    if args.smoke:
        return run_smoke_test()

    from ui.app import run

    run(args.project)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
