from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


SUPPORTED_WINDOWS_ROCM_GPUS = {
    "AMD Radeon RX 9070",
    "AMD Radeon RX 9070 XT",
    "AMD Radeon AI PRO R9700",
    "AMD Radeon RX 9060 XT",
    "AMD Radeon RX 7900 XTX",
    "AMD Radeon PRO W7900",
    "AMD Radeon PRO W7900 Dual Slot",
    "AMD Radeon RX 7700",
}


@dataclass
class RocmCheck:
    gpu_names: list[str]
    supported_gpu: bool
    hipcc: str | None
    hipconfig: str | None
    rocminfo: str | None
    cmake: str | None
    ninja: str | None
    cl: str | None
    torch_version: str | None
    torch_hip: str | None
    torch_cuda_available: bool | None


def _gpu_names() -> list[str]:
    try:
        result = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def run_check() -> RocmCheck:
    torch_version = None
    torch_hip = None
    torch_cuda_available = None
    if importlib.util.find_spec("torch"):
        import torch

        torch_version = torch.__version__
        torch_hip = getattr(torch.version, "hip", None)
        torch_cuda_available = torch.cuda.is_available()

    gpu_names = _gpu_names()
    return RocmCheck(
        gpu_names=gpu_names,
        supported_gpu=any(any(supported in name for supported in SUPPORTED_WINDOWS_ROCM_GPUS) for name in gpu_names),
        hipcc=shutil.which("hipcc"),
        hipconfig=shutil.which("hipconfig"),
        rocminfo=shutil.which("rocminfo"),
        cmake=shutil.which("cmake"),
        ninja=shutil.which("ninja"),
        cl=shutil.which("cl"),
        torch_version=torch_version,
        torch_hip=torch_hip,
        torch_cuda_available=torch_cuda_available,
    )


def main() -> int:
    check = run_check()
    print("Napkin Art ROCm preflight")
    print(f"GPUs: {', '.join(check.gpu_names) or 'none detected'}")
    print(f"Windows ROCm PyTorch supported GPU: {check.supported_gpu}")
    print(f"hipcc: {check.hipcc or 'not found'}")
    print(f"hipconfig: {check.hipconfig or 'not found'}")
    print(f"rocminfo: {check.rocminfo or 'not found'}")
    print(f"cmake: {check.cmake or 'not found'}")
    print(f"ninja: {check.ninja or 'not found'}")
    print(f"MSVC cl: {check.cl or 'not found'}")
    print(f"torch: {check.torch_version or 'not installed'}")
    print(f"torch.version.hip: {check.torch_hip or 'none'}")
    print(f"torch.cuda.is_available(): {check.torch_cuda_available}")

    if not check.supported_gpu:
        print()
        print("This GPU is not in AMD's current Windows ROCm PyTorch support matrix.")
        return 2
    if not check.torch_hip or not check.torch_cuda_available:
        print()
        print("ROCm PyTorch is not active in this Python environment.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
