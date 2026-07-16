from __future__ import annotations

import argparse
import concurrent.futures
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_PYTHON = Path.home() / ".napkin-art" / "env" / "Scripts" / "python.exe"
DEFAULT_DOWNLOAD_DIR = Path.home() / ".napkin-art" / "downloads" / "rocm-7.2.1"
BASE_URL = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1"


@dataclass(frozen=True)
class Artifact:
    filename: str
    size: int
    url: str


ARTIFACTS = [
    Artifact(
        "rocm_sdk_core-7.2.1-py3-none-win_amd64.whl",
        644_793_492,
        f"{BASE_URL}/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl",
    ),
    Artifact(
        "rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl",
        232_840_013,
        f"{BASE_URL}/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl",
    ),
    Artifact(
        "rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl",
        489_964_648,
        f"{BASE_URL}/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl",
    ),
    Artifact("rocm-7.2.1.tar.gz", 15_940, f"{BASE_URL}/rocm-7.2.1.tar.gz"),
    Artifact(
        "torch-2.9.1+rocm7.2.1-cp312-cp312-win_amd64.whl",
        821_065_907,
        f"{BASE_URL}/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
    ),
    Artifact(
        "torchaudio-2.9.1+rocm7.2.1-cp312-cp312-win_amd64.whl",
        514_708,
        f"{BASE_URL}/torchaudio-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
    ),
    Artifact(
        "torchvision-0.24.1+rocm7.2.1-cp312-cp312-win_amd64.whl",
        1_863_312,
        f"{BASE_URL}/torchvision-0.24.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
    ),
]


def _curl() -> str:
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        raise RuntimeError("curl was not found on PATH")
    return curl


def _run(command: list[str | Path]) -> None:
    printable = " ".join(str(part) for part in command)
    print(f"> {printable}", flush=True)
    subprocess.check_call([str(part) for part in command], cwd=ROOT)


def _chunk_path(parts_dir: Path, index: int) -> Path:
    return parts_dir / f"part-{index:04d}"


def _download_range(curl: str, artifact: Artifact, parts_dir: Path, chunk_size: int, index: int) -> None:
    start = index * chunk_size
    end = min(artifact.size - 1, start + chunk_size - 1)
    expected = end - start + 1
    path = _chunk_path(parts_dir, index)
    if path.exists() and path.stat().st_size == expected:
        return
    if path.exists():
        path.unlink()
    command = [
        curl,
        "-L",
        "--fail",
        "--retry",
        "5",
        "--retry-delay",
        "5",
        "--connect-timeout",
        "30",
        "--silent",
        "--show-error",
        "--range",
        f"{start}-{end}",
        "--output",
        str(path),
        artifact.url,
    ]
    subprocess.check_call(command)
    actual = path.stat().st_size
    if actual != expected:
        raise RuntimeError(f"{artifact.filename} chunk {index} has {actual} bytes, expected {expected}")


def _combine_chunks(target: Path, parts_dir: Path, count: int) -> None:
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    with tmp_path.open("wb") as output:
        for index in range(count):
            with _chunk_path(parts_dir, index).open("rb") as chunk:
                shutil.copyfileobj(chunk, output, length=1024 * 1024)
    tmp_path.replace(target)


def _artifact_progress(download_dir: Path) -> tuple[int, int]:
    total_done = 0
    total = sum(item.size for item in ARTIFACTS)
    for artifact in ARTIFACTS:
        target = download_dir / artifact.filename
        if target.exists():
            total_done += min(target.stat().st_size, artifact.size)
            continue
        parts_dir = download_dir / f"{artifact.filename}.parts"
        if parts_dir.exists():
            total_done += sum(path.stat().st_size for path in parts_dir.glob("part-*") if path.is_file())
    return total_done, total


def _print_progress(download_dir: Path, prefix: str) -> None:
    done, total = _artifact_progress(download_dir)
    pct = (done / total * 100.0) if total else 0.0
    print(f"{prefix}: {done / 1024 / 1024:.1f} MiB / {total / 1024 / 1024:.1f} MiB ({pct:.1f}%)", flush=True)


def download_artifact(curl: str, artifact: Artifact, download_dir: Path, chunk_size: int, workers: int) -> Path:
    target = download_dir / artifact.filename
    if target.exists() and target.stat().st_size == artifact.size:
        print(f"Already downloaded {artifact.filename}", flush=True)
        return target
    if target.exists():
        target.unlink()

    parts_dir = download_dir / f"{artifact.filename}.parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    count = max(1, math.ceil(artifact.size / chunk_size))
    if artifact.size < chunk_size:
        workers = 1
    workers = max(1, min(workers, count))
    print(f"Downloading {artifact.filename} in {count} chunks with {workers} workers", flush=True)

    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(_download_range, curl, artifact, parts_dir, chunk_size, index)
            for index in range(count)
        ]
        completed = 0
        for future in concurrent.futures.as_completed(futures):
            future.result()
            completed += 1
            if completed == count or completed % max(1, workers) == 0:
                elapsed = max(0.1, time.monotonic() - started)
                done = sum(_chunk_path(parts_dir, index).stat().st_size for index in range(count) if _chunk_path(parts_dir, index).exists())
                rate = done / elapsed / 1024
                print(f"  {completed}/{count} chunks, {done / 1024 / 1024:.1f} MiB, {rate:.1f} KiB/s", flush=True)

    _combine_chunks(target, parts_dir, count)
    actual = target.stat().st_size
    if actual != artifact.size:
        raise RuntimeError(f"{artifact.filename} has {actual} bytes, expected {artifact.size}")
    shutil.rmtree(parts_dir)
    print(f"Downloaded {artifact.filename}", flush=True)
    return target


def install_rocm(python: Path, download_dir: Path) -> None:
    paths = [download_dir / artifact.filename for artifact in ARTIFACTS]
    _run([python, "-m", "pip", "install", "--no-cache-dir", *paths])
    _run([python, "-m", "pip", "install", "-r", ROOT / "requirements" / "windows-amd.txt"])
    _run([python, ROOT / "scripts" / "check_rocm.py"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and install AMD ROCm PyTorch for Napkin Art on Windows.")
    parser.add_argument("--python", type=Path, default=DEFAULT_ENV_PYTHON, help="Managed environment Python.")
    parser.add_argument("--download-dir", type=Path, default=DEFAULT_DOWNLOAD_DIR)
    parser.add_argument("--chunk-size-mb", type=int, default=32)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args(argv)

    if os.name != "nt":
        print("This installer is for Windows ROCm PyTorch only.", file=sys.stderr)
        return 2
    if not args.python.exists():
        print(f"Python not found: {args.python}", file=sys.stderr)
        return 1

    download_dir = args.download_dir.expanduser()
    download_dir.mkdir(parents=True, exist_ok=True)
    curl = _curl()
    chunk_size = max(1, args.chunk_size_mb) * 1024 * 1024

    _print_progress(download_dir, "Starting ROCm download")
    for artifact in ARTIFACTS:
        download_artifact(curl, artifact, download_dir, chunk_size, args.workers)
        _print_progress(download_dir, "ROCm download progress")

    if not args.download_only:
        install_rocm(args.python, download_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
