from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANAGED_ENV = Path(os.environ.get("NAPKIN_ART_ENV", Path.home() / ".napkin-art" / "env")).expanduser()
VERSION_FILE = MANAGED_ENV / "napkin_art_version"


def napkin_art_version() -> str:
    sys.path.insert(0, str(ROOT))
    from bible.project import NAPKIN_ART_VERSION

    return NAPKIN_ART_VERSION


def env_python(env_dir: Path) -> Path:
    if os.name == "nt":
        return env_dir / "Scripts" / "python.exe"
    return env_dir / "bin" / "python"


def env_pythonw(env_dir: Path) -> Path:
    if os.name == "nt":
        return env_dir / "Scripts" / "pythonw.exe"
    return env_python(env_dir)


def managed_env_has_rocm_torch() -> bool:
    if platform.system().lower() != "windows":
        return False
    python = env_python(MANAGED_ENV)
    if not python.exists():
        return False
    probe = "import torch, sys; sys.exit(0 if getattr(torch.version, 'hip', None) else 1)"
    try:
        result = subprocess.run(
            [str(python), "-c", probe],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
        )
    except Exception:
        return False
    return result.returncode == 0


def default_requirements() -> Path:
    backend = os.environ.get("NAPKIN_ART_BACKEND", "").strip().lower()
    if backend:
        candidate = ROOT / "requirements" / f"{backend}.txt"
        if candidate.exists():
            return candidate

    system = platform.system().lower()
    machine = platform.machine().lower()
    if system == "darwin" and machine in {"arm64", "aarch64"}:
        return ROOT / "requirements" / "mac-arm64.txt"
    if system == "windows":
        if managed_env_has_rocm_torch():
            return ROOT / "requirements" / "windows-amd.txt"
        return ROOT / "requirements" / "windows-cpu.txt"
    return ROOT / "requirements" / "windows-cpu.txt"


def run(cmd: list[str | Path], dry_run: bool = False) -> None:
    printable = " ".join(str(part) for part in cmd)
    print(f"> {printable}")
    if dry_run:
        return
    subprocess.check_call([str(part) for part in cmd], cwd=ROOT)


def start_detached(cmd: list[str | Path], dry_run: bool = False) -> None:
    printable = " ".join(str(part) for part in cmd)
    print(f"> {printable}")
    if dry_run:
        return

    kwargs: dict[str, object] = {
        "cwd": ROOT,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    subprocess.Popen([str(part) for part in cmd], **kwargs)


def env_is_current(env_dir: Path, version: str, requirements: Path) -> bool:
    python = env_python(env_dir)
    if not python.exists() or not VERSION_FILE.exists():
        return False
    installed = VERSION_FILE.read_text(encoding="utf-8").splitlines()
    expected = [version, f"requirements={requirements_hash(requirements)}"]
    return installed == expected


def env_requirements_hash(env_dir: Path) -> str | None:
    if not env_python(env_dir).exists() or not VERSION_FILE.exists():
        return None
    for line in VERSION_FILE.read_text(encoding="utf-8").splitlines():
        if line.startswith("requirements="):
            return line.split("=", 1)[1].strip()
    return None


def requirements_hash(requirements: Path) -> str:
    digest = hashlib.sha256()

    def add_file(path: Path, active: set[Path]) -> None:
        resolved = path.resolve()
        if resolved in active:
            raise ValueError(f"Circular requirements include: {resolved}")

        content = resolved.read_bytes()
        digest.update(b"\0file\0")
        digest.update(resolved.name.encode("utf-8"))
        digest.update(b"\0content\0")
        digest.update(content)

        active.add(resolved)
        try:
            for raw_line in content.decode("utf-8").splitlines():
                line = raw_line.split("#", 1)[0].strip()
                include = ""
                if line.startswith("-r "):
                    include = line[3:].strip()
                elif line.startswith("--requirement "):
                    include = line[len("--requirement ") :].strip()
                elif line.startswith("--requirement="):
                    include = line[len("--requirement=") :].strip()
                if include:
                    add_file(resolved.parent / include.strip("'\""), active)
        finally:
            active.remove(resolved)

    add_file(requirements, set())
    return digest.hexdigest()[:16]


def write_env_version(version: str, requirements: Path, dry_run: bool = False) -> None:
    print(f"Writing environment version: {version}")
    if dry_run:
        return
    VERSION_FILE.parent.mkdir(parents=True, exist_ok=True)
    VERSION_FILE.write_text(
        f"{version}\nrequirements={requirements_hash(requirements)}\n",
        encoding="utf-8",
    )


def runtime_env_is_usable(python: Path, requirements: Path) -> bool:
    if not python.exists():
        return False
    if requirements.name == "windows-amd.txt" and not managed_env_has_rocm_torch():
        return False
    try:
        result = subprocess.run(
            [str(python), str(ROOT / "main.py"), "--smoke"],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
    except Exception:
        return False
    return result.returncode == 0


def create_or_update_env(env_dir: Path, requirements: Path, rebuild: bool = False, dry_run: bool = False) -> Path:
    version = napkin_art_version()
    python = env_python(env_dir)
    if not rebuild and env_is_current(env_dir, version, requirements):
        print(f"Using Napkin Art environment: {env_dir}")
        return python

    if (
        not rebuild
        and env_requirements_hash(env_dir) == requirements_hash(requirements)
        and runtime_env_is_usable(python, requirements)
    ):
        print(f"Using existing Napkin Art environment after smoke check: {env_dir}")
        write_env_version(version, requirements, dry_run=dry_run)
        return python

    if rebuild and env_dir.exists():
        print(f"Removing old Napkin Art environment: {env_dir}")
        if not dry_run:
            shutil.rmtree(env_dir)

    print(f"Preparing Napkin Art environment: {env_dir}")
    if not python.exists():
        run([sys.executable, "-m", "venv", env_dir], dry_run=dry_run)
    else:
        print(f"Reusing existing Python environment: {env_dir}")
    run([python, "-m", "pip", "install", "--upgrade", "pip"], dry_run=dry_run)
    run([python, "-m", "pip", "install", "-r", requirements], dry_run=dry_run)
    write_env_version(version, requirements, dry_run=dry_run)
    return python


def cleanup_generation_lock(dry_run: bool = False) -> None:
    sys.path.insert(0, str(ROOT))
    from pipeline.generation_lock import cleanup_image_generation_lock_on_startup

    if dry_run:
        print("Would check for stale Napkin Art image generation lock.")
        return

    result = cleanup_image_generation_lock_on_startup(ROOT)
    if result.was_locked or result.terminated_pids:
        print(result.message)
    if result.still_locked:
        print("Napkin Art will still open, but image generation may wait for the existing lock.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bootstrap and launch Napkin Art.")
    parser.add_argument("--project", type=Path, default=None, help="Project folder to open.")
    parser.add_argument("--requirements", type=Path, default=None, help="Override requirements file.")
    parser.add_argument("--rebuild-env", action="store_true", help="Delete and rebuild the managed environment.")
    parser.add_argument("--dry-run", action="store_true", help="Print bootstrap actions without running them.")
    parser.add_argument("--no-launch", action="store_true", help="Prepare the environment but do not start the app.")
    parser.add_argument("--smoke", action="store_true", help="Run dependency smoke test after loading the environment.")
    parser.add_argument("--skip-lock-cleanup", action="store_true", help="Do not clear stale image generation locks.")
    args = parser.parse_args(argv)

    requirements = (args.requirements or default_requirements()).resolve()
    if not requirements.exists():
        print(f"Requirements file not found: {requirements}")
        return 1

    python = create_or_update_env(
        MANAGED_ENV,
        requirements=requirements,
        rebuild=args.rebuild_env,
        dry_run=args.dry_run,
    )

    if args.no_launch:
        return 0

    if not args.skip_lock_cleanup:
        cleanup_generation_lock(dry_run=args.dry_run)

    silent_launch = os.name == "nt" and not args.smoke and os.environ.get("NAPKIN_ART_SILENT_LAUNCH")
    launch_python = python
    if silent_launch:
        silent_python = env_pythonw(MANAGED_ENV)
        if silent_python.exists():
            launch_python = silent_python

    command: list[str | Path] = [launch_python, ROOT / "main.py"]
    if args.project:
        command.extend(["--project", args.project])
    if args.smoke:
        command.append("--smoke")
    if silent_launch:
        start_detached(command, dry_run=args.dry_run)
    else:
        run(command, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
