from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Callable, Iterable


def napkin_art_home() -> Path:
    return Path(os.environ.get("NAPKIN_ART_HOME", Path.home() / ".napkin-art")).expanduser()


def image_generation_lock_path(home: Path | None = None) -> Path:
    return (home or napkin_art_home()) / "locks" / "image_generation.lock"


def image_generation_lock_metadata_path(lock_path: Path | None = None) -> Path:
    path = lock_path or image_generation_lock_path()
    return path.with_suffix(path.suffix + ".json")


@dataclass
class HeldImageGenerationLock:
    path: Path
    handle: object
    released: bool = False

    def release(self) -> None:
        if self.released:
            return
        try:
            self.handle.seek(0)
            _unlock_handle(self.handle)
        finally:
            self.released = True
            self.handle.close()

    def __enter__(self) -> "HeldImageGenerationLock":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.release()


@dataclass(frozen=True)
class NapkinArtProcess:
    pid: int
    command_line: str = ""
    executable: str = ""


@dataclass
class GenerationLockCleanupResult:
    lock_path: Path
    was_locked: bool
    cleared: bool
    terminated_pids: list[int] = field(default_factory=list)
    message: str = ""

    @property
    def still_locked(self) -> bool:
        return self.was_locked and not self.cleared


def _lock_handle_nonblocking(handle: object) -> None:
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        return

    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_handle(handle: object) -> None:
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return

    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def try_acquire_image_generation_lock(lock_path: Path | None = None) -> HeldImageGenerationLock | None:
    path = lock_path or image_generation_lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        _lock_handle_nonblocking(handle)
    except OSError:
        handle.close()
        return None
    return HeldImageGenerationLock(path=path, handle=handle)


def image_generation_lock_is_held(lock_path: Path | None = None) -> bool:
    held = try_acquire_image_generation_lock(lock_path)
    if held is None:
        return True
    held.release()
    return False


def _metadata(lock_path: Path, root: Path | None = None) -> dict[str, object]:
    return {
        "pid": os.getpid(),
        "executable": sys.executable,
        "command_line": " ".join(sys.argv),
        "cwd": str(Path.cwd()),
        "root": str(root.resolve(strict=False)) if root is not None else "",
        "started_at": datetime.now(timezone.utc).isoformat(),
    }


def write_image_generation_lock_metadata(lock_path: Path, root: Path | None = None) -> None:
    metadata_path = image_generation_lock_metadata_path(lock_path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
    temp_path.write_text(json.dumps(_metadata(lock_path, root), indent=2) + "\n", encoding="utf-8")
    temp_path.replace(metadata_path)


def clear_image_generation_lock_metadata(lock_path: Path, pid: int | None = None) -> None:
    metadata_path = image_generation_lock_metadata_path(lock_path)
    if pid is not None and metadata_path.exists():
        try:
            data = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
        if data.get("pid") not in {pid, str(pid)}:
            return
    try:
        metadata_path.unlink()
    except FileNotFoundError:
        return


@contextmanager
def image_generation_lock(
    timeout_seconds: float = 1800.0,
    wait_callback: Callable[[float], None] | None = None,
    root: Path | None = None,
) -> object:
    lock_path = image_generation_lock_path()
    started_at = time.monotonic()
    last_wait_emit = 0.0

    def emit_wait() -> None:
        nonlocal last_wait_emit
        if wait_callback is None:
            return
        elapsed = time.monotonic() - started_at
        if elapsed - last_wait_emit < 1.0:
            return
        last_wait_emit = elapsed
        wait_callback(elapsed)

    held: HeldImageGenerationLock | None = None
    while held is None:
        held = try_acquire_image_generation_lock(lock_path)
        if held is not None:
            break
        emit_wait()
        if time.monotonic() - started_at >= timeout_seconds:
            raise TimeoutError("Timed out waiting for another Napkin Art image generation to finish.")
        time.sleep(0.25)

    try:
        try:
            write_image_generation_lock_metadata(lock_path, root=root)
        except OSError:
            pass
        yield
    finally:
        clear_image_generation_lock_metadata(lock_path, pid=os.getpid())
        held.release()


def _normal(value: str | Path) -> str:
    return str(value).replace("/", "\\").casefold() if os.name == "nt" else str(value).casefold()


def _is_napkin_art_main_process(process: NapkinArtProcess, root: Path, current_pid: int) -> bool:
    if process.pid == current_pid:
        return False
    command = process.command_line or ""
    executable = process.executable or ""
    if "main.py" not in command:
        return False

    root_main = _normal(root / "main.py")
    root_text = _normal(root)
    command_norm = _normal(command)
    executable_norm = _normal(executable)
    managed_env = _normal(Path(os.environ.get("NAPKIN_ART_ENV", Path.home() / ".napkin-art" / "env")).expanduser())
    return root_main in command_norm or root_text in command_norm or executable_norm.startswith(managed_env)


def _windows_processes() -> list[NapkinArtProcess]:
    command = [
        "powershell.exe",
        "-NoProfile",
        "-Command",
        (
            "Get-CimInstance Win32_Process | "
            "Select-Object ProcessId,ExecutablePath,CommandLine | "
            "ConvertTo-Json -Compress"
        ),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
    except Exception:
        return []
    if result.returncode != 0 or not result.stdout.strip():
        return []
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        return []
    rows = data if isinstance(data, list) else [data]
    processes: list[NapkinArtProcess] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            pid = int(row.get("ProcessId"))
        except (TypeError, ValueError):
            continue
        processes.append(
            NapkinArtProcess(
                pid=pid,
                command_line=str(row.get("CommandLine") or ""),
                executable=str(row.get("ExecutablePath") or ""),
            )
        )
    return processes


def _posix_processes() -> list[NapkinArtProcess]:
    try:
        result = subprocess.run(["ps", "-eo", "pid=,comm=,args="], capture_output=True, text=True, timeout=10, check=False)
    except Exception:
        return []
    if result.returncode != 0:
        return []
    processes: list[NapkinArtProcess] = []
    for line in result.stdout.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        executable = parts[1]
        command_line = parts[2] if len(parts) > 2 else executable
        processes.append(NapkinArtProcess(pid=pid, command_line=command_line, executable=executable))
    return processes


def list_napkin_art_main_processes(root: Path, current_pid: int | None = None) -> list[NapkinArtProcess]:
    current = current_pid or os.getpid()
    processes = _windows_processes() if os.name == "nt" else _posix_processes()
    return [process for process in processes if _is_napkin_art_main_process(process, root, current)]


def terminate_process_tree(process: NapkinArtProcess) -> None:
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
            return
        except Exception:
            pass
    try:
        os.kill(process.pid, signal.SIGTERM)
    except OSError:
        return


def cleanup_image_generation_lock_on_startup(
    root: Path,
    *,
    wait_seconds: float = 5.0,
    lock_path: Path | None = None,
    lock_is_held: Callable[[Path], bool] = image_generation_lock_is_held,
    process_lister: Callable[[Path], Iterable[NapkinArtProcess]] = list_napkin_art_main_processes,
    terminator: Callable[[NapkinArtProcess], None] = terminate_process_tree,
    sleeper: Callable[[float], None] = time.sleep,
) -> GenerationLockCleanupResult:
    path = lock_path or image_generation_lock_path()
    if not lock_is_held(path):
        clear_image_generation_lock_metadata(path)
        return GenerationLockCleanupResult(path, was_locked=False, cleared=True, message="Image generation lock is free.")

    processes = list(process_lister(root))
    if not processes:
        return GenerationLockCleanupResult(
            path,
            was_locked=True,
            cleared=False,
            message="Image generation lock is held, but no stale Napkin Art process was found.",
        )

    terminated: list[int] = []
    for process in processes:
        terminator(process)
        terminated.append(process.pid)

    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if not lock_is_held(path):
            clear_image_generation_lock_metadata(path)
            return GenerationLockCleanupResult(
                path,
                was_locked=True,
                cleared=True,
                terminated_pids=terminated,
                message=f"Cleared stale image generation lock by closing Napkin Art process(es): {terminated}.",
            )
        sleeper(0.25)

    return GenerationLockCleanupResult(
        path,
        was_locked=True,
        cleared=False,
        terminated_pids=terminated,
        message=f"Image generation lock is still held after closing Napkin Art process(es): {terminated}.",
    )
