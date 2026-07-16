from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from launcher import bootstrap


class BootstrapTests(unittest.TestCase):
    def test_requirements_hash_includes_nested_requirement_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            common = root / "common.txt"
            requirements = root / "requirements.txt"
            common.write_text("package==1\n", encoding="utf-8")
            requirements.write_text("-r common.txt\n", encoding="utf-8")

            original_hash = bootstrap.requirements_hash(requirements)
            common.write_text("package==2\n", encoding="utf-8")

            self.assertNotEqual(bootstrap.requirements_hash(requirements), original_hash)

    def test_start_detached_spawns_without_waiting(self) -> None:
        with patch.object(bootstrap.subprocess, "Popen") as popen:
            bootstrap.start_detached([Path("python"), Path("main.py")])

        popen.assert_called_once()
        args, kwargs = popen.call_args
        self.assertEqual(args[0], ["python", "main.py"])
        self.assertEqual(kwargs["cwd"], bootstrap.ROOT)
        self.assertEqual(kwargs["stdin"], bootstrap.subprocess.DEVNULL)
        self.assertEqual(kwargs["stdout"], bootstrap.subprocess.DEVNULL)
        self.assertEqual(kwargs["stderr"], bootstrap.subprocess.DEVNULL)
        self.assertTrue(kwargs["close_fds"])

    def test_silent_windows_launch_detaches_app_process(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            requirements = root / "requirements.txt"
            requirements.write_text("package==1\n", encoding="utf-8")
            python = root / "env" / "Scripts" / "python.exe"
            pythonw = root / "env" / "Scripts" / "pythonw.exe"
            pythonw.parent.mkdir(parents=True)
            python.write_text("", encoding="utf-8")
            pythonw.write_text("", encoding="utf-8")

            with (
                patch.dict(os.environ, {"NAPKIN_ART_SILENT_LAUNCH": "1"}),
                patch.object(bootstrap.os, "name", "nt"),
                patch.object(bootstrap, "MANAGED_ENV", root / "env"),
                patch.object(bootstrap, "create_or_update_env", return_value=python),
                patch.object(bootstrap, "cleanup_generation_lock"),
                patch.object(bootstrap, "start_detached") as start_detached,
                patch.object(bootstrap, "run") as run,
            ):
                result = bootstrap.main(["--requirements", str(requirements)])

        self.assertEqual(result, 0)
        start_detached.assert_called_once_with([pythonw, bootstrap.ROOT / "main.py"], dry_run=False)
        run.assert_not_called()

    def test_stale_requirements_hash_updates_existing_env(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            env_dir = root / "env"
            scripts_dir = env_dir / "Scripts"
            scripts_dir.mkdir(parents=True)
            python = scripts_dir / "python.exe"
            python.write_text("", encoding="utf-8")
            requirements = root / "requirements.txt"
            requirements.write_text("package==1\n", encoding="utf-8")
            version_file = env_dir / "napkin_art_version"
            version_file.write_text("0.1.0\nrequirements=oldhash\n", encoding="utf-8")

            with (
                patch.object(bootstrap, "env_python", return_value=python),
                patch.object(bootstrap, "VERSION_FILE", version_file),
                patch.object(bootstrap, "napkin_art_version", return_value="0.1.0"),
                patch.object(bootstrap, "runtime_env_is_usable", return_value=True) as smoke,
                patch.object(bootstrap, "run") as run,
            ):
                result = bootstrap.create_or_update_env(env_dir, requirements)

            self.assertEqual(result, python)
            smoke.assert_not_called()
            self.assertEqual(run.call_count, 2)
            self.assertEqual(
                version_file.read_text(encoding="utf-8").splitlines(),
                ["0.1.0", f"requirements={bootstrap.requirements_hash(requirements)}"],
            )

    def test_stale_version_same_requirements_uses_existing_env_when_runtime_smoke_passes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            env_dir = root / "env"
            scripts_dir = env_dir / "Scripts"
            scripts_dir.mkdir(parents=True)
            python = scripts_dir / "python.exe"
            python.write_text("", encoding="utf-8")
            requirements = root / "requirements.txt"
            requirements.write_text("package==1\n", encoding="utf-8")
            current_hash = bootstrap.requirements_hash(requirements)
            version_file = env_dir / "napkin_art_version"
            version_file.write_text(f"0.0.9\nrequirements={current_hash}\n", encoding="utf-8")

            with (
                patch.object(bootstrap, "env_python", return_value=python),
                patch.object(bootstrap, "VERSION_FILE", version_file),
                patch.object(bootstrap, "napkin_art_version", return_value="0.1.0"),
                patch.object(bootstrap, "runtime_env_is_usable", return_value=True) as smoke,
                patch.object(bootstrap, "run") as run,
            ):
                result = bootstrap.create_or_update_env(env_dir, requirements)

            self.assertEqual(result, python)
            smoke.assert_called_once_with(python, requirements)
            run.assert_not_called()
            self.assertEqual(
                version_file.read_text(encoding="utf-8").splitlines(),
                ["0.1.0", f"requirements={current_hash}"],
            )


if __name__ == "__main__":
    unittest.main()
