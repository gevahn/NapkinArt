from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from pipeline.generation_lock import (
    NapkinArtProcess,
    cleanup_image_generation_lock_on_startup,
    image_generation_lock,
    image_generation_lock_metadata_path,
    image_generation_lock_path,
)


class GenerationLockTests(unittest.TestCase):
    def setUp(self) -> None:
        self._old_napkin_art_home = os.environ.get("NAPKIN_ART_HOME")
        self._temp_napkin_art_home = tempfile.TemporaryDirectory()
        os.environ["NAPKIN_ART_HOME"] = self._temp_napkin_art_home.name

    def tearDown(self) -> None:
        if self._old_napkin_art_home is None:
            os.environ.pop("NAPKIN_ART_HOME", None)
        else:
            os.environ["NAPKIN_ART_HOME"] = self._old_napkin_art_home
        self._temp_napkin_art_home.cleanup()

    def test_generation_lock_writes_and_clears_owner_metadata(self) -> None:
        lock_path = image_generation_lock_path()
        metadata_path = image_generation_lock_metadata_path(lock_path)

        with image_generation_lock(timeout_seconds=0.1, root=Path("fixture-root")):
            data = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(data["pid"], os.getpid())
            self.assertIn("fixture-root", data["root"])

        self.assertFalse(metadata_path.exists())

    def test_startup_cleanup_removes_stale_metadata_when_lock_is_free(self) -> None:
        lock_path = image_generation_lock_path()
        metadata_path = image_generation_lock_metadata_path(lock_path)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text('{"pid": 999999}\n', encoding="utf-8")

        result = cleanup_image_generation_lock_on_startup(Path("root"), lock_path=lock_path)

        self.assertFalse(result.was_locked)
        self.assertTrue(result.cleared)
        self.assertFalse(metadata_path.exists())

    def test_startup_cleanup_terminates_known_napkin_art_process_when_lock_is_held(self) -> None:
        lock_path = image_generation_lock_path()
        held_states = iter([True, True, False])
        process = NapkinArtProcess(pid=1234, command_line="python main.py", executable="python")
        terminated: list[int] = []

        result = cleanup_image_generation_lock_on_startup(
            Path("root"),
            lock_path=lock_path,
            lock_is_held=lambda _: next(held_states),
            process_lister=lambda _: [process],
            terminator=lambda item: terminated.append(item.pid),
            sleeper=lambda _: None,
        )

        self.assertTrue(result.was_locked)
        self.assertTrue(result.cleared)
        self.assertEqual(terminated, [1234])
        self.assertEqual(result.terminated_pids, [1234])


if __name__ == "__main__":
    unittest.main()
