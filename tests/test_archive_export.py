from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

from bible.lora_registry import LoraEntry, compute_sha256, save_registry
from bible.project import get_chapter_path, init_project_folder, load_project
from bible.vignette import Vignette, load_vignettes, save_vignettes
from export.archive import ArchiveMode, archive_items, estimate_archive_size, export_project_archive, restore_project_archive


class ArchiveExportTests(unittest.TestCase):
    def test_project_archive_modes_include_expected_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            project = root / "project"
            init_project_folder(project)
            chapter_images = project / "chapters" / "ch01" / "images"
            chapter_images.mkdir(parents=True)
            (chapter_images / "v001_preview.png").write_bytes(b"preview")
            (chapter_images / "v001_render.png").write_bytes(b"render")
            (chapter_images / "v001_prompt.json").write_text("{}", encoding="utf-8")

            project_only = export_project_archive(project, ArchiveMode.PROJECT_ONLY, root / "project_only.zip")
            with zipfile.ZipFile(project_only) as archive:
                names = set(archive.namelist())
            self.assertIn("project.json", names)
            self.assertIn("chapters/ch01/images/v001_prompt.json", names)
            self.assertNotIn("chapters/ch01/images/v001_preview.png", names)
            self.assertNotIn("chapters/ch01/images/v001_render.png", names)

            with_previews = export_project_archive(project, ArchiveMode.PROJECT_WITH_PREVIEWS, root / "with_previews.zip")
            with zipfile.ZipFile(with_previews) as archive:
                names = set(archive.namelist())
            self.assertIn("chapters/ch01/images/v001_preview.png", names)
            self.assertNotIn("chapters/ch01/images/v001_render.png", names)

    def test_project_archive_with_loras_includes_matching_weight(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            project = root / "project"
            init_project_folder(project)
            lora_library = root / "lora_library"
            lora_library.mkdir()
            lora_path = lora_library / "elena.safetensors"
            lora_path.write_bytes(b"fake lora")
            save_registry(
                {
                    "elena": LoraEntry(
                        id="elena",
                        display_name="Elena",
                        sha256=compute_sha256(lora_path),
                        scope="character",
                    )
                },
                project,
            )

            output = export_project_archive(
                project,
                ArchiveMode.PROJECT_WITH_LORAS,
                root / "with_loras.zip",
                lora_library=lora_library,
            )
            with zipfile.ZipFile(output) as archive:
                names = set(archive.namelist())

            self.assertIn("loras/weights/elena.safetensors", names)
            self.assertGreaterEqual(
                estimate_archive_size(project, ArchiveMode.PROJECT_WITH_LORAS, lora_library=lora_library),
                lora_path.stat().st_size,
            )

    def test_archive_items_skip_output_zip_inside_project(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project = Path(temp_dir) / "project"
            init_project_folder(project)
            output = project / "export" / "project.zip"
            output.write_bytes(b"old archive")
            stale = project / "export" / "old.zip"
            stale.write_bytes(b"stale archive")

            names = {item.archive_name for item in archive_items(project, ArchiveMode.PROJECT_ONLY, output=output)}

            self.assertNotIn("export/project.zip", names)
            self.assertNotIn("export/old.zip", names)

    def test_archive_rejects_non_project_folder(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(FileNotFoundError):
                archive_items(Path(temp_dir), ArchiveMode.PROJECT_ONLY)

    def test_lora_weights_with_duplicate_names_get_unique_archive_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            project = root / "project"
            init_project_folder(project)
            first = root / "library_a" / "style.safetensors"
            second = root / "library_b" / "style.safetensors"
            first.parent.mkdir()
            second.parent.mkdir()
            first.write_bytes(b"first")
            second.write_bytes(b"second")
            save_registry(
                {
                    "first": LoraEntry(id="first", display_name="First", sha256=compute_sha256(first), scope="style"),
                    "second": LoraEntry(id="second", display_name="Second", sha256=compute_sha256(second), scope="style"),
                },
                project,
            )

            items = archive_items(project, ArchiveMode.PROJECT_WITH_LORAS, lora_library=root)
            weight_names = [item.archive_name for item in items if item.archive_name.startswith("loras/weights/")]

        self.assertEqual(len(weight_names), 2)
        self.assertEqual(len(set(weight_names)), 2)

    def test_project_archive_restores_loadable_project_with_preview(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            project = root / "project"
            init_project_folder(project)
            (project / "input.txt").write_text("A scene.", encoding="utf-8")
            chapter = get_chapter_path(project, 1)
            chapter.mkdir(parents=True)
            images = chapter / "images"
            images.mkdir()
            (images / "v001_preview.png").write_bytes(b"preview")
            save_vignettes(
                [
                    Vignette(
                        id="v001",
                        chapter=1,
                        index=1,
                        source_text="A scene.",
                        preview_path="chapters/ch01/images/v001_preview.png",
                    )
                ],
                chapter,
            )

            archive = export_project_archive(project, ArchiveMode.PROJECT_WITH_PREVIEWS, root / "project.zip")
            restored = restore_project_archive(archive, root / "restored")

            self.assertEqual(load_project(restored).name, "project")
            restored_vignettes = load_vignettes(get_chapter_path(restored, 1))
            self.assertEqual(restored_vignettes[0].source_text, "A scene.")
            self.assertTrue((restored / "chapters" / "ch01" / "images" / "v001_preview.png").is_file())

    def test_project_archive_restore_rejects_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            archive = root / "bad.zip"
            with zipfile.ZipFile(archive, "w") as handle:
                handle.writestr("project.json", "{}")
                handle.writestr("../outside.txt", "nope")

            with self.assertRaises(ValueError):
                restore_project_archive(archive, root / "restored")

            self.assertFalse((root / "outside.txt").exists())


if __name__ == "__main__":
    unittest.main()
