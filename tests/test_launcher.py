from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bible.project import RecentProject, init_project_folder
from ui.launcher import (
    DEFAULT_VISUAL_STYLE_KEY,
    copy_sample_project,
    default_project_parent,
    format_recent_summary,
    project_folder_for_name,
    safe_project_folder_name,
    sample_project_destination,
    starter_project_text,
    visual_style_prompt,
)


class LauncherTests(unittest.TestCase):
    def test_default_projects_live_outside_a_typical_source_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            home = Path(temp_dir)
            with patch("pathlib.Path.home", return_value=home):
                self.assertEqual(default_project_parent(), home / "Documents" / "Napkin Art Projects")
                self.assertEqual(
                    sample_project_destination(),
                    home / "Documents" / "Napkin Art Projects" / "Sample Project",
                )

    def test_copy_sample_project_creates_editable_copy(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source"
            destination = root / "Documents" / "Napkin Art Projects" / "Sample Project"
            init_project_folder(source, mode="illustrate")
            (source / "input.txt").write_text("sample text", encoding="utf-8")

            copied = copy_sample_project(source, destination)

            self.assertEqual(copied, destination)
            self.assertTrue((copied / "project.json").is_file())
            self.assertEqual((copied / "input.txt").read_text(encoding="utf-8"), "sample text")

            copied_again = copy_sample_project(source, destination)
            self.assertEqual(copied_again, destination)

    def test_copy_sample_project_avoids_existing_non_project_folder(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source"
            destination = root / "Sample Project"
            init_project_folder(source, mode="illustrate")
            destination.mkdir()
            (destination / "notes.txt").write_text("keep me", encoding="utf-8")

            copied = copy_sample_project(source, destination)

            self.assertEqual(copied, root / "Sample Project 2")
            self.assertTrue((copied / "project.json").is_file())
            self.assertEqual((destination / "notes.txt").read_text(encoding="utf-8"), "keep me")

    def test_copy_sample_project_can_use_named_destination(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source"
            init_project_folder(source, mode="storyboard")

            with patch("pathlib.Path.home", return_value=root):
                copied = copy_sample_project(source, destination_name="Storyboard Sample Project")

                self.assertEqual(copied, sample_project_destination("Storyboard Sample Project"))
            self.assertTrue((copied / "project.json").is_file())

    def test_format_recent_summary_uses_mode_counts_and_age(self) -> None:
        summary = format_recent_summary(
            RecentProject(
                path="C:/Story",
                mode="storyboard",
                chapter_count=0,
                vignette_count=3,
                last_opened="",
            )
        )

        self.assertEqual(summary, "Storyboard - 3 scenes - not opened yet")

    def test_new_project_folder_name_is_sanitized_and_unique(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            parent = Path(temp_dir)
            existing = parent / "My_Book Draft"
            existing.mkdir()

            self.assertEqual(safe_project_folder_name(' My:Book/ Draft. '), "My_Book Draft")
            self.assertEqual(project_folder_for_name(parent, ' My:Book/ Draft. '), parent / "My_Book Draft 2")

    def test_starter_project_text_matches_mode(self) -> None:
        self.assertEqual(starter_project_text("illustrate"), "Chapter 1\n\nYour text here.\n")
        self.assertEqual(starter_project_text("storyboard"), "INT. LOCATION - DAY\n\nYour scene here.\n")

    def test_visual_style_choices_resolve_to_prompt_contracts(self) -> None:
        default_style = visual_style_prompt(DEFAULT_VISUAL_STYLE_KEY)
        anime_style = visual_style_prompt("anime")
        custom_style = visual_style_prompt("custom", "  woodcut   print, limited palette  ")

        self.assertIn("book illustration", default_style)
        self.assertIn("anime illustration", anime_style)
        self.assertEqual(custom_style, "woodcut print, limited palette")

    def test_unknown_visual_style_falls_back_to_book_illustration(self) -> None:
        self.assertEqual(
            visual_style_prompt("unknown"),
            visual_style_prompt(DEFAULT_VISUAL_STYLE_KEY),
        )


if __name__ == "__main__":
    unittest.main()
