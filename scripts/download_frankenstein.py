from __future__ import annotations

import argparse
import re
import sys
import textwrap
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bible.bible import Bible, save_bible
from bible.project import get_chapter_path, init_project_folder, load_project, save_project
from bible.snapshot import save_snapshot
from bible.vignette import save_vignettes


SOURCE_URL = "https://www.gutenberg.org/cache/epub/84/pg84.txt"


def download_text(url: str = SOURCE_URL) -> str:
    request = Request(url, headers={"User-Agent": "Napkin Art fixture downloader"})
    with urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8-sig")


def strip_gutenberg_wrapper(text: str) -> str:
    start = re.search(r"(?m)^\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK .+ \*\*\*\s*$", text)
    end = re.search(r"(?m)^\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK .+ \*\*\*\s*$", text)
    if start and end and start.end() < end.start():
        return text[start.end() : end.start()].strip()
    return text.strip()


def extract_chapter(text: str, chapter_num: int) -> str:
    pattern = rf"(?im)^Chapter {chapter_num}\s*$"
    next_pattern = rf"(?im)^Chapter {chapter_num + 1}\s*$"

    start = re.search(pattern, text)
    if not start:
        raise ValueError(f"Could not find Chapter {chapter_num}")

    end = re.search(next_pattern, text[start.end() :])
    end_index = start.end() + end.start() if end else len(text)
    chapter = text[start.start() : end_index].strip()
    return normalize_text(chapter)


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def count_words(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def count_paragraphs(text: str) -> int:
    return len([part for part in re.split(r"\n\s*\n", text.strip()) if part.strip()])


def write_fixture(root: Path, chapter_text: str) -> Path:
    fixture_path = root / "tests" / "fixtures" / "frankenstein_ch1.txt"
    fixture_path.parent.mkdir(parents=True, exist_ok=True)
    fixture_path.write_text(chapter_text, encoding="utf-8")
    return fixture_path


def write_sample_project(root: Path, chapter_text: str) -> Path:
    project_folder = root / "samples" / "frankenstein_ch1"
    project = init_project_folder(project_folder, mode="illustrate")
    project = load_project(project_folder)
    project.name = "Frankenstein Chapter 1"
    project.chapter_map = [
        {
            "chapter": 1,
            "title": "Chapter 1",
            "folder": "ch01",
            "source": "Project Gutenberg ebook #84",
        }
    ]
    save_project(project, project_folder)

    (project_folder / "input.txt").write_text(chapter_text, encoding="utf-8")

    bible = Bible()
    save_bible(bible, project_folder)

    chapter_path = get_chapter_path(project_folder, 1)
    (chapter_path / "images").mkdir(parents=True, exist_ok=True)
    save_snapshot(bible, chapter_path)
    save_vignettes([], chapter_path)

    readme = textwrap.dedent(
        f"""\
        # Frankenstein Chapter 1 Sample

        Source: Project Gutenberg ebook #84, Mary Wollstonecraft Shelley,
        Frankenstein; Or, The Modern Prometheus.

        This project is seeded with Chapter 1 text only. The Napkin Art text and
        image pipelines are not implemented yet, so `vignettes.json` is empty.
        """
    )
    (project_folder / "README.md").write_text(readme, encoding="utf-8")
    return project_folder


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Frankenstein Chapter 1 as a Napkin Art fixture.")
    parser.add_argument("--url", default=SOURCE_URL, help="Source text URL.")
    args = parser.parse_args()

    root = ROOT
    raw_text = download_text(args.url)
    book_text = strip_gutenberg_wrapper(raw_text)
    chapter_text = extract_chapter(book_text, 1)

    fixture_path = write_fixture(root, chapter_text)
    project_folder = write_sample_project(root, chapter_text)

    print(f"Downloaded: {args.url}")
    print(f"Fixture: {fixture_path}")
    print(f"Sample project: {project_folder}")
    print(f"Words: {count_words(chapter_text)}")
    print(f"Paragraphs: {count_paragraphs(chapter_text)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
