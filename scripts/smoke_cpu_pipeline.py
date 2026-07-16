from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.preview_pipeline import run_preview_pipeline
from ui.app_state import DEFAULT_PROJECT, load_project_view, passage_prompt


def main() -> int:
    parser = argparse.ArgumentParser(description="Exercise Napkin Art's CPU LLM -> SD preview path.")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--passage", type=int, default=1)
    parser.add_argument("--skip-llm", action="store_true", help="Use the fallback prompt directly.")
    args = parser.parse_args()

    view = load_project_view(args.project)
    index = max(0, min(args.passage - 1, len(view.passages) - 1))
    passage = view.passages[index]
    fallback_prompt = passage_prompt(passage)
    output_path = args.project / "chapters" / "ch01" / "images" / "cpu_smoke_preview.png"

    image_path, prompt, blurb = run_preview_pipeline(
        passage=passage,
        fallback_prompt=fallback_prompt,
        seed=1847,
        output_path=output_path,
        use_llm=not args.skip_llm,
    )
    print(f"Project: {view.name}")
    print(f"Passage: {index + 1} / {len(view.passages)}")
    print(f"Image: {image_path}")
    print(f"Blurb: {blurb}")
    print(f"Prompt: {prompt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
