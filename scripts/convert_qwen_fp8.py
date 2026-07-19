from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert Qwen3 BF16 weights into Napkin's persisted native FP8 format.")
    parser.add_argument(
        "--source",
        type=Path,
        default=Path.home() / ".napkin-art" / "models" / "flux2-klein-9b" / "qwen_bf16" / "text_encoder",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=Path.home() / ".napkin-art" / "models" / "flux2-klein-9b" / "qwen_fp8_native" / "text_encoder",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    from pipeline.qwen_fp8_checkpoint import convert_qwen_bf16_to_native_fp8

    report = convert_qwen_bf16_to_native_fp8(args.source, args.target, overwrite=args.overwrite)
    print(json.dumps(asdict(report), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
