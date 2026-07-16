from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from models.config import ImageBackendConfig, load_global_config, napkin_art_home


def default_targets() -> dict[str, ImageBackendConfig]:
    home = napkin_art_home()
    current = load_global_config().image_backend
    return {
        "current": current,
        "flux2-9b-layerwise-fp8": ImageBackendConfig(
            type="flux2_klein_layerwise_fp8_local",
            model_path=str(home / "models" / "flux2-klein-9b"),
        ),
        "flux2-9b-fp8": ImageBackendConfig(
            type="flux2_klein_fp8_local",
            model_path=str(home / "models" / "flux2-klein-9b-fp8"),
            transformer_path=str(home / "models" / "flux2-klein-9b"),
        ),
        "flux2-9b-kv-fp8": ImageBackendConfig(
            type="flux2_klein_kv_fp8_local",
            model_path=str(home / "models" / "flux2-klein-9b-kv-fp8"),
            transformer_path=str(home / "models" / "flux2-klein-9b"),
        ),
        "flux2-4b-int8": ImageBackendConfig(
            type="flux2_klein_4b_int8_local",
            model_path=str(home / "models" / "flux2-klein-4b-int8"),
            transformer_path=str(home / "models" / "flux2-klein-4b-components"),
        ),
    }


def path_exists(value: str | None) -> bool:
    if not value:
        return True
    return Path(value).expanduser().exists()


def missing_paths(config: ImageBackendConfig) -> list[str]:
    missing: list[str] = []
    if not path_exists(config.model_path):
        missing.append(str(Path(config.model_path or "").expanduser()))
    if config.transformer_path and not path_exists(config.transformer_path):
        missing.append(str(Path(config.transformer_path).expanduser()))
    return missing


def selected_targets(raw: str, targets: dict[str, ImageBackendConfig]) -> list[str]:
    if raw.strip().lower() == "all":
        return list(targets)
    names = [name.strip() for name in raw.split(",") if name.strip()]
    unknown = [name for name in names if name not in targets]
    if unknown:
        raise ValueError(f"Unknown target(s): {', '.join(unknown)}. Known targets: {', '.join(targets)}")
    return names


def number(value: object) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def extract_summary(name: str, config: ImageBackendConfig, profile: dict[str, Any] | None, status: str, error: str = "") -> dict[str, object]:
    row: dict[str, object] = {
        "target": name,
        "status": status,
        "backend": config.type,
        "model_path": config.model_path or "",
        "transformer_path": config.transformer_path or "",
        "error": error,
    }
    if profile is None:
        return row
    load_stats = profile.get("load_stats", {}) if isinstance(profile.get("load_stats"), dict) else {}
    gen_stats = (
        profile.get("timed_generation_stats", {})
        if isinstance(profile.get("timed_generation_stats"), dict)
        else {}
    )
    runs = [run for run in profile.get("runs", []) if isinstance(run, dict)]
    max_allocated = None
    max_reserved = None
    min_free = None
    max_process_peak = None
    placements: list[str] = []
    for run in runs:
        after = run.get("after", {})
        gpu = after.get("gpu", {}) if isinstance(after, dict) else {}
        process = after.get("process", {}) if isinstance(after, dict) else {}
        metadata = run.get("metadata", {}) if isinstance(run.get("metadata"), dict) else {}
        placement = metadata.get("placement")
        if isinstance(placement, str) and placement not in placements:
            placements.append(placement)
        for key, holder, reducer in [
            ("max_allocated_gb", "max_allocated", max),
            ("max_reserved_gb", "max_reserved", max),
            ("free_gb", "min_free", min),
        ]:
            value = number(gpu.get(key))
            if value is None:
                continue
            if holder == "max_allocated":
                max_allocated = value if max_allocated is None else reducer(max_allocated, value)
            elif holder == "max_reserved":
                max_reserved = value if max_reserved is None else reducer(max_reserved, value)
            elif holder == "min_free":
                min_free = value if min_free is None else reducer(min_free, value)
        process_peak = number(process.get("peak_rss_gb"))
        if process_peak is not None:
            max_process_peak = process_peak if max_process_peak is None else max(max_process_peak, process_peak)
    row.update(
        {
            "load_mean_s": load_stats.get("mean"),
            "load_min_s": load_stats.get("min"),
            "gen_mean_s": gen_stats.get("mean"),
            "gen_median_s": gen_stats.get("median"),
            "gen_min_s": gen_stats.get("min"),
            "gen_p90_s": gen_stats.get("p90"),
            "gpu_max_allocated_gb": max_allocated,
            "gpu_max_reserved_gb": max_reserved,
            "gpu_min_free_gb": min_free,
            "process_peak_rss_gb": max_process_peak,
            "placement": ",".join(placements),
        }
    )
    return row


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    all_keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in all_keys:
                all_keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=all_keys)
        writer.writeheader()
        writer.writerows(rows)


def parse_env(values: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Environment override must be KEY=VALUE, got {value!r}")
        key, item = value.split("=", 1)
        parsed[key] = item
    return parsed


def build_command(args: argparse.Namespace, name: str, config: ImageBackendConfig, output_dir: Path) -> list[str]:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "perf_image_backend.py"),
        "--backend",
        config.type,
        "--model-path",
        str(config.model_path or ""),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--steps",
        str(args.steps),
        "--cfg-scale",
        str(args.cfg_scale),
        "--seed",
        str(args.seed),
        "--warmup",
        str(args.warmup),
        "--iterations",
        str(args.iterations),
        "--prompt",
        args.prompt,
        "--prompt-mode",
        args.prompt_mode,
        "--output-dir",
        str(output_dir / name),
        "--continue-on-error",
    ]
    if config.transformer_path:
        command.extend(["--transformer-path", str(config.transformer_path)])
    if args.reload_between:
        command.append("--reload-between")
    if args.defer_load:
        command.append("--defer-load")
    if args.clear_cache_between:
        command.append("--clear-cache-between")
    if args.capture_progress:
        command.append("--capture-progress")
    if args.write_images:
        command.append("--write-images")
    return command


def print_table(rows: list[dict[str, object]]) -> None:
    print()
    print(f"{'target':24} {'status':10} {'load s':>9} {'gen s':>9} {'alloc GB':>9} {'free GB':>8} {'placement'}")
    print("-" * 104)
    for row in rows:
        print(
            f"{str(row.get('target', '')):24} "
            f"{str(row.get('status', '')):10} "
            f"{str(row.get('load_mean_s', '') or ''):>9} "
            f"{str(row.get('gen_mean_s', '') or ''):>9} "
            f"{str(row.get('gpu_max_allocated_gb', '') or ''):>9} "
            f"{str(row.get('gpu_min_free_gb', '') or ''):>8} "
            f"{str(row.get('placement', '') or '')}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare FLUX.2 Napkin Art backends in clean subprocesses."
    )
    parser.add_argument("--targets", default="all", help="Comma list or all. Known: current, flux2-9b-layerwise-fp8, flux2-9b-fp8, flux2-9b-kv-fp8, flux2-4b-int8.")
    parser.add_argument("--include-missing", action="store_true", help="Run targets even if configured paths are missing.")
    parser.add_argument("--prompt", default="early nineteenth-century Geneva family portrait, painterly illustration")
    parser.add_argument("--prompt-mode", choices=["same", "vary"], default="vary")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1850)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--reload-between", action="store_true")
    parser.add_argument("--defer-load", action="store_true")
    parser.add_argument("--clear-cache-between", action="store_true")
    parser.add_argument("--capture-progress", action="store_true")
    parser.add_argument("--write-images", action="store_true")
    parser.add_argument("--env", action="append", default=[], help="Environment override KEY=VALUE. Can repeat.")
    parser.add_argument("--enable-true-fp8", action="store_true")
    parser.add_argument("--drop-qwen-after-prompt", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "perf" / f"flux2-compare-{time.strftime('%Y%m%d-%H%M%S')}",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    targets = default_targets()
    names = selected_targets(args.targets, targets)
    env = os.environ.copy()
    env.update(parse_env(args.env))
    if args.enable_true_fp8:
        env["NAPKIN_ART_ENABLE_TRUE_FP8_LINEAR"] = "1"
        env.pop("NAPKIN_ART_DISABLE_TRUE_FP8_LINEAR", None)
    if args.drop_qwen_after_prompt:
        env["NAPKIN_ART_DROP_QWEN_AFTER_PROMPT"] = "1"

    rows: list[dict[str, object]] = []
    details: dict[str, object] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "targets": {},
    }
    for name in names:
        config = targets[name]
        target_dir = args.output_dir / name
        target_dir.mkdir(parents=True, exist_ok=True)
        missing = missing_paths(config)
        if missing and not args.include_missing:
            row = extract_summary(name, config, None, "missing", "; ".join(missing))
            rows.append(row)
            details["targets"][name] = {"status": "missing", "missing": missing, "config": config.to_dict()}
            print(f"Skipping {name}: missing {', '.join(missing)}")
            continue

        command = build_command(args, name, config, args.output_dir)
        print(f"Running {name}: {' '.join(command)}")
        started = time.perf_counter()
        completed = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
        elapsed = time.perf_counter() - started
        (target_dir / "stdout.txt").write_text(completed.stdout, encoding="utf-8", errors="replace")
        (target_dir / "stderr.txt").write_text(completed.stderr, encoding="utf-8", errors="replace")
        profile_path = target_dir / "profile.json"
        profile = None
        if profile_path.is_file():
            profile = json.loads(profile_path.read_text(encoding="utf-8"))
        status = "ok" if completed.returncode == 0 else "failed"
        error = "" if completed.returncode == 0 else completed.stderr[-2000:]
        row = extract_summary(name, config, profile, status, error)
        row["wall_seconds"] = round(elapsed, 4)
        rows.append(row)
        details["targets"][name] = {
            "status": status,
            "returncode": completed.returncode,
            "wall_seconds": round(elapsed, 4),
            "command": command,
            "config": config.to_dict(),
            "profile_path": str(profile_path) if profile_path.is_file() else None,
            "stdout_path": str(target_dir / "stdout.txt"),
            "stderr_path": str(target_dir / "stderr.txt"),
            "summary": row,
        }

    summary_csv = args.output_dir / "summary.csv"
    comparison_json = args.output_dir / "comparison.json"
    write_csv(summary_csv, rows)
    details["summary"] = rows
    comparison_json.write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")
    print_table(rows)
    print(f"\nSummary CSV: {summary_csv}")
    print(f"Comparison JSON: {comparison_json}")
    return 0 if all(row.get("status") in {"ok", "missing"} for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
