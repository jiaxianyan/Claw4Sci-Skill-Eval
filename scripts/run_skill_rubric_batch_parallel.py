#!/usr/bin/env python3
"""Run evaluate_skill_rubric.py in parallel for every skill in public/skill-survey-data.json.

Works on Windows, macOS, and Linux (no GNU parallel required).

Usage (from repo root):

    python scripts/run_skill_rubric_batch_parallel.py
    python scripts/run_skill_rubric_batch_parallel.py --jobs 8 --skip-llm --skip-links
    python scripts/run_skill_rubric_batch_parallel.py --random-sample 200 --seed 42

Any flags not consumed by this script are forwarded to evaluate_skill_rubric.py
(same as passing them after the skill path when invoking that script directly).

Environment: OPENROUTER_API_KEY and other vars are inherited by child processes.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Batch-run evaluate_skill_rubric.py over skill-survey-data.json entries."
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=16,
        help="Max concurrent evaluations (default: 16)",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="Directory for per-skill .log files (default: logs/skill-rubric-batch/<timestamp>)",
    )
    parser.add_argument(
        "--data-json",
        type=Path,
        default=None,
        help="JSON array with objects containing local_path (default: <repo>/public/skill-survey-data.json)",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root (default: parent of scripts/)",
    )
    parser.add_argument(
        "--random-sample",
        type=int,
        default=None,
        metavar="N",
        help="Randomly choose N skills from the list (no replacement). If N exceeds list size, use all.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed for --random-sample (omit for nondeterministic runs)",
    )
    args, rubric_argv = parser.parse_known_args()
    return args, rubric_argv


def main() -> int:
    args, rubric_argv = parse_args()
    repo_root = (args.repo_root or Path(__file__).resolve().parent.parent).resolve()
    data_path = (args.data_json or repo_root / "public" / "skill-survey-data.json").resolve()
    eval_script = repo_root / "scripts" / "evaluate_skill_rubric.py"

    if not data_path.is_file():
        print(f"Missing data file: {data_path}", file=sys.stderr)
        return 1
    if not eval_script.is_file():
        print(f"Missing evaluator: {eval_script}", file=sys.stderr)
        return 1

    if args.log_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        log_dir = repo_root / "logs" / "skill-rubric-batch" / stamp
    else:
        log_dir = args.log_dir.resolve()
    log_dir.mkdir(parents=True, exist_ok=True)

    with data_path.open(encoding="utf-8") as f:
        rows = json.load(f)
    paths: list[str] = []
    for item in rows:
        lp = item.get("local_path")
        if isinstance(lp, str) and lp.strip():
            paths.append(lp.strip())

    if not paths:
        print("No local_path entries found.", file=sys.stderr)
        return 1

    total_loaded = len(paths)
    if args.random_sample is not None:
        if args.random_sample < 1:
            print("--random-sample must be >= 1", file=sys.stderr)
            return 1
        rng = random.Random(args.seed)
        k = min(args.random_sample, len(paths))
        paths = rng.sample(paths, k=k)

    print(f"Repo:    {repo_root}")
    print(f"Data:    {data_path}")
    if args.random_sample is not None:
        seed_note = f", seed={args.seed}" if args.seed is not None else ""
        print(f"Skills:  {len(paths)} (random sample of {total_loaded}{seed_note})")
    else:
        print(f"Skills:  {len(paths)}")
    print(f"Jobs:    {args.jobs}")
    print(f"Logs:    {log_dir}")
    if rubric_argv:
        print(f"Extra:   {' '.join(rubric_argv)}")
    print()

    lock = Lock()
    done = 0

    def run_one(local_path: str) -> tuple[str, int]:
        nonlocal done
        skill_path = (repo_root / local_path).resolve()
        safe = local_path.replace("\\", "__").replace("/", "__")
        log_file = log_dir / f"{safe}.log"
        cmd = [sys.executable, str(eval_script), str(skill_path), *rubric_argv]
        with log_file.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(
                cmd,
                cwd=repo_root,
                stdout=lf,
                stderr=subprocess.STDOUT,
                text=True,
            )
        with lock:
            done += 1
            print(f"[{done}/{len(paths)}] exit={proc.returncode}  {local_path}")
        return local_path, proc.returncode

    failures: list[tuple[str, int]] = []
    max_workers = max(1, args.jobs)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(run_one, p): p for p in paths}
        for fut in as_completed(futures):
            local_path, code = fut.result()
            if code != 0:
                failures.append((local_path, code))

    print()
    print(f"Done. Logs under: {log_dir}")
    if failures:
        print(f"Failed ({len(failures)}):", file=sys.stderr)
        for p, c in failures:
            print(f"  {c}  {p}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
