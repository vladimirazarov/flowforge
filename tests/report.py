"""Print aggregate numbers for generated programs across many configurations.

Usage: python -m tests.report [first_seed] [last_seed_exclusive] [--jobs N]

Configurations run in parallel processes (the pipeline uses global state, so
each process handles one configuration at a time).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import os
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

KEYS = ["runs", "runs_fully_ok", "runs_missing_nodes", "runs_with_hangs", "compile_errors",
        "paths", "ok", "ok_exact", "hang", "wrong_path", "no_inputs"]


def evaluate(job):
    seed, cx, crit = job
    from tests.program_check import check_program, generate
    with contextlib.redirect_stdout(io.StringIO()):
        r = check_program(*generate(seed, cx, crit))
    return cx, Counter(
        runs=1,
        runs_missing_nodes=bool(r.missing_nodes),
        runs_with_hangs=bool(r.hangs),
        runs_fully_ok=not (r.missing_nodes or r.duplicated_nodes or r.compile_error
                           or r.hangs or r.wrong_paths or r.paths_without_inputs),
        compile_errors=bool(r.compile_error),
        paths=len(r.paths) + r.paths_without_inputs,
        ok=sum(p.ok for p in r.paths),
        ok_exact=sum(p.exact for p in r.paths),
        hang=len(r.hangs),
        wrong_path=len(r.wrong_paths),
        no_inputs=r.paths_without_inputs,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=int, nargs="?", default=1)
    parser.add_argument("last", type=int, nargs="?", default=16)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()

    jobs = list(itertools.product(range(args.first, args.last), [1, 2, 3, 4], ["NC", "EC", "EPC", "PPC"]))
    total = Counter()
    by_cx = defaultdict(Counter)
    start = time.time()
    with Pool(args.jobs) as pool:
        for i, (cx, row) in enumerate(pool.imap_unordered(evaluate, jobs), 1):
            total.update(row)
            by_cx[cx].update(row)
            print(f"\r{i}/{len(jobs)} configurations, {time.time() - start:.0f}s", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)

    print("complexity  " + "  ".join(f"{k:>18}" for k in KEYS))
    for cx in sorted(by_cx):
        print(f"{cx:<10}  " + "  ".join(f"{by_cx[cx][k]:>18}" for k in KEYS))
    print(f"{'total':<10}  " + "  ".join(f"{total[k]:>18}" for k in KEYS))


if __name__ == "__main__":
    main()
