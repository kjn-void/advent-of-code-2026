#!/usr/bin/env python3
"""Compare median wall times from two local release --bench --markdown reports.

Use the same inputs on a quiet Mac. Reports cannot verify input identity or load.
Repeat slow runs to check for noise. GPU means are excluded.
"""

import argparse
import re
import sys
from decimal import Decimal
from pathlib import Path

HEADERS = {
    "Single run": "Puzzle | Parse | Part 1 | Part 1 GPU | Part 2 | Part 2 GPU | Parse + both | Iterations",
    "Stream": "Puzzle | Part 1 | Part 1 GPU | Part 2 | Part 2 GPU | Both | Iterations",
}
NANOSECONDS = {"ns": 1, "µs": 1_000, "ms": 1_000_000, "s": 1_000_000_000}


def duration(cell):
    match = re.fullmatch(r"(\d+(?:\.\d+)?) (ns|µs|ms|s)", cell)
    if not match or Decimal(match[1]) <= 0:
        raise ValueError(f"expected a positive duration, got {cell!r}")
    return Decimal(match[1]) * NANOSECONDS[match[2]]


def report(text):
    intro, *sections = re.split(r"^## (.+)$", text, flags=re.MULTILINE)
    title = re.match(r"# Benchmark Summary — (.+)\n\nRelease build\.", intro)
    if not title or not title[1].strip():
        raise ValueError("missing release benchmark header or machine")
    if sorted(sections[::2]) != sorted(HEADERS):
        raise ValueError("expected one Single run and one Stream table")

    times = {}
    puzzles = {}
    for mode, body in zip(sections[::2], sections[1::2]):
        rows = [line.strip("| ") for line in body.splitlines() if line.startswith("|")]
        if len(rows) < 3 or rows[0] != HEADERS[mode] or not rows[1].startswith("---"):
            raise ValueError(f"missing or malformed {mode} table")
        columns = rows[0].split(" | ")
        puzzles[mode] = {}
        for row in rows[2:]:
            cells = row.split(" | ")
            puzzle = cells[0]
            if len(cells) != len(columns) or not puzzle or puzzle in puzzles[mode]:
                raise ValueError(f"{mode}: malformed or duplicate row for {puzzle!r}")
            if not re.fullmatch(r"[1-9]\d*", cells[-1]):
                raise ValueError(f"{mode}, {puzzle}: expected positive iterations")
            for phase, cell in zip(columns[1:-1], cells[1:-1]):
                if phase.endswith(" GPU") or (phase == "Part 2" and cell == "-"):
                    continue
                times[mode, puzzle, phase] = duration(cell)
            puzzles[mode][puzzle] = (mode, puzzle, "Part 2") in times

    if puzzles["Single run"] != puzzles["Stream"]:
        raise ValueError("puzzles or supported parts differ between modes")
    return title[1].strip(), times


def regressions(before, after, limit):
    machine, old = report(before)
    other, new = report(after)
    if machine != other:
        raise ValueError(f"machines differ: {machine} vs {other}")
    if old.keys() != new.keys():
        raise ValueError("puzzles or supported parts differ between reports")

    failures = []
    for key, baseline in old.items():
        change = 100 * (new[key] - baseline) / baseline
        if change > limit:
            label = ", ".join(key)
            failures.append(f"{label}: {baseline / 1000:.3f} → {new[key] / 1000:.3f} µs (+{change:.2f}%)")
    return failures


def self_test():
    sample = f"""# Benchmark Summary — Test Mac

Release build.
## Single run
| {HEADERS['Single run']} |
| -------- | ------: | ------: | ------: | ------: | ------: | ------: | ------: |
| Day 12 | 500 ns | 1000 µs | 5 µs | - | - | 1.00 ms | 20 |
## Stream
| {HEADERS['Stream']} |
| -------- | ------: | ------: | ------: | ------: | ------: | ------: |
| Day 12 | 1.00 ms | 5 µs | - | - | 0.001 s | 12 |
"""
    at_limit = sample.replace("1000 µs", "1.10 ms").replace("5 µs", "8 ms")
    assert not regressions(sample, at_limit, 10)
    slower = at_limit.replace("0.001 s", "1200 µs")
    assert len(regressions(sample, slower, 10)) == 1
    for token, replacement in [
        ("Release build.", "Debug build."),
        ("Test Mac", "Other Mac"),
        ("Day 12", "Day 11"),
        ("## Stream", "## Single run"),
        ("20 |", "0 |"),
        ("500 ns", "-"),
        ("- | - | 0.001 s", "1 ms | 1 ms | 0.001 s"),
    ]:
        try:
            regressions(sample, sample.replace(token, replacement), 10)
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid change to {token}")
    print("compare-benchmarks self-test passed")


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return 0

    parser = argparse.ArgumentParser(description=__doc__, epilog="Run synthetic tests with --self-test.")
    parser.add_argument("before", type=Path, metavar="BEFORE.md")
    parser.add_argument("after", type=Path, metavar="AFTER.md")
    parser.add_argument("--limit", default="10", help="allowed percentage increase per wall time (default 10)")
    args = parser.parse_args()
    if not re.fullmatch(r"\d+(?:\.\d+)?", args.limit):
        parser.error("--limit must be a nonnegative percentage")
    try:
        before = args.before.read_text(encoding="utf-8")
        after = args.after.read_text(encoding="utf-8")
        failures = regressions(before, after, Decimal(args.limit))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if failures:
        print(*failures, sep="\n")
        print(f"Wall times over the {args.limit}% limit: {len(failures)}. Repeat to check noise.")
        return 1
    print(f"No wall time increased by more than {args.limit}%.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
