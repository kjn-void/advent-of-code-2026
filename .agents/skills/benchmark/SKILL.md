---
name: benchmark
description: How to benchmark puzzles in this repository and record the results in README.md's "Benchmark results" tables, on this Mac (Apple M3 Max) or on the Apple M6 over SSH (host `m6`). Use when asked to benchmark a day, fill in missing benchmark rows, or update the M3 Max or M6 tables.
---

# Benchmarking in advent-of-code-2026

README.md ends with "Benchmark results": one section per machine (Apple M3 Max, Apple M6), each
with a **Single run** table and a **Stream** table (the modes are explained in README's
"Benchmarks" section). A row is only worth recording if it was measured on a quiet machine with
the current solver.

## Keep the machine awake

Every benchmark command runs under `caffeinate`. A Mac that idles into sleep mid-run produces
garbage or nothing.

- **The M6 (`ssh m6`) must be fully awake, not just answering.** Over SSH it is often only in a
  *dark wake*: `caffeinate -i` doesn't keep it from going back to sleep between commands, and the
  GPU runs slower (day 12 took up to 20 % longer). Start a time-limited guard before anything else:
  `ssh m6 'nohup caffeinate -u -s -i -t 2700 >/dev/null 2>&1 &'` (45 minutes; it exits by itself).
  `-u` wakes it fully and turns the display on, `-s` keeps it from sleeping at all on AC power.
  Without `-t`, `-u` only lasts 5 seconds.
- Check that it worked: `ssh m6 'pmset -g assertions | head -9'` must show `UserIsActive 1` and
  `PreventSystemSleep 1`.
- Wrap the M6 commands themselves, builds included, in `caffeinate -s -i`.
- Locally: `caffeinate -i "$BIN" --bench …`.

## Procedure

1. **Build release.** Always benchmark release builds:
   `swift build -c release --product aoc2026`, then `BIN=$(swift build -c release --show-bin-path)/aoc2026`.
2. **Check the load.** `uptime` and `ps -Ao pcpu,comm -r | head`. Other sessions' servers,
   builds or `mediaanalysisd` skew the numbers, on the GPU too.
3. **Run a control.** Benchmark Day 06 (`caffeinate -i "$BIN" --bench --markdown <scratch>/control.md 6`)
   and compare it with that machine's existing Day 06 rows. Go on only if it is within about 10 %.
   If not, stop and report the numbers; do not record anything.
4. **Benchmark the days** one at a time, each to its own Markdown file:
   `caffeinate -i "$BIN" --bench --markdown <scratch>/dayNN.md N`. Each file holds the day's
   single-run row first and its stream row second.
5. **Run the control again.** If it moved by more than about 10 %, the run was disturbed: redo it.
   A steady control doesn't prove the day itself was: if two runs of the day differ by more than
   about 10 %, find out why before recording either.
6. **Update README.md**: replace or add the rows in that machine's two tables, in day order, and
   keep the note under the machine heading true (it lists rows that are stale or missing).

For optimization work save reports before and after the change on the same machine and inputs.
Run `scripts/compare-benchmarks.py before.md after.md`. A median wall time increase over 10%
fails the comparison. Repeat on a quiet machine and report persistent regressions.

## Which rows are stale

A row is stale when the day's solver changed after the row was measured. Compare the commit that
added the row with the solver's history:

```bash
git log --format='%h %ad %s' --date=iso -S '| Day 09 | 263.1' -- README.md      # when the row came in
git log --format='%h %ad %s' --date=iso -- Sources/Solutions/Day09.swift Sources/Solutions/Shaders/Day09.metal
```

## The M6 over SSH

- Only use the remote host and transfer inputs when the user has authorized that scope.
- Host `m6`, checkout at `~/repos/advent-of-code-2026`. Check `git status` there is clean, then
  `git pull --ff-only` so it runs the same commit as here.
- Puzzle inputs are gitignored, so the M6 may lack new days. Copy them from this Mac:
  `scp input/2026/dayNN.txt m6:repos/advent-of-code-2026/input/2026/`. Never copy or write the
  AoC session cookie.
- Build and benchmark on the M6 (with the guard running, under `caffeinate -s -i`), bring the
  Markdown files back with `scp`, and edit README.md here, not on the M6.

## Committing

Only README.md changes. Follow the git-commit skill; the subject names the days and the machine
(`Benchmark days 7 to 10 on the M3 Max`), and the body says which control was run and how it came out.
