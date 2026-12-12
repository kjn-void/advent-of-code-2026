---
name: solve-puzzle
description: How to solve or change an Advent of Code puzzle in this repository so the GPU does the whole solve. Use when adding a new day (scripts/new-day.sh), writing or changing a solution's part1/part2 (Sources/Solutions/DayNN.swift, ExampleNN.swift) or its compute kernels (Shaders/DayNN.metal), or when scripts/gpu-lint.py reports a finding.
---

# Solving a puzzle: the CPU parses, the GPU solves

The point of this repository is that **Metal kernels compute the whole answer**. Swift only turns
the input into GPU-friendly buffers and reads the final value back. `scripts/gpu-lint.py` (run by
`scripts/lint.sh` and CI) enforces it.

## The rule

| Where | Allowed |
|-------|---------|
| `init(input:gpu:)` | Parsing and validation: build flat buffers (`gpu.buffer(capacity:…) { dst in … }`, `Grid`, structs from `DayNNTypes.h`), allocate scratch, create pipelines. |
| `part1()` / `part2()` and everything they call | Clear buffers allocated in `init`, set up parameters, batch dispatches in one `gpu.run` when possible and decode the final answer in O(1). |
| Inside `gpu.run { encoder in … }` | Swift still runs on the CPU. Encode work, including loops that drive dispatches. Put the computation in Metal. |
| The visualization (`DayNNScene`) | CPU data prep is fine; drawing runs on the GPU. |

Avoid CPU computation on the solve path, even inside `gpu.run`. That includes loops, `.map` / `.reduce` / `.sorted` /
`.max(` / `.filter` / `.array` read-backs, building lookup tables, walking paths, ranking or
summing results. If it computes part of the answer, it belongs in a kernel.

## Patterns for the awkward cases

- **Inherently sequential work** (a walk, a simulation, a state machine): a single-thread kernel
  (`if (i != 0) return;`). It is still the GPU's job, and it keeps everything in one command
  buffer. Examples: `example02_walk`, `example03_height`.
- **Several stages:** several `encoder.dispatch` calls in one `gpu.run`. The encoder is serial, so
  each dispatch sees the previous one's writes. Example: Example 2 builds its jump table, walks,
  then searches, in one encoder.
- **A count only the GPU knows** (how many candidates a walk found): dispatch the maximum
  possible count and have the kernel read the real count from a device buffer and return early.
  Example: `example02_search` reads `walk.candidateCount`.
- **Top-k / ranking:** SIMD-group reductions (`simd_max`) over packed `uint2(rank, tiebreak)` keys,
  repeated pass after pass into ping-pong buffers, then a one-thread finisher kernel. Example:
  `day01_rank` / `day01_answer`.
- **Closed forms over a histogram:** count on the GPU, then a one-thread kernel applies the
  formula. Example: `day02_count_colors` → `day02_rearranged_distance`.
- **Hash tables, cycle detection, memo tables:** in device memory, written by the kernel.
  Example 3 keeps an open-addressing table and contour store for exact cycle detection.
- **64-bit answers:** `aoc::reduceAdd64` / `aoc::atomicAdd64` into a `{lo, hi}` pair, read with
  `buffer.uint64()`, or a result struct with `uint64_t`. `aoc::reduceAdd*` needs uniform control
  flow: give out-of-range threads 0, don't return early before it.
- **Iterate until stable:** a `changed` flag (`aoc::markChanged`) and a CPU loop around `gpu.run`
  is fine. The loop only drives the GPU, and the linter allows loops whose body dispatches.

## Shared POD structs (`DayNNTypes.h`)

- **Compose small sub-structs:** keep each leaf POD struct cohesive and small (≤ 8–10 fields); if a
  uniform or result struct grows past ~12 fields, compose nested POD sub-structs inside it rather
  than accumulating a large flat struct (nested C structs stay one contiguous GPU buffer).
- **Pack multi-flag states:** combine related boolean/state switches into a documented
  `uint32_t flags` bitmask with `#define` bit constants instead of separate `uint32_t` fields.
- **Guard the ABI layout:** `#include "AoCShared.h"`, order wide types (`simd_float4`/`simd_float3`,
  `simd_float2`, `uint64_t`) cleanly with explicit padding so there are no hidden holes, and add
  `AOC_ASSERT_SIZE(Type, Bytes);` for every shared struct.

## Language & naming

- **American English** everywhere — identifiers, types, comments, captions, and docs (`neighbor`,
  `color`, `center`/`centered`, `gray`, `labeling`, `traveled`).
- **Problem terminology:** name types, functions, and variables after the puzzle's own concepts.
- **Explain the idea first.** See AGENTS.md. Give the goal, insight, algorithm, correctness
  argument and complexity before GPU details. State and verify input-specific assumptions.
- **Keep functions small:** cyclomatic complexity must stay ≤ 10 in Swift, Metal, and C headers
  (`scripts/complexity-lint.py`).

## Workflow

1. `scripts/new-day.sh N` (or `make new-day D=N`) scaffolds the files from `templates/`.
2. Parse in `init`, put shared structs in `Sources/AoCShared/include/DayNNTypes.h`.
3. Write the kernels with the header comment format used everywhere: **Inputs** (buffers and
   what produced them), **GPU computation**, **Output ->** (the final answer, or the next kernel).
4. Replace the template sum with a worked example and expected answers for each supported part.
   Register the examples in `RegisteredSolutionTests` and add a plain independent CPU reference
   in tests. Mark it with `@Test(.tags(.cpuReference))` and use public or generated inputs.
   Use `check` to exercise buffer reuse in both orders. Test edge cases and fallbacks.
5. `scripts/format.sh`, `scripts/gpu-lint.py`, then `scripts/lint.sh --fast` and `swift test`.
   Code is spaced out as the `code-spacing` skill describes.
6. Update `algorithm(part:)` (the info-button text) so it says what runs on the GPU.

## When the linter complains

- `partN() never reaches a ComputeEncoder dispatch` means the part needs a real dispatch.
  Keep helpers in the same day’s Swift files so the linter can follow them.
- `GPU buffer allocated on the solve path` means to allocate it in `init` and reset it per call.
- `CPU \`for\` loop on the solve path` / `CPU \`.map\` …`: move that work into a kernel (see the
  patterns above). For a tiny fixed-size decode, write it without the loop
  (`[Int(r.ids.0), Int(r.ids.1), Int(r.ids.2)]`).
- Require explicit approval for exceptions. Record the precise suppression and reason in
  `scripts/check-policy.py`. Never silence a check just to pass CI.
