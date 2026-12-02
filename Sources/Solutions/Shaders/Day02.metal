// Day 2 — Fulminating Farmland (compute kernels)
//
// Two independent GPU compute kernels:
//   * `day02_travel` (Part 1) — sums the distance of every move in parallel
//   * `day02_counts` (Part 2) — counts instructions per color so the CPU can evaluate the
//                               rearranged greedy total in O(1)
#include "AoCKernels.h"
#include "Day02Types.h"

using namespace metal;

/// Part 1: total distance traveled by following the robot's program as written.
///
/// Inputs (from `Day02.part1`):
///   program [buffer(0)]  `params.count` color indices 0..5 (`r=0, o=1, y=2, g=3, b=4, v=5`),
///                        parsed straight into a shared GPU buffer from the puzzle input.
///   total   [buffer(1)]  Zeroed 2-element `{lo, hi}` 64-bit atomic accumulator.
///   params  [buffer(2)]  `Day02Params { count }` = number of instructions in `program`.
///
/// GPU computation:
///   One thread per instruction `i` reads the color it leaves from (`0` = red for `i == 0`,
///   otherwise `program[i - 1]`) and its target color `program[i]`, computes the distance
///   `(to + DAY02_COLORS - 1 - from) % DAY02_COLORS + 1` (in 1..DAY02_COLORS), and reduces
///   per SIMD-group into `total` via `aoc::reduceAdd64`.
///
/// Output -> Final answer (`Day02.part1`):
///   CPU reads `total.uint64()` (`lo | (hi << 32)`) directly as the Part 1 answer.
[[kernel]] void day02_travel(const device uchar* program [[buffer(0)]], device atomic_uint* total [[buffer(1)]],
                             constant Day02Params& params [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint distance = 0;
    if (i < params.count) {
        const uint from = i == 0 ? 0u : uint(program[i - 1]);
        distance = (uint(program[i]) + DAY02_COLORS - 1u - from) % DAY02_COLORS + 1u;
    }
    aoc::reduceAdd64(distance, total);
}

/// Part 2: counts how many instructions target each of the `DAY02_COLORS` colors.
///
/// Inputs (from `Day02.colorCounts`):
///   program [buffer(0)]  `params.count` color indices 0..5 (`r, o, y, g, b, v`).
///   counts  [buffer(1)]  Zeroed `DAY02_COLORS`-element atomic histogram, one slot per color.
///   params  [buffer(2)]  `Day02Params { count }` = number of instructions in `program`.
///
/// GPU computation:
///   Every lane joins all `DAY02_COLORS` SIMD-group reductions (`c = 0..<DAY02_COLORS`, with
///   out-of-range lanes contributing 0) so `aoc::reduceAdd` executes in uniform control flow and accumulates each
///   color's frequency into `counts[c]`.
///
/// Output -> Final answer (`Day02.part2` -> `Day02.rearrangedDistance`):
///   CPU reads `counts[0..5]` and evaluates the greedy closed form in reverse-cycle order
///   `[r(0), v(5), b(4), g(3), y(2), o(1)]`: starting at `at = 0` (red), for each color with
///   `counts[c] > 0`, add `distance(from: at, to: c) + DAY02_COLORS * (counts[c] - 1)` and set
///   `at = c`.
[[kernel]] void day02_counts(const device uchar* program [[buffer(0)]], device atomic_uint* counts [[buffer(1)]],
                             constant Day02Params& params [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint color = i < params.count ? uint(program[i]) : DAY02_COLORS;  // out of range: counts nowhere
    for (uint c = 0; c < DAY02_COLORS; ++c) {
        aoc::reduceAdd(color == c ? 1u : 0u, &counts[c]);
    }
}
