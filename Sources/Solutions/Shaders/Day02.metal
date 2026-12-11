// Day 2 — Fulminating Farmland (compute kernels)
//
// GPU compute kernels:
//   * `day02_sum_distances`      (Part 1) — sums the distance of every move in parallel
//   * `day02_count_colors`       (Part 2) — counts instructions per color
//   * `day02_rearranged_distance` (Part 2) — turns those counts into the rearranged greedy total in O(1)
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
[[kernel]] void day02_sum_distances(const device uchar* program [[buffer(0)]], device atomic_uint* total [[buffer(1)]],
                                    constant Day02Params& params [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint distance = 0;

    if (i < params.count) {
        constexpr uint kStartColor = 0;  // red
        const uint from = i == 0 ? kStartColor : uint(program[i - 1]);
        const uint to = program[i];

        distance = (to + DAY02_COLORS - 1u - from) % DAY02_COLORS + 1u;
    }

    aoc::reduceAdd64(distance, total);
}

/// Part 2: counts how many instructions target each of the `DAY02_COLORS` colors.
///
/// Inputs (from `Day02.part2` / `Day02.colorCounts`):
///   program [buffer(0)]  `params.count` color indices 0..5 (`r, o, y, g, b, v`).
///   counts  [buffer(1)]  Zeroed `DAY02_COLORS`-element atomic histogram, one slot per color.
///   params  [buffer(2)]  `Day02Params { count }` = number of instructions in `program`.
///
/// GPU computation:
///   Every lane joins all `DAY02_COLORS` SIMD-group reductions (`c = 0..<DAY02_COLORS`, with
///   out-of-range lanes contributing 0) so `aoc::reduceAdd` executes in uniform control flow and accumulates each
///   color's frequency into `counts[c]`.
///
/// Output -> `day02_rearranged_distance`, dispatched right after in the same encoder (`Day02.part2`).
[[kernel]] void day02_count_colors(const device uchar* program [[buffer(0)]], device atomic_uint* counts [[buffer(1)]],
                                   constant Day02Params& params [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    constexpr uint kNoColor = DAY02_COLORS;  // out-of-range lanes count toward no color
    const uint color = i < params.count ? uint(program[i]) : kNoColor;

    for (uint c = 0; c < DAY02_COLORS; ++c) {
        aoc::reduceAdd(color == c ? 1u : 0u, &counts[c]);
    }
}

/// Part 2: the rearranged program's total distance, from the color counts alone.
///
/// Inputs (from `Day02.part2`, after `day02_count_colors` in the same serial encoder):
///   counts [buffer(0)]  `DAY02_COLORS` instruction counts, one per color (`r, o, y, g, b, v`).
///   total  [buffer(1)]  2-element `{lo, hi}` 64-bit result.
///
/// GPU computation:
///   The greedy rearrangement always takes the longest move: the color it stands on (a full lap,
///   `DAY02_COLORS`) while any is left, otherwise the color just behind it in the cycle. So it
///   uses up the colors in reverse-cycle order `r, v, b, g, y, o`, each once. One thread walks that
///   order from red: for each color with `counts[c] > 0`, add the move onto it,
///   `(c + DAY02_COLORS - 1 - at) % DAY02_COLORS + 1`, plus `DAY02_COLORS * (counts[c] - 1)` for
///   its other instructions, and stand on `c`.
///
/// Output -> Final answer (`Day02.part2`):
///   CPU reads `total.uint64()` (`lo | (hi << 32)`) directly as the Part 2 answer.
[[kernel]] void day02_rearranged_distance(const device uint* counts [[buffer(0)]], device uint* total [[buffer(1)]],
                                          uint i [[thread_position_in_grid]]) {
    if (i != 0) {
        return;
    }

    constexpr uint kDrainOrder[DAY02_COLORS] = {0u, 5u, 4u, 3u, 2u, 1u};  // r, v, b, g, y, o
    uint standingOn = 0;                                                  // red
    ulong distance = 0;

    for (uint k = 0; k < DAY02_COLORS; ++k) {
        const uint color = kDrainOrder[k];
        const ulong count = counts[color];

        if (count > 0) {
            const ulong moveOnto = (color + DAY02_COLORS - 1u - standingOn) % DAY02_COLORS + 1u;
            const ulong fullLaps = DAY02_COLORS * (count - 1u);  // every other one is a full lap

            distance += moveOnto + fullLaps;
            standingOn = color;
        }
    }

    total[0] = uint(distance);
    total[1] = uint(distance >> 32);
}
