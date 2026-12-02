// Day 1 — Dusty Shed (compute kernel)
//
// Builds a frequency histogram of all input IDs on the GPU once during `Day01.init`, which both
// Part 1 and Part 2 then scan on the CPU.
#include "AoCKernels.h"
#include "Day01Types.h"

using namespace metal;

/// Counts how many times each ID appears in the puzzle input.
///
/// Inputs (from `Day01.init`):
///   ids     [buffer(0)]  `params.count` non-negative integer IDs (each <= 2^21), parsed directly
///                        into a shared GPU buffer from the puzzle input.
///   counts  [buffer(1)]  Zero-initialized array of `maxID + 1` atomic counters, indexed by ID.
///   params  [buffer(2)]  `Day01Params { count }` = number of IDs in `ids`.
///
/// GPU computation:
///   One thread per input ID atomically increments `counts[ids[i]]` by 1.
///
/// Output -> Final answer (`Day01.ranked` / `part1` / `part2`):
///   `counts[id]` holds the exact occurrence count of `id`. On the CPU, `Day01.ranked(3, ...)`
///   scans non-zero entries of `counts` (checking for cutoff ties) and multiplies:
///     * Part 1: the 3 IDs with the largest counts.
///     * Part 2: the 3 IDs with the smallest non-zero counts.
[[kernel]] void day01_histogram(const device uint* ids [[buffer(0)]], device atomic_uint* counts [[buffer(1)]],
                                constant Day01Params& params [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= params.count) {
        return;
    }
    atomic_fetch_add_explicit(&counts[ids[i]], 1u, memory_order_relaxed);
}
