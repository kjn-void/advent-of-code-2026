// Day 4 — Perilous Pier (compute kernels)
//
//   * `day04_periods` (Part 1) — one thread per barcode finds its shortest period; SIMD sums
//   * `day04_giant_period`   (Part 2) — one SIMD-group per candidate period of the joined barcode, its
//                               lanes checking consecutive positions together; atomic min
//
// The kernels solve the WHOLE puzzle: Swift only parses the input into buffers, dispatches these
// kernels in one `gpu.run`, and reads the final answer back (scripts/gpu-lint.py checks this).
// Sequential steps run in a single-thread kernel; follow-up stages are further dispatches in the
// same encoder, never CPU code between them.
#include "AoCKernels.h"
#include "Day04Types.h"

using namespace metal;

namespace {

/// Whether `period` instructions can print the barcode `codes[0..<length]` (0 = `?`): every
/// readable color must equal the nearest readable color a whole number of periods before it.
/// Comparing with the nearest one is enough, since equality chains through the rest.
bool repeatsEvery(const device uchar* codes, uint length, uint period) {
    constexpr uchar kUnreadable = 0;  // `?`

    for (uint i = period; i < length; ++i) {
        const uchar color = codes[i];

        if (color == kUnreadable) {
            continue;
        }

        // Walk back one period at a time to the nearest readable color in the same class.
        for (uint earlier = i - period;; earlier -= period) {
            if (codes[earlier] != kUnreadable) {
                if (codes[earlier] != color) {
                    return false;
                }

                break;
            }

            const bool firstInClass = earlier < period;

            if (firstInClass) {
                break;
            }
        }
    }

    return true;
}

}  // namespace

/// Part 1: the total of every barcode's shortest repeating period.
///
/// Inputs (from `Day04.part1`):
///   colors   [buffer(0)]  Color codes of all barcodes back to back, parsed in `Day04.init`:
///                         0 for `?`, then `r o y g b v` as 1...6.
///   barcodes [buffer(1)]  `params.count` records `(offset into colors, length)`, one per barcode.
///   total    [buffer(2)]  Zeroed 2-element `{lo, hi}` 64-bit atomic accumulator.
///   params   [buffer(3)]  `Day04Params { count }` = number of barcodes.
///
/// GPU computation:
///   One thread per barcode tries `p = 1, 2, …` and stops at the first period every readable color
///   agrees with (the whole length always works). Out-of-range threads contribute 0, and
///   `aoc::reduceAdd64` adds the periods per SIMD-group into `total`.
///
/// Output -> Final answer (`Day04.part1`):
///   CPU reads `total.uint64()` (`lo | (hi << 32)`) directly as the Part 1 answer.
[[kernel]] void day04_periods(const device uchar* colors [[buffer(0)]], const device uint2* barcodes [[buffer(1)]],
                              device atomic_uint* total [[buffer(2)]], constant Day04Params& params [[buffer(3)]],
                              uint i [[thread_position_in_grid]]) {
    uint period = 0;

    if (i < params.count) {
        const uint2 barcode = barcodes[i];
        const device uchar* codes = colors + barcode.x;
        const uint length = barcode.y;

        period = length;  // the whole barcode always fits

        for (uint p = 1; p < length; ++p) {
            if (repeatsEvery(codes, length, p)) {
                period = p;
                break;
            }
        }
    }

    aoc::reduceAdd64(period, total);
}

/// Part 2: the shortest period of all barcodes joined into one.
///
/// Inputs (from `Day04.part2`):
///   colors         [buffer(0)]  The same color codes as part 1. Parsing skipped the newlines, so the first
///                               `params.count` codes are exactly the giant barcode.
///   shortestPeriod [buffer(1)]  1-element atomic minimum, preset to `params.count` (always a valid period).
///   params         [buffer(2)]  `Day04Params { count }` = length of the giant barcode.
///
/// GPU computation:
///   One SIMD-group tests each candidate period `p = threadIndex / simdWidth + 1` in coalesced 32-byte
///   waves over the whole barcode. All lanes share `shortestPeriod` via `simd_broadcast_first` so exits stay
///   uniform, bail together via `simd_any` on the first clash, and lane 0 lowers `shortestPeriod` with
///   `atomic_fetch_min` when every position agrees.
///
/// Output -> Final answer (`Day04.part2`):
///   CPU reads `shortestPeriod[0]` directly as the Part 2 answer.
namespace {

bool clashesAt(const device uchar* colors, uint i, uint period, uint count) {
    constexpr uchar kUnreadable = 0;  // `?`

    if (i >= count) {
        return false;
    }

    const uchar color = colors[i];

    if (color == kUnreadable) {
        return false;
    }

    for (uint earlier = i - period;; earlier -= period) {
        const uchar prior = colors[earlier];

        if (prior != kUnreadable) {
            return prior != color;
        }

        if (earlier < period) {
            return false;
        }
    }
}

}  // namespace

[[kernel]] void day04_giant_period(const device uchar* colors [[buffer(0)]],
                                   device atomic_uint* shortestPeriod [[buffer(1)]],
                                   constant Day04Params& params [[buffer(2)]],
                                   uint threadIndex [[thread_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]], uint simdWidth [[threads_per_simdgroup]]) {
    const uint period = threadIndex / simdWidth + 1;
    const uint initialBest = simd_broadcast_first(atomic_load_explicit(shortestPeriod, memory_order_relaxed));

    if (period >= params.count || period >= initialBest) {
        return;
    }

    for (uint base = period; base < params.count; base += simdWidth) {
        if (simd_any(clashesAt(colors, base + lane, period, params.count))) {
            return;
        }

        if (((base - period) & 255u) == 0u) {
            const uint bestSoFar = simd_broadcast_first(atomic_load_explicit(shortestPeriod, memory_order_relaxed));

            if (period >= bestSoFar) {
                return;
            }
        }
    }

    if (lane == 0) {
        atomic_fetch_min_explicit(shortestPeriod, period, memory_order_relaxed);
    }
}
