// Day 1 — Dusty Shed (compute kernels)
//
// The whole puzzle runs on the GPU:
//   * `day01_histogram` (once, in `Day01.init`) counts every ID into a table indexed by ID
//   * `day01_rank`      (per part, repeated) keeps the best 4 (count, ID) pairs of every 32
//                       entries, shrinking the table eightfold per pass until 4 are left
//   * `day01_answer`    (per part) checks those 4 for a tie for third place and multiplies the
//                       top three IDs
#include "AoCKernels.h"
#include "Day01Types.h"

using namespace metal;

/// `kFlip - x` reverses the order of `x`: ranks and tiebreaks where smaller should win are stored flipped.
constant uint kFlip = 0xFFFFFFFFu;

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
/// Output -> `day01_rank` (both parts): `counts[id]` holds the exact occurrence count of `id`.
[[kernel]] void day01_histogram(const device uint* ids [[buffer(0)]], device atomic_uint* counts [[buffer(1)]],
                                constant Day01Params& params [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= params.count) {
        return;
    }

    const uint id = ids[i];

    atomic_fetch_add_explicit(&counts[id], 1u, memory_order_relaxed);
}

/// One pass of a top-4 reduction over the histogram.
///
/// Inputs (from `Day01.topThree`, one dispatch per pass in a single serial encoder):
///   counts [buffer(0)]  The histogram (`counts[id]`), read on the first pass only.
///   keys   [buffer(1)]  The keys the previous pass kept (`params.count` of them), later passes.
///   out    [buffer(2)]  4 keys per SIMD-group of this pass, best first.
///   params [buffer(3)]  `Day01RankParams { count, flags }`.
///
/// GPU computation:
///   A key is a `uint2 (rank, tiebreak)` compared as a 64-bit number, so that the best ID has the
///   largest key and 0 means "nothing":
///     rank     = count (most often) or 0xFFFFFFFF - count (fewest; IDs with count 0 get key 0)
///     tiebreak = 0xFFFFFFFF - id, so equal counts rank the smaller ID first
///   Each SIMD-group picks its 4 largest keys with four rounds of `simd_max` (on the rank, then on
///   the tiebreak among lanes with that rank; keys are unique, so exactly one lane holds it and
///   drops out). Every lane takes part in every round (out-of-range lanes hold key 0), so the SIMD
///   operations run in uniform control flow.
///
/// Output -> the next pass, or `day01_answer` once a pass had a single SIMD-group (4 keys left).
[[kernel]] void day01_rank(const device uint* counts [[buffer(0)]], const device uint2* keys [[buffer(1)]],
                           device uint2* out [[buffer(2)]], constant Day01RankParams& params [[buffer(3)]],
                           uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                           uint simdWidth [[threads_per_simdgroup]]) {
    constexpr uint kKept = 4;  // keys each SIMD-group keeps, best first
    uint2 key = uint2(0u);     // 0: nothing (out of range, or an ID that never appears)

    if (i < params.count) {
        if ((params.flags & DAY01_RANK_FROM_COUNTS) != 0) {
            const uint id = i;
            const uint count = counts[id];

            if (count > 0) {
                const uint rank = (params.flags & DAY01_RANK_MOST_COMMON) != 0 ? count : kFlip - count;
                const uint tiebreak = kFlip - id;  // equal counts: the smaller ID ranks higher

                key = uint2(rank, tiebreak);
            }
        } else {
            key = keys[i];
        }
    }

    const uint simdGroup = i / simdWidth;

    for (uint round = 0; round < kKept; ++round) {
        const uint bestRank = simd_max(key.x);
        const uint bestTiebreak = simd_max(key.x == bestRank ? key.y : 0u);

        if (lane == 0) {
            out[simdGroup * kKept + round] = uint2(bestRank, bestTiebreak);
        }

        const bool keptMine = key.x == bestRank && key.y == bestTiebreak;  // keys are unique: one lane

        if (keptMine) {
            key = uint2(0u);
        }
    }
}

/// The answer from the 4 best keys: the product of the top three IDs.
///
/// Inputs (from `Day01.topThree`, after the last `day01_rank` pass in the same encoder):
///   keys   [buffer(0)]  The 4 best keys, best first (key 0 = fewer IDs than that).
///   answer [buffer(1)]  `Day01Answer`.
///
/// GPU computation:
///   One thread. Fewer than three keys means fewer than three distinct IDs (status 1). A fourth key
///   with the same count as the third is a tie for third place, which makes the answer ambiguous
///   (status 2). Otherwise multiply the three IDs (each <= 2^21, so the product fits 64 bits).
///
/// Output -> Final answer (`Day01.part1` / `part2`): the CPU reads `Day01Answer` and returns the
/// product or throws for statuses 1 and 2.
[[kernel]] void day01_answer(const device uint2* keys [[buffer(0)]], device Day01Answer* answer [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
    if (i != 0) {
        return;
    }

    const bool fewerThanThree = keys[2].x == 0u;
    const bool tieForThird = keys[3].x != 0u && keys[3].x == keys[2].x;
    Day01Answer result = {};

    if (fewerThanThree) {
        result.status = 1u;
    } else if (tieForThird) {
        result.status = 2u;
    }

    ulong product = 1;

    for (uint k = 0; k < 3; ++k) {
        result.ids[k] = kFlip - keys[k].y;  // the tiebreak is kFlip - id
        product *= ulong(result.ids[k]);
    }

    result.tied = kFlip - keys[3].y;
    result.productLo = uint(product);
    result.productHi = uint(product >> 32);

    *answer = result;
}
