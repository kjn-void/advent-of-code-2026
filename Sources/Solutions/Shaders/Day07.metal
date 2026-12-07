// Day 7 — Lava Flows (compute kernels)
//
// Every instruction places one location relative to others. Swift parses them into uniform rules,
// `target = midpoint(a, b) + offset`, and dispatches:
//   * `day07_resolve`         one threadgroup relaxes rules in threadgroup SRAM (part 1)
//   * `day07_eliminate`       one thread per row runs parallel independent-set sparse Gaussian
//                             elimination (~8 rounds total; part 2 fast path)
//   * `day07_eliminate_large` device-memory sparse fallback for inputs > 1024 rules/locations or
//                             dense fill
//   * `day07_solve_all`       sparse forward elimination + reverse RREF back-substitution to solve
//                             every pinned location in one dispatch (for the visualization)
#include "AoCKernels.h"
#include "Day07Types.h"

using namespace metal;

namespace {

constant uint kUnknown = 0xFFFFFFFFu;
constant uint kMaxLocalLocations = 2048u;
constant uint kMaxTgRows = 4096u;
constant uint kMaxPivCols = 1024u;
constant uint kHalfSlot = 32u;
constant uint kRetired = 0xFFFFFFFFu;

/// The prime 2^31 - 1. Elimination works modulo it, so every coefficient stays exact in 32 bits.
constant uint kPrime = 0x7FFFFFFFu;

/// A fraction such as 7/2 has a huge residue mod 2^31 - 1, far outside any real coordinate.
constant int kMaxCoordinate = 1 << 24;

/// `a * b` modulo `kPrime`, for `a` and `b` below it: 2^31 is 1 here, so the high bits just add on.
inline uint multiply(uint a, uint b) {
    const ulong product = ulong(a) * ulong(b);
    const uint folded = uint(product & kPrime) + uint(product >> 31);

    return folded >= kPrime ? folded - kPrime : folded;
}

/// `a - b` modulo `kPrime`.
inline uint subtract(uint a, uint b) {
    return a >= b ? a - b : a + kPrime - b;
}

/// The signed value `v` (smaller than `kPrime` either way) modulo `kPrime`.
inline uint residue(int v) {
    return v < 0 ? kPrime - uint(-v) : uint(v);
}

inline int signedValue(uint residueValue) {
    return residueValue > kPrime / 2 ? -int(kPrime - residueValue) : int(residueValue);
}

/// `1 / a` modulo `kPrime`: `a^(kPrime - 2)`, by Fermat's little theorem.
inline uint inverse(uint a) {
    uint power = 1;

    for (uint exponent = kPrime - 2; exponent != 0; exponent >>= 1) {
        if ((exponent & 1u) != 0) {
            power = multiply(power, a);
        }
        a = multiply(a, a);
    }
    return power;
}

/// Shared relaxation body for `day07_resolve`, parameterized over threadgroup vs device storage.
template <typename PosPtr, typename KnownPtr>
inline void runResolve(const device Day07Rule* rules, PosPtr pos, KnownPtr known, device Day07Result* result,
                       constant Day07Params& params, uint tid, uint threads, mem_flags roundFence,
                       threadgroup atomic_uint* placed, threadgroup atomic_uint* conflicts,
                       threadgroup atomic_uint* inexact) {
    // 1. Only the origin is known.
    for (uint location = tid; location < params.locations; location += threads) {
        const bool isOrigin = location == DAY07_ORIGIN;

        atomic_store_explicit(&known[location], isOrigin ? 0u : kUnknown, memory_order_relaxed);
        atomic_store_explicit(&pos[2 * location], 0, memory_order_relaxed);
        atomic_store_explicit(&pos[2 * location + 1], 0, memory_order_relaxed);
    }
    if (tid == 0) {
        atomic_store_explicit(&placed[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&placed[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&placed[2], 0u, memory_order_relaxed);
        atomic_store_explicit(conflicts, 0u, memory_order_relaxed);
        atomic_store_explicit(inexact, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(roundFence);

    // 2. Apply the rules until a round places nothing. Rotating through 3 `placed` slots lets each
    //    round reset the next slot without a second barrier.
    for (uint round = 1;; ++round) {
        const uint slot = round % 3u;
        const uint nextSlot = (round + 1u) % 3u;

        if (tid == 0) {
            atomic_store_explicit(&placed[nextSlot], 0u, memory_order_relaxed);
        }
        for (uint i = tid; i < params.rules; i += threads) {
            const Day07Rule rule = rules[i];

            if (atomic_load_explicit(&known[rule.target], memory_order_relaxed) < round) {
                continue;
            }
            const bool sourcesKnown = atomic_load_explicit(&known[rule.a], memory_order_relaxed) < round &&
                                      atomic_load_explicit(&known[rule.b], memory_order_relaxed) < round;

            if (!sourcesKnown) {
                continue;
            }

            for (uint axis = 0; axis < 2; ++axis) {
                const int sum = atomic_load_explicit(&pos[2 * rule.a + axis], memory_order_relaxed) +
                                atomic_load_explicit(&pos[2 * rule.b + axis], memory_order_relaxed);

                atomic_store_explicit(&pos[2 * rule.target + axis], (sum >> 1) + rule.offset[axis],
                                      memory_order_relaxed);
            }
            atomic_store_explicit(&known[rule.target], round, memory_order_relaxed);
            atomic_store_explicit(&placed[slot], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(roundFence);

        if (atomic_load_explicit(&placed[slot], memory_order_relaxed) == 0) {
            break;
        }
    }

    // 3. Every rule must agree with the positions found.
    for (uint i = tid; i < params.rules; i += threads) {
        const Day07Rule rule = rules[i];
        const bool allKnown = atomic_load_explicit(&known[rule.a], memory_order_relaxed) != kUnknown &&
                              atomic_load_explicit(&known[rule.b], memory_order_relaxed) != kUnknown;

        if (!allKnown) {
            continue;
        }

        bool agrees = true;
        bool exact = true;

        for (uint axis = 0; axis < 2; ++axis) {
            const int sum = atomic_load_explicit(&pos[2 * rule.a + axis], memory_order_relaxed) +
                            atomic_load_explicit(&pos[2 * rule.b + axis], memory_order_relaxed);
            const int actual = atomic_load_explicit(&pos[2 * rule.target + axis], memory_order_relaxed);

            agrees = agrees && actual == (sum >> 1) + rule.offset[axis];
            exact = exact && (sum & 1) == 0;
        }
        if (!agrees) {
            atomic_fetch_add_explicit(conflicts, 1u, memory_order_relaxed);
        }
        if (!exact) {
            atomic_fetch_add_explicit(inexact, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        const uint target = params.target;

        result->x = atomic_load_explicit(&pos[2 * target], memory_order_relaxed);
        result->y = atomic_load_explicit(&pos[2 * target + 1], memory_order_relaxed);
        result->found = atomic_load_explicit(&known[target], memory_order_relaxed) != kUnknown ? 1u : 0u;
        result->conflicts = atomic_load_explicit(conflicts, memory_order_relaxed);
        result->inexact = atomic_load_explicit(inexact, memory_order_relaxed);
        result->overflow = 0u;
    }
}

/// Builds the <= 3 sorted nonzero entries of `2 * target - a - b` purely in registers (no stack).
inline uint buildRuleScalars(Day07Rule rule, uint target, uint targetCol, thread uint& c0, thread uint& v0,
                             thread uint& c1, thread uint& v1, thread uint& c2, thread uint& v2) {
    c0 = (target != 0 && rule.target == target) ? targetCol : rule.target;
    v0 = 2u;
    c1 = 0xFFFFFFFFu;
    v1 = 0u;
    c2 = 0xFFFFFFFFu;
    v2 = 0u;

    if (rule.a != DAY07_ORIGIN) {
        const uint ca = (target != 0 && rule.a == target) ? targetCol : rule.a;

        if (ca == c0) {
            v0 = subtract(v0, 1u);
        } else {
            c1 = ca;
            v1 = kPrime - 1u;
        }
    }
    if (rule.b != DAY07_ORIGIN) {
        const uint cb = (target != 0 && rule.b == target) ? targetCol : rule.b;

        if (cb == c0) {
            v0 = subtract(v0, 1u);
        } else if (cb == c1) {
            v1 = subtract(v1, 1u);
        } else if (v1 == 0u) {
            c1 = cb;
            v1 = kPrime - 1u;
        } else {
            c2 = cb;
            v2 = kPrime - 1u;
        }
    }

    // Compact zeros.
    if (v0 == 0u) {
        c0 = c1;
        v0 = v1;
        c1 = c2;
        v1 = v2;
        c2 = 0xFFFFFFFFu;
        v2 = 0u;
    }
    if (v1 == 0u) {
        c1 = c2;
        v1 = v2;
        c2 = 0xFFFFFFFFu;
        v2 = 0u;
    }

    const uint len = (v0 != 0u ? 1u : 0u) + (v1 != 0u ? 1u : 0u) + (v2 != 0u ? 1u : 0u);

    // 3-element sorting network.
    if (len >= 2u && c0 > c1) {
        const uint tc = c0;
        const uint tv = v0;

        c0 = c1;
        v0 = v1;
        c1 = tc;
        v1 = tv;
    }
    if (len == 3u) {
        if (c1 > c2) {
            const uint tc = c1;
            const uint tv = v1;

            c1 = c2;
            v1 = v2;
            c2 = tc;
            v2 = tv;
        }
        if (c0 > c1) {
            const uint tc = c0;
            const uint tv = v0;

            c0 = c1;
            v0 = v1;
            c1 = tc;
            v1 = tv;
        }
    }
    return len;
}

/// Sorted two-pointer merge computing `other[1..] * pivCoeff - pivot[1..] * othCoeff` in device memory.
inline uint mergeEliminate(const device Day07Entry* piv, uint pivLen, uint pivCoeff, const device Day07Entry* oth,
                           uint othLen, uint othCoeff, device Day07Entry* dst) {
    uint pi = 1;
    uint oi = 1;
    uint out = 0;

    while (pi < pivLen && oi < othLen) {
        const Day07Entry pe = piv[pi];
        const Day07Entry oe = oth[oi];

        if (pe.column == oe.column) {
            const uint val = subtract(multiply(oe.coefficient, pivCoeff), multiply(pe.coefficient, othCoeff));

            if (val != 0) {
                dst[out++] = Day07Entry{pe.column, val};
            }
            ++pi;
            ++oi;
        } else if (oe.column < pe.column) {
            dst[out++] = Day07Entry{oe.column, multiply(oe.coefficient, pivCoeff)};
            ++oi;
        } else {
            dst[out++] = Day07Entry{pe.column, subtract(0u, multiply(pe.coefficient, othCoeff))};
            ++pi;
        }
    }
    while (oi < othLen) {
        const Day07Entry oe = oth[oi++];

        dst[out++] = Day07Entry{oe.column, multiply(oe.coefficient, pivCoeff)};
    }
    while (pi < pivLen) {
        const Day07Entry pe = piv[pi++];

        dst[out++] = Day07Entry{pe.column, subtract(0u, multiply(pe.coefficient, othCoeff))};
    }
    return out;
}

inline void eliminateOneRow(uint rowIdx, Day07Row pivRow, uint pivCoeff, const device Day07Entry* pivEntries,
                            device Day07Row* rows, device Day07Entry* pool, threadgroup uint* tgFirst,
                            device uint* devFirst, bool useTg, uint kEmpty, uint poolCapacity,
                            threadgroup atomic_uint* poolTop, threadgroup atomic_uint* overflow) {
    const Day07Row othRow = rows[rowIdx];
    const device Day07Entry* othEntries = pool + othRow.offset;
    const uint othCoeff = othEntries[0].coefficient;
    const uint maxNewLen = (pivRow.length - 1u) + (othRow.length - 1u);
    uint dstOffset = 0;

    if (maxNewLen > 0) {
        dstOffset = atomic_fetch_add_explicit(poolTop, maxNewLen, memory_order_relaxed);
        if (maxNewLen > poolCapacity || dstOffset > poolCapacity - maxNewLen) {
            atomic_store_explicit(overflow, 1u, memory_order_relaxed);
            return;
        }
    }

    const uint newLen =
        mergeEliminate(pivEntries, pivRow.length, pivCoeff, othEntries, othRow.length, othCoeff, pool + dstOffset);
    const uint newRhsX = subtract(multiply(othRow.rhsX, pivCoeff), multiply(pivRow.rhsX, othCoeff));
    const uint newRhsY = subtract(multiply(othRow.rhsY, pivCoeff), multiply(pivRow.rhsY, othCoeff));

    rows[rowIdx] = Day07Row{dstOffset, newLen, newRhsX, newRhsY};

    const uint nextFirst = newLen > 0 ? pool[dstOffset].column : kEmpty;

    if (useTg) {
        tgFirst[rowIdx] = nextFirst;
    } else {
        devFirst[rowIdx] = nextFirst;
    }
}

/// Device-memory sparse forward elimination (shared by `day07_eliminate_large` and `day07_solve_all`).
inline bool runSparseForward(const device Day07Rule* rules, device Day07Row* rows, device Day07Entry* pool,
                             threadgroup uint* tgFirst, device uint* devFirst, device uint* pivotRows,
                             device uint* pivotOfCol, bool recordPivots, constant Day07Params& params, uint lane,
                             uint simdWidth, threadgroup atomic_uint* poolTop, threadgroup atomic_uint* overflow,
                             threadgroup uint* outPivotCount) {
    const uint numRows = params.rules;
    const uint kTargetCol = params.locations;
    const uint kEmpty = params.locations + 1u;
    const bool useTg = tgFirst != nullptr && numRows <= kMaxTgRows;

    if (lane == 0) {
        atomic_store_explicit(poolTop, numRows * 3u, memory_order_relaxed);
        atomic_store_explicit(overflow, numRows * 3u > params.poolCapacity ? 1u : 0u, memory_order_relaxed);
        *outPivotCount = 0u;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(overflow, memory_order_relaxed) != 0) {
        return false;
    }

    for (uint r = lane; r < numRows; r += simdWidth) {
        const Day07Rule rule = rules[r];
        uint c0, v0, c1, v1, c2, v2;
        const uint len = buildRuleScalars(rule, params.target, kTargetCol, c0, v0, c1, v1, c2, v2);
        const uint base = r * 3u;

        if (len >= 1u) {
            pool[base] = Day07Entry{c0, v0};
        }
        if (len >= 2u) {
            pool[base + 1u] = Day07Entry{c1, v1};
        }
        if (len >= 3u) {
            pool[base + 2u] = Day07Entry{c2, v2};
        }
        rows[r] = Day07Row{base, len, residue(2 * rule.offset.x), residue(2 * rule.offset.y)};

        const uint first = len > 0 ? c0 : kEmpty;

        if (useTg) {
            tgFirst[r] = first;
        } else {
            devFirst[r] = first;
        }
    }
    if (recordPivots) {
        for (uint c = lane; c < params.locations; c += simdWidth) {
            pivotOfCol[c] = kRetired;
        }
    }
    simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (;;) {
        uint localMin = kTargetCol;
        uint localCount = 0u;
        uint localBestLen = 0xFFFFFFFFu;
        uint localBestRow = 0xFFFFFFFFu;

        for (uint r = lane; r < numRows; r += simdWidth) {
            const uint c = useTg ? tgFirst[r] : devFirst[r];

            if (c < localMin) {
                localMin = c;
                localCount = 1u;
                localBestLen = rows[r].length;
                localBestRow = r;
            } else if (c == localMin && c < kTargetCol) {
                ++localCount;
                const uint len = rows[r].length;

                if (len < localBestLen) {
                    localBestLen = len;
                    localBestRow = r;
                }
            }
        }

        const uint minCol = simd_min(localMin);

        if (minCol >= kTargetCol) {
            break;
        }

        const bool hasMin = localMin == minCol;
        const uint totalMatches = simd_sum(hasMin ? localCount : 0u);
        const uint pivotLen = simd_min(hasMin ? localBestLen : 0xFFFFFFFFu);
        const uint pivotRow = simd_min(hasMin && localBestLen == pivotLen ? localBestRow : 0xFFFFFFFFu);

        if (recordPivots && lane == 0) {
            const uint pIdx = *outPivotCount;

            pivotRows[pIdx] = pivotRow;
            pivotOfCol[minCol] = pivotRow;
            *outPivotCount = pIdx + 1u;
        }

        if (totalMatches == 1u) {
            if (lane == 0) {
                if (useTg) {
                    tgFirst[pivotRow] = kRetired;
                } else {
                    devFirst[pivotRow] = kRetired;
                }
            }
            simdgroup_barrier(useTg ? mem_flags::mem_threadgroup : mem_flags::mem_device);
            continue;
        }

        const Day07Row pivRow = rows[pivotRow];
        const device Day07Entry* pivEntries = pool + pivRow.offset;
        const uint pivCoeff = pivEntries[0].coefficient;

        if (hasMin) {
            const uint rStart = localCount == 1u ? localBestRow : lane;
            const uint rEnd = localCount == 1u ? localBestRow + 1u : numRows;

            for (uint r = rStart; r < rEnd; r += simdWidth) {
                const uint c = useTg ? tgFirst[r] : devFirst[r];

                if (c != minCol) {
                    continue;
                }
                if (r == pivotRow) {
                    if (useTg) {
                        tgFirst[r] = kRetired;
                    } else {
                        devFirst[r] = kRetired;
                    }
                } else {
                    eliminateOneRow(r, pivRow, pivCoeff, pivEntries, rows, pool, tgFirst, devFirst, useTg, kEmpty,
                                    params.poolCapacity, poolTop, overflow);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        if (atomic_load_explicit(overflow, memory_order_relaxed) != 0) {
            return false;
        }
    }
    return true;
}

/// Sorted merge for reverse RREF substitution: `tail` (skipping `skipIdx`) minus `factor * subTail`.
inline uint mergeSubstitute(const device Day07Entry* tail, uint tailLen, uint skipIdx, const device Day07Entry* subTail,
                            uint subLen, uint factor, device Day07Entry* dst) {
    uint ti = 0;
    uint si = 0;
    uint out = 0;

    while (ti < tailLen && si < subLen) {
        if (ti == skipIdx) {
            ++ti;
            continue;
        }

        const Day07Entry te = tail[ti];
        const Day07Entry se = subTail[si];

        if (te.column == se.column) {
            const uint val = subtract(te.coefficient, multiply(factor, se.coefficient));

            if (val != 0) {
                dst[out++] = Day07Entry{te.column, val};
            }
            ++ti;
            ++si;
        } else if (te.column < se.column) {
            dst[out++] = te;
            ++ti;
        } else {
            dst[out++] = Day07Entry{se.column, subtract(0u, multiply(factor, se.coefficient))};
            ++si;
        }
    }
    while (ti < tailLen) {
        if (ti != skipIdx) {
            dst[out++] = tail[ti];
        }
        ++ti;
    }
    while (si < subLen) {
        const Day07Entry se = subTail[si++];

        dst[out++] = Day07Entry{se.column, subtract(0u, multiply(factor, se.coefficient))};
    }
    return out;
}

}  // namespace

/// Works out every location that can be reached from the known ones, and reports one of them.
[[kernel]] void day07_resolve(const device Day07Rule* rules [[buffer(0)]], device atomic_int* positions [[buffer(1)]],
                              device atomic_uint* knownAt [[buffer(2)]], device Day07Result* result [[buffer(3)]],
                              constant Day07Params& params [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
                              uint threads [[threads_per_threadgroup]]) {
    threadgroup atomic_int tgPos[2 * kMaxLocalLocations];
    threadgroup atomic_uint tgKnown[kMaxLocalLocations];
    threadgroup atomic_uint placed[3];
    threadgroup atomic_uint conflicts;
    threadgroup atomic_uint inexact;

    if (params.locations <= kMaxLocalLocations) {
        runResolve(rules, tgPos, tgKnown, result, params, tid, threads, mem_flags::mem_threadgroup, placed, &conflicts,
                   &inexact);
        for (uint location = tid; location < params.locations; location += threads) {
            atomic_store_explicit(&knownAt[location], atomic_load_explicit(&tgKnown[location], memory_order_relaxed),
                                  memory_order_relaxed);
            atomic_store_explicit(&positions[2 * location],
                                  atomic_load_explicit(&tgPos[2 * location], memory_order_relaxed),
                                  memory_order_relaxed);
            atomic_store_explicit(&positions[2 * location + 1],
                                  atomic_load_explicit(&tgPos[2 * location + 1], memory_order_relaxed),
                                  memory_order_relaxed);
        }
    } else {
        runResolve(rules, positions, knownAt, result, params, tid, threads,
                   mem_flags::mem_device | mem_flags::mem_threadgroup, placed, &conflicts, &inexact);
    }
}

/// Fast-path parallel sparse Gaussian elimination with 1 thread per row. Each round elects a
/// maximal independent set of (column, pivot-row) pairs—guaranteed non-empty and mutually
/// non-interfering—normalizes all chosen pivots in parallel, and substitutes them into every
/// remaining active row simultaneously. Solves the real input in ~8 rounds (~48 barriers total).
/// Sets `result->overflow = 1` if limits are exceeded so Swift dispatches `day07_eliminate_large`.
[[kernel]] void day07_eliminate(const device Day07Rule* rules [[buffer(0)]], device Day07Row* rows [[buffer(1)]],
                                device Day07Entry* pool [[buffer(2)]], device Day07Result* result [[buffer(3)]],
                                constant Day07Params& params [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
                                uint threads [[threads_per_threadgroup]]) {
    const uint numRows = params.rules;
    const uint numCols = params.locations;
    const uint kTargetCol = numCols;
    const uint kNone = 0xFFFFFFFFu;
    constexpr uint kForbidWords = (kMaxPivCols + 31u) / 32u;

    if (numRows > threads || numCols > kMaxPivCols || numRows * (2u * kHalfSlot) > params.poolCapacity) {
        if (tid == 0) {
            result->overflow = 1u;
        }
        return;
    }

    threadgroup atomic_uint tgColCount[kMaxPivCols];
    threadgroup atomic_uint tgBestRow[kMaxPivCols];
    threadgroup uint tgColKey[kMaxPivCols];
    threadgroup uint tgColPivot[kMaxPivCols];
    threadgroup atomic_uint tgForbidden[kForbidWords];
    threadgroup atomic_uint tgAnyActive;
    threadgroup atomic_uint tgOverflow;
    threadgroup atomic_uint tgSolRow;
    threadgroup atomic_uint tgConflicts;
    threadgroup uint tgSol[2];

    if (tid == 0) {
        atomic_store_explicit(&tgOverflow, 0u, memory_order_relaxed);
        atomic_store_explicit(&tgSolRow, kNone, memory_order_relaxed);
        atomic_store_explicit(&tgConflicts, 0u, memory_order_relaxed);
    }

    // 1. Thread `tid` owns rule `tid` and its private ping-pong slice in `pool`.
    const uint rowBase = tid * (2u * kHalfSlot);
    uint myBuf = 0u;
    uint myLen = 0u;
    uint myRhsX = 0u;
    uint myRhsY = 0u;
    bool myActive = tid < numRows;

    if (myActive) {
        const Day07Rule rule = rules[tid];
        uint c0 = 0u, v0 = 0u, c1 = 0u, v1 = 0u, c2 = 0u, v2 = 0u;

        myLen = buildRuleScalars(rule, params.target, kTargetCol, c0, v0, c1, v1, c2, v2);
        if (myLen >= 1u) {
            pool[rowBase] = Day07Entry{c0, v0};
        }
        if (myLen >= 2u) {
            pool[rowBase + 1u] = Day07Entry{c1, v1};
        }
        if (myLen >= 3u) {
            pool[rowBase + 2u] = Day07Entry{c2, v2};
        }
        myRhsX = residue(2 * rule.offset.x);
        myRhsY = residue(2 * rule.offset.y);
    }

    // 2. Parallel independent-set elimination rounds.
    for (;;) {
        for (uint c = tid; c < numCols; c += threads) {
            atomic_store_explicit(&tgColCount[c], 0u, memory_order_relaxed);
            atomic_store_explicit(&tgBestRow[c], kNone, memory_order_relaxed);
            tgColKey[c] = kNone;
            tgColPivot[c] = kNone;
        }
        for (uint w = tid; w < kForbidWords; w += threads) {
            atomic_store_explicit(&tgForbidden[w], 0u, memory_order_relaxed);
        }
        if (tid == 0) {
            atomic_store_explicit(&tgAnyActive, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Vote for every non-target column in each active row.
        if (myActive) {
            const device Day07Entry* cur = pool + rowBase + myBuf * kHalfSlot;
            const uint rowKey = (myLen << 16) | tid;
            bool hasNonTarget = false;

            for (uint k = 0u; k < myLen; ++k) {
                const uint c = cur[k].column;

                if (c < numCols) {
                    atomic_fetch_add_explicit(&tgColCount[c], 1u, memory_order_relaxed);
                    atomic_fetch_min_explicit(&tgBestRow[c], rowKey, memory_order_relaxed);
                    hasNonTarget = true;
                }
            }
            if (hasNonTarget) {
                atomic_store_explicit(&tgAnyActive, 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (atomic_load_explicit(&tgAnyActive, memory_order_relaxed) == 0u) {
            break;
        }

        // Each row claims at most one column (the lowest-degree one where it is the best row).
        uint claimCol = kNone;
        uint claimKey = kNone;
        uint claimIdx = kNone;

        if (myActive) {
            const device Day07Entry* cur = pool + rowBase + myBuf * kHalfSlot;

            for (uint k = 0u; k < myLen; ++k) {
                const uint c = cur[k].column;

                if (c < numCols && (atomic_load_explicit(&tgBestRow[c], memory_order_relaxed) & 0xFFFFu) == tid) {
                    const uint count = atomic_load_explicit(&tgColCount[c], memory_order_relaxed);
                    const uint key = (count << 16) | c;

                    if (key < claimKey) {
                        claimKey = key;
                        claimCol = c;
                        claimIdx = k;
                    }
                }
            }
            if (claimCol != kNone) {
                tgColKey[claimCol] = claimKey;
                tgColPivot[claimCol] = tid;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 1: keep a claim iff no other column in this row has a higher-priority (smaller) key.
        // Passing claims mark all their other columns as forbidden so chosen pivots never interact.
        if (claimCol != kNone) {
            const device Day07Entry* cur = pool + rowBase + myBuf * kHalfSlot;
            bool pass = true;

            for (uint k = 0u; k < myLen; ++k) {
                const uint oc = cur[k].column;

                if (oc != claimCol && oc < numCols && tgColKey[oc] < claimKey) {
                    pass = false;
                    break;
                }
            }
            if (pass) {
                for (uint k = 0u; k < myLen; ++k) {
                    const uint oc = cur[k].column;

                    if (oc != claimCol && oc < numCols) {
                        atomic_fetch_or_explicit(&tgForbidden[oc >> 5], 1u << (oc & 31u), memory_order_relaxed);
                    }
                }
            } else {
                tgColPivot[claimCol] = kNone;
                claimCol = kNone;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 2: drop forbidden claims; surviving pivots normalize their tail into `pool` & retire.
        if (claimCol != kNone) {
            const bool isForbidden = (atomic_load_explicit(&tgForbidden[claimCol >> 5], memory_order_relaxed) &
                                      (1u << (claimCol & 31u))) != 0u;

            if (isForbidden) {
                tgColPivot[claimCol] = kNone;
                claimCol = kNone;
            } else {
                const device Day07Entry* cur = pool + rowBase + myBuf * kHalfSlot;
                const uint nextBuf = myBuf ^ 1u;
                const uint dstOff = rowBase + nextBuf * kHalfSlot;
                device Day07Entry* dst = pool + dstOff;
                const uint invCoeff = inverse(cur[claimIdx].coefficient);
                uint out = 0u;

                for (uint k = 0u; k < myLen; ++k) {
                    if (k != claimIdx) {
                        const Day07Entry e = cur[k];

                        dst[out++] = Day07Entry{e.column, multiply(e.coefficient, invCoeff)};
                    }
                }
                rows[tid] = Day07Row{dstOff, out, multiply(myRhsX, invCoeff), multiply(myRhsY, invCoeff)};
                myActive = false;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        // Step 3: every still-active row eliminates all chosen pivot columns present in it.
        if (myActive) {
            for (;;) {
                const device Day07Entry* cur = pool + rowBase + myBuf * kHalfSlot;
                uint hitIdx = kNone;
                uint pivRow = kNone;

                for (uint k = 0u; k < myLen; ++k) {
                    const uint c = cur[k].column;

                    if (c < numCols) {
                        const uint p = tgColPivot[c];

                        if (p != kNone) {
                            hitIdx = k;
                            pivRow = p;
                            break;
                        }
                    }
                }
                if (hitIdx == kNone) {
                    break;
                }

                const Day07Row prow = rows[pivRow];
                const uint maxNewLen = (myLen - 1u) + prow.length;

                if (maxNewLen > kHalfSlot) {
                    atomic_store_explicit(&tgOverflow, 1u, memory_order_relaxed);
                    myActive = false;
                    break;
                }

                const uint factor = cur[hitIdx].coefficient;
                const uint nextBuf = myBuf ^ 1u;
                device Day07Entry* dst = pool + rowBase + nextBuf * kHalfSlot;

                myLen = mergeSubstitute(cur, myLen, hitIdx, pool + prow.offset, prow.length, factor, dst);
                myRhsX = subtract(myRhsX, multiply(factor, prow.rhsX));
                myRhsY = subtract(myRhsY, multiply(factor, prow.rhsY));
                myBuf = nextBuf;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Solve for the target and check every leftover row.
    if (atomic_load_explicit(&tgOverflow, memory_order_relaxed) != 0u) {
        if (tid == 0) {
            result->overflow = 1u;
        }
        return;
    }

    if (myActive && myLen == 1u) {
        atomic_fetch_min_explicit(&tgSolRow, tid, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint solRow = atomic_load_explicit(&tgSolRow, memory_order_relaxed);
    const bool found = solRow != kNone;

    if (found && tid == solRow) {
        const device Day07Entry* src = pool + rowBase + myBuf * kHalfSlot;
        const uint scale = inverse(src[0].coefficient);

        tgSol[0] = multiply(myRhsX, scale);
        tgSol[1] = multiply(myRhsY, scale);
    } else if (!found && tid == 0) {
        tgSol[0] = 0u;
        tgSol[1] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (myActive) {
        const device Day07Entry* src = pool + rowBase + myBuf * kHalfSlot;
        const uint coeff = myLen == 1u ? src[0].coefficient : 0u;
        const bool agrees = multiply(coeff, tgSol[0]) == myRhsX && multiply(coeff, tgSol[1]) == myRhsY;

        if (!agrees) {
            atomic_fetch_add_explicit(&tgConflicts, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        const int x = signedValue(tgSol[0]);
        const int y = signedValue(tgSol[1]);

        result->x = x;
        result->y = y;
        result->found = found ? 1u : 0u;
        result->conflicts = atomic_load_explicit(&tgConflicts, memory_order_relaxed);
        result->inexact = abs(x) > kMaxCoordinate || abs(y) > kMaxCoordinate ? 1u : 0u;
        result->overflow = 0u;
    }
}

/// Device-memory sparse elimination fallback for inputs exceeding SRAM limits.
[[kernel]] void day07_eliminate_large(const device Day07Rule* rules [[buffer(0)]], device Day07Row* rows [[buffer(1)]],
                                      device Day07Entry* pool [[buffer(2)]], device uint* firstCols [[buffer(3)]],
                                      device Day07Result* result [[buffer(4)]],
                                      constant Day07Params& params [[buffer(5)]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint simdWidth [[threads_per_simdgroup]]) {
    threadgroup uint tgFirst[kMaxTgRows];
    threadgroup atomic_uint poolTop;
    threadgroup atomic_uint overflow;
    threadgroup uint unusedPivotCount;

    if (!runSparseForward(rules, rows, pool, tgFirst, firstCols, nullptr, nullptr, false, params, lane, simdWidth,
                          &poolTop, &overflow, &unusedPivotCount)) {
        if (lane == 0) {
            result->overflow = 1u;
        }
        return;
    }

    const uint numRows = params.rules;
    const uint kTargetCol = params.locations;
    const bool useTg = numRows <= kMaxTgRows;

    uint localTargetRow = 0xFFFFFFFFu;

    for (uint r = lane; r < numRows; r += simdWidth) {
        const uint c = useTg ? tgFirst[r] : firstCols[r];

        if (c == kTargetCol && r < localTargetRow) {
            localTargetRow = r;
        }
    }

    const uint solRow = simd_min(localTargetRow);
    const bool found = solRow != 0xFFFFFFFFu;
    uint solX = 0u;
    uint solY = 0u;

    if (found && lane == 0) {
        const Day07Row row = rows[solRow];
        const uint scale = inverse(pool[row.offset].coefficient);

        solX = multiply(row.rhsX, scale);
        solY = multiply(row.rhsY, scale);
    }
    solX = simd_broadcast_first(solX);
    solY = simd_broadcast_first(solY);

    uint localConflicts = 0u;

    for (uint r = lane; r < numRows; r += simdWidth) {
        const uint c = useTg ? tgFirst[r] : firstCols[r];

        if (c == kRetired) {
            continue;
        }

        const Day07Row row = rows[r];
        const uint coeff = c == kTargetCol ? pool[row.offset].coefficient : 0u;
        const bool agrees = multiply(coeff, solX) == row.rhsX && multiply(coeff, solY) == row.rhsY;

        if (!agrees) {
            ++localConflicts;
        }
    }

    const uint totalConflicts = simd_sum(localConflicts);

    if (lane == 0) {
        const int x = signedValue(solX);
        const int y = signedValue(solY);

        result->x = x;
        result->y = y;
        result->found = found ? 1u : 0u;
        result->conflicts = totalConflicts;
        result->inexact = abs(x) > kMaxCoordinate || abs(y) > kMaxCoordinate ? 1u : 0u;
        result->overflow = 0u;
    }
}

/// Solves every pinned location on the map in one dispatch (for `Day07Scene`), using sparse forward
/// elimination followed by reverse RREF back-substitution.
[[kernel]] void day07_solve_all(const device Day07Rule* rules [[buffer(0)]], device Day07Row* rows [[buffer(1)]],
                                device Day07Entry* pool [[buffer(2)]], device uint* firstCols [[buffer(3)]],
                                device uint* pivotRows [[buffer(4)]], device uint* pivotOfCol [[buffer(5)]],
                                device int* allPositions [[buffer(6)]], device uint* allPinned [[buffer(7)]],
                                device Day07Result* result [[buffer(8)]], constant Day07Params& params [[buffer(9)]],
                                uint lane [[thread_index_in_simdgroup]], uint simdWidth [[threads_per_simdgroup]]) {
    threadgroup uint tgFirst[kMaxTgRows];
    threadgroup atomic_uint poolTop;
    threadgroup atomic_uint overflow;
    threadgroup uint pivotCount;

    if (!runSparseForward(rules, rows, pool, tgFirst, firstCols, pivotRows, pivotOfCol, true, params, lane, simdWidth,
                          &poolTop, &overflow, &pivotCount)) {
        if (lane == 0) {
            result->overflow = 1u;
        }
        return;
    }

    for (uint c = lane; c < params.locations; c += simdWidth) {
        allPinned[c] = 0u;
        allPositions[2 * c] = 0;
        allPositions[2 * c + 1] = 0;
    }
    simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // Reverse RREF substitution: reduce every pivot row so its tail holds only free columns.
    if (lane == 0) {
        uint top = atomic_load_explicit(&poolTop, memory_order_relaxed);
        bool overflowed = false;

        for (int p = int(pivotCount) - 1; p >= 0; --p) {
            const uint r = pivotRows[p];
            const Day07Row row = rows[r];
            const Day07Entry lead = pool[row.offset];
            const uint pivCol = lead.column;
            uint tailOff = row.offset + 1u;
            uint tailLen = row.length - 1u;
            uint rhsX = row.rhsX;
            uint rhsY = row.rhsY;

            for (;;) {
                uint subIdx = kRetired;

                for (uint k = 0; k < tailLen; ++k) {
                    const uint col = pool[tailOff + k].column;
                    const uint pr = pivotOfCol[col];

                    if (pr != kRetired && rows[pr].length > 1u) {
                        subIdx = k;
                        break;
                    }
                }
                if (subIdx == kRetired) {
                    break;
                }

                const Day07Entry targetEntry = pool[tailOff + subIdx];
                const Day07Row prow = rows[pivotOfCol[targetEntry.column]];
                const uint needed = (tailLen - 1u) + (prow.length - 1u);

                if (needed > params.poolCapacity || top > params.poolCapacity - needed) {
                    overflowed = true;
                    break;
                }
                rhsX = subtract(rhsX, multiply(targetEntry.coefficient, prow.rhsX));
                rhsY = subtract(rhsY, multiply(targetEntry.coefficient, prow.rhsY));

                const uint mergedLen = mergeSubstitute(pool + tailOff, tailLen, subIdx, pool + prow.offset + 1u,
                                                       prow.length - 1u, targetEntry.coefficient, pool + top);

                tailOff = top;
                tailLen = mergedLen;
                top += needed;
            }
            if (overflowed) {
                break;
            }

            uint freeCount = 0u;

            for (uint k = 0; k < tailLen; ++k) {
                const Day07Entry e = pool[tailOff + k];
                const uint pr = pivotOfCol[e.column];

                if (pr != kRetired) {
                    rhsX = subtract(rhsX, multiply(e.coefficient, rows[pr].rhsX));
                    rhsY = subtract(rhsY, multiply(e.coefficient, rows[pr].rhsY));
                } else {
                    ++freeCount;
                }
            }

            const uint invLead = inverse(lead.coefficient);

            rhsX = multiply(rhsX, invLead);
            rhsY = multiply(rhsY, invLead);

            if (freeCount == 0u) {
                rows[r] = Day07Row{row.offset, 1u, rhsX, rhsY};

                const int x = signedValue(rhsX);
                const int y = signedValue(rhsY);

                if (abs(x) <= kMaxCoordinate && abs(y) <= kMaxCoordinate) {
                    allPositions[2 * pivCol] = x;
                    allPositions[2 * pivCol + 1] = y;
                    allPinned[pivCol] = 1u;
                }
            } else {
                const uint needed = 1u + freeCount;

                if (needed > params.poolCapacity || top > params.poolCapacity - needed) {
                    overflowed = true;
                    break;
                }

                const uint dst = top;
                uint out = 0u;

                pool[dst + out++] = Day07Entry{pivCol, 1u};
                for (uint k = 0; k < tailLen; ++k) {
                    const Day07Entry e = pool[tailOff + k];

                    if (pivotOfCol[e.column] == kRetired) {
                        pool[dst + out++] = Day07Entry{e.column, multiply(e.coefficient, invLead)};
                    }
                }
                rows[r] = Day07Row{dst, out, rhsX, rhsY};
                top += needed;
            }
        }
        result->overflow = overflowed ? 1u : 0u;
    }
}
