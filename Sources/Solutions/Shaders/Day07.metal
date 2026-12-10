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

template <typename PosPtr, typename KnownPtr>
inline void initResolve(PosPtr pos, KnownPtr known, uint locations, uint tid, uint threads,
                        threadgroup atomic_uint* placed, threadgroup atomic_uint* conflicts,
                        threadgroup atomic_uint* inexact) {
    for (uint location = tid; location < locations; location += threads) {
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
}

template <typename PosPtr, typename KnownPtr>
inline void applyResolveRule(Day07Rule rule, uint round, PosPtr pos, KnownPtr known,
                             threadgroup atomic_uint* placedSlot) {
    if (atomic_load_explicit(&known[rule.target], memory_order_relaxed) < round) {
        return;
    }
    if (atomic_load_explicit(&known[rule.a], memory_order_relaxed) >= round ||
        atomic_load_explicit(&known[rule.b], memory_order_relaxed) >= round) {
        return;
    }
    for (uint axis = 0; axis < 2; ++axis) {
        const int sum = atomic_load_explicit(&pos[2 * rule.a + axis], memory_order_relaxed) +
                        atomic_load_explicit(&pos[2 * rule.b + axis], memory_order_relaxed);
        atomic_store_explicit(&pos[2 * rule.target + axis], (sum >> 1) + rule.offset[axis], memory_order_relaxed);
    }
    atomic_store_explicit(&known[rule.target], round, memory_order_relaxed);
    atomic_store_explicit(placedSlot, 1u, memory_order_relaxed);
}

template <typename PosPtr, typename KnownPtr>
inline void verifyResolvedRules(const device Day07Rule* rules, uint ruleCount, PosPtr pos, KnownPtr known, uint tid,
                                uint threads, threadgroup atomic_uint* conflicts, threadgroup atomic_uint* inexact) {
    for (uint i = tid; i < ruleCount; i += threads) {
        const Day07Rule rule = rules[i];
        if (atomic_load_explicit(&known[rule.a], memory_order_relaxed) == kUnknown ||
            atomic_load_explicit(&known[rule.b], memory_order_relaxed) == kUnknown) {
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
}

/// Shared relaxation body for `day07_resolve`, parameterized over threadgroup vs device storage.
template <typename PosPtr, typename KnownPtr>
inline void runResolve(const device Day07Rule* rules, PosPtr pos, KnownPtr known, device Day07Result* result,
                       constant Day07Params& params, uint tid, uint threads, mem_flags roundFence,
                       threadgroup atomic_uint* placed, threadgroup atomic_uint* conflicts,
                       threadgroup atomic_uint* inexact) {
    initResolve(pos, known, params.locations, tid, threads, placed, conflicts, inexact);
    threadgroup_barrier(roundFence);

    for (uint round = 1;; ++round) {
        const uint slot = round % 3u;
        const uint nextSlot = (round + 1u) % 3u;
        if (tid == 0) {
            atomic_store_explicit(&placed[nextSlot], 0u, memory_order_relaxed);
        }
        for (uint i = tid; i < params.rules; i += threads) {
            applyResolveRule(rules[i], round, pos, known, &placed[slot]);
        }
        threadgroup_barrier(roundFence);
        if (atomic_load_explicit(&placed[slot], memory_order_relaxed) == 0) {
            break;
        }
    }

    verifyResolvedRules(rules, params.rules, pos, known, tid, threads, conflicts, inexact);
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

inline uint mapRuleColumn(uint loc, uint target, uint targetCol) {
    return (target != 0 && loc == target) ? targetCol : loc;
}

inline void addMinusTerm(uint col, thread uint& c0, thread uint& v0, thread uint& c1, thread uint& v1, thread uint& c2,
                         thread uint& v2) {
    if (col == c0) {
        v0 = subtract(v0, 1u);
    } else if (col == c1) {
        v1 = subtract(v1, 1u);
    } else if (v1 == 0u) {
        c1 = col;
        v1 = kPrime - 1u;
    } else {
        c2 = col;
        v2 = kPrime - 1u;
    }
}

inline void sortTermPair(thread uint& ca, thread uint& va, thread uint& cb, thread uint& vb) {
    if (ca > cb) {
        const uint tc = ca;
        const uint tv = va;
        ca = cb;
        va = vb;
        cb = tc;
        vb = tv;
    }
}

/// Builds the <= 3 sorted nonzero entries of `2 * target - a - b` purely in registers (no stack).
inline uint buildRuleScalars(Day07Rule rule, uint target, uint targetCol, thread uint& c0, thread uint& v0,
                             thread uint& c1, thread uint& v1, thread uint& c2, thread uint& v2) {
    c0 = mapRuleColumn(rule.target, target, targetCol);
    v0 = 2u;
    c1 = 0xFFFFFFFFu;
    v1 = 0u;
    c2 = 0xFFFFFFFFu;
    v2 = 0u;

    if (rule.a != DAY07_ORIGIN) {
        addMinusTerm(mapRuleColumn(rule.a, target, targetCol), c0, v0, c1, v1, c2, v2);
    }
    if (rule.b != DAY07_ORIGIN) {
        addMinusTerm(mapRuleColumn(rule.b, target, targetCol), c0, v0, c1, v1, c2, v2);
    }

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

    const uint len = uint(v0 != 0u) + uint(v1 != 0u) + uint(v2 != 0u);
    if (len >= 2u) {
        sortTermPair(c0, v0, c1, v1);
    }
    if (len == 3u) {
        sortTermPair(c1, v1, c2, v2);
        sortTermPair(c0, v0, c1, v1);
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

inline uint getFirstCol(uint r, threadgroup uint* tgFirst, device uint* devFirst, bool useTg) {
    return useTg ? tgFirst[r] : devFirst[r];
}

inline void setFirstCol(uint r, uint val, threadgroup uint* tgFirst, device uint* devFirst, bool useTg) {
    if (useTg) {
        tgFirst[r] = val;
    } else {
        devFirst[r] = val;
    }
}

inline void writeRuleToPool(uint base, uint len, uint c0, uint v0, uint c1, uint v1, uint c2, uint v2,
                            device Day07Entry* pool) {
    if (len >= 1u) {
        pool[base] = Day07Entry{c0, v0};
    }
    if (len >= 2u) {
        pool[base + 1u] = Day07Entry{c1, v1};
    }
    if (len >= 3u) {
        pool[base + 2u] = Day07Entry{c2, v2};
    }
}

inline void initSparseRows(const device Day07Rule* rules, device Day07Row* rows, device Day07Entry* pool,
                           threadgroup uint* tgFirst, device uint* devFirst, device uint* pivotOfCol, bool recordPivots,
                           bool useTg, constant Day07Params& params, uint lane, uint simdWidth) {
    const uint kTargetCol = params.locations;
    const uint kEmpty = params.locations + 1u;

    for (uint r = lane; r < params.rules; r += simdWidth) {
        const Day07Rule rule = rules[r];
        uint c0, v0, c1, v1, c2, v2;
        const uint len = buildRuleScalars(rule, params.target, kTargetCol, c0, v0, c1, v1, c2, v2);
        const uint base = r * 3u;
        writeRuleToPool(base, len, c0, v0, c1, v1, c2, v2, pool);
        rows[r] = Day07Row{base, len, residue(2 * rule.offset.x), residue(2 * rule.offset.y)};
        setFirstCol(r, len > 0 ? c0 : kEmpty, tgFirst, devFirst, useTg);
    }
    if (recordPivots) {
        for (uint c = lane; c < params.locations; c += simdWidth) {
            pivotOfCol[c] = kRetired;
        }
    }
}

struct LaneMinCol {
    uint col;
    uint count;
    uint bestLen;
    uint bestRow;
};

inline LaneMinCol scanLaneMinCol(uint numRows, uint kTargetCol, const device Day07Row* rows, threadgroup uint* tgFirst,
                                 device uint* devFirst, bool useTg, uint lane, uint simdWidth) {
    LaneMinCol best = {kTargetCol, 0u, 0xFFFFFFFFu, 0xFFFFFFFFu};
    for (uint r = lane; r < numRows; r += simdWidth) {
        const uint c = getFirstCol(r, tgFirst, devFirst, useTg);
        if (c < best.col) {
            best = {c, 1u, rows[r].length, r};
        } else if (c == best.col && c < kTargetCol) {
            ++best.count;
            const uint len = rows[r].length;
            if (len < best.bestLen) {
                best.bestLen = len;
                best.bestRow = r;
            }
        }
    }
    return best;
}

inline void eliminateColumnLane(uint minCol, uint pivotRow, LaneMinCol local, uint numRows, uint kEmpty,
                                device Day07Row* rows, device Day07Entry* pool, threadgroup uint* tgFirst,
                                device uint* devFirst, bool useTg, uint poolCapacity, threadgroup atomic_uint* poolTop,
                                threadgroup atomic_uint* overflow, uint lane, uint simdWidth) {
    const Day07Row pivRow = rows[pivotRow];
    const device Day07Entry* pivEntries = pool + pivRow.offset;
    const uint pivCoeff = pivEntries[0].coefficient;
    const uint rStart = local.count == 1u ? local.bestRow : lane;
    const uint rEnd = local.count == 1u ? local.bestRow + 1u : numRows;

    for (uint r = rStart; r < rEnd; r += simdWidth) {
        if (getFirstCol(r, tgFirst, devFirst, useTg) != minCol) {
            continue;
        }
        if (r == pivotRow) {
            setFirstCol(r, kRetired, tgFirst, devFirst, useTg);
        } else {
            eliminateOneRow(r, pivRow, pivCoeff, pivEntries, rows, pool, tgFirst, devFirst, useTg, kEmpty, poolCapacity,
                            poolTop, overflow);
        }
    }
}

inline void recordPivotIfRequested(bool recordPivots, uint lane, uint minCol, uint pivotRow, device uint* pivotRows,
                                   device uint* pivotOfCol, threadgroup uint* outPivotCount) {
    if (recordPivots && lane == 0) {
        const uint pIdx = *outPivotCount;
        pivotRows[pIdx] = pivotRow;
        pivotOfCol[minCol] = pivotRow;
        *outPivotCount = pIdx + 1u;
    }
}

inline bool sparseForwardStep(uint numRows, uint kTargetCol, uint kEmpty, device Day07Row* rows,
                              device Day07Entry* pool, threadgroup uint* tgFirst, device uint* devFirst,
                              device uint* pivotRows, device uint* pivotOfCol, bool recordPivots, bool useTg,
                              uint poolCapacity, threadgroup atomic_uint* poolTop, threadgroup atomic_uint* overflow,
                              threadgroup uint* outPivotCount, uint lane, uint simdWidth, thread bool& done) {
    const LaneMinCol local = scanLaneMinCol(numRows, kTargetCol, rows, tgFirst, devFirst, useTg, lane, simdWidth);
    const uint minCol = simd_min(local.col);
    if (minCol >= kTargetCol) {
        done = true;
        return true;
    }
    const bool hasMin = local.col == minCol;
    const uint totalMatches = simd_sum(hasMin ? local.count : 0u);
    const uint pivotLen = simd_min(hasMin ? local.bestLen : 0xFFFFFFFFu);
    const uint pivotRow = simd_min(hasMin && local.bestLen == pivotLen ? local.bestRow : 0xFFFFFFFFu);

    recordPivotIfRequested(recordPivots, lane, minCol, pivotRow, pivotRows, pivotOfCol, outPivotCount);
    if (totalMatches == 1u) {
        if (lane == 0) {
            setFirstCol(pivotRow, kRetired, tgFirst, devFirst, useTg);
        }
        simdgroup_barrier(useTg ? mem_flags::mem_threadgroup : mem_flags::mem_device);
        return true;
    }
    if (hasMin) {
        eliminateColumnLane(minCol, pivotRow, local, numRows, kEmpty, rows, pool, tgFirst, devFirst, useTg,
                            poolCapacity, poolTop, overflow, lane, simdWidth);
    }
    simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    return atomic_load_explicit(overflow, memory_order_relaxed) == 0;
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

    initSparseRows(rules, rows, pool, tgFirst, devFirst, pivotOfCol, recordPivots, useTg, params, lane, simdWidth);
    simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    bool done = false;
    while (!done) {
        if (!sparseForwardStep(numRows, kTargetCol, kEmpty, rows, pool, tgFirst, devFirst, pivotRows, pivotOfCol,
                               recordPivots, useTg, params.poolCapacity, poolTop, overflow, outPivotCount, lane,
                               simdWidth, done)) {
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

namespace {

constant constexpr uint kElimNone = 0xFFFFFFFFu;
constant constexpr uint kForbidWords = (kMaxPivCols + 31u) / 32u;

inline void resetElimRound(threadgroup atomic_uint* tgColCount, threadgroup atomic_uint* tgBestRow,
                           threadgroup uint* tgColKey, threadgroup uint* tgColPivot,
                           threadgroup atomic_uint* tgForbidden, threadgroup atomic_uint* tgAnyActive, uint numCols,
                           uint tid, uint threads) {
    for (uint c = tid; c < numCols; c += threads) {
        atomic_store_explicit(&tgColCount[c], 0u, memory_order_relaxed);
        atomic_store_explicit(&tgBestRow[c], kElimNone, memory_order_relaxed);
        tgColKey[c] = kElimNone;
        tgColPivot[c] = kElimNone;
    }
    for (uint w = tid; w < kForbidWords; w += threads) {
        atomic_store_explicit(&tgForbidden[w], 0u, memory_order_relaxed);
    }
    if (tid == 0) {
        atomic_store_explicit(tgAnyActive, 0u, memory_order_relaxed);
    }
}

inline void voteRowColumns(const device Day07Entry* cur, uint myLen, uint numCols, uint tid,
                           threadgroup atomic_uint* tgColCount, threadgroup atomic_uint* tgBestRow,
                           threadgroup atomic_uint* tgAnyActive) {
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
        atomic_store_explicit(tgAnyActive, 1u, memory_order_relaxed);
    }
}

inline void claimBestColumn(const device Day07Entry* cur, uint myLen, uint numCols, uint tid,
                            threadgroup atomic_uint* tgColCount, threadgroup atomic_uint* tgBestRow,
                            threadgroup uint* tgColKey, threadgroup uint* tgColPivot, thread uint& claimCol,
                            thread uint& claimKey, thread uint& claimIdx) {
    for (uint k = 0u; k < myLen; ++k) {
        const uint c = cur[k].column;
        if (c < numCols && (atomic_load_explicit(&tgBestRow[c], memory_order_relaxed) & 0xFFFFu) == tid) {
            const uint key = (atomic_load_explicit(&tgColCount[c], memory_order_relaxed) << 16) | c;
            if (key < claimKey) {
                claimKey = key;
                claimCol = c;
                claimIdx = k;
            }
        }
    }
    if (claimCol != kElimNone) {
        tgColKey[claimCol] = claimKey;
        tgColPivot[claimCol] = tid;
    }
}

inline void filterAndForbidClaim(const device Day07Entry* cur, uint myLen, uint numCols, thread uint& claimCol,
                                 uint claimKey, threadgroup uint* tgColKey, threadgroup uint* tgColPivot,
                                 threadgroup atomic_uint* tgForbidden) {
    bool pass = true;
    for (uint k = 0u; k < myLen; ++k) {
        const uint oc = cur[k].column;
        if (oc != claimCol && oc < numCols && tgColKey[oc] < claimKey) {
            pass = false;
            break;
        }
    }
    if (!pass) {
        tgColPivot[claimCol] = kElimNone;
        claimCol = kElimNone;
        return;
    }
    for (uint k = 0u; k < myLen; ++k) {
        const uint oc = cur[k].column;
        if (oc != claimCol && oc < numCols) {
            atomic_fetch_or_explicit(&tgForbidden[oc >> 5], 1u << (oc & 31u), memory_order_relaxed);
        }
    }
}

inline void retireChosenPivot(uint tid, uint rowBase, uint myBuf, uint myLen, uint myRhsX, uint myRhsY, uint claimCol,
                              uint claimIdx, device Day07Row* rows, device Day07Entry* pool,
                              threadgroup uint* tgColPivot, threadgroup atomic_uint* tgForbidden,
                              thread bool& myActive) {
    const bool isForbidden =
        (atomic_load_explicit(&tgForbidden[claimCol >> 5], memory_order_relaxed) & (1u << (claimCol & 31u))) != 0u;
    if (isForbidden) {
        tgColPivot[claimCol] = kElimNone;
        return;
    }
    const device Day07Entry* cur = pool + rowBase + myBuf * kHalfSlot;
    const uint dstOff = rowBase + (myBuf ^ 1u) * kHalfSlot;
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

inline uint findFirstPivotHit(const device Day07Entry* cur, uint myLen, uint numCols, threadgroup uint* tgColPivot,
                              thread uint& pivRow) {
    for (uint k = 0u; k < myLen; ++k) {
        const uint c = cur[k].column;
        if (c < numCols && tgColPivot[c] != kElimNone) {
            pivRow = tgColPivot[c];
            return k;
        }
    }
    return kElimNone;
}

inline void substituteChosenPivots(uint rowBase, uint numCols, device Day07Row* rows, device Day07Entry* pool,
                                   threadgroup uint* tgColPivot, threadgroup atomic_uint* tgOverflow,
                                   thread uint& myBuf, thread uint& myLen, thread uint& myRhsX, thread uint& myRhsY,
                                   thread bool& myActive) {
    for (;;) {
        const device Day07Entry* cur = pool + rowBase + myBuf * kHalfSlot;
        uint pivRow = kElimNone;
        const uint hitIdx = findFirstPivotHit(cur, myLen, numCols, tgColPivot, pivRow);
        if (hitIdx == kElimNone) {
            break;
        }
        const Day07Row prow = rows[pivRow];
        if ((myLen - 1u) + prow.length > kHalfSlot) {
            atomic_store_explicit(tgOverflow, 1u, memory_order_relaxed);
            myActive = false;
            break;
        }
        const uint factor = cur[hitIdx].coefficient;
        const uint nextBuf = myBuf ^ 1u;
        myLen = mergeSubstitute(cur, myLen, hitIdx, pool + prow.offset, prow.length, factor,
                                pool + rowBase + nextBuf * kHalfSlot);
        myRhsX = subtract(myRhsX, multiply(factor, prow.rhsX));
        myRhsY = subtract(myRhsY, multiply(factor, prow.rhsY));
        myBuf = nextBuf;
    }
}

inline void writeEliminateResult(device Day07Result* result, uint solX, uint solY, bool found, uint conflicts) {
    const int x = signedValue(solX);
    const int y = signedValue(solY);
    result->x = x;
    result->y = y;
    result->found = found ? 1u : 0u;
    result->conflicts = conflicts;
    result->inexact = abs(x) > kMaxCoordinate || abs(y) > kMaxCoordinate ? 1u : 0u;
    result->overflow = 0u;
}

inline uint countLargeConflicts(uint numRows, uint kTargetCol, uint solX, uint solY, const device Day07Row* rows,
                                const device Day07Entry* pool, threadgroup uint* tgFirst, device uint* firstCols,
                                bool useTg, uint lane, uint simdWidth) {
    uint localConflicts = 0u;
    for (uint r = lane; r < numRows; r += simdWidth) {
        const uint c = getFirstCol(r, tgFirst, firstCols, useTg);
        if (c == kRetired) {
            continue;
        }
        const Day07Row row = rows[r];
        const uint coeff = c == kTargetCol ? pool[row.offset].coefficient : 0u;
        if (multiply(coeff, solX) != row.rhsX || multiply(coeff, solY) != row.rhsY) {
            ++localConflicts;
        }
    }
    return simd_sum(localConflicts);
}

inline uint findSubIndex(const device Day07Entry* tail, uint tailLen, const device Day07Row* rows,
                         const device uint* pivotOfCol) {
    for (uint k = 0; k < tailLen; ++k) {
        const uint pr = pivotOfCol[tail[k].column];
        if (pr != kRetired && rows[pr].length > 1u) {
            return k;
        }
    }
    return kRetired;
}

inline bool reducePivotTail(thread uint& tailOff, thread uint& tailLen, thread uint& rhsX, thread uint& rhsY,
                            thread uint& top, uint poolCapacity, const device Day07Row* rows, device Day07Entry* pool,
                            const device uint* pivotOfCol) {
    for (;;) {
        const uint subIdx = findSubIndex(pool + tailOff, tailLen, rows, pivotOfCol);
        if (subIdx == kRetired) {
            return true;
        }
        const Day07Entry targetEntry = pool[tailOff + subIdx];
        const Day07Row prow = rows[pivotOfCol[targetEntry.column]];
        const uint needed = (tailLen - 1u) + (prow.length - 1u);
        if (needed > poolCapacity || top > poolCapacity - needed) {
            return false;
        }
        rhsX = subtract(rhsX, multiply(targetEntry.coefficient, prow.rhsX));
        rhsY = subtract(rhsY, multiply(targetEntry.coefficient, prow.rhsY));
        const uint mergedLen = mergeSubstitute(pool + tailOff, tailLen, subIdx, pool + prow.offset + 1u,
                                               prow.length - 1u, targetEntry.coefficient, pool + top);
        tailOff = top;
        tailLen = mergedLen;
        top += needed;
    }
}

inline bool finalizePivotRow(uint r, uint pivCol, uint invLead, uint tailOff, uint tailLen, uint rhsX, uint rhsY,
                             thread uint& top, uint poolCapacity, device Day07Row* rows, device Day07Entry* pool,
                             const device uint* pivotOfCol, device int* allPositions, device uint* allPinned) {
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
    rhsX = multiply(rhsX, invLead);
    rhsY = multiply(rhsY, invLead);
    if (freeCount == 0u) {
        rows[r] = Day07Row{rows[r].offset, 1u, rhsX, rhsY};
        const int x = signedValue(rhsX);
        const int y = signedValue(rhsY);
        if (abs(x) <= kMaxCoordinate && abs(y) <= kMaxCoordinate) {
            allPositions[2 * pivCol] = x;
            allPositions[2 * pivCol + 1] = y;
            allPinned[pivCol] = 1u;
        }
        return true;
    }
    const uint needed = 1u + freeCount;
    if (needed > poolCapacity || top > poolCapacity - needed) {
        return false;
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
    return true;
}

inline bool runElimRound(uint tid, uint threads, uint rowBase, uint numCols, device Day07Row* rows,
                         device Day07Entry* pool, threadgroup atomic_uint* tgColCount,
                         threadgroup atomic_uint* tgBestRow, threadgroup uint* tgColKey, threadgroup uint* tgColPivot,
                         threadgroup atomic_uint* tgForbidden, threadgroup atomic_uint* tgAnyActive,
                         threadgroup atomic_uint* tgOverflow, thread uint& myBuf, thread uint& myLen,
                         thread uint& myRhsX, thread uint& myRhsY, thread bool& myActive) {
    resetElimRound(tgColCount, tgBestRow, tgColKey, tgColPivot, tgForbidden, tgAnyActive, numCols, tid, threads);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (myActive) {
        voteRowColumns(pool + rowBase + myBuf * kHalfSlot, myLen, numCols, tid, tgColCount, tgBestRow, tgAnyActive);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(tgAnyActive, memory_order_relaxed) == 0u) {
        return false;
    }

    uint claimCol = kElimNone;
    uint claimKey = kElimNone;
    uint claimIdx = kElimNone;
    if (myActive) {
        claimBestColumn(pool + rowBase + myBuf * kHalfSlot, myLen, numCols, tid, tgColCount, tgBestRow, tgColKey,
                        tgColPivot, claimCol, claimKey, claimIdx);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (claimCol != kElimNone) {
        filterAndForbidClaim(pool + rowBase + myBuf * kHalfSlot, myLen, numCols, claimCol, claimKey, tgColKey,
                             tgColPivot, tgForbidden);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (claimCol != kElimNone) {
        retireChosenPivot(tid, rowBase, myBuf, myLen, myRhsX, myRhsY, claimCol, claimIdx, rows, pool, tgColPivot,
                          tgForbidden, myActive);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (myActive) {
        substituteChosenPivots(rowBase, numCols, rows, pool, tgColPivot, tgOverflow, myBuf, myLen, myRhsX, myRhsY,
                               myActive);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return true;
}

inline void checkRowAgreement(uint rowBase, uint myBuf, uint myLen, uint myRhsX, uint myRhsY, bool myActive,
                              const device Day07Entry* pool, threadgroup uint* tgSol,
                              threadgroup atomic_uint* tgConflicts) {
    if (!myActive) {
        return;
    }
    const uint coeff = myLen == 1u ? pool[rowBase + myBuf * kHalfSlot].coefficient : 0u;
    if (multiply(coeff, tgSol[0]) != myRhsX || multiply(coeff, tgSol[1]) != myRhsY) {
        atomic_fetch_add_explicit(tgConflicts, 1u, memory_order_relaxed);
    }
}

inline void finishEliminate(uint tid, uint rowBase, uint myBuf, uint myLen, uint myRhsX, uint myRhsY, bool myActive,
                            const device Day07Entry* pool, threadgroup atomic_uint* tgSolRow,
                            threadgroup atomic_uint* tgConflicts, threadgroup uint* tgSol, device Day07Result* result) {
    if (myActive && myLen == 1u) {
        atomic_fetch_min_explicit(tgSolRow, tid, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint solRow = atomic_load_explicit(tgSolRow, memory_order_relaxed);
    const bool found = solRow != kElimNone;
    if (found && tid == solRow) {
        const uint scale = inverse(pool[rowBase + myBuf * kHalfSlot].coefficient);
        tgSol[0] = multiply(myRhsX, scale);
        tgSol[1] = multiply(myRhsY, scale);
    } else if (!found && tid == 0) {
        tgSol[0] = 0u;
        tgSol[1] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    checkRowAgreement(rowBase, myBuf, myLen, myRhsX, myRhsY, myActive, pool, tgSol, tgConflicts);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        writeEliminateResult(result, tgSol[0], tgSol[1], found,
                             atomic_load_explicit(tgConflicts, memory_order_relaxed));
    }
}

}  // namespace

[[kernel]] void day07_eliminate(const device Day07Rule* rules [[buffer(0)]], device Day07Row* rows [[buffer(1)]],
                                device Day07Entry* pool [[buffer(2)]], device Day07Result* result [[buffer(3)]],
                                constant Day07Params& params [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
                                uint threads [[threads_per_threadgroup]]) {
    const uint numRows = params.rules;
    const uint numCols = params.locations;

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
        atomic_store_explicit(&tgSolRow, kElimNone, memory_order_relaxed);
        atomic_store_explicit(&tgConflicts, 0u, memory_order_relaxed);
    }

    const uint rowBase = tid * (2u * kHalfSlot);
    uint myBuf = 0u;
    uint myLen = 0u;
    uint myRhsX = 0u;
    uint myRhsY = 0u;
    bool myActive = tid < numRows;

    if (myActive) {
        const Day07Rule rule = rules[tid];
        uint c0 = 0u, v0 = 0u, c1 = 0u, v1 = 0u, c2 = 0u, v2 = 0u;
        myLen = buildRuleScalars(rule, params.target, numCols, c0, v0, c1, v1, c2, v2);
        writeRuleToPool(rowBase, myLen, c0, v0, c1, v1, c2, v2, pool);
        myRhsX = residue(2 * rule.offset.x);
        myRhsY = residue(2 * rule.offset.y);
    }

    while (runElimRound(tid, threads, rowBase, numCols, rows, pool, tgColCount, tgBestRow, tgColKey, tgColPivot,
                        tgForbidden, &tgAnyActive, &tgOverflow, myBuf, myLen, myRhsX, myRhsY, myActive)) {
    }

    if (atomic_load_explicit(&tgOverflow, memory_order_relaxed) != 0u) {
        if (tid == 0) {
            result->overflow = 1u;
        }
        return;
    }

    finishEliminate(tid, rowBase, myBuf, myLen, myRhsX, myRhsY, myActive, pool, &tgSolRow, &tgConflicts, tgSol, result);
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
    uint localTargetRow = kElimNone;

    for (uint r = lane; r < numRows; r += simdWidth) {
        if (getFirstCol(r, tgFirst, firstCols, useTg) == kTargetCol) {
            localTargetRow = min(localTargetRow, r);
        }
    }

    const uint solRow = simd_min(localTargetRow);
    const bool found = solRow != kElimNone;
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

    const uint totalConflicts =
        countLargeConflicts(numRows, kTargetCol, solX, solY, rows, pool, tgFirst, firstCols, useTg, lane, simdWidth);
    if (lane == 0) {
        writeEliminateResult(result, solX, solY, found, totalConflicts);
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

    if (lane == 0) {
        uint top = atomic_load_explicit(&poolTop, memory_order_relaxed);
        bool overflowed = false;

        for (int p = int(pivotCount) - 1; p >= 0; --p) {
            const uint r = pivotRows[p];
            const Day07Row row = rows[r];
            const Day07Entry lead = pool[row.offset];
            uint tailOff = row.offset + 1u;
            uint tailLen = row.length - 1u;
            uint rhsX = row.rhsX;
            uint rhsY = row.rhsY;

            if (!reducePivotTail(tailOff, tailLen, rhsX, rhsY, top, params.poolCapacity, rows, pool, pivotOfCol) ||
                !finalizePivotRow(r, lead.column, inverse(lead.coefficient), tailOff, tailLen, rhsX, rhsY, top,
                                  params.poolCapacity, rows, pool, pivotOfCol, allPositions, allPinned)) {
                overflowed = true;
                break;
            }
        }
        result->overflow = overflowed ? 1u : 0u;
    }
}
