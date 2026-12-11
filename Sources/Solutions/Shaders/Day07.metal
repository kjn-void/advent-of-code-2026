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
constant uint kMaxColumns = 1024u;
constant uint kRowCapacity = 32u;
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
inline void applyRule(Day07Rule rule, uint round, PosPtr pos, KnownPtr known, threadgroup atomic_uint* placedSlot) {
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
    initResolve(pos, known, params.locationCount, tid, threads, placed, conflicts, inexact);
    threadgroup_barrier(roundFence);

    for (uint round = 1;; ++round) {
        const uint slot = round % 3u;
        const uint nextSlot = (round + 1u) % 3u;

        if (tid == 0) {
            atomic_store_explicit(&placed[nextSlot], 0u, memory_order_relaxed);
        }

        for (uint i = tid; i < params.ruleCount; i += threads) {
            applyRule(rules[i], round, pos, known, &placed[slot]);
        }

        threadgroup_barrier(roundFence);

        if (atomic_load_explicit(&placed[slot], memory_order_relaxed) == 0) {
            break;
        }
    }

    verifyResolvedRules(rules, params.ruleCount, pos, known, tid, threads, conflicts, inexact);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        const uint goal = params.goal;

        result->x = atomic_load_explicit(&pos[2 * goal], memory_order_relaxed);
        result->y = atomic_load_explicit(&pos[2 * goal + 1], memory_order_relaxed);
        result->found = atomic_load_explicit(&known[goal], memory_order_relaxed) != kUnknown ? 1u : 0u;
        result->conflicts = atomic_load_explicit(conflicts, memory_order_relaxed);
        result->inexact = atomic_load_explicit(inexact, memory_order_relaxed);
        result->overflow = 0u;
    }
}

inline uint columnOf(uint location, uint goal, uint goalColumn) {
    return (goal != 0 && location == goal) ? goalColumn : location;
}

inline void addMinusTerm(uint col, thread uint& column0, thread uint& coefficient0, thread uint& column1,
                         thread uint& coefficient1, thread uint& column2, thread uint& coefficient2) {
    if (col == column0) {
        coefficient0 = subtract(coefficient0, 1u);
    } else if (col == column1) {
        coefficient1 = subtract(coefficient1, 1u);
    } else if (coefficient1 == 0u) {
        column1 = col;
        coefficient1 = kPrime - 1u;
    } else {
        column2 = col;
        coefficient2 = kPrime - 1u;
    }
}

inline void sortTermPair(thread uint& columnA, thread uint& coefficientA, thread uint& columnB,
                         thread uint& coefficientB) {
    if (columnA > columnB) {
        const uint swapColumn = columnA;
        const uint swapCoefficient = coefficientA;

        columnA = columnB;
        coefficientA = coefficientB;
        columnB = swapColumn;
        coefficientB = swapCoefficient;
    }
}

/// Builds the <= 3 sorted nonzero entries of `2 * target - a - b` purely in registers (no stack).
inline uint buildRuleEntries(Day07Rule rule, uint goal, uint goalColumn, thread uint& column0,
                             thread uint& coefficient0, thread uint& column1, thread uint& coefficient1,
                             thread uint& column2, thread uint& coefficient2) {
    column0 = columnOf(rule.target, goal, goalColumn);
    coefficient0 = 2u;
    column1 = 0xFFFFFFFFu;
    coefficient1 = 0u;
    column2 = 0xFFFFFFFFu;
    coefficient2 = 0u;

    if (rule.a != DAY07_ORIGIN) {
        addMinusTerm(columnOf(rule.a, goal, goalColumn), column0, coefficient0, column1, coefficient1, column2,
                     coefficient2);
    }

    if (rule.b != DAY07_ORIGIN) {
        addMinusTerm(columnOf(rule.b, goal, goalColumn), column0, coefficient0, column1, coefficient1, column2,
                     coefficient2);
    }

    if (coefficient0 == 0u) {
        column0 = column1;
        coefficient0 = coefficient1;
        column1 = column2;
        coefficient1 = coefficient2;
        column2 = 0xFFFFFFFFu;
        coefficient2 = 0u;
    }

    if (coefficient1 == 0u) {
        column1 = column2;
        coefficient1 = coefficient2;
        column2 = 0xFFFFFFFFu;
        coefficient2 = 0u;
    }

    const uint len = uint(coefficient0 != 0u) + uint(coefficient1 != 0u) + uint(coefficient2 != 0u);

    if (len >= 2u) {
        sortTermPair(column0, coefficient0, column1, coefficient1);
    }

    if (len == 3u) {
        sortTermPair(column1, coefficient1, column2, coefficient2);
        sortTermPair(column0, coefficient0, column1, coefficient1);
    }

    return len;
}

/// Sorted two-pointer merge computing `other[1..] * pivotLead - pivot[1..] * otherLead` in device memory.
inline uint mergeEliminate(const device Day07Entry* pivot, uint pivotLength, uint pivotLead,
                           const device Day07Entry* other, uint otherLength, uint otherLead, device Day07Entry* dst) {
    uint pivotNext = 1;
    uint otherNext = 1;
    uint out = 0;

    while (pivotNext < pivotLength && otherNext < otherLength) {
        const Day07Entry pivotEntry = pivot[pivotNext];
        const Day07Entry otherEntry = other[otherNext];

        if (pivotEntry.column == otherEntry.column) {
            const uint difference =
                subtract(multiply(otherEntry.coefficient, pivotLead), multiply(pivotEntry.coefficient, otherLead));

            if (difference != 0) {
                dst[out++] = Day07Entry{pivotEntry.column, difference};
            }

            ++pivotNext;
            ++otherNext;
        } else if (otherEntry.column < pivotEntry.column) {
            dst[out++] = Day07Entry{otherEntry.column, multiply(otherEntry.coefficient, pivotLead)};
            ++otherNext;
        } else {
            dst[out++] = Day07Entry{pivotEntry.column, subtract(0u, multiply(pivotEntry.coefficient, otherLead))};
            ++pivotNext;
        }
    }

    while (otherNext < otherLength) {
        const Day07Entry otherEntry = other[otherNext++];

        dst[out++] = Day07Entry{otherEntry.column, multiply(otherEntry.coefficient, pivotLead)};
    }

    while (pivotNext < pivotLength) {
        const Day07Entry pivotEntry = pivot[pivotNext++];

        dst[out++] = Day07Entry{pivotEntry.column, subtract(0u, multiply(pivotEntry.coefficient, otherLead))};
    }

    return out;
}

inline void eliminateOneRow(uint row, Day07Row pivot, uint pivotLead, const device Day07Entry* pivotEntries,
                            device Day07Row* rows, device Day07Entry* pool, threadgroup uint* tgFirstColumn,
                            device uint* deviceFirstColumn, bool useTg, uint emptyColumn, uint poolCapacity,
                            threadgroup atomic_uint* poolTop, threadgroup atomic_uint* overflow) {
    const Day07Row otherRow = rows[row];
    const device Day07Entry* otherEntries = pool + otherRow.offset;
    const uint otherLead = otherEntries[0].coefficient;
    const uint maxNewLen = (pivot.length - 1u) + (otherRow.length - 1u);
    uint dstOffset = 0;

    if (maxNewLen > 0) {
        dstOffset = atomic_fetch_add_explicit(poolTop, maxNewLen, memory_order_relaxed);

        if (maxNewLen > poolCapacity || dstOffset > poolCapacity - maxNewLen) {
            atomic_store_explicit(overflow, 1u, memory_order_relaxed);
            return;
        }
    }

    const uint newLen = mergeEliminate(pivotEntries, pivot.length, pivotLead, otherEntries, otherRow.length, otherLead,
                                       pool + dstOffset);
    const uint newRhsX = subtract(multiply(otherRow.rhsX, pivotLead), multiply(pivot.rhsX, otherLead));
    const uint newRhsY = subtract(multiply(otherRow.rhsY, pivotLead), multiply(pivot.rhsY, otherLead));

    rows[row] = Day07Row{dstOffset, newLen, newRhsX, newRhsY};

    const uint nextFirst = newLen > 0 ? pool[dstOffset].column : emptyColumn;

    if (useTg) {
        tgFirstColumn[row] = nextFirst;
    } else {
        deviceFirstColumn[row] = nextFirst;
    }
}

inline uint getFirstColumn(uint r, threadgroup uint* tgFirstColumn, device uint* deviceFirstColumn, bool useTg) {
    return useTg ? tgFirstColumn[r] : deviceFirstColumn[r];
}

inline void setFirstColumn(uint r, uint difference, threadgroup uint* tgFirstColumn, device uint* deviceFirstColumn,
                           bool useTg) {
    if (useTg) {
        tgFirstColumn[r] = difference;
    } else {
        deviceFirstColumn[r] = difference;
    }
}

inline void writeRuleToPool(uint base, uint len, uint column0, uint coefficient0, uint column1, uint coefficient1,
                            uint column2, uint coefficient2, device Day07Entry* pool) {
    if (len >= 1u) {
        pool[base] = Day07Entry{column0, coefficient0};
    }

    if (len >= 2u) {
        pool[base + 1u] = Day07Entry{column1, coefficient1};
    }

    if (len >= 3u) {
        pool[base + 2u] = Day07Entry{column2, coefficient2};
    }
}

inline void initSparseRows(const device Day07Rule* rules, device Day07Row* rows, device Day07Entry* pool,
                           threadgroup uint* tgFirstColumn, device uint* deviceFirstColumn, device uint* pivotOfCol,
                           bool recordPivots, bool useTg, constant Day07Params& params, uint lane, uint simdWidth) {
    const uint goalColumn = params.locationCount;
    const uint emptyColumn = params.locationCount + 1u;

    for (uint r = lane; r < params.ruleCount; r += simdWidth) {
        const Day07Rule rule = rules[r];
        uint column0, coefficient0, column1, coefficient1, column2, coefficient2;
        const uint len = buildRuleEntries(rule, params.goal, goalColumn, column0, coefficient0, column1, coefficient1,
                                          column2, coefficient2);
        const uint base = r * 3u;

        writeRuleToPool(base, len, column0, coefficient0, column1, coefficient1, column2, coefficient2, pool);
        rows[r] = Day07Row{base, len, residue(2 * rule.offset.x), residue(2 * rule.offset.y)};
        setFirstColumn(r, len > 0 ? column0 : emptyColumn, tgFirstColumn, deviceFirstColumn, useTg);
    }

    if (recordPivots) {
        for (uint c = lane; c < params.locationCount; c += simdWidth) {
            pivotOfCol[c] = kRetired;
        }
    }
}

struct LaneMinColumn {
    uint col;
    uint count;
    uint bestLen;
    uint bestRow;
};

inline LaneMinColumn scanLaneMinColumn(uint rowCount, uint goalColumn, const device Day07Row* rows,
                                       threadgroup uint* tgFirstColumn, device uint* deviceFirstColumn, bool useTg,
                                       uint lane, uint simdWidth) {
    LaneMinColumn best = {goalColumn, 0u, 0xFFFFFFFFu, 0xFFFFFFFFu};

    for (uint r = lane; r < rowCount; r += simdWidth) {
        const uint c = getFirstColumn(r, tgFirstColumn, deviceFirstColumn, useTg);

        if (c < best.col) {
            best = {c, 1u, rows[r].length, r};
        } else if (c == best.col && c < goalColumn) {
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

inline void eliminateColumnLane(uint minColumn, uint pivotRow, LaneMinColumn local, uint rowCount, uint emptyColumn,
                                device Day07Row* rows, device Day07Entry* pool, threadgroup uint* tgFirstColumn,
                                device uint* deviceFirstColumn, bool useTg, uint poolCapacity,
                                threadgroup atomic_uint* poolTop, threadgroup atomic_uint* overflow, uint lane,
                                uint simdWidth) {
    const Day07Row pivot = rows[pivotRow];
    const device Day07Entry* pivotEntries = pool + pivot.offset;
    const uint pivotLead = pivotEntries[0].coefficient;
    const uint rStart = local.count == 1u ? local.bestRow : lane;
    const uint rEnd = local.count == 1u ? local.bestRow + 1u : rowCount;

    for (uint r = rStart; r < rEnd; r += simdWidth) {
        if (getFirstColumn(r, tgFirstColumn, deviceFirstColumn, useTg) != minColumn) {
            continue;
        }

        if (r == pivotRow) {
            setFirstColumn(r, kRetired, tgFirstColumn, deviceFirstColumn, useTg);
        } else {
            eliminateOneRow(r, pivot, pivotLead, pivotEntries, rows, pool, tgFirstColumn, deviceFirstColumn, useTg,
                            emptyColumn, poolCapacity, poolTop, overflow);
        }
    }
}

inline void recordPivotIfRequested(bool recordPivots, uint lane, uint minColumn, uint pivotRow, device uint* pivotRows,
                                   device uint* pivotOfCol, threadgroup uint* outPivotCount) {
    if (recordPivots && lane == 0) {
        const uint pIdx = *outPivotCount;

        pivotRows[pIdx] = pivotRow;
        pivotOfCol[minColumn] = pivotRow;
        *outPivotCount = pIdx + 1u;
    }
}

inline bool sparseForwardStep(uint rowCount, uint goalColumn, uint emptyColumn, device Day07Row* rows,
                              device Day07Entry* pool, threadgroup uint* tgFirstColumn, device uint* deviceFirstColumn,
                              device uint* pivotRows, device uint* pivotOfCol, bool recordPivots, bool useTg,
                              uint poolCapacity, threadgroup atomic_uint* poolTop, threadgroup atomic_uint* overflow,
                              threadgroup uint* outPivotCount, uint lane, uint simdWidth, thread bool& done) {
    const LaneMinColumn local =
        scanLaneMinColumn(rowCount, goalColumn, rows, tgFirstColumn, deviceFirstColumn, useTg, lane, simdWidth);
    const uint minColumn = simd_min(local.col);

    if (minColumn >= goalColumn) {
        done = true;
        return true;
    }

    const bool hasMin = local.col == minColumn;
    const uint totalMatches = simd_sum(hasMin ? local.count : 0u);
    const uint pivotLen = simd_min(hasMin ? local.bestLen : 0xFFFFFFFFu);
    const uint pivotRow = simd_min(hasMin && local.bestLen == pivotLen ? local.bestRow : 0xFFFFFFFFu);

    recordPivotIfRequested(recordPivots, lane, minColumn, pivotRow, pivotRows, pivotOfCol, outPivotCount);

    if (totalMatches == 1u) {
        if (lane == 0) {
            setFirstColumn(pivotRow, kRetired, tgFirstColumn, deviceFirstColumn, useTg);
        }

        simdgroup_barrier(useTg ? mem_flags::mem_threadgroup : mem_flags::mem_device);
        return true;
    }

    if (hasMin) {
        eliminateColumnLane(minColumn, pivotRow, local, rowCount, emptyColumn, rows, pool, tgFirstColumn,
                            deviceFirstColumn, useTg, poolCapacity, poolTop, overflow, lane, simdWidth);
    }

    simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    return atomic_load_explicit(overflow, memory_order_relaxed) == 0;
}

/// Device-memory sparse forward elimination (shared by `day07_eliminate_large` and `day07_solve_all`).
inline bool runSparseForward(const device Day07Rule* rules, device Day07Row* rows, device Day07Entry* pool,
                             threadgroup uint* tgFirstColumn, device uint* deviceFirstColumn, device uint* pivotRows,
                             device uint* pivotOfCol, bool recordPivots, constant Day07Params& params, uint lane,
                             uint simdWidth, threadgroup atomic_uint* poolTop, threadgroup atomic_uint* overflow,
                             threadgroup uint* outPivotCount) {
    const uint rowCount = params.ruleCount;
    const uint goalColumn = params.locationCount;
    const uint emptyColumn = params.locationCount + 1u;
    const bool useTg = tgFirstColumn != nullptr && rowCount <= kMaxTgRows;

    if (lane == 0) {
        atomic_store_explicit(poolTop, rowCount * 3u, memory_order_relaxed);
        atomic_store_explicit(overflow, rowCount * 3u > params.poolCapacity ? 1u : 0u, memory_order_relaxed);
        *outPivotCount = 0u;
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(overflow, memory_order_relaxed) != 0) {
        return false;
    }

    initSparseRows(rules, rows, pool, tgFirstColumn, deviceFirstColumn, pivotOfCol, recordPivots, useTg, params, lane,
                   simdWidth);
    simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    bool done = false;

    while (!done) {
        if (!sparseForwardStep(rowCount, goalColumn, emptyColumn, rows, pool, tgFirstColumn, deviceFirstColumn,
                               pivotRows, pivotOfCol, recordPivots, useTg, params.poolCapacity, poolTop, overflow,
                               outPivotCount, lane, simdWidth, done)) {
            return false;
        }
    }

    return true;
}

/// Sorted merge for reverse RREF substitution: `tail` (skipping `skipIdx`) minus `factor * subTail`.
inline uint mergeSubstitute(const device Day07Entry* tail, uint tailLen, uint skipIdx, const device Day07Entry* subTail,
                            uint subLen, uint factor, device Day07Entry* dst) {
    uint tailNext = 0;
    uint subNext = 0;
    uint out = 0;

    while (tailNext < tailLen && subNext < subLen) {
        if (tailNext == skipIdx) {
            ++tailNext;
            continue;
        }

        const Day07Entry tailEntry = tail[tailNext];
        const Day07Entry subEntry = subTail[subNext];

        if (tailEntry.column == subEntry.column) {
            const uint difference = subtract(tailEntry.coefficient, multiply(factor, subEntry.coefficient));

            if (difference != 0) {
                dst[out++] = Day07Entry{tailEntry.column, difference};
            }

            ++tailNext;
            ++subNext;
        } else if (tailEntry.column < subEntry.column) {
            dst[out++] = tailEntry;
            ++tailNext;
        } else {
            dst[out++] = Day07Entry{subEntry.column, subtract(0u, multiply(factor, subEntry.coefficient))};
            ++subNext;
        }
    }

    while (tailNext < tailLen) {
        if (tailNext != skipIdx) {
            dst[out++] = tail[tailNext];
        }

        ++tailNext;
    }

    while (subNext < subLen) {
        const Day07Entry subEntry = subTail[subNext++];

        dst[out++] = Day07Entry{subEntry.column, subtract(0u, multiply(factor, subEntry.coefficient))};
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

    if (params.locationCount <= kMaxLocalLocations) {
        runResolve(rules, tgPos, tgKnown, result, params, tid, threads, mem_flags::mem_threadgroup, placed, &conflicts,
                   &inexact);

        for (uint location = tid; location < params.locationCount; location += threads) {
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

constant constexpr uint kNone = 0xFFFFFFFFu;
constant constexpr uint kForbiddenWords = (kMaxColumns + 31u) / 32u;

inline void resetElimRound(threadgroup atomic_uint* tgColCount, threadgroup atomic_uint* tgBestRow,
                           threadgroup uint* tgColKey, threadgroup uint* tgColPivot,
                           threadgroup atomic_uint* tgForbidden, threadgroup atomic_uint* tgAnyActive, uint columnCount,
                           uint tid, uint threads) {
    for (uint c = tid; c < columnCount; c += threads) {
        atomic_store_explicit(&tgColCount[c], 0u, memory_order_relaxed);
        atomic_store_explicit(&tgBestRow[c], kNone, memory_order_relaxed);
        tgColKey[c] = kNone;
        tgColPivot[c] = kNone;
    }

    for (uint w = tid; w < kForbiddenWords; w += threads) {
        atomic_store_explicit(&tgForbidden[w], 0u, memory_order_relaxed);
    }

    if (tid == 0) {
        atomic_store_explicit(tgAnyActive, 0u, memory_order_relaxed);
    }
}

inline void voteRowColumns(const device Day07Entry* cur, uint myLen, uint columnCount, uint tid,
                           threadgroup atomic_uint* tgColCount, threadgroup atomic_uint* tgBestRow,
                           threadgroup atomic_uint* tgAnyActive) {
    const uint rowKey = (myLen << 16) | tid;
    bool hasNonTarget = false;

    for (uint k = 0u; k < myLen; ++k) {
        const uint c = cur[k].column;

        if (c < columnCount) {
            atomic_fetch_add_explicit(&tgColCount[c], 1u, memory_order_relaxed);
            atomic_fetch_min_explicit(&tgBestRow[c], rowKey, memory_order_relaxed);
            hasNonTarget = true;
        }
    }

    if (hasNonTarget) {
        atomic_store_explicit(tgAnyActive, 1u, memory_order_relaxed);
    }
}

inline void claimBestColumn(const device Day07Entry* cur, uint myLen, uint columnCount, uint tid,
                            threadgroup atomic_uint* tgColCount, threadgroup atomic_uint* tgBestRow,
                            threadgroup uint* tgColKey, threadgroup uint* tgColPivot, thread uint& claimedColumn,
                            thread uint& claimedKey, thread uint& claimedEntry) {
    for (uint k = 0u; k < myLen; ++k) {
        const uint c = cur[k].column;

        if (c < columnCount && (atomic_load_explicit(&tgBestRow[c], memory_order_relaxed) & 0xFFFFu) == tid) {
            const uint key = (atomic_load_explicit(&tgColCount[c], memory_order_relaxed) << 16) | c;

            if (key < claimedKey) {
                claimedKey = key;
                claimedColumn = c;
                claimedEntry = k;
            }
        }
    }

    if (claimedColumn != kNone) {
        tgColKey[claimedColumn] = claimedKey;
        tgColPivot[claimedColumn] = tid;
    }
}

inline void filterAndForbidClaim(const device Day07Entry* cur, uint myLen, uint columnCount, thread uint& claimedColumn,
                                 uint claimedKey, threadgroup uint* tgColKey, threadgroup uint* tgColPivot,
                                 threadgroup atomic_uint* tgForbidden) {
    bool pass = true;

    for (uint k = 0u; k < myLen; ++k) {
        const uint otherColumn = cur[k].column;

        if (otherColumn != claimedColumn && otherColumn < columnCount && tgColKey[otherColumn] < claimedKey) {
            pass = false;
            break;
        }
    }

    if (!pass) {
        tgColPivot[claimedColumn] = kNone;
        claimedColumn = kNone;
        return;
    }

    for (uint k = 0u; k < myLen; ++k) {
        const uint otherColumn = cur[k].column;

        if (otherColumn != claimedColumn && otherColumn < columnCount) {
            atomic_fetch_or_explicit(&tgForbidden[otherColumn >> 5], 1u << (otherColumn & 31u), memory_order_relaxed);
        }
    }
}

inline void retireChosenPivot(uint tid, uint rowBase, uint myBuf, uint myLen, uint myRhsX, uint myRhsY,
                              uint claimedColumn, uint claimedEntry, device Day07Row* rows, device Day07Entry* pool,
                              threadgroup uint* tgColPivot, threadgroup atomic_uint* tgForbidden,
                              thread bool& myActive) {
    const bool isForbidden = (atomic_load_explicit(&tgForbidden[claimedColumn >> 5], memory_order_relaxed) &
                              (1u << (claimedColumn & 31u))) != 0u;

    if (isForbidden) {
        tgColPivot[claimedColumn] = kNone;
        return;
    }

    const device Day07Entry* cur = pool + rowBase + myBuf * kRowCapacity;
    const uint dstOff = rowBase + (myBuf ^ 1u) * kRowCapacity;
    device Day07Entry* dst = pool + dstOff;
    const uint inverseLead = inverse(cur[claimedEntry].coefficient);
    uint out = 0u;

    for (uint k = 0u; k < myLen; ++k) {
        if (k != claimedEntry) {
            const Day07Entry e = cur[k];

            dst[out++] = Day07Entry{e.column, multiply(e.coefficient, inverseLead)};
        }
    }

    rows[tid] = Day07Row{dstOff, out, multiply(myRhsX, inverseLead), multiply(myRhsY, inverseLead)};
    myActive = false;
}

inline uint findFirstPivotHit(const device Day07Entry* cur, uint myLen, uint columnCount, threadgroup uint* tgColPivot,
                              thread uint& pivotRow) {
    for (uint k = 0u; k < myLen; ++k) {
        const uint c = cur[k].column;

        if (c < columnCount && tgColPivot[c] != kNone) {
            pivotRow = tgColPivot[c];
            return k;
        }
    }

    return kNone;
}

inline void substituteChosenPivots(uint rowBase, uint columnCount, device Day07Row* rows, device Day07Entry* pool,
                                   threadgroup uint* tgColPivot, threadgroup atomic_uint* tgOverflow,
                                   thread uint& myBuf, thread uint& myLen, thread uint& myRhsX, thread uint& myRhsY,
                                   thread bool& myActive) {
    for (;;) {
        const device Day07Entry* cur = pool + rowBase + myBuf * kRowCapacity;
        uint pivotRow = kNone;
        const uint hitIdx = findFirstPivotHit(cur, myLen, columnCount, tgColPivot, pivotRow);

        if (hitIdx == kNone) {
            break;
        }

        const Day07Row pivot = rows[pivotRow];

        if ((myLen - 1u) + pivot.length > kRowCapacity) {
            atomic_store_explicit(tgOverflow, 1u, memory_order_relaxed);
            myActive = false;
            break;
        }

        const uint factor = cur[hitIdx].coefficient;
        const uint nextBuf = myBuf ^ 1u;

        myLen = mergeSubstitute(cur, myLen, hitIdx, pool + pivot.offset, pivot.length, factor,
                                pool + rowBase + nextBuf * kRowCapacity);
        myRhsX = subtract(myRhsX, multiply(factor, pivot.rhsX));
        myRhsY = subtract(myRhsY, multiply(factor, pivot.rhsY));
        myBuf = nextBuf;
    }
}

inline void writeEliminateResult(device Day07Result* result, uint goalX, uint goalY, bool found, uint conflicts) {
    const int x = signedValue(goalX);
    const int y = signedValue(goalY);

    result->x = x;
    result->y = y;
    result->found = found ? 1u : 0u;
    result->conflicts = conflicts;
    result->inexact = abs(x) > kMaxCoordinate || abs(y) > kMaxCoordinate ? 1u : 0u;
    result->overflow = 0u;
}

inline uint countLargeConflicts(uint rowCount, uint goalColumn, uint goalX, uint goalY, const device Day07Row* rows,
                                const device Day07Entry* pool, threadgroup uint* tgFirstColumn,
                                device uint* firstColumns, bool useTg, uint lane, uint simdWidth) {
    uint localConflicts = 0u;

    for (uint r = lane; r < rowCount; r += simdWidth) {
        const uint c = getFirstColumn(r, tgFirstColumn, firstColumns, useTg);

        if (c == kRetired) {
            continue;
        }

        const Day07Row row = rows[r];
        const uint coeff = c == goalColumn ? pool[row.offset].coefficient : 0u;

        if (multiply(coeff, goalX) != row.rhsX || multiply(coeff, goalY) != row.rhsY) {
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
        const Day07Row pivot = rows[pivotOfCol[targetEntry.column]];
        const uint needed = (tailLen - 1u) + (pivot.length - 1u);

        if (needed > poolCapacity || top > poolCapacity - needed) {
            return false;
        }

        rhsX = subtract(rhsX, multiply(targetEntry.coefficient, pivot.rhsX));
        rhsY = subtract(rhsY, multiply(targetEntry.coefficient, pivot.rhsY));
        const uint mergedLen = mergeSubstitute(pool + tailOff, tailLen, subIdx, pool + pivot.offset + 1u,
                                               pivot.length - 1u, targetEntry.coefficient, pool + top);

        tailOff = top;
        tailLen = mergedLen;
        top += needed;
    }
}

inline bool finalizePivotRow(uint r, uint pivotColumn, uint inverseLead, uint tailOff, uint tailLen, uint rhsX,
                             uint rhsY, thread uint& top, uint poolCapacity, device Day07Row* rows,
                             device Day07Entry* pool, const device uint* pivotOfCol, device int* allPositions,
                             device uint* allPinned) {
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

    rhsX = multiply(rhsX, inverseLead);
    rhsY = multiply(rhsY, inverseLead);

    if (freeCount == 0u) {
        rows[r] = Day07Row{rows[r].offset, 1u, rhsX, rhsY};
        const int x = signedValue(rhsX);
        const int y = signedValue(rhsY);

        if (abs(x) <= kMaxCoordinate && abs(y) <= kMaxCoordinate) {
            allPositions[2 * pivotColumn] = x;
            allPositions[2 * pivotColumn + 1] = y;
            allPinned[pivotColumn] = 1u;
        }

        return true;
    }

    const uint needed = 1u + freeCount;

    if (needed > poolCapacity || top > poolCapacity - needed) {
        return false;
    }

    const uint dst = top;
    uint out = 0u;

    pool[dst + out++] = Day07Entry{pivotColumn, 1u};

    for (uint k = 0; k < tailLen; ++k) {
        const Day07Entry e = pool[tailOff + k];

        if (pivotOfCol[e.column] == kRetired) {
            pool[dst + out++] = Day07Entry{e.column, multiply(e.coefficient, inverseLead)};
        }
    }

    rows[r] = Day07Row{dst, out, rhsX, rhsY};
    top += needed;
    return true;
}

inline bool runElimRound(uint tid, uint threads, uint rowBase, uint columnCount, device Day07Row* rows,
                         device Day07Entry* pool, threadgroup atomic_uint* tgColCount,
                         threadgroup atomic_uint* tgBestRow, threadgroup uint* tgColKey, threadgroup uint* tgColPivot,
                         threadgroup atomic_uint* tgForbidden, threadgroup atomic_uint* tgAnyActive,
                         threadgroup atomic_uint* tgOverflow, thread uint& myBuf, thread uint& myLen,
                         thread uint& myRhsX, thread uint& myRhsY, thread bool& myActive) {
    resetElimRound(tgColCount, tgBestRow, tgColKey, tgColPivot, tgForbidden, tgAnyActive, columnCount, tid, threads);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (myActive) {
        voteRowColumns(pool + rowBase + myBuf * kRowCapacity, myLen, columnCount, tid, tgColCount, tgBestRow,
                       tgAnyActive);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(tgAnyActive, memory_order_relaxed) == 0u) {
        return false;
    }

    uint claimedColumn = kNone;
    uint claimedKey = kNone;
    uint claimedEntry = kNone;

    if (myActive) {
        claimBestColumn(pool + rowBase + myBuf * kRowCapacity, myLen, columnCount, tid, tgColCount, tgBestRow, tgColKey,
                        tgColPivot, claimedColumn, claimedKey, claimedEntry);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (claimedColumn != kNone) {
        filterAndForbidClaim(pool + rowBase + myBuf * kRowCapacity, myLen, columnCount, claimedColumn, claimedKey,
                             tgColKey, tgColPivot, tgForbidden);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (claimedColumn != kNone) {
        retireChosenPivot(tid, rowBase, myBuf, myLen, myRhsX, myRhsY, claimedColumn, claimedEntry, rows, pool,
                          tgColPivot, tgForbidden, myActive);
    }

    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (myActive) {
        substituteChosenPivots(rowBase, columnCount, rows, pool, tgColPivot, tgOverflow, myBuf, myLen, myRhsX, myRhsY,
                               myActive);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    return true;
}

inline void checkRowAgreement(uint rowBase, uint myBuf, uint myLen, uint myRhsX, uint myRhsY, bool myActive,
                              const device Day07Entry* pool, threadgroup uint* tgSolution,
                              threadgroup atomic_uint* tgConflicts) {
    if (!myActive) {
        return;
    }

    const uint coeff = myLen == 1u ? pool[rowBase + myBuf * kRowCapacity].coefficient : 0u;

    if (multiply(coeff, tgSolution[0]) != myRhsX || multiply(coeff, tgSolution[1]) != myRhsY) {
        atomic_fetch_add_explicit(tgConflicts, 1u, memory_order_relaxed);
    }
}

inline void finishEliminate(uint tid, uint rowBase, uint myBuf, uint myLen, uint myRhsX, uint myRhsY, bool myActive,
                            const device Day07Entry* pool, threadgroup atomic_uint* tgGoalRow,
                            threadgroup atomic_uint* tgConflicts, threadgroup uint* tgSolution,
                            device Day07Result* result) {
    if (myActive && myLen == 1u) {
        atomic_fetch_min_explicit(tgGoalRow, tid, memory_order_relaxed);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint goalRow = atomic_load_explicit(tgGoalRow, memory_order_relaxed);
    const bool found = goalRow != kNone;

    if (found && tid == goalRow) {
        const uint scale = inverse(pool[rowBase + myBuf * kRowCapacity].coefficient);

        tgSolution[0] = multiply(myRhsX, scale);
        tgSolution[1] = multiply(myRhsY, scale);
    } else if (!found && tid == 0) {
        tgSolution[0] = 0u;
        tgSolution[1] = 0u;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    checkRowAgreement(rowBase, myBuf, myLen, myRhsX, myRhsY, myActive, pool, tgSolution, tgConflicts);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        writeEliminateResult(result, tgSolution[0], tgSolution[1], found,
                             atomic_load_explicit(tgConflicts, memory_order_relaxed));
    }
}

}  // namespace

[[kernel]] void day07_eliminate(const device Day07Rule* rules [[buffer(0)]], device Day07Row* rows [[buffer(1)]],
                                device Day07Entry* pool [[buffer(2)]], device Day07Result* result [[buffer(3)]],
                                constant Day07Params& params [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
                                uint threads [[threads_per_threadgroup]]) {
    const uint rowCount = params.ruleCount;
    const uint columnCount = params.locationCount;

    if (rowCount > threads || columnCount > kMaxColumns || rowCount * (2u * kRowCapacity) > params.poolCapacity) {
        if (tid == 0) {
            result->overflow = 1u;
        }

        return;
    }

    threadgroup atomic_uint tgColCount[kMaxColumns];
    threadgroup atomic_uint tgBestRow[kMaxColumns];
    threadgroup uint tgColKey[kMaxColumns];
    threadgroup uint tgColPivot[kMaxColumns];
    threadgroup atomic_uint tgForbidden[kForbiddenWords];
    threadgroup atomic_uint tgAnyActive;
    threadgroup atomic_uint tgOverflow;
    threadgroup atomic_uint tgGoalRow;
    threadgroup atomic_uint tgConflicts;
    threadgroup uint tgSolution[2];

    if (tid == 0) {
        atomic_store_explicit(&tgOverflow, 0u, memory_order_relaxed);
        atomic_store_explicit(&tgGoalRow, kNone, memory_order_relaxed);
        atomic_store_explicit(&tgConflicts, 0u, memory_order_relaxed);
    }

    const uint rowBase = tid * (2u * kRowCapacity);
    uint myBuf = 0u;
    uint myLen = 0u;
    uint myRhsX = 0u;
    uint myRhsY = 0u;
    bool myActive = tid < rowCount;

    if (myActive) {
        const Day07Rule rule = rules[tid];
        uint column0 = 0u, coefficient0 = 0u, column1 = 0u, coefficient1 = 0u, column2 = 0u, coefficient2 = 0u;

        myLen = buildRuleEntries(rule, params.goal, columnCount, column0, coefficient0, column1, coefficient1, column2,
                                 coefficient2);
        writeRuleToPool(rowBase, myLen, column0, coefficient0, column1, coefficient1, column2, coefficient2, pool);
        myRhsX = residue(2 * rule.offset.x);
        myRhsY = residue(2 * rule.offset.y);
    }

    while (runElimRound(tid, threads, rowBase, columnCount, rows, pool, tgColCount, tgBestRow, tgColKey, tgColPivot,
                        tgForbidden, &tgAnyActive, &tgOverflow, myBuf, myLen, myRhsX, myRhsY, myActive)) {
    }

    if (atomic_load_explicit(&tgOverflow, memory_order_relaxed) != 0u) {
        if (tid == 0) {
            result->overflow = 1u;
        }

        return;
    }

    finishEliminate(tid, rowBase, myBuf, myLen, myRhsX, myRhsY, myActive, pool, &tgGoalRow, &tgConflicts, tgSolution,
                    result);
}

/// Device-memory sparse elimination fallback for inputs exceeding SRAM limits.
[[kernel]] void day07_eliminate_large(const device Day07Rule* rules [[buffer(0)]], device Day07Row* rows [[buffer(1)]],
                                      device Day07Entry* pool [[buffer(2)]], device uint* firstColumns [[buffer(3)]],
                                      device Day07Result* result [[buffer(4)]],
                                      constant Day07Params& params [[buffer(5)]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint simdWidth [[threads_per_simdgroup]]) {
    threadgroup uint tgFirstColumn[kMaxTgRows];
    threadgroup atomic_uint poolTop;
    threadgroup atomic_uint overflow;
    threadgroup uint unusedPivotCount;

    if (!runSparseForward(rules, rows, pool, tgFirstColumn, firstColumns, nullptr, nullptr, false, params, lane,
                          simdWidth, &poolTop, &overflow, &unusedPivotCount)) {
        if (lane == 0) {
            result->overflow = 1u;
        }

        return;
    }

    const uint rowCount = params.ruleCount;
    const uint goalColumn = params.locationCount;
    const bool useTg = rowCount <= kMaxTgRows;
    uint laneGoalRow = kNone;

    for (uint r = lane; r < rowCount; r += simdWidth) {
        if (getFirstColumn(r, tgFirstColumn, firstColumns, useTg) == goalColumn) {
            laneGoalRow = min(laneGoalRow, r);
        }
    }

    const uint goalRow = simd_min(laneGoalRow);
    const bool found = goalRow != kNone;
    uint goalX = 0u;
    uint goalY = 0u;

    if (found && lane == 0) {
        const Day07Row row = rows[goalRow];
        const uint scale = inverse(pool[row.offset].coefficient);

        goalX = multiply(row.rhsX, scale);
        goalY = multiply(row.rhsY, scale);
    }

    goalX = simd_broadcast_first(goalX);
    goalY = simd_broadcast_first(goalY);

    const uint totalConflicts = countLargeConflicts(rowCount, goalColumn, goalX, goalY, rows, pool, tgFirstColumn,
                                                    firstColumns, useTg, lane, simdWidth);

    if (lane == 0) {
        writeEliminateResult(result, goalX, goalY, found, totalConflicts);
    }
}

/// Solves every pinned location on the map in one dispatch (for `Day07Scene`), using sparse forward
/// elimination followed by reverse RREF back-substitution.
[[kernel]] void day07_solve_all(const device Day07Rule* rules [[buffer(0)]], device Day07Row* rows [[buffer(1)]],
                                device Day07Entry* pool [[buffer(2)]], device uint* firstColumns [[buffer(3)]],
                                device uint* pivotRows [[buffer(4)]], device uint* pivotOfCol [[buffer(5)]],
                                device int* allPositions [[buffer(6)]], device uint* allPinned [[buffer(7)]],
                                device Day07Result* result [[buffer(8)]], constant Day07Params& params [[buffer(9)]],
                                uint lane [[thread_index_in_simdgroup]], uint simdWidth [[threads_per_simdgroup]]) {
    threadgroup uint tgFirstColumn[kMaxTgRows];
    threadgroup atomic_uint poolTop;
    threadgroup atomic_uint overflow;
    threadgroup uint pivotCount;

    if (!runSparseForward(rules, rows, pool, tgFirstColumn, firstColumns, pivotRows, pivotOfCol, true, params, lane,
                          simdWidth, &poolTop, &overflow, &pivotCount)) {
        if (lane == 0) {
            result->overflow = 1u;
        }

        return;
    }

    for (uint c = lane; c < params.locationCount; c += simdWidth) {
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
