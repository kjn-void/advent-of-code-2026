// Day 9 — Peaceful Parlor (compute kernels)
//
// Every trace connects in exactly two directions, and a connection has to be returned by the
// neighbour on the other side. Each damaged trace starts as any of the six shapes; shapes that no
// neighbour can agree with are crossed off until nothing changes (arc consistency):
//   * `day09_deduce`  one threadgroup narrows the board in threadgroup SRAM (with a device-memory
//                     fallback for oversized boards) using zero-division red-black checkerboard
//                     sweeps, then adds up the print time
// Part 2 needs one closed loop through every trace. On top of the same narrowing, a join between two
// cells already on the same path would close a loop early, so it is cut:
//   * `day09_loop`    runs Round 0 across the full board, then compacts the remaining undecided
//                     cells into an SRAM active list so subsequent rounds only narrow, label, and
//                     cut the tiny shrinking frontier
#include "AoCKernels.h"
#include "Day09Types.h"

using namespace metal;

namespace {

constant uint kMaxSramCells = 22528u;  // 22 KB in threadgroup SRAM (fits up to ~150x150 boards)
constant uint kMaxActive = 4096u;      // 8 KB ushort active list in threadgroup SRAM

// Shape bits: | - F 7 L J. The shapes that connect up, right, down and left.
constant uchar connectsUp = 0x31;     // | L J
constant uchar connectsRight = 0x16;  // - F L
constant uchar connectsDown = 0x0D;   // | F 7
constant uchar connectsLeft = 0x2A;   // - 7 J
constant uchar sideShapes[4] = {connectsUp, connectsRight, connectsDown, connectsLeft};

constant ulong basePrintTime[6] = {2, 3, 5, 7, 11, 13};

/// Shapes of `cell` that the neighbour across one side can agree with.
inline uchar agreeWith(uchar cell, uchar neighbour, bool exists, uchar towardCell, uchar facing) {
    const uchar shapes = exists ? (neighbour & uchar(DAY09_SHAPES)) : uchar(0);
    const bool canConnect = (shapes & towardCell) != 0;
    const bool canStayApart = !exists || (neighbour & uchar(DAY09_OBSTRUCTION)) != 0 || (shapes & ~towardCell) != 0;

    uchar kept = cell;

    if (!canConnect) {
        kept &= ~facing;
    }
    if (!canStayApart) {
        kept &= facing;
    }
    return kept;
}

/// The shapes cell (x, y) can still be, given its neighbours' current shapes.
template <typename CellPtr>
inline uchar narrowed(CellPtr cells, uint x, uint y, uint width, uint height) {
    const uint i = y * width + x;

    uchar kept = cells[i];
    kept = agreeWith(kept, y > 0 ? cells[i - width] : 0, y > 0, connectsDown, connectsUp);
    kept = agreeWith(kept, x + 1 < width ? cells[i + 1] : 0, x + 1 < width, connectsLeft, connectsRight);
    kept = agreeWith(kept, y + 1 < height ? cells[i + width] : 0, y + 1 < height, connectsUp, connectsDown);
    kept = agreeWith(kept, x > 0 ? cells[i - 1] : 0, x > 0, connectsRight, connectsLeft);
    return kept;
}

/// The print time of the trace at `index`, if it has exactly one shape left.
inline ulong printTimeOf(uchar cell, uint index, uint width) {
    if ((cell & uchar(DAY09_OBSTRUCTION)) != 0 || popcount(cell) != 1) {
        return 0;
    }

    const ulong positionFactor = 1 + ulong(index / width) + 1000 * ulong(index % width);

    return basePrintTime[ctz(cell)] * positionFactor;
}

/// Zero-division, zero-divergence red-black checkerboard arc consistency over the full board.
/// Sweep 0 checks every trace (catching intact-vs-intact contradictions); later sweeps skip cells
/// already down to <= 1 shape (any neighbour that becomes incompatible shrinks itself to 0).
template <typename CellPtr>
inline void narrowBoard(CellPtr cells, uint width, uint height, uint tid, uint threads, mem_flags fence,
                        threadgroup atomic_uint* changed) {
    const uint rowHalf = (width + 1u) >> 1;
    const uint stepY = threads / rowHalf;
    const uint stepX = threads % rowHalf;
    const uint startY = tid / rowHalf;
    const uint startX = tid % rowHalf;

    if (tid == 0) {
        atomic_store_explicit(&changed[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&changed[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&changed[2], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(fence);

    for (uint sweep = 0u;; ++sweep) {
        const uint slot = sweep % 3u;
        const uint nextSlot = (sweep + 1u) % 3u;

        if (tid == 0) {
            atomic_store_explicit(&changed[nextSlot], 0u, memory_order_relaxed);
        }

        const bool checkSettled = sweep == 0u;
        bool changedHere = false;

        for (uint parity = 0u; parity < 2u; ++parity) {
            uint y = startY;
            uint hx = startX;

            while (y < height) {
                const uint x = (hx << 1) + ((y ^ parity) & 1u);

                if (x < width) {
                    const uint i = y * width + x;
                    const uchar cell = cells[i];

                    if ((cell & uchar(DAY09_OBSTRUCTION)) == 0 && (checkSettled ? cell != 0 : popcount(cell) > 1)) {
                        const uchar kept = narrowed(cells, x, y, width, height);

                        if (kept != cell) {
                            cells[i] = kept;
                            changedHere = true;
                        }
                    }
                }
                hx += stepX;
                y += stepY;
                if (hx >= rowHalf) {
                    hx -= rowHalf;
                    ++y;
                }
            }
            if (parity == 0u) {
                threadgroup_barrier(fence);
            }
        }

        if (simd_any(changedHere) && simd_is_first()) {
            atomic_store_explicit(&changed[slot], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(fence);

        if (atomic_load_explicit(&changed[slot], memory_order_relaxed) == 0u) {
            break;
        }
    }
}

/// Red-black checkerboard arc consistency restricted to the active frontier `active[0..<activeCount]`.
inline void narrowActive(threadgroup uchar* tgCells, const threadgroup ushort* active, uint activeCount, uint width,
                         uint height, uint tid, uint threads, threadgroup atomic_uint* changed) {
    if (tid == 0) {
        atomic_store_explicit(&changed[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&changed[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&changed[2], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint sweep = 0u;; ++sweep) {
        const uint slot = sweep % 3u;
        const uint nextSlot = (sweep + 1u) % 3u;

        if (tid == 0) {
            atomic_store_explicit(&changed[nextSlot], 0u, memory_order_relaxed);
        }

        bool changedHere = false;

        for (uint parity = 0u; parity < 2u; ++parity) {
            for (uint a = tid; a < activeCount; a += threads) {
                const uint i = uint(active[a]);
                const uint x = i % width;
                const uint y = i / width;

                if (((x + y) & 1u) != parity) {
                    continue;
                }

                const uchar cell = tgCells[i];

                if (cell == 0) {
                    continue;
                }

                const uchar kept = narrowed(tgCells, x, y, width, height);

                if (kept != cell) {
                    tgCells[i] = kept;
                    changedHere = true;
                }
            }
            if (parity == 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (simd_any(changedHere) && simd_is_first()) {
            atomic_store_explicit(&changed[slot], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (atomic_load_explicit(&changed[slot], memory_order_relaxed) == 0u) {
            break;
        }
    }
}

inline uint across(uint cell, uint side, uint width, uint height) {
    const uint x = cell % width;
    const uint y = cell / width;

    switch (side) {
        case 0:
            return y > 0 ? cell - width : cell;
        case 1:
            return x + 1 < width ? cell + 1 : cell;
        case 2:
            return y + 1 < height ? cell + width : cell;
        default:
            return x > 0 ? cell - 1 : cell;
    }
}

inline bool isTrace(uchar cell) {
    return (cell & uchar(DAY09_OBSTRUCTION)) == 0;
}

/// Whether `cell` has at least one shape left and every remaining shape connects across `side`.
inline bool isJoined(uchar cell, uint side) {
    const uchar shapes = cell & uchar(DAY09_SHAPES);

    return shapes != 0 && (shapes & ~sideShapes[side]) == 0;
}

/// Whether the two cells may or may not connect across the side between them.
inline bool isOpen(uchar cell, uchar neighbour, uint side) {
    const bool cellMay = (cell & sideShapes[side]) != 0 && !isJoined(cell, side);
    const bool neighbourMay = (neighbour & sideShapes[(side + 2) % 4]) != 0;

    return cellMay && neighbourMay;
}

/// Follows parent pointers to the component root (with path halving on `cell`).
inline uint rootOf(device atomic_uint* label, uint cell) {
    uint root = atomic_load_explicit(&label[cell], memory_order_relaxed);
    uint next = atomic_load_explicit(&label[root], memory_order_relaxed);

    while (next != root) {
        root = next;
        next = atomic_load_explicit(&label[root], memory_order_relaxed);
    }
    return root;
}

/// Full-board parallel path labelling with per-iteration flattening so `rootOf` stays O(1).
template <typename CellPtr>
inline void labelBoardPaths(CellPtr cells, device atomic_uint* label, uint width, uint height, uint tid, uint threads,
                            threadgroup atomic_uint* changed) {
    const uint count = width * height;

    if (tid == 0) {
        atomic_store_explicit(&changed[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&changed[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&changed[2], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint iter = 0u;; ++iter) {
        const uint slot = iter % 3u;
        const uint nextSlot = (iter + 1u) % 3u;

        if (tid == 0) {
            atomic_store_explicit(&changed[nextSlot], 0u, memory_order_relaxed);
        }

        bool hookedHere = false;

        for (uint i = tid; i < count; i += threads) {
            const uchar cell = cells[i];

            if (!isTrace(cell)) {
                continue;
            }
            for (uint side = 1u; side <= 2u; ++side) {
                const uint neighbour = across(i, side, width, height);

                if (neighbour == i || !isJoined(cell, side)) {
                    continue;
                }

                const uint mine = rootOf(label, i);
                const uint theirs = rootOf(label, neighbour);

                if (mine != theirs) {
                    atomic_fetch_min_explicit(&label[max(mine, theirs)], min(mine, theirs), memory_order_relaxed);
                    hookedHere = true;
                }
            }
        }

        if (simd_any(hookedHere) && simd_is_first()) {
            atomic_store_explicit(&changed[slot], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        if (atomic_load_explicit(&changed[slot], memory_order_relaxed) == 0u) {
            break;
        }
        for (uint i = tid; i < count; i += threads) {
            const uint cur = atomic_load_explicit(&label[i], memory_order_relaxed);
            const uint root = rootOf(label, cur);

            if (root != cur) {
                atomic_store_explicit(&label[i], root, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

/// Incremental path labelling restricted to joins incident to `active[0..<activeCount]`.
inline void labelActivePaths(const threadgroup uchar* tgCells, const threadgroup ushort* active, uint activeCount,
                             device atomic_uint* label, uint width, uint height, uint tid, uint threads,
                             threadgroup atomic_uint* changed) {
    if (tid == 0) {
        atomic_store_explicit(&changed[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&changed[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&changed[2], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint iter = 0u;; ++iter) {
        const uint slot = iter % 3u;
        const uint nextSlot = (iter + 1u) % 3u;

        if (tid == 0) {
            atomic_store_explicit(&changed[nextSlot], 0u, memory_order_relaxed);
        }

        bool hookedHere = false;

        for (uint a = tid; a < activeCount; a += threads) {
            const uint i = uint(active[a]);
            const uchar cell = tgCells[i];

            for (uint side = 0u; side < 4u; ++side) {
                const uint neighbour = across(i, side, width, height);

                if (neighbour == i || !isJoined(cell, side)) {
                    continue;
                }

                const uint mine = rootOf(label, i);
                const uint theirs = rootOf(label, neighbour);

                if (mine != theirs) {
                    const uint low = min(mine, theirs);
                    const uint high = max(mine, theirs);

                    atomic_fetch_min_explicit(&label[high], low, memory_order_relaxed);
                    atomic_fetch_min_explicit(&label[i], low, memory_order_relaxed);
                    hookedHere = true;
                }
            }
        }

        if (simd_any(hookedHere) && simd_is_first()) {
            atomic_store_explicit(&changed[slot], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        if (atomic_load_explicit(&changed[slot], memory_order_relaxed) == 0u) {
            break;
        }
    }
}

template <typename CellPtr>
inline uint countBoardJoins(CellPtr cells, uint width, uint height, uint tid, uint threads,
                            threadgroup atomic_uint* joins) {
    const uint count = width * height;

    if (tid == 0) {
        atomic_store_explicit(joins, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint joinsHere = 0u;

    for (uint i = tid; i < count; i += threads) {
        const uchar cell = cells[i];

        if (!isTrace(cell)) {
            continue;
        }
        for (uint side = 1u; side <= 2u; ++side) {
            joinsHere += across(i, side, width, height) != i && isJoined(cell, side) ? 1u : 0u;
        }
    }

    const uint sgJoins = simd_sum(joinsHere);

    if (sgJoins != 0u && simd_is_first()) {
        atomic_fetch_add_explicit(joins, sgJoins, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return atomic_load_explicit(joins, memory_order_relaxed);
}

template <typename CellPtr>
inline void finalizeLoop(CellPtr cells, device atomic_uint* label, device atomic_uint* result,
                         constant Day09Params& params, uint tid, uint threads, threadgroup atomic_uint* empty,
                         threadgroup atomic_uint* undecided, threadgroup atomic_uint* paths) {
    const uint width = params.width;
    const uint count = width * params.height;

    if (tid == 0) {
        atomic_store_explicit(empty, 0u, memory_order_relaxed);
        atomic_store_explicit(undecided, 0u, memory_order_relaxed);
        atomic_store_explicit(paths, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong printTime = 0;
    uint emptyHere = 0u;
    uint undecidedHere = 0u;
    uint pathsHere = 0u;

    for (uint i = tid; i < count; i += threads) {
        const uchar cell = cells[i];

        if (!isTrace(cell)) {
            continue;
        }
        emptyHere += cell == 0 ? 1u : 0u;
        undecidedHere += popcount(cell) > 1 ? 1u : 0u;
        pathsHere += rootOf(label, i) == i ? 1u : 0u;
        printTime += printTimeOf(cell, i, width);
    }

    aoc::atomicAdd64(result, printTime);

    const uint sgEmpty = simd_sum(emptyHere);
    const uint sgUndecided = simd_sum(undecidedHere);
    const uint sgPaths = simd_sum(pathsHere);

    if (simd_is_first()) {
        if (sgEmpty != 0u) {
            atomic_fetch_add_explicit(empty, sgEmpty, memory_order_relaxed);
        }
        if (sgUndecided != 0u) {
            atomic_fetch_add_explicit(undecided, sgUndecided, memory_order_relaxed);
        }
        if (sgPaths != 0u) {
            atomic_fetch_add_explicit(paths, sgPaths, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint status = DAY09_SOLVED;

        if (atomic_load_explicit(empty, memory_order_relaxed) != 0u) {
            status = DAY09_CONTRADICTION;
        } else if (atomic_load_explicit(undecided, memory_order_relaxed) != 0u) {
            status = DAY09_UNDECIDED;
        } else if (atomic_load_explicit(paths, memory_order_relaxed) != 1u) {
            status = DAY09_CONTRADICTION;
        }
        atomic_store_explicit(&result[2], status, memory_order_relaxed);
    }
}

}  // namespace

/// Deduces every trace that can only have one shape and adds up the print time.
[[kernel]] void day09_deduce(const device uchar* board [[buffer(0)]], device uchar* cells [[buffer(1)]],
                             device atomic_uint* result [[buffer(2)]], constant Day09Params& params [[buffer(3)]],
                             uint tid [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    const uint width = params.width;
    const uint count = width * params.height;

    threadgroup uchar tgCells[kMaxSramCells];
    threadgroup atomic_uint changed[3];

    ulong printTime = 0;
    uint contradictions = 0u;

    if (count <= kMaxSramCells) {
        for (uint i = tid; i < count; i += threads) {
            tgCells[i] = board[i];
        }
        narrowBoard(tgCells, width, params.height, tid, threads, mem_flags::mem_threadgroup, changed);
        for (uint i = tid; i < count; i += threads) {
            const uchar cell = tgCells[i];

            contradictions += cell == 0 ? 1u : 0u;
            printTime += printTimeOf(cell, i, width);
        }
    } else {
        for (uint i = tid; i < count; i += threads) {
            cells[i] = board[i];
        }
        narrowBoard(cells, width, params.height, tid, threads, mem_flags::mem_device | mem_flags::mem_threadgroup,
                    changed);
        for (uint i = tid; i < count; i += threads) {
            const uchar cell = cells[i];

            contradictions += cell == 0 ? 1u : 0u;
            printTime += printTimeOf(cell, i, width);
        }
    }

    aoc::atomicAdd64(result, printTime);

    const uint sgContra = simd_sum(contradictions);

    if (sgContra != 0u && simd_is_first()) {
        atomic_fetch_add_explicit(&result[2], sgContra, memory_order_relaxed);
    }
}

/// Finds the one closed loop through every trace and adds up its print time.
[[kernel]] void day09_loop(const device uchar* board [[buffer(0)]], device uchar* cells [[buffer(1)]],
                           device atomic_uint* label [[buffer(2)]], device atomic_uint* result [[buffer(3)]],
                           constant Day09Params& params [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
                           uint threads [[threads_per_threadgroup]]) {
    const uint width = params.width;
    const uint height = params.height;
    const uint count = width * height;

    threadgroup uchar tgCells[kMaxSramCells];
    threadgroup ushort active[kMaxActive];
    threadgroup atomic_uint activeCount;
    threadgroup atomic_uint changed[3];
    threadgroup atomic_uint traces;
    threadgroup atomic_uint joins;
    threadgroup atomic_uint cut;

    if (tid == 0) {
        atomic_store_explicit(&traces, 0u, memory_order_relaxed);
        atomic_store_explicit(&activeCount, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (count <= kMaxSramCells) {
        uint tracesHere = 0u;

        for (uint i = tid; i < count; i += threads) {
            const uchar b = board[i];

            tgCells[i] = b;
            atomic_store_explicit(&label[i], i, memory_order_relaxed);
            tracesHere += isTrace(b) ? 1u : 0u;
        }
        const uint sgTraces = simd_sum(tracesHere);

        if (sgTraces != 0u && simd_is_first()) {
            atomic_fetch_add_explicit(&traces, sgTraces, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        // Round 0: full-board narrowing & path labelling.
        narrowBoard(tgCells, width, height, tid, threads, mem_flags::mem_threadgroup, changed);
        labelBoardPaths(tgCells, label, width, height, tid, threads, changed);

        // Build the SRAM active list of undecided cells.
        for (uint i = tid; i < count; i += threads) {
            const uchar cell = tgCells[i];

            if (isTrace(cell) && popcount(cell) > 1) {
                const uint slot = atomic_fetch_add_explicit(&activeCount, 1u, memory_order_relaxed);

                if (slot < kMaxActive) {
                    active[slot] = ushort(i);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint traceCount = atomic_load_explicit(&traces, memory_order_relaxed);
        uint curActive = atomic_load_explicit(&activeCount, memory_order_relaxed);

        if (curActive <= kMaxActive) {
            // Fast path: operate only on the active frontier (`active[0..<curActive]`, <= 2 cells/thread).
            for (uint round = 0u; curActive > 0u; ++round) {
                if (round > 0u) {
                    narrowActive(tgCells, active, curActive, width, height, tid, threads, changed);
                    labelActivePaths(tgCells, active, curActive, label, width, height, tid, threads, changed);
                }

                const uint totalJoins = countBoardJoins(tgCells, width, height, tid, threads, &joins);

                if (totalJoins + 1u >= traceCount) {
                    break;
                }
                if (tid == 0) {
                    atomic_store_explicit(&cut, 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                bool cutHere = false;

                for (uint a = tid; a < curActive; a += threads) {
                    const uint i = uint(active[a]);
                    const uchar cell = tgCells[i];

                    if (popcount(cell) <= 1) {
                        cells[i] = cell;
                        continue;
                    }

                    const uint mine = rootOf(label, i);
                    uchar kept = cell;

                    for (uint side = 0u; side < 4u; ++side) {
                        const uint neighbour = across(i, side, width, height);

                        if (neighbour == i || !isOpen(cell, tgCells[neighbour], side)) {
                            continue;
                        }
                        if (rootOf(label, neighbour) == mine) {
                            kept &= ~sideShapes[side];
                        }
                    }
                    cells[i] = kept;
                    if (kept != cell) {
                        cutHere = true;
                    }
                }
                if (simd_any(cutHere) && simd_is_first()) {
                    atomic_store_explicit(&cut, 1u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (atomic_load_explicit(&cut, memory_order_relaxed) == 0u) {
                    break;
                }
                for (uint a = tid; a < curActive; a += threads) {
                    const uint i = uint(active[a]);

                    tgCells[i] = cells[i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            // Board fits in SRAM but has > kMaxActive undecided cells: run full-board rounds in SRAM.
            for (;;) {
                const uint totalJoins = countBoardJoins(tgCells, width, height, tid, threads, &joins);

                if (totalJoins + 1u >= traceCount) {
                    break;
                }
                if (tid == 0) {
                    atomic_store_explicit(&cut, 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                bool cutHere = false;

                for (uint i = tid; i < count; i += threads) {
                    const uchar cell = tgCells[i];

                    if (!isTrace(cell) || popcount(cell) <= 1) {
                        cells[i] = cell;
                        continue;
                    }

                    const uint mine = rootOf(label, i);
                    uchar kept = cell;

                    for (uint side = 0u; side < 4u; ++side) {
                        const uint neighbour = across(i, side, width, height);

                        if (neighbour == i || !isOpen(cell, tgCells[neighbour], side)) {
                            continue;
                        }
                        if (rootOf(label, neighbour) == mine) {
                            kept &= ~sideShapes[side];
                        }
                    }
                    cells[i] = kept;
                    if (kept != cell) {
                        cutHere = true;
                    }
                }
                if (simd_any(cutHere) && simd_is_first()) {
                    atomic_store_explicit(&cut, 1u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (atomic_load_explicit(&cut, memory_order_relaxed) == 0u) {
                    break;
                }
                for (uint i = tid; i < count; i += threads) {
                    tgCells[i] = cells[i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                narrowBoard(tgCells, width, height, tid, threads, mem_flags::mem_threadgroup, changed);
                labelBoardPaths(tgCells, label, width, height, tid, threads, changed);
            }
        }

        finalizeLoop(tgCells, label, result, params, tid, threads, &joins, &cut, &changed[0]);
        return;
    }

    // Oversized board (> 22528 cells) device-memory fallback.
    uint tracesHere = 0u;

    for (uint i = tid; i < count; i += threads) {
        const uchar b = board[i];

        cells[i] = b;
        atomic_store_explicit(&label[i], i, memory_order_relaxed);
        tracesHere += isTrace(b) ? 1u : 0u;
    }
    const uint sgTraces = simd_sum(tracesHere);

    if (sgTraces != 0u && simd_is_first()) {
        atomic_fetch_add_explicit(&traces, sgTraces, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint traceCount = atomic_load_explicit(&traces, memory_order_relaxed);

    for (;;) {
        narrowBoard(cells, width, height, tid, threads, mem_flags::mem_device | mem_flags::mem_threadgroup, changed);
        labelBoardPaths(cells, label, width, height, tid, threads, changed);

        const uint totalJoins = countBoardJoins(cells, width, height, tid, threads, &joins);

        if (totalJoins + 1u >= traceCount) {
            break;
        }
        if (tid == 0) {
            atomic_store_explicit(&cut, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool cutHere = false;

        for (uint parity = 0u; parity < 2u; ++parity) {
            for (uint i = tid; i < count; i += threads) {
                if ((((i % width) + (i / width)) & 1u) != parity) {
                    continue;
                }

                const uchar cell = cells[i];

                if (!isTrace(cell) || popcount(cell) <= 1) {
                    continue;
                }

                const uint mine = rootOf(label, i);
                uchar kept = cell;

                for (uint side = 0u; side < 4u; ++side) {
                    const uint neighbour = across(i, side, width, height);

                    if (neighbour == i || !isOpen(cell, cells[neighbour], side)) {
                        continue;
                    }
                    if (rootOf(label, neighbour) == mine) {
                        kept &= ~sideShapes[side];
                    }
                }
                if (kept != cell) {
                    cells[i] = kept;
                    cutHere = true;
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
        if (simd_any(cutHere) && simd_is_first()) {
            atomic_store_explicit(&cut, 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (atomic_load_explicit(&cut, memory_order_relaxed) == 0u) {
            break;
        }
    }

    finalizeLoop(cells, label, result, params, tid, threads, &joins, &cut, &changed[0]);
}
