// Day 9 — Peaceful Parlor (compute kernels)
//
// Every trace connects in exactly two directions, and a connection has to be returned by the
// neighbour on the other side. Each damaged trace starts as any of the six shapes; shapes that no
// neighbour can agree with are crossed off until nothing changes (arc consistency):
//   * `day09_deduce`  one threadgroup narrows the whole board in place, then adds up the print time
// Part 2 needs one closed loop through every trace. On top of the same narrowing, a join between two
// cells already on the same path would close a loop early, so it is cut:
//   * `day09_loop`    one threadgroup alternates narrowing, labelling the paths, and cutting joins
#include "AoCKernels.h"
#include "Day09Types.h"

using namespace metal;

// Shape bits: | - F 7 L J. The shapes that connect up, right, down and left.
constant uchar connectsUp = 0x31;     // | L J
constant uchar connectsRight = 0x16;  // - F L
constant uchar connectsDown = 0x0D;   // | F 7
constant uchar connectsLeft = 0x2A;   // - 7 J

constant ulong basePrintTime[6] = {2, 3, 5, 7, 11, 13};

/// Shapes of `cell` that the neighbour across one side can agree with. `towardCell` holds the
/// neighbour's shapes that connect back across that side; `facing` holds the cell's shapes that
/// connect out across it. A missing neighbour or an obstruction can only take "no connection".
static uchar agreeWith(uchar cell, uchar neighbour, bool exists, uchar towardCell, uchar facing) {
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
static uchar narrowed(const device uchar* cells, uint x, uint y, uint width, uint height) {
    const uint i = y * width + x;

    uchar kept = cells[i];
    kept = agreeWith(kept, y > 0 ? cells[i - width] : 0, y > 0, connectsDown, connectsUp);
    kept = agreeWith(kept, x + 1 < width ? cells[i + 1] : 0, x + 1 < width, connectsLeft, connectsRight);
    kept = agreeWith(kept, y + 1 < height ? cells[i + width] : 0, y + 1 < height, connectsUp, connectsDown);
    kept = agreeWith(kept, x > 0 ? cells[i - 1] : 0, x > 0, connectsRight, connectsLeft);
    return kept;
}

/// The print time of the trace at `index`, if it has exactly one shape left.
static ulong printTimeOf(uchar cell, uint index, uint width) {
    if ((cell & uchar(DAY09_OBSTRUCTION)) != 0 || popcount(cell) != 1) {
        return 0;
    }

    const ulong positionFactor = 1 + ulong(index / width) + 1000 * ulong(index % width);

    return basePrintTime[ctz(cell)] * positionFactor;
}

/// Narrows every cell until a sweep changes nothing. Each thread of the one threadgroup owns the
/// cells threadIndex, threadIndex + threadCount, ... and is the only one to write them. Sets only
/// shrink, so reading a neighbour before or after its own update this sweep is equally sound.
static void narrowUntilSettled(device uchar* cells, uint width, uint height, uint threadIndex, uint threadCount,
                               threadgroup atomic_uint& changed) {
    const uint count = width * height;

    bool settled = false;

    while (!settled) {
        if (threadIndex == 0) {
            atomic_store_explicit(&changed, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        bool changedHere = false;

        for (uint i = threadIndex; i < count; i += threadCount) {
            const uchar cell = cells[i];

            if ((cell & uchar(DAY09_OBSTRUCTION)) != 0) {
                continue;
            }

            const uchar kept = narrowed(cells, i % width, i / width, width, height);

            if (kept != cell) {
                cells[i] = kept;
                changedHere = true;
            }
        }

        if (changedHere) {
            atomic_store_explicit(&changed, 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        settled = atomic_load_explicit(&changed, memory_order_relaxed) == 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/// Deduces every trace that can only have one shape and adds up the print time.
///
/// Inputs (from `Day09.part1`):
///   board  [buffer(0)]  One byte per tile (`Day09.init`): the shape bit of an intact trace, all six
///                       shape bits for a damaged one, `DAY09_OBSTRUCTION` for an obstruction.
///   cells  [buffer(1)]  Scratch of the same size; the board is copied in and narrowed in place.
///   result [buffer(2)]  `Day09Result`, zeroed by the CPU.
///   params [buffer(3)]  `Day09Params { width, height }`.
///
/// GPU computation (exactly one threadgroup):
///   `narrowUntilSettled` replaces each cell's shapes with those every neighbour can agree with,
///   until a sweep changes nothing. Then each thread adds base time × (1 + y + 1000·x) for its cells
///   with one shape left, and counts traces with none.
///
/// Output -> Final answer (part 1): `result.totalLo | totalHi << 32`.
[[kernel]] void day09_deduce(const device uchar* board [[buffer(0)]], device uchar* cells [[buffer(1)]],
                             device atomic_uint* result [[buffer(2)]], constant Day09Params& params [[buffer(3)]],
                             uint threadIndex [[thread_index_in_threadgroup]],
                             uint threadCount [[threads_per_threadgroup]]) {
    const uint width = params.width;
    const uint count = width * params.height;

    threadgroup atomic_uint changed;

    for (uint i = threadIndex; i < count; i += threadCount) {
        cells[i] = board[i];
    }
    narrowUntilSettled(cells, width, params.height, threadIndex, threadCount, changed);

    ulong printTime = 0;
    uint contradictions = 0;

    for (uint i = threadIndex; i < count; i += threadCount) {
        const uchar cell = cells[i];

        contradictions += cell == 0 ? 1 : 0;
        printTime += printTimeOf(cell, i, width);
    }

    aoc::atomicAdd64(result, printTime);

    if (contradictions != 0) {
        atomic_fetch_add_explicit(&result[2], contradictions, memory_order_relaxed);
    }
}

// MARK: - Part 2: one closed loop through every trace

/// The cell across `side` (0 up, 1 right, 2 down, 3 left) of `cell`, or `cell` itself if that is
/// off the board.
static uint across(uint cell, uint side, uint width, uint height) {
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

/// The shapes that connect across each side, clockwise from the top.
constant uchar sideShapes[4] = {connectsUp, connectsRight, connectsDown, connectsLeft};

static bool isTrace(uchar cell) {
    return (cell & uchar(DAY09_OBSTRUCTION)) == 0;
}

/// Whether every shape `cell` has left connects across `side`. Once the cells are narrowed, the
/// neighbour across it then has only shapes that connect back.
static bool isJoined(uchar cell, uint side) {
    return (cell & uchar(DAY09_SHAPES) & ~sideShapes[side]) == 0;
}

/// Whether the two cells may or may not connect across the side between them.
static bool isOpen(uchar cell, uchar neighbour, uint side) {
    const bool cellMay = (cell & sideShapes[side]) != 0 && !isJoined(cell, side);
    const bool neighbourMay = (neighbour & sideShapes[(side + 2) % 4]) != 0;

    return cellMay && neighbourMay;
}

/// The label of `cell`'s path: follow the labels down to one that labels itself.
static uint rootOf(device atomic_uint* label, uint cell) {
    uint root = atomic_load_explicit(&label[cell], memory_order_relaxed);
    uint next = atomic_load_explicit(&label[root], memory_order_relaxed);

    while (next != root) {
        root = next;
        next = atomic_load_explicit(&label[root], memory_order_relaxed);
    }
    return root;
}

/// Gives every cell the label of its path (the smallest cell index on it, more or less), by hooking
/// the larger root of every join onto the smaller one and then pointing every cell straight at its
/// root, until no join has two different labels. Joins only ever appear, so labels carry over from
/// the last call.
static void labelPaths(const device uchar* cells, device atomic_uint* label, uint width, uint height, uint threadIndex,
                       uint threadCount, threadgroup atomic_uint& changed) {
    const uint count = width * height;

    bool settled = false;

    while (!settled) {
        if (threadIndex == 0) {
            atomic_store_explicit(&changed, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        bool hookedHere = false;

        for (uint i = threadIndex; i < count; i += threadCount) {
            const uchar cell = cells[i];

            for (uint side = 1; side <= 2 && isTrace(cell); side++) {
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

        if (hookedHere) {
            atomic_store_explicit(&changed, 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        for (uint i = threadIndex; i < count; i += threadCount) {
            atomic_store_explicit(&label[i], rootOf(label, i), memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        settled = atomic_load_explicit(&changed, memory_order_relaxed) == 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/// Finds the one closed loop through every trace and adds up its print time.
///
/// Inputs (from `Day09.part2`):
///   board  [buffer(0)]  The parsed tiles (`Day09.init`), as in `day09_deduce`.
///   cells  [buffer(1)]  Scratch, one byte per cell; the board is copied in and narrowed in place.
///   label  [buffer(2)]  Scratch, one uint per cell: the label of each cell's path.
///   result [buffer(3)]  `Day09LoopResult`, zeroed by the CPU.
///   params [buffer(4)]  `Day09Params { width, height }`.
///
/// GPU computation (exactly one threadgroup), in rounds until a round cuts nothing:
///   1. `narrowUntilSettled`, as in part 1. Every trace connects in exactly two directions, so the
///      shapes alone already say "two sides, no more, no fewer".
///   2. `labelPaths` labels the paths that the certain joins (every shape left connects across)
///      form. A path's two ends share a label.
///   3. Unless the certain joins already number all but one of the traces (the last join closes the
///      loop through everything), every join that is still open between two cells with the same
///      label would close a loop early: each thread removes it from its own cells' shapes.
///   Then: a trace with no shape left is a contradiction, one with several is undecided, and with
///   every trace decided, more than one label means several loops. Each thread adds base time ×
///   (1 + y + 1000·x) for its cells.
///
/// Output -> Final answer (part 2): `result.totalLo | totalHi << 32`, if `result.status` is SOLVED.
[[kernel]] void day09_loop(const device uchar* board [[buffer(0)]], device uchar* cells [[buffer(1)]],
                           device atomic_uint* label [[buffer(2)]], device atomic_uint* result [[buffer(3)]],
                           constant Day09Params& params [[buffer(4)]], uint threadIndex [[thread_index_in_threadgroup]],
                           uint threadCount [[threads_per_threadgroup]]) {
    const uint width = params.width;
    const uint height = params.height;
    const uint count = width * height;

    threadgroup atomic_uint changed;
    threadgroup atomic_uint traces;
    threadgroup atomic_uint joins;
    threadgroup atomic_uint cut;

    if (threadIndex == 0) {
        atomic_store_explicit(&traces, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tracesHere = 0;

    for (uint i = threadIndex; i < count; i += threadCount) {
        cells[i] = board[i];
        atomic_store_explicit(&label[i], i, memory_order_relaxed);
        tracesHere += isTrace(board[i]) ? 1 : 0;
    }
    atomic_fetch_add_explicit(&traces, tracesHere, memory_order_relaxed);

    bool settled = false;

    while (!settled) {
        narrowUntilSettled(cells, width, height, threadIndex, threadCount, changed);
        labelPaths(cells, label, width, height, threadIndex, threadCount, changed);

        if (threadIndex == 0) {
            atomic_store_explicit(&joins, 0u, memory_order_relaxed);
            atomic_store_explicit(&cut, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint joinsHere = 0;

        for (uint i = threadIndex; i < count; i += threadCount) {
            const uchar cell = cells[i];

            for (uint side = 1; side <= 2 && isTrace(cell); side++) {
                joinsHere += across(i, side, width, height) != i && isJoined(cell, side) ? 1 : 0;
            }
        }
        atomic_fetch_add_explicit(&joins, joinsHere, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint traceCount = atomic_load_explicit(&traces, memory_order_relaxed);
        const bool mayCut = atomic_load_explicit(&joins, memory_order_relaxed) + 1 < traceCount;
        bool cutHere = false;

        for (uint i = threadIndex; i < count && mayCut; i += threadCount) {
            const uchar cell = cells[i];

            if (!isTrace(cell)) {
                continue;
            }

            const uint mine = atomic_load_explicit(&label[i], memory_order_relaxed);

            uchar kept = cell;

            for (uint side = 0; side < 4; side++) {
                const uint neighbour = across(i, side, width, height);

                if (neighbour == i || !isOpen(cell, cells[neighbour], side)) {
                    continue;
                }
                if (atomic_load_explicit(&label[neighbour], memory_order_relaxed) == mine) {
                    kept &= ~sideShapes[side];
                }
            }
            if (kept != cell) {
                cells[i] = kept;
                cutHere = true;
            }
        }

        if (cutHere) {
            atomic_store_explicit(&cut, 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        settled = atomic_load_explicit(&cut, memory_order_relaxed) == 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse the counters: traces with no shape left, traces still undecided, path labels.
    threadgroup atomic_uint* const empty = &joins;
    threadgroup atomic_uint* const undecided = &cut;
    threadgroup atomic_uint* const paths = &changed;

    if (threadIndex == 0) {
        atomic_store_explicit(empty, 0u, memory_order_relaxed);
        atomic_store_explicit(undecided, 0u, memory_order_relaxed);
        atomic_store_explicit(paths, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong printTime = 0;
    uint emptyHere = 0;
    uint undecidedHere = 0;
    uint pathsHere = 0;

    for (uint i = threadIndex; i < count; i += threadCount) {
        const uchar cell = cells[i];

        if (!isTrace(cell)) {
            continue;
        }

        emptyHere += cell == 0 ? 1 : 0;
        undecidedHere += popcount(cell) > 1 ? 1 : 0;
        pathsHere += atomic_load_explicit(&label[i], memory_order_relaxed) == i ? 1 : 0;
        printTime += printTimeOf(cell, i, width);
    }

    aoc::atomicAdd64(result, printTime);
    atomic_fetch_add_explicit(empty, emptyHere, memory_order_relaxed);
    atomic_fetch_add_explicit(undecided, undecidedHere, memory_order_relaxed);
    atomic_fetch_add_explicit(paths, pathsHere, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (threadIndex == 0) {
        uint status = DAY09_SOLVED;

        if (atomic_load_explicit(empty, memory_order_relaxed) != 0) {
            status = DAY09_CONTRADICTION;
        } else if (atomic_load_explicit(undecided, memory_order_relaxed) != 0) {
            status = DAY09_UNDECIDED;
        } else if (atomic_load_explicit(paths, memory_order_relaxed) != 1) {
            status = DAY09_CONTRADICTION;
        }
        atomic_store_explicit(&result[2], status, memory_order_relaxed);
    }
}
