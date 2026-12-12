// Day 12 — Unfathomable Workshop (compute kernels)
//
// The fully expanded workshop is about 6 * 10^12 cells on a side, so nothing walks it. Every room
// has one door in the middle of each wall, and in a block of rooms built from one recursive
// diagram, only the door in the middle of each side leads anywhere (`day12_expand` checks this).
// So a block of any size is four doors and the 4 x 4 table of fewest steps between them, and the
// table of a block one level up follows from the tables of the blocks it is made of.
//
//   * `day12_rooms`   one thread per room type and door: BFS through the mundane diagram.
//   * `day12_expand`  one threadgroup per room type, once per level: Bellman-Ford over the doors
//                     of the recursive diagram's blocks, in threadgroup memory.
//   * `day12_answer`  one thread: reads the workshop's west-to-east steps and the status.
#include "AoCKernels.h"
#include "Day12Types.h"

using namespace metal;

namespace {

/// Steps between two doors that are not connected.
constant constexpr ulong kNoPath = ~0ul;

/// Cell index of a room or a block that is off the diagram.
constant constexpr uint kOutside = ~0u;

/// Row and column offset of the neighbor through each door: north, east, south, west.
constant constexpr int kRowStep[DAY12_DOORS] = {-1, 0, 1, 0};
constant constexpr int kColumnStep[DAY12_DOORS] = {0, 1, 0, -1};

uint opposite(uint door) {
    return (door + 2u) % DAY12_DOORS;
}

/// The cell in the middle of side `door` of a `side` x `side` diagram.
uint middleCell(uint door, uint side) {
    const uint middle = side / 2u;
    const uint last = side - 1u;

    switch (door) {
        case DAY12_NORTH:
            return middle;

        case DAY12_EAST:
            return middle * side + last;

        case DAY12_SOUTH:
            return last * side + middle;

        default:
            return middle * side;
    }
}

/// The cell next to `cell` through `door`, or `kOutside`.
uint neighbor(uint cell, uint door, uint side) {
    const int row = int(cell / side) + kRowStep[door];
    const int column = int(cell % side) + kColumnStep[door];

    if (row < 0 || column < 0 || row >= int(side) || column >= int(side)) {
        return kOutside;
    }

    return uint(row) * side + uint(column);
}

/// Node of block door `door` of the cell at `cell`: the graph has four nodes per cell.
uint node(uint cell, uint door) {
    return cell * DAY12_DOORS + door;
}

/// The node of the `port`-th door along the outside of a diagram, side by side: north (west to
/// east), east (north to south), south (west to east), west (north to south).
uint outsideDoor(uint port, uint side) {
    const uint door = port / side;
    const uint offset = port % side;
    const uint last = side - 1u;

    switch (door) {
        case DAY12_NORTH:
            return node(offset, door);

        case DAY12_EAST:
            return node(offset * side + last, door);

        case DAY12_SOUTH:
            return node(last * side + offset, door);

        default:
            return node(offset * side, door);
    }
}

/// What the block layout and the previous level's tables give one level's graph.
struct Level {
    const device uchar* layout;  ///< Room type of every block of the recursive diagram.
    const device ulong* inner;   ///< 4 x 4 steps between the doors of every type's block.
    uint side;                   ///< Side of the recursive diagram.
};

/// Fewest steps to `target` known after one more round: through another door of its own block,
/// or from the door it faces in the neighboring block, one step away.
ulong relax(threadgroup const ulong* steps, uint target, Level level) {
    const uint cell = target / DAY12_DOORS;
    const uint door = target % DAY12_DOORS;
    const device ulong* across = level.inner + uint(level.layout[cell]) * DAY12_DOORS * DAY12_DOORS;
    ulong best = steps[target];

    for (uint other = 0; other < DAY12_DOORS; ++other) {
        const ulong through = across[other * DAY12_DOORS + door];
        const ulong reached = steps[node(cell, other)];

        if (other != door && through != kNoPath && reached != kNoPath) {
            best = min(best, reached + through);
        }
    }

    const uint facing = neighbor(cell, door, level.side);

    if (facing != kOutside) {
        const ulong reached = steps[node(facing, opposite(door))];

        if (reached != kNoPath) {
            best = min(best, reached + 1ul);
        }
    }

    return best;
}

/// The smallest component label next to `target`, through the same connections `relax` uses.
uint joinLabels(threadgroup const uint* labels, uint target, Level level) {
    const uint cell = target / DAY12_DOORS;
    const uint door = target % DAY12_DOORS;
    const device ulong* across = level.inner + uint(level.layout[cell]) * DAY12_DOORS * DAY12_DOORS;
    uint smallest = labels[target];

    for (uint other = 0; other < DAY12_DOORS; ++other) {
        if (other != door && across[other * DAY12_DOORS + door] != kNoPath) {
            smallest = min(smallest, labels[node(cell, other)]);
        }
    }

    const uint facing = neighbor(cell, door, level.side);

    if (facing != kOutside) {
        smallest = min(smallest, labels[node(facing, opposite(door))]);
    }

    return smallest;
}

/// Lane 0 clears the flag the round after next reads; the third flag is still being read.
void prepareFlags(threadgroup atomic_uint* changed, uint round, uint lane) {
    if (lane == 0) {
        atomic_store_explicit(&changed[(round + 1u) % 3u], 0u, memory_order_relaxed);
    }
}

/// Fewest steps from node `source` to every node of the level's graph. Jacobi rounds between two
/// halves of `buffers` until nothing improves; returns the half that holds the result.
threadgroup const ulong* shortestFrom(uint source, Level level, threadgroup ulong* buffers,
                                      threadgroup atomic_uint* changed, uint lane, uint threads) {
    const uint nodes = level.side * level.side * DAY12_DOORS;
    threadgroup ulong* now = buffers;
    threadgroup ulong* next = buffers + DAY12_MAX_TEMPLATE_DOORS;

    for (uint target = lane; target < nodes; target += threads) {
        now[target] = target == source ? 0ul : kNoPath;
    }

    if (lane == 0) {
        atomic_store_explicit(&changed[0], 0u, memory_order_relaxed);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint round = 0;; ++round) {
        prepareFlags(changed, round, lane);

        for (uint target = lane; target < nodes; target += threads) {
            const ulong best = relax(now, target, level);

            next[target] = best;

            if (best < now[target]) {
                atomic_store_explicit(&changed[round % 3u], 1u, memory_order_relaxed);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (atomic_load_explicit(&changed[round % 3u], memory_order_relaxed) == 0u) {
            return next;
        }

        threadgroup ulong* swap = now;

        now = next;
        next = swap;
    }
}

/// Labels every node with the smallest node it is connected to, the same way.
threadgroup const uint* components(Level level, threadgroup uint* buffers, threadgroup atomic_uint* changed, uint lane,
                                   uint threads) {
    const uint nodes = level.side * level.side * DAY12_DOORS;
    threadgroup uint* now = buffers;
    threadgroup uint* next = buffers + DAY12_MAX_TEMPLATE_DOORS;

    for (uint target = lane; target < nodes; target += threads) {
        now[target] = target;
    }

    if (lane == 0) {
        atomic_store_explicit(&changed[0], 0u, memory_order_relaxed);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint round = 0;; ++round) {
        prepareFlags(changed, round, lane);

        for (uint target = lane; target < nodes; target += threads) {
            const uint smallest = joinLabels(now, target, level);

            next[target] = smallest;

            if (smallest < now[target]) {
                atomic_store_explicit(&changed[round % 3u], 1u, memory_order_relaxed);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (atomic_load_explicit(&changed[round % 3u], memory_order_relaxed) == 0u) {
            return next;
        }

        threadgroup uint* swap = now;

        now = next;
        next = swap;
    }
}

}  // namespace

/// Fewest steps between the four doors of every room type, walking its mundane diagram.
///
/// Inputs (from `Day12.part1`):
///   floors    [buffer(0)]  `typeCount` mundane diagrams of `roomSide`² bytes, 1 = empty space.
///                          Parsed in `Day12.init`, which checked that every room has its doors in
///                          the middle of its walls.
///   walk      [buffer(1)]  Scratch: per thread, `roomSide`² step counts and a queue as long.
///   doorSteps [buffer(2)]  `typeCount` 4 x 4 tables to fill in, rows from and columns to
///                          (DAY12_NORTH ... DAY12_WEST).
///   params    [buffer(3)]  `Day12Params`.
///
/// GPU computation:
///   One thread per room type and door: breadth-first search from that door through empty space.
///
/// Output -> `day12_expand` (level 1):
///   doorSteps[type * 16 + from * 4 + to] = steps, or ~0 when the doors are not connected.
[[kernel]] void day12_rooms(const device uchar* floors [[buffer(0)]], device uint* walk [[buffer(1)]],
                            device ulong* doorSteps [[buffer(2)]], constant Day12Params& params [[buffer(3)]],
                            uint index [[thread_position_in_grid]]) {
    if (index >= params.typeCount * DAY12_DOORS) {
        return;
    }

    const uint type = index / DAY12_DOORS;
    const uint from = index % DAY12_DOORS;
    const uint side = params.roomSide;
    const uint cells = side * side;
    const uint unvisited = ~0u;

    const device uchar* floor = floors + type * cells;
    device uint* steps = walk + index * cells * 2u;
    device uint* queue = steps + cells;

    for (uint cell = 0; cell < cells; ++cell) {
        steps[cell] = unvisited;
    }

    const uint start = middleCell(from, side);

    steps[start] = 0;
    queue[0] = start;
    uint head = 0;
    uint tail = 1;

    while (head < tail) {
        const uint cell = queue[head];

        head += 1;

        for (uint door = 0; door < DAY12_DOORS; ++door) {
            const uint next = neighbor(cell, door, side);

            if (next != kOutside && floor[next] != 0 && steps[next] == unvisited) {
                steps[next] = steps[cell] + 1u;
                queue[tail] = next;
                tail += 1;
            }
        }
    }

    for (uint to = 0; to < DAY12_DOORS; ++to) {
        const uint reached = steps[middleCell(to, side)];

        doorSteps[index * DAY12_DOORS + to] = reached == unvisited ? kNoPath : ulong(reached);
    }
}

/// One level up: fewest steps between the four middle doors of every type's block, from the
/// tables of the blocks one level down that its recursive diagram is made of.
///
/// Inputs (from `Day12.part1`, once per level):
///   layouts [buffer(0)]  `typeCount` recursive diagrams of `templateSide`² room type indices.
///   inner   [buffer(1)]  4 x 4 tables one level down: from `day12_rooms` for level 1, else from
///                        the previous `day12_expand`.
///   outer   [buffer(2)]  4 x 4 tables of this level, to fill in.
///   status  [buffer(3)]  DAY12_* bits, cleared by `Day12.part1`.
///   params  [buffer(4)]  `Day12Params`.
///
/// GPU computation (one threadgroup per room type):
///   The graph has a node per door of every block of the diagram. A block joins its own doors by
///   its inner table; facing doors of neighboring blocks are one step apart. Bellman-Ford rounds
///   from each of the four middle doors give this level's table. Then the graph's components show
///   whether a door off the middle of the block's side is connected to any other outside door;
///   if one is, the four-door model does not hold one level up and DAY12_SIDE_DOOR is set.
///
/// Output -> `day12_expand` (next level), then `day12_answer`:
///   outer[type * 16 + from * 4 + to] = steps, or ~0 when the doors are not connected.
[[kernel]] void day12_expand(const device uchar* layouts [[buffer(0)]], const device ulong* inner [[buffer(1)]],
                             device ulong* outer [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                             constant Day12Params& params [[buffer(4)]], uint type [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    threadgroup ulong steps[2u * DAY12_MAX_TEMPLATE_DOORS];
    threadgroup atomic_uint changed[3];

    if (type >= params.typeCount) {
        return;
    }

    const uint side = params.templateSide;
    const Level level = {layouts + type * side * side, inner, side};

    for (uint from = 0; from < DAY12_DOORS; ++from) {
        threadgroup const ulong* reached =
            shortestFrom(node(middleCell(from, side), from), level, steps, changed, lane, threads);

        if (lane < DAY12_DOORS) {
            outer[(type * DAY12_DOORS + from) * DAY12_DOORS + lane] = reached[node(middleCell(lane, side), lane)];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse the step counts: the first half holds both label buffers, the second the counts.
    threadgroup const uint* label =
        components(level, reinterpret_cast<threadgroup uint*>(steps), changed, lane, threads);

    threadgroup atomic_uint* members = reinterpret_cast<threadgroup atomic_uint*>(steps + DAY12_MAX_TEMPLATE_DOORS);
    const uint nodes = side * side * DAY12_DOORS;
    const uint ports = side * DAY12_DOORS;

    for (uint target = lane; target < nodes; target += threads) {
        atomic_store_explicit(&members[target], 0u, memory_order_relaxed);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint port = lane; port < ports; port += threads) {
        atomic_fetch_add_explicit(&members[label[outsideDoor(port, side)]], 1u, memory_order_relaxed);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint port = lane; port < ports; port += threads) {
        const bool middle = port % side == side / 2u;
        const uint shared = atomic_load_explicit(&members[label[outsideDoor(port, side)]], memory_order_relaxed);

        if (!middle && shared > 1u) {
            atomic_fetch_or_explicit(status, DAY12_SIDE_DOOR, memory_order_relaxed);
        }
    }
}

/// Reads the answer: fewest steps from the west door to the east door of the whole workshop.
///
/// Inputs (from `Day12.part1`):
///   doorSteps [buffer(0)]  The last level's 4 x 4 tables from `day12_expand`.
///   status    [buffer(1)]  DAY12_* bits from `day12_expand`.
///   result    [buffer(2)]  Written here.
///   params    [buffer(3)]  `Day12Params`; `workshop` is the type the workshop is a block of.
///
/// GPU computation:
///   One thread. Only the middle doors of a side lead anywhere, so the front door is the west one
///   and the receiving department the east one.
///
/// Output -> Final answer (`Day12.part1`):
///   result = { steps, status }; the CPU throws unless status is 0.
[[kernel]] void day12_answer(const device ulong* doorSteps [[buffer(0)]], device atomic_uint* status [[buffer(1)]],
                             device Day12Result* result [[buffer(2)]], constant Day12Params& params [[buffer(3)]],
                             uint index [[thread_position_in_grid]]) {
    if (index != 0) {
        return;
    }

    const ulong steps = doorSteps[(params.workshop * DAY12_DOORS + DAY12_WEST) * DAY12_DOORS + DAY12_EAST];
    uint flags = atomic_load_explicit(status, memory_order_relaxed);

    if (steps == kNoPath) {
        flags |= DAY12_NO_PATH;
    }

    result->steps = steps;
    result->status = flags;
    result->pad = 0;
}
