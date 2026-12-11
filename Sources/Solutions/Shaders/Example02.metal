// Example 2 — AoC 2024 day 6 "Guard Gallivant" (compute kernel)
//
// GPU compute kernels, dispatched in order in one encoder (`Example02.solve`):
//   * `example02_jumps`  — builds the turn-to-turn jump table, one thread per line and direction
//   * `example02_walk`   (Part 1) — walks the guard off the map, recording visits and candidates
//   * `example02_search` (Part 2) — tests every candidate obstruction in parallel with Brent's
//                                   cycle detection over the jump table
#include "AoCKernels.h"
#include "Example02Types.h"

using namespace metal;

namespace {

int2 cellPoint(uint cell, AoCGridSize size) {
    return int2(uint2(cell % size.width, cell / size.width));
}

/// Last free cell of a straight run from `state` with an extra obstruction at `extra`.
/// `exits` says whether the guard leaves the map after it instead of turning.
uint runEnd(uint state, uint extra, const device uint* jumps, AoCGridSize size, thread bool& exits) {
    const uint cells = size.width * size.height;
    const uint cell = state >> 2;
    const uint direction = state & 3;
    const uint jump = jumps[direction * cells + cell];
    uint stop = jump & ~EXAMPLE02_EXIT_BIT;

    exits = (jump & EXAMPLE02_EXIT_BIT) != 0;

    // Does the extra obstruction sit on this run, before where it would have stopped?
    const int2 from = cellPoint(cell, size);
    const int2 dir = aoc::kDirs4[direction];
    const int2 toExtra = cellPoint(extra, size) - from;
    const int2 toStop = cellPoint(stop, size) - from;
    const int reach = toStop.x * dir.x + toStop.y * dir.y;
    const int ahead = toExtra.x * dir.x + toExtra.y * dir.y;
    const bool inLine = dir.x != 0 ? toExtra.y == 0 : toExtra.x == 0;
    const bool blocksRun = inLine && ahead >= 1 && ahead <= reach;

    if (blocksRun) {
        exits = false;
        stop = aoc::index(from + dir * (ahead - 1), size);
    }

    return stop;
}

/// The state after the next turn, or EXAMPLE02_EXIT.
uint advance(uint state, uint extra, const device uint* jumps, AoCGridSize size) {
    bool exits;
    const uint stop = runEnd(state, extra, jumps, size, exits);
    const uint turnedRight = ((state & 3) + 1) & 3;

    return exits ? EXAMPLE02_EXIT : (stop << 2) | turnedRight;
}

/// Brent's cycle detection over turn states. Leaving the map is a fixed point, so the search
/// always ends; it is a loop unless it ended there.
bool loops(uint start, uint extra, const device uint* jumps, AoCGridSize size) {
    uint power = 1;
    uint length = 1;
    uint tortoise = start;
    uint hare = advance(start, extra, jumps, size);

    while (hare != tortoise) {
        if (hare == EXAMPLE02_EXIT) {
            return false;
        }

        if (power == length) {
            tortoise = hare;
            power <<= 1;
            length = 0;
        }

        hare = advance(hare, extra, jumps, size);
        ++length;
    }

    return hare != EXAMPLE02_EXIT;
}

}  // namespace

/// Builds the jump table: where a straight run from every cell in every direction stops.
///
/// Inputs (from `Example02.solve`):
///   blocked    [buffer(0)]  `width * height` cells, 1 for an obstacle ('#') and 0 for floor.
///   jumps      [buffer(1)]  `4 * width * height` output entries.
///   firstVisit [buffer(2)]  `width * height` slots, reset to `EXAMPLE02_NONE` for `example02_walk`.
///   p          [buffer(3)]  `Example02Params { size, startState }`.
///
/// GPU computation:
///   One thread per row and horizontal direction and per column and vertical direction
///   (`2 * (width + height)` threads). Each scans its line against its direction, from the map
///   edge it runs off, carrying the entry of the cell ahead: a free cell before the edge stops
///   there with `EXAMPLE02_EXIT_BIT`, a free cell before an obstacle stops on itself, and any
///   other free cell copies the cell ahead. Obstacles get 0. The rightward row threads also reset
///   their row of `firstVisit`, so the walk thread does not have to clear the map alone.
///
/// Output -> `example02_search` (and `Example02Scene`'s route kernel):
///   `jumps[dir * cells + cell]` is the last free cell of the run from `cell` heading `dir`
///   (`aoc::kDirs4`), with `EXAMPLE02_EXIT_BIT` set if the run leaves the map.
namespace {

bool decodeJumpLine(uint i, uint width, uint height, thread uint& direction, thread uint& line) {
    if (i < 2 * height) {
        direction = i < height ? 0u : 2u;  // right, left
        line = i % height;
        return true;
    }

    if (i < 2 * (width + height)) {
        direction = i - 2 * height < width ? 1u : 3u;  // down, up
        line = (i - 2 * height) % width;
        return true;
    }

    return false;
}

}  // namespace

[[kernel]] void example02_jumps(const device uchar* blocked [[buffer(0)]], device uint* jumps [[buffer(1)]],
                                device uint* firstVisit [[buffer(2)]], constant Example02Params& p [[buffer(3)]],
                                uint i [[thread_position_in_grid]]) {
    const uint width = p.size.width;
    const uint height = p.size.height;
    uint direction = 0;
    uint line = 0;

    if (!decodeJumpLine(i, width, height, direction, line)) {
        return;
    }

    const bool horizontal = (direction & 1) == 0;
    const bool forward = direction < 2;
    const uint length = horizontal ? width : height;
    const uint cells = width * height;

    // Scan against the direction, from the edge the run leaves by, remembering what is ahead.
    enum { kOffMap, kObstacle, kFree } ahead = kOffMap;
    uint entry = 0;

    for (uint k = 0; k < length; ++k) {
        const uint along = forward ? length - 1 - k : k;
        const uint cell = horizontal ? line * width + along : along * width + line;

        if (direction == 0) {
            firstVisit[cell] = EXAMPLE02_NONE;
        }

        if (blocked[cell] != 0) {
            jumps[direction * cells + cell] = 0;
            ahead = kObstacle;
            continue;
        }

        if (ahead == kOffMap) {
            entry = cell | EXAMPLE02_EXIT_BIT;
        } else if (ahead == kObstacle) {
            entry = cell;
        }

        jumps[direction * cells + cell] = entry;
        ahead = kFree;
    }
}

/// Part 1: walks the guard, cell by cell, until she leaves the map.
///
/// Inputs (from `Example02.solve`):
///   blocked    [buffer(0)]  `width * height` cells, 1 for an obstacle.
///   ticks      [buffer(1)]  `4 * cells + 1` slots: the state after every tick (`cell * 4 + dir`).
///   firstVisit [buffer(2)]  `cells` slots, all `EXAMPLE02_NONE` (from `example02_jumps`): gets the
///                           tick each cell is first entered.
///   candidates [buffer(3)]  `cells` slots: visited cells but the start, in the order she reaches them.
///   starts     [buffer(4)]  `cells` slots: her state just before stepping onto each candidate.
///   walk       [buffer(5)]  `Example02Walk` summary.
///   p          [buffer(6)]  `Example02Params { size, startState }`.
///
/// GPU computation:
///   Every tick depends on the one before, so thread 0 alone walks: turn right when the cell
///   ahead is blocked, otherwise step into it, recording first visits as she goes. There are
///   `4 * cells` states, so more ticks than that means she is stuck in a loop (`status = 1`).
///
/// Output -> Final answer (`Example02.part1`) and `example02_search`:
///   CPU reads `walk.visited` directly as the Part 1 answer; `candidates`, `starts` and
///   `walk.candidateCount` feed the loop search dispatched right after.
[[kernel]] void example02_walk(const device uchar* blocked [[buffer(0)]], device uint* ticks [[buffer(1)]],
                               device uint* firstVisit [[buffer(2)]], device uint* candidates [[buffer(3)]],
                               device uint* starts [[buffer(4)]], device Example02Walk& walk [[buffer(5)]],
                               constant Example02Params& p [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    if (i != 0) {
        return;
    }

    const uint cells = p.size.width * p.size.height;
    uint state = p.startState;
    uint tick = 0;
    uint found = 0;
    uint status = 0;

    ticks[0] = state;
    firstVisit[state >> 2] = 0;

    while (true) {
        const uint direction = state & 3;
        const int2 next = cellPoint(state >> 2, p.size) + aoc::kDirs4[direction];

        if (!aoc::inBounds(next, p.size)) {
            break;
        }

        const uint nextCell = aoc::index(next, p.size);
        const uint previous = state;

        if (blocked[nextCell] != 0) {
            state = (state & ~3u) | ((direction + 1) & 3);
        } else {
            state = (nextCell << 2) | direction;

            if (firstVisit[nextCell] == EXAMPLE02_NONE) {
                firstVisit[nextCell] = tick + 1;
                candidates[found] = nextCell;
                starts[found] = previous;
                ++found;
            }
        }

        if (++tick > 4 * cells) {  // more ticks than states: one repeated
            status = 1;
            break;
        }

        ticks[tick] = state;
    }

    walk.status = status;
    walk.ticks = min(tick, 4 * cells) + 1;
    walk.visited = found + 1;
    walk.candidateCount = found;
}

/// Part 2: tests every candidate obstruction cell in parallel to count how many trap the guard in
/// a loop.
///
/// Inputs (from `Example02.solve`, after `example02_jumps` and `example02_walk` in the same
/// serial encoder; dispatched with one thread per cell, the most candidates there can be):
///   jumps      [buffer(0)]  `4 * width * height` jump table from `example02_jumps`.
///   candidates [buffer(1)]  `walk.candidateCount` visited cells from `example02_walk` (no start).
///   starts     [buffer(2)]  Packed guard state `cell * 4 + dir` just before the guard first steps
///                           onto `candidates[i]` (nothing before that point can change).
///   loopFlags  [buffer(3)]  Output array of `walk.candidateCount` flags (`1` = loops, `0` = exits),
///                           kept for `Example02Scene`.
///   total      [buffer(4)]  Zeroed 1-element atomic counter of looping obstructions.
///   walk       [buffer(5)]  `Example02Walk` from `example02_walk` (`candidateCount`, `status`).
///   p          [buffer(6)]  `Example02Params { size, startState }`.
///
/// GPU computation:
///   One thread per candidate simulates the guard from `starts[i]` with an extra obstacle at
///   `candidates[i]`, jumping turn-to-turn via `jumps` and running Brent's cycle detection with
///   zero per-thread memory. Each thread records `1` or `0` in `loopFlags[i]` and reduces into
///   `total` via `aoc::reduceAdd`.
///
/// Output -> Final answer (`Example02.part2`):
///   CPU reads `total[0]` directly as the Part 2 count of loop-forming obstruction positions.
[[kernel]] void example02_search(const device uint* jumps [[buffer(0)]], const device uint* candidates [[buffer(1)]],
                                 const device uint* starts [[buffer(2)]], device uint* loopFlags [[buffer(3)]],
                                 device atomic_uint* total [[buffer(4)]],
                                 const device Example02Walk& walk [[buffer(5)]],
                                 constant Example02Params& p [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    uint found = 0;

    if (walk.status == 0 && i < walk.candidateCount) {
        found = loops(starts[i], candidates[i], jumps, p.size) ? 1u : 0u;
        loopFlags[i] = found;
    }

    aoc::reduceAdd(found, total);
}
