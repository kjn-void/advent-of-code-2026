// Example 2 — AoC 2024 day 6 "Guard Gallivant" (compute kernel)
//
// Part 1 is a single sequential walk and runs on the CPU (`Example02.walk`).
// Part 2 tests every visited cell (except the guard's starting position) as a candidate extra
// obstruction in parallel on the GPU using a precomputed turn-to-turn jump table and Brent's
// cycle detection.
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
    if (inLine && ahead >= 1 && ahead <= reach) {
        exits = false;
        stop = aoc::index(from + dir * (ahead - 1), size);
    }
    return stop;
}

/// The state after the next turn, or EXAMPLE02_EXIT.
uint advance(uint state, uint extra, const device uint* jumps, AoCGridSize size) {
    bool exits;
    const uint stop = runEnd(state, extra, jumps, size, exits);
    return exits ? EXAMPLE02_EXIT : (stop << 2) | (((state & 3) + 1) & 3);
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

/// Part 2: tests every candidate obstruction cell in parallel to count how many trap the guard in
/// a loop.
///
/// Inputs (from `Example02.searchLoops`):
///   jumps      [buffer(0)]  `4 * width * height` precomputed jump table built in `Example02.init`:
///                           `jumps[dir * cells + cell]` is the last free cell of a straight run
///                           from `cell` heading `dir` (`aoc::kDirs4`), with `EXAMPLE02_EXIT_BIT`
///                           set if the run leaves the map.
///   candidates [buffer(1)]  `p.candidateCount` visited cells from Part 1's walk (excluding start).
///   starts     [buffer(2)]  Packed guard state `cell * 4 + dir` just before the guard first steps
///                           onto `candidates[i]` (nothing before that point can change).
///   loopFlags  [buffer(3)]  Output array of `p.candidateCount` flags (`1` = loops, `0` = exits),
///                           kept for `Example02Scene`.
///   total      [buffer(4)]  Zeroed 1-element atomic counter of looping obstructions.
///   p          [buffer(5)]  `Example02Params { size, candidateCount }`.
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
                                 device atomic_uint* total [[buffer(4)]], constant Example02Params& p [[buffer(5)]],
                                 uint i [[thread_position_in_grid]]) {
    uint found = 0;
    if (i < p.candidateCount) {
        found = loops(starts[i], candidates[i], jumps, p.size) ? 1u : 0u;
        loopFlags[i] = found;
    }
    aoc::reduceAdd(found, total);
}
