// Example 3 — AoC 2022 day 17 "Pyroclastic Flow" (compute kernel)
//
// One kernel for both parts, `example03_height`: a single GPU thread drops the rocks on a bitboard
// chamber and finds the exact cycle in device memory, then extrapolates the height. Each rock
// depends on the tower the previous one left, so the simulation itself is strictly sequential.
#include "AoCKernels.h"
#include "Example03Types.h"

using namespace metal;

namespace {

/// Rock shapes packed bottom-to-top in the 4 bytes of a `uint` (bit `c` = column `c`) at the spawn
/// column `x = 2`: -, +, J, |, o. Must match `PyroclasticSim.shapes`.
constant uint kShapeMask[EXAMPLE03_SHAPES] = {0x0000003Cu, 0x00081C08u, 0x0010101Cu, 0x04040404u, 0x00000C0Cu};
constant uint kShapeHeight[EXAMPLE03_SHAPES] = {1u, 3u, 3u, 4u, 2u};
/// Bits of column 0 (left wall) and column 6 (right wall) in all four rows.
constant uint kLeftColumn = 0x01010101u;
constant uint kRightColumn = 0x40404040u;
constant uchar kFullRow = 0x7F;

/// Chamber rows `y..y+3` packed like a rock; rows at or above `count` are air.
uint windowMask(const device uchar* chamber, uint count, uint y) {
    uint mask = 0;

    for (uint k = 0; k < 4 && y + k < count; ++k) {
        mask |= uint(chamber[y + k]) << (8 * k);
    }

    return mask;
}

/// Copies the top rows of the tower into `contour`, down to the row where air flood-filled from
/// above (down and sideways, the only ways a rock moves) is sealed off, at most
/// `EXAMPLE03_CONTOUR_ROWS` rows. Returns how many rows it copied.
uint copyContour(const device uchar* chamber, uint count, device uchar* contour) {
    uint rows = 0;
    uchar air = kFullRow;

    for (uint y = count; y > 0; --y) {
        const uchar row = chamber[y - 1];

        contour[rows++] = row;

        // Air spreads from above into this row's open cells, then sideways along it.
        const uchar open = ~row & kFullRow;

        air &= open;

        while (true) {
            const uchar expanded = (air | ((air << 1) & kFullRow) | (air >> 1)) & open;

            if (expanded == air) {
                break;
            }

            air = expanded;
        }

        if (air == 0 || rows == EXAMPLE03_CONTOUR_ROWS) {
            break;
        }
    }

    return rows;
}

/// FNV-1a over the rock type, the jet index and the contour rows.
ulong keyHash(uint rockType, uint jetIndex, const device uchar* contour, uint rows) {
    constexpr ulong kPrime = 0x100000001B3ul;
    ulong hash = 0xCBF29CE484222325ul;

    hash = (hash ^ rockType) * kPrime;

    for (uint k = 0; k < 4; ++k) {
        hash = (hash ^ ((jetIndex >> (8 * k)) & 0xFF)) * kPrime;
    }

    for (uint k = 0; k < rows; ++k) {
        hash = (hash ^ contour[k]) * kPrime;
    }

    return hash;
}

/// Whether the states after rocks `a` and `b` have the same key, contour byte for byte.
bool sameKey(uint a, uint b, const device Example03Key* keys, const device uchar* contours) {
    const Example03Key ka = keys[a];
    const Example03Key kb = keys[b];
    const bool sameShape = a % EXAMPLE03_SHAPES == b % EXAMPLE03_SHAPES;

    if (ka.hash != kb.hash || ka.jetIndex != kb.jetIndex || ka.rows != kb.rows || !sameShape) {
        return false;
    }

    for (uint k = 0; k < ka.rows; ++k) {
        if (contours[ulong(a) * EXAMPLE03_CONTOUR_ROWS + k] != contours[ulong(b) * EXAMPLE03_CONTOUR_ROWS + k]) {
            return false;
        }
    }

    return true;
}

}  // namespace

/// Both parts: the tower height after `p.target` rocks.
///
/// Inputs (from `Example03.height(after:)`):
///   jets     [buffer(0)]  `p.jetCount` jet directions, -1 for '<' and +1 for '>'.
///   chamber  [buffer(1)]  Scratch, `4 * p.maxRocks + 8` rows of 7 bits (bit c = column c).
///   heights  [buffer(2)]  Scratch, `p.maxRocks + 1`: tower height after each rock (`heights[0] = 0`).
///   lowest   [buffer(3)]  Scratch, `p.maxRocks`: lowest row rock `r + 1` inspected (-1 = the floor).
///   keys     [buffer(4)]  Scratch, `p.maxRocks + 1` cycle keys, one per rock count.
///   contours [buffer(5)]  Scratch, `(p.maxRocks + 1) * EXAMPLE03_CONTOUR_ROWS` key contour rows.
///   table    [buffer(6)]  Zeroed `p.tableMask + 1` hash slots: a rock count, or 0 for empty.
///   answer   [buffer(7)]  `Example03Answer` output.
///   p        [buffer(8)]  `Example03Params { jetCount, maxRocks, tableMask, target }`.
///
/// GPU computation:
///   Thread 0 drops rocks one by one. Each falls from 3 rows above the tower: a jet pushes it
///   sideways unless a wall bit or the chamber window is in the way (one shift and AND), then it
///   drops one row unless that would collide, and settles by OR-ing its rows into the chamber.
///   After each rock the key (next rock type, jet index, top rows down to where open air is sealed
///   off) goes into an open-addressing hash table. A repeat counts as a cycle only if no rock in
///   between inspected a row below the key's rows: then the next period meets exactly the same rows
///   and repeats move for move, forever. The height is then
///   `heights[start + remainder] + fullCycles * cycleHeight` in 64-bit arithmetic.
///
/// Output -> Final answer (`Example03.part1` / `Example03.part2`):
///   CPU reads `answer.height` directly (after checking `answer.status`).
namespace {

uint pushMask(uint mask, char push, uint window) {
    if (push < 0) {
        return (mask & kLeftColumn) == 0 && ((mask >> 1) & window) == 0 ? (mask >> 1) : mask;
    }

    return (mask & kRightColumn) == 0 && ((mask << 1) & window) == 0 ? (mask << 1) : mask;
}

void dropAndSettle(uint shape, const device char* jets, device uchar* chamber, constant Example03Params& p,
                   thread uint& count, thread uint& jet, thread int& lowestRow) {
    constexpr uint kSpawnGap = 3;
    uint mask = kShapeMask[shape];
    uint y = count + kSpawnGap;

    while (true) {
        const char push = jets[jet];

        jet = jet + 1 == p.jetCount ? 0u : jet + 1;
        mask = pushMask(mask, push, windowMask(chamber, count, y));

        if (y == 0 || (mask & windowMask(chamber, count, y - 1)) != 0) {
            break;
        }

        --y;
    }

    for (; count < y + kShapeHeight[shape]; ++count) {
        chamber[count] = 0;
    }

    for (uint row = 0; row < kShapeHeight[shape]; ++row) {
        chamber[y + row] |= uchar((mask >> (8 * row)) & kFullRow);
    }

    lowestRow = int(y) - 1;
}

bool matchCycle(uint rocks, uint rows, const device uint* heights, const device int* lowest,
                const device Example03Key* keys, const device uchar* contours, device uint* table,
                device Example03Answer& answer, constant Example03Params& p) {
    uint slot = uint(keys[rocks].hash) & p.tableMask;

    while (table[slot] != 0) {
        const uint previous = table[slot];

        if (sameKey(previous, rocks, keys, contours)) {
            const int keyBottom = int(heights[previous]) - int(rows);
            int deepest = lowest[previous];

            for (uint r = previous + 1; r < rocks; ++r) {
                deepest = min(deepest, lowest[r]);
            }

            if (deepest >= keyBottom) {
                const uint length = rocks - previous;
                const ulong cycleHeight = heights[rocks] - heights[previous];
                const ulong remaining = p.target - previous;

                answer.rocks = rocks;
                answer.cycleStart = previous;
                answer.cycleLength = length;
                answer.height = heights[previous + uint(remaining % length)] + remaining / length * cycleHeight;
                return true;
            }

            break;
        }

        slot = (slot + 1) & p.tableMask;
    }

    table[slot] = rocks;
    return false;
}

}  // namespace

[[kernel]] void example03_height(const device char* jets [[buffer(0)]], device uchar* chamber [[buffer(1)]],
                                 device uint* heights [[buffer(2)]], device int* lowest [[buffer(3)]],
                                 device Example03Key* keys [[buffer(4)]], device uchar* contours [[buffer(5)]],
                                 device uint* table [[buffer(6)]], device Example03Answer& answer [[buffer(7)]],
                                 constant Example03Params& p [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    if (i != 0) {
        return;
    }

    answer.status = 0;
    answer.cycleStart = 0;
    answer.cycleLength = 0;
    heights[0] = 0;
    uint count = 0;  // chamber rows
    uint jet = 0;
    uint rocks = 0;

    while (ulong(rocks) < p.target) {
        int lowestRow = 0;

        dropAndSettle(rocks % EXAMPLE03_SHAPES, jets, chamber, p, count, jet, lowestRow);
        lowest[rocks] = lowestRow;
        ++rocks;
        heights[rocks] = count;

        device uchar* contour = contours + ulong(rocks) * EXAMPLE03_CONTOUR_ROWS;
        const uint rows = copyContour(chamber, count, contour);

        keys[rocks] = Example03Key{keyHash(rocks % EXAMPLE03_SHAPES, jet, contour, rows), jet, rows};

        if (matchCycle(rocks, rows, heights, lowest, keys, contours, table, answer, p)) {
            return;
        }

        if (rocks >= p.maxRocks) {
            answer.status = 1;
            answer.rocks = rocks;
            return;
        }
    }

    answer.rocks = rocks;
    answer.height = count;
}
