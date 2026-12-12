// Day 3 — Foggy Forest (compute kernels)
//
// Count squares with a tree at every corner. Each square has a unique edge pointing right and
// level or down when walking counterclockwise. Rotate that edge to locate the other two trees.
//   * `day03_aligned_squares` (part 1) checks horizontal bottom edges, one thread per starting tree.
//   * `day03_all_squares` (part 2) allows tilted edges, one thread per pair of trees.
#include "AoCKernels.h"
#include "Day03Types.h"

using namespace metal;

/// Whether `cell` (x = column, y = row) is on the map and holds a tree.
static bool isTree(const device uchar* grid, constant Day03Params& params, int2 cell) {
    const bool onMap = cell.x >= 0 && cell.y >= 0 && cell.x < params.width && cell.y < params.height;

    return onMap && grid[cell.y * params.width + cell.x] != 0;
}

/// Part 1: counts grid-aligned squares with a tree on every corner.
///
/// Inputs (from `Day03.countSquares(anyRotation: false)`):
///   trees  [buffer(0)]  `params.treeCount` tree positions `(column, row)`, in row-major order.
///   grid   [buffer(1)]  `params.width * params.height` cells, 1 for a tree and 0 for ground.
///   total  [buffer(2)]  Zeroed 2-element `{lo, hi}` 64-bit atomic accumulator.
///   params [buffer(3)]  `Day03Params { treeCount, width, height }`.
///
/// GPU computation:
///   Thread `i` takes tree `bottomLeft = trees[i]` as the bottom-left corner and walks later trees on the
///   same row (`trees[j].y == bottomLeft.y`), checking the two corners `side = bottomRight.x - bottomLeft.x` rows
///   straight above.
///
/// Output -> Final answer (`Day03.part1`): CPU reads `total.uint64()`.
[[kernel]] void day03_aligned_squares(const device int2* trees [[buffer(0)]], const device uchar* grid [[buffer(1)]],
                                      device atomic_uint* total [[buffer(2)]],
                                      constant Day03Params& params [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    uint squares = 0;

    if (i < params.treeCount) {
        const int2 bottomLeft = trees[i];

        for (uint j = i + 1; j < params.treeCount; ++j) {
            const int2 bottomRight = trees[j];

            if (bottomRight.y != bottomLeft.y) {
                break;
            }

            const int side = bottomRight.x - bottomLeft.x;
            const int topY = bottomLeft.y - side;

            if (topY < 0) {
                break;
            }

            if (grid[topY * params.width + bottomLeft.x] != 0 && grid[topY * params.width + bottomRight.x] != 0) {
                ++squares;
            }
        }
    }

    aoc::reduceAdd64(squares, total);
}

/// Part 2: counts squares at any rotation with a tree on every corner.
///
/// Inputs (from `Day03.countSquares(anyRotation: true)`):
///   trees  [buffer(0)]  `params.treeCount` tree positions `(column, row)`, in row-major order.
///   grid   [buffer(1)]  `params.width * params.height` cells, 1 for a tree and 0 for ground.
///   total  [buffer(2)]  Zeroed 2-element `{lo, hi}` 64-bit atomic accumulator.
///   params [buffer(3)]  `Day03Params { treeCount, width, height }`.
///
/// GPU computation:
///   Thread `(j, i)` tries the edge from `trees[i]` to `trees[j]`. Reading order (`j > i`) puts the
///   second tree on the same row or below. The separate `edge.x > 0` check puts it strictly to the right.
///   This selects exactly one edge of each square in counterclockwise order. Rows increase downward,
///   so a counterclockwise quarter turn gives `side = (edge.y, -edge.x)`. The other corners are
///   `to + side` and `from + side`. Each thread contributes 0 or 1 to its SIMD-group's sum.
///
/// Output -> Final answer (`Day03.part2`):
///   CPU reads `total.uint64()` (`lo | (hi << 32)`) directly as the answer.
[[kernel]] void day03_all_squares(const device int2* trees [[buffer(0)]], const device uchar* grid [[buffer(1)]],
                                  device atomic_uint* total [[buffer(2)]], constant Day03Params& params [[buffer(3)]],
                                  uint2 ij [[thread_position_in_grid]]) {
    const uint i = ij.y;
    const uint j = ij.x;
    uint squares = 0;

    if (i < j && j < params.treeCount) {
        const int2 from = trees[i];
        const int2 to = trees[j];
        const int2 edge = to - from;
        const bool pointsRight = edge.x > 0;

        if (pointsRight) {
            const int2 side = int2(edge.y, -edge.x);

            squares = isTree(grid, params, to + side) && isTree(grid, params, from + side) ? 1u : 0u;
        }
    }

    aoc::reduceAdd64(squares, total);
}
