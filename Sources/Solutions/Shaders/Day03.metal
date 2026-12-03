// Day 3 — Foggy Forest (compute kernel)
//
// One kernel for both parts, `day03_squares`: every pair of trees is tried as one edge of a square.
#include "AoCKernels.h"
#include "Day03Types.h"

using namespace metal;

/// Whether `cell` (x = column, y = row) is on the map and holds a tree.
static bool isTree(const device uchar* grid, constant Day03Params& params, int2 cell) {
    return cell.x >= 0 && cell.y >= 0 && cell.x < params.width && cell.y < params.height &&
           grid[cell.y * params.width + cell.x] != 0;
}

/// Counts squares with a tree on every corner.
///
/// Inputs (from `Day03.countSquares`):
///   trees  [buffer(0)]  `params.treeCount` tree positions `(column, row)`, in row-major order.
///   grid   [buffer(1)]  `params.width * params.height` cells, 1 for a tree and 0 for ground.
///   total  [buffer(2)]  Zeroed 2-element `{lo, hi}` 64-bit atomic accumulator.
///   params [buffer(3)]  `Day03Params { treeCount, width, height, rotated }`.
///
/// GPU computation:
///   2D thread `(j, i)` takes trees `p = trees[i]` and `q = trees[j]` (with `j > i`) as the edge
///   `v = q - p` of a square, walked clockwise on screen (rows grow downward). The other two
///   corners are `q + w` and `p + w` with `w = (v.y, -v.x)`, `v` turned a quarter. Each square has
///   four such edges, one per corner, and exactly one of them points right and not up
///   (`v.x > 0, v.y >= 0`), so only that one counts. In row-major order `v.y >= 0` (and `v.x > 0`
///   on the same row) just means `q` comes after `p`. Part 1 also wants `v.y == 0`: the square's
///   bottom edge, its other corners straight above. Each thread's 0 or 1 goes into a SIMD-group
///   sum and one 64-bit atomic add.
///
/// Output -> Final answer (`Day03.part1` / `Day03.part2`):
///   CPU reads `total.uint64()` (`lo | (hi << 32)`) directly as the answer.
[[kernel]] void day03_squares(const device int2* trees [[buffer(0)]], const device uchar* grid [[buffer(1)]],
                              device atomic_uint* total [[buffer(2)]], constant Day03Params& params [[buffer(3)]],
                              uint2 ij [[thread_position_in_grid]]) {
    const uint n = params.treeCount;
    const uint i = ij.y;
    const uint j = ij.x;
    uint square = 0;
    if (i < n && j < n && j > i) {
        const int2 p = trees[i];
        const int2 v = trees[j] - p;
        if (v.x > 0 && (params.rotated != 0 || v.y == 0)) {
            const int2 w = int2(v.y, -v.x);
            square = isTree(grid, params, p + v + w) && isTree(grid, params, p + w) ? 1u : 0u;
        }
    }
    aoc::reduceAdd64(square, total);
}
