// Day 6 — Obscured Airfield (compute kernels)
//
// The wires form a square grid of lights; the middle light is the one the same number of wires
// from all four corners. Swift parses the manual into a CSR adjacency list and dispatches:
//   * `day06_flood`   one threadgroup finds the corners, runs four breadth-first searches at once,
//                     then picks the light whose four distances agree (part 1)
//   * `day06_orient`  one thread turns two corners' distances into grid coordinates, and tries the
//                     eight rotations and flips until the anchor lights land in place (part 2)
#include "AoCKernels.h"
#include "Day06Types.h"

using namespace metal;

/// Finds the light in the middle of the grid.
///
/// Inputs (from `Day06.part1`):
///   offsets   [buffer(0)]  CSR row starts, `params.lights + 1` of them (`Day06.init`).
///   neighbors [buffer(1)]  CSR neighbours: light `v` is wired to `neighbors[offsets[v]..<offsets[v + 1]]`.
///   ids       [buffer(2)]  Each light's ID from the manual, by dense index.
///   distance  [buffer(3)]  Scratch, `DAY06_CORNERS` rows of `params.lights`: wires from each corner.
///   result    [buffer(4)]  Zeroed `Day06Result`.
///   params    [buffer(5)]  `Day06Params { lights }`.
///
/// GPU computation (exactly one threadgroup; barriers separate the stages and rounds):
///   1. Every distance starts unreached; each light with two wires is a corner and claims a row.
///   2. Round r: every light r wires from a corner marks its unreached neighbours r + 1 for that
///      corner. Writers in the same round all write r + 1, so no compare-exchange is needed. The
///      rounds stop once one adds nothing.
///   3. Light (row, col) of an n x n grid is row + col, row + (n-1-col), ... wires from the corners;
///      only the middle light has all four equal. The same pass notes where part 2's anchor and
///      target lights are.
///
/// Output -> Final answer (`Day06.part1`): `result.middle`, with `matches` and `corners` for the
///   CPU to reject input that is not a square grid. Part 2 -> `day06_orient` (`distance`,
///   `cornerLight`, `anchorLight`).
[[kernel]] void day06_flood(const device uint* offsets [[buffer(0)]], const device uint* neighbors [[buffer(1)]],
                            const device uint* ids [[buffer(2)]], device uint* distance [[buffer(3)]],
                            device Day06Result* result [[buffer(4)]], constant Day06Params& params [[buffer(5)]],
                            uint tid [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    constexpr uint kUnreached = 0xFFFFFFFFu;
    constexpr uint kCornerWires = 2;
    const uint lights = params.lights;
    device atomic_uint* corners = reinterpret_cast<device atomic_uint*>(&result->corners);
    threadgroup atomic_uint grew;  // whether the current round reached any new light

    if (tid == 0) {
        atomic_store_explicit(&grew, 0u, memory_order_relaxed);
    }
    for (uint i = tid; i < DAY06_CORNERS * lights; i += threads) {
        distance[i] = kUnreached;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // 1. Each corner starts its own search, 0 wires from itself.
    for (uint light = tid; light < lights; light += threads) {
        const uint wires = offsets[light + 1] - offsets[light];

        if (wires != kCornerWires) {
            continue;
        }

        const uint corner = atomic_fetch_add_explicit(corners, 1u, memory_order_relaxed);

        if (corner < DAY06_CORNERS) {
            distance[corner * lights + light] = 0;
            result->cornerLight[corner] = light;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint cornerCount = atomic_load_explicit(corners, memory_order_relaxed);

    if (cornerCount != DAY06_CORNERS) {
        return;  // every thread sees the same count, so all leave together; the CPU rejects it
    }

    // 2. Grow all four searches one ring per round.
    for (uint round = 0;; ++round) {
        for (uint i = tid; i < DAY06_CORNERS * lights; i += threads) {
            if (distance[i] != round) {
                continue;
            }

            const uint row = i - i % lights;  // this corner's row of `distance`
            const uint light = i - row;

            for (uint k = offsets[light]; k < offsets[light + 1]; ++k) {
                const uint next = row + neighbors[k];

                if (distance[next] == kUnreached) {
                    distance[next] = round + 1;
                    atomic_store_explicit(&grew, 1u, memory_order_relaxed);
                }
            }
        }

        // Every write and flag is in; every thread reads the flag before thread 0 resets it, and
        // the reset lands before the next round can set it again.
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        const bool anyNew = atomic_load_explicit(&grew, memory_order_relaxed) != 0;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!anyNew) {
            break;
        }

        if (tid == 0) {
            atomic_store_explicit(&grew, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. The middle is the same distance from every corner.
    device atomic_uint* matches = reinterpret_cast<device atomic_uint*>(&result->matches);
    device atomic_uint* found = reinterpret_cast<device atomic_uint*>(&result->found);

    for (uint light = tid; light < lights; light += threads) {
        const uint id = ids[light];

        for (uint k = 0; k <= DAY06_ANCHORS; ++k) {
            const uint wanted = k < DAY06_ANCHORS ? params.anchor[k] : params.target;

            if (id == wanted) {
                result->anchorLight[k] = light;
                atomic_fetch_add_explicit(found, 1u, memory_order_relaxed);
            }
        }

        const uint fromFirst = distance[light];
        bool balanced = fromFirst != kUnreached;

        for (uint corner = 1; corner < DAY06_CORNERS; ++corner) {
            balanced = balanced && distance[corner * lights + light] == fromFirst;
        }

        if (balanced) {
            atomic_fetch_add_explicit(matches, 1u, memory_order_relaxed);
            result->middle = id;
        }
    }
}

namespace {

/// One of the grid's eight orientations: optionally swap the axes, then optionally mirror each.
int2 orient(int2 p, uint orientation) {
    const bool swapAxes = (orientation & 1) != 0;
    const int2 swapped = swapAxes ? p.yx : p;
    const int2 mirror = int2((orientation & 2) != 0 ? -1 : 1, (orientation & 4) != 0 ? -1 : 1);

    return swapped * mirror;
}

}  // namespace

/// Places the grid so the anchor lights land on their coordinates, and reads off the target's.
///
/// Inputs (from `Day06.part2`, after `day06_flood` in the same encoder):
///   distance [buffer(0)]  Wires from each corner, `DAY06_CORNERS` rows of `params.lights`.
///   result   [buffer(1)]  `Day06Result` with `corners`, `cornerLight`, `anchorLight` and `found`.
///   params   [buffer(2)]  `Day06Params`: the anchors' IDs and coordinates, and the target's ID.
///
/// GPU computation (one thread; 8 orientations of 4 lights):
///   1. Grid coordinates: put corner 0 at (0, 0) and a corner next to it (the nearest one, `side`
///      wires away) at (0, side). A light a wires from corner 0 and b from the other is at
///      row (a + b - side) / 2, column (a - b + side) / 2.
///   2. For each orientation, the first two anchors fix the spacing s (a positive whole number:
///      wired lights are all the same distance apart) and the offset; the third anchor checks them.
///   3. Every orientation that fits places the target; they must agree.
///
/// Output -> Final answer (`Day06.part2`): `result.x`, `result.y`, with `fits` and `disagree` for the
///   CPU to reject anchors that no orientation (or more than one placement) satisfies. Also
///   `side`, `neighborCorner`, `orientation`, `spacing` and the offset, for the visualization.
[[kernel]] void day06_orient(const device uint* distance [[buffer(0)]], device Day06Result* result [[buffer(1)]],
                             constant Day06Params& params [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    constexpr uint kTarget = DAY06_ANCHORS;  // `anchorLight` holds the anchors, then the target
    constexpr uint kOrientations = 8;
    const uint lights = params.lights;

    if (i != 0 || result->corners != DAY06_CORNERS) {
        return;
    }

    // 1. The nearest other corner shares an edge with corner 0.
    uint side = 0xFFFFFFFFu;
    uint neighborCorner = 1;

    for (uint corner = 1; corner < DAY06_CORNERS; ++corner) {
        const uint wires = distance[result->cornerLight[corner]];

        if (wires < side) {
            side = wires;
            neighborCorner = corner;
        }
    }

    result->side = side;
    result->neighborCorner = neighborCorner;
    if (result->found != DAY06_ANCHORS + 1) {
        return;  // the CPU rejects it; the grid coordinates above still serve the visualization
    }

    int2 grid[DAY06_ANCHORS + 1];

    for (uint k = 0; k <= kTarget; ++k) {
        const uint light = result->anchorLight[k];
        const int fromFirst = int(distance[light]);
        const int fromNeighbor = int(distance[neighborCorner * lights + light]);

        grid[k] = int2(fromFirst + fromNeighbor - int(side), fromFirst - fromNeighbor + int(side)) / 2;
    }

    // 2. Try every orientation against the anchors.
    const int2 firstAt = int2(params.anchorX[0], params.anchorY[0]);
    const int2 secondAt = int2(params.anchorX[1], params.anchorY[1]);
    const int2 thirdAt = int2(params.anchorX[2], params.anchorY[2]);
    uint fits = 0;
    int2 placed = int2(0);
    bool disagree = false;

    for (uint orientation = 0; orientation < kOrientations; ++orientation) {
        const int2 first = orient(grid[0], orientation);
        const int2 step = orient(grid[1], orientation) - first;  // grid steps from anchor 0 to 1
        const int2 span = secondAt - firstAt;                    // the same, in coordinates
        const int stepLength = step.x * step.x + step.y * step.y;

        if (stepLength == 0) {
            continue;  // anchors 0 and 1 are the same light: no spacing to read off
        }

        const int spacing = (span.x * step.x + span.y * step.y) / stepLength;
        const int2 offset = firstAt - spacing * first;
        const bool spacingFits = spacing > 0 && all(spacing * step == span);
        const bool thirdFits = all(spacing * orient(grid[2], orientation) + offset == thirdAt);

        if (!spacingFits || !thirdFits) {
            continue;
        }

        // 3. This orientation works; where does it put the target?
        const int2 target = spacing * orient(grid[kTarget], orientation) + offset;

        disagree = disagree || (fits > 0 && any(target != placed));
        placed = target;
        ++fits;
        result->orientation = orientation;
        result->spacing = spacing;
        result->offsetX = offset.x;
        result->offsetY = offset.y;
    }

    result->x = placed.x;
    result->y = placed.y;
    result->fits = fits;
    result->disagree = disagree ? 1u : 0u;
}
