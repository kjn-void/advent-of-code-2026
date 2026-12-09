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
///   2. Round r: every light r wires from any corner marks its unreached neighbours r + 1. Grids
///      up to `kMaxLocalLights` run the entire flood in threadgroup memory, then copy out once.
///   3. Light (row, col) of an n x n grid is row + col, row + (n-1-col), ... wires from the corners;
///      only the middle light has all four equal. The same pass notes where part 2's anchor and
///      target lights are.
///
/// Output -> Final answer (`Day06.part1`): `result.middle`, with `matches` and `corners` for the
///   CPU to reject input that is not a square grid. Part 2 -> `day06_orient` (`distance`,
///   `cornerLight`, `anchorLight`).
[[kernel]] void day06_flood(const device uint* offsets [[buffer(0)]], const device uint* neighbors [[buffer(1)]],
                            const device uint* ids [[buffer(2)]], device atomic_uint* distance [[buffer(3)]],
                            device Day06Result* result [[buffer(4)]], constant Day06Params& params [[buffer(5)]],
                            uint tid [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    constexpr uint kUnreached = 0xFFFFFFFFu;
    constexpr uint kCornerWires = 2;
    // 2040 * 4 * 4 = 32,640 bytes, leaving headroom inside Metal's 32 KB threadgroup memory limit.
    constexpr uint kMaxLocalLights = 2040;
    const uint lights = params.lights;
    const bool useLocal = lights <= kMaxLocalLights;

    threadgroup atomic_uint localDist[kMaxLocalLights * DAY06_CORNERS];
    threadgroup atomic_uint cornerCount;
    threadgroup atomic_uint matchCount;
    threadgroup atomic_uint foundCount;
    threadgroup atomic_uint grew;  // whether the current round reached any new light

    if (tid == 0) {
        atomic_store_explicit(&cornerCount, 0u, memory_order_relaxed);
        atomic_store_explicit(&matchCount, 0u, memory_order_relaxed);
        atomic_store_explicit(&foundCount, 0u, memory_order_relaxed);
        atomic_store_explicit(&grew, 0u, memory_order_relaxed);
    }

    if (useLocal) {
        for (uint i = tid; i < DAY06_CORNERS * lights; i += threads) {
            atomic_store_explicit(&localDist[i], kUnreached, memory_order_relaxed);
        }
    } else {
        for (uint i = tid; i < DAY06_CORNERS * lights; i += threads) {
            atomic_store_explicit(&distance[i], kUnreached, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // 1. Each corner starts its own search, 0 wires from itself.
    for (uint light = tid; light < lights; light += threads) {
        const uint wires = offsets[light + 1] - offsets[light];

        if (wires != kCornerWires) {
            continue;
        }

        const uint corner = atomic_fetch_add_explicit(&cornerCount, 1u, memory_order_relaxed);

        if (corner < DAY06_CORNERS) {
            if (useLocal) {
                atomic_store_explicit(&localDist[light * DAY06_CORNERS + corner], 0u, memory_order_relaxed);
            } else {
                atomic_store_explicit(&distance[corner * lights + light], 0u, memory_order_relaxed);
            }
            result->part1.cornerLight[corner] = light;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint cornersFound = atomic_load_explicit(&cornerCount, memory_order_relaxed);

    if (tid == 0) {
        result->part1.corners = cornersFound;
    }
    if (cornersFound != DAY06_CORNERS) {
        return;  // every thread sees the same count, so all leave together; the CPU rejects it
    }

    // 2. Grow all four searches one ring per round.
    if (useLocal) {
        for (uint round = 0;; ++round) {
            for (uint light = tid; light < lights; light += threads) {
                const uint base = light * DAY06_CORNERS;
                uint activeMask = 0u;

                for (uint corner = 0; corner < DAY06_CORNERS; ++corner) {
                    if (atomic_load_explicit(&localDist[base + corner], memory_order_relaxed) == round) {
                        activeMask |= 1u << corner;
                    }
                }
                if (activeMask == 0u) {
                    continue;
                }

                const uint start = offsets[light];
                const uint end = offsets[light + 1];

                for (uint k = start; k < end; ++k) {
                    const uint nextBase = neighbors[k] * DAY06_CORNERS;

                    for (uint corner = 0; corner < DAY06_CORNERS; ++corner) {
                        if ((activeMask & (1u << corner)) == 0u) {
                            continue;
                        }
                        if (atomic_load_explicit(&localDist[nextBase + corner], memory_order_relaxed) == kUnreached) {
                            atomic_store_explicit(&localDist[nextBase + corner], round + 1, memory_order_relaxed);
                            atomic_store_explicit(&grew, 1u, memory_order_relaxed);
                        }
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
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
    } else {
        for (uint round = 0;; ++round) {
            for (uint light = tid; light < lights; light += threads) {
                uint activeMask = 0u;

                for (uint corner = 0; corner < DAY06_CORNERS; ++corner) {
                    if (atomic_load_explicit(&distance[corner * lights + light], memory_order_relaxed) == round) {
                        activeMask |= 1u << corner;
                    }
                }
                if (activeMask == 0u) {
                    continue;
                }

                const uint start = offsets[light];
                const uint end = offsets[light + 1];

                for (uint k = start; k < end; ++k) {
                    const uint nextLight = neighbors[k];

                    for (uint corner = 0; corner < DAY06_CORNERS; ++corner) {
                        if ((activeMask & (1u << corner)) == 0u) {
                            continue;
                        }
                        const uint slot = corner * lights + nextLight;

                        if (atomic_load_explicit(&distance[slot], memory_order_relaxed) == kUnreached) {
                            atomic_store_explicit(&distance[slot], round + 1, memory_order_relaxed);
                            atomic_store_explicit(&grew, 1u, memory_order_relaxed);
                        }
                    }
                }
            }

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
    }

    // 3. Copy local distances out (for `day06_orient` and the visualizer), locate anchors/target,
    //    and find the middle light (same distance from every corner).
    for (uint light = tid; light < lights; light += threads) {
        const uint id = ids[light];

        for (uint k = 0; k <= DAY06_ANCHORS; ++k) {
            const uint wanted = k < DAY06_ANCHORS ? params.anchor[k] : params.target;

            if (id == wanted) {
                result->part2.anchorLight[k] = light;
                atomic_fetch_add_explicit(&foundCount, 1u, memory_order_relaxed);
            }
        }

        uint fromFirst = 0;
        bool balanced = false;

        if (useLocal) {
            const uint base = light * DAY06_CORNERS;

            fromFirst = atomic_load_explicit(&localDist[base], memory_order_relaxed);
            atomic_store_explicit(&distance[light], fromFirst, memory_order_relaxed);
            balanced = fromFirst != kUnreached;
            for (uint corner = 1; corner < DAY06_CORNERS; ++corner) {
                const uint d = atomic_load_explicit(&localDist[base + corner], memory_order_relaxed);

                atomic_store_explicit(&distance[corner * lights + light], d, memory_order_relaxed);
                balanced = balanced && d == fromFirst;
            }
        } else {
            fromFirst = atomic_load_explicit(&distance[light], memory_order_relaxed);
            balanced = fromFirst != kUnreached;
            for (uint corner = 1; corner < DAY06_CORNERS; ++corner) {
                balanced = balanced &&
                           atomic_load_explicit(&distance[corner * lights + light], memory_order_relaxed) == fromFirst;
            }
        }

        if (balanced) {
            atomic_fetch_add_explicit(&matchCount, 1u, memory_order_relaxed);
            result->part1.middle = id;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        result->part1.matches = atomic_load_explicit(&matchCount, memory_order_relaxed);
        result->part2.found = atomic_load_explicit(&foundCount, memory_order_relaxed);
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
    constexpr uint kUnreached = 0xFFFFFFFFu;
    constexpr uint kTarget = DAY06_ANCHORS;  // `anchorLight` holds the anchors, then the target
    constexpr uint kOrientations = 8;
    const uint lights = params.lights;

    if (i != 0 || result->part1.corners != DAY06_CORNERS) {
        return;
    }

    // 1. The nearest other corner shares an edge with corner 0.
    uint side = kUnreached;
    uint neighborCorner = 1;

    for (uint corner = 1; corner < DAY06_CORNERS; ++corner) {
        const uint wires = distance[result->part1.cornerLight[corner]];

        if (wires < side) {
            side = wires;
            neighborCorner = corner;
        }
    }

    if (side == kUnreached) {
        return;  // disconnected graph: corner 0 cannot reach any other corner
    }

    result->grid.side = side;
    result->grid.neighborCorner = neighborCorner;
    if (result->part2.found != DAY06_ANCHORS + 1) {
        return;  // the CPU rejects it; the grid coordinates above still serve the visualization
    }

    int2 grid[DAY06_ANCHORS + 1];

    for (uint k = 0; k <= kTarget; ++k) {
        const uint light = result->part2.anchorLight[k];
        const uint rawFirst = distance[light];
        const uint rawNeighbor = distance[neighborCorner * lights + light];

        if (rawFirst == kUnreached || rawNeighbor == kUnreached) {
            return;  // disconnected anchor or target
        }

        const int fromFirst = int(rawFirst);
        const int fromNeighbor = int(rawNeighbor);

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
        result->grid.orientation = orientation;
        result->grid.spacing = spacing;
        result->grid.offsetX = offset.x;
        result->grid.offsetY = offset.y;
    }

    result->part2.x = placed.x;
    result->part2.y = placed.y;
    result->part2.fits = fits;
    result->part2.disagree = disagree ? 1u : 0u;
}
