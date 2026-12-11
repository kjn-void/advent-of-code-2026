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
///   offsets   [buffer(0)]  CSR row starts, `params.lightCount + 1` of them (`Day06.init`).
///   neighbors [buffer(1)]  CSR neighbors: light `v` is wired to `neighbors[offsets[v]..<offsets[v + 1]]`.
///   ids       [buffer(2)]  Each light's ID from the manual, by dense index.
///   distance  [buffer(3)]  Scratch, `DAY06_CORNERS` rows of `params.lightCount`: wires from each corner.
///   result    [buffer(4)]  Zeroed `Day06Result`.
///   params    [buffer(5)]  `Day06Params { lightCount }`.
///
/// GPU computation (exactly one threadgroup; barriers separate the stages and rounds):
///   1. Every distance starts unreached; each light with two wires is a corner and claims a row.
///   2. Round r: every light r wires from any corner marks its unreached neighbors r + 1. Grids
///      up to `kMaxLocalLights` run the entire flood in threadgroup memory, then copy out once.
///   3. Light (row, col) of an n x n grid is row + col, row + (n-1-col), ... wires from the corners;
///      only the middle light has all four equal. The same pass notes where part 2's anchor and
///      target lights are.
///
/// Output -> Final answer (`Day06.part1`): `result.middle`, with `middleCount` and `cornerCount` for the
///   CPU to reject input that is not a square grid. Part 2 -> `day06_orient` (`distance`,
///   `cornerLight`, `anchorLight`).
namespace {

constant constexpr uint kUnreached = 0xFFFFFFFFu;
constant constexpr uint kCornerWires = 2;

void initDistances(threadgroup atomic_uint* localDistance, device atomic_uint* distance, uint lights, bool useLocal,
                   uint tid, uint threads) {
    const uint total = DAY06_CORNERS * lights;

    if (useLocal) {
        for (uint i = tid; i < total; i += threads) {
            atomic_store_explicit(&localDistance[i], kUnreached, memory_order_relaxed);
        }
    } else {
        for (uint i = tid; i < total; i += threads) {
            atomic_store_explicit(&distance[i], kUnreached, memory_order_relaxed);
        }
    }
}

void seedCorners(const device uint* offsets, threadgroup atomic_uint* localDistance, device atomic_uint* distance,
                 device Day06Result* result, threadgroup atomic_uint* cornerCount, uint lights, bool useLocal, uint tid,
                 uint threads) {
    for (uint light = tid; light < lights; light += threads) {
        if (offsets[light + 1] - offsets[light] != kCornerWires) {
            continue;
        }

        const uint corner = atomic_fetch_add_explicit(cornerCount, 1u, memory_order_relaxed);

        if (corner < DAY06_CORNERS) {
            if (useLocal) {
                atomic_store_explicit(&localDistance[light * DAY06_CORNERS + corner], 0u, memory_order_relaxed);
            } else {
                atomic_store_explicit(&distance[corner * lights + light], 0u, memory_order_relaxed);
            }

            result->part1.cornerLight[corner] = light;
        }
    }
}

uint activeMaskLocal(threadgroup atomic_uint* localDistance, uint base, uint round) {
    uint mask = 0u;

    for (uint corner = 0; corner < DAY06_CORNERS; ++corner) {
        if (atomic_load_explicit(&localDistance[base + corner], memory_order_relaxed) == round) {
            mask |= 1u << corner;
        }
    }

    return mask;
}

void reachLocalNeighbor(threadgroup atomic_uint* localDistance, uint nextBase, uint activeMask, uint nextRound,
                        threadgroup atomic_uint* grew) {
    for (uint corner = 0; corner < DAY06_CORNERS; ++corner) {
        if ((activeMask & (1u << corner)) == 0u) {
            continue;
        }

        if (atomic_load_explicit(&localDistance[nextBase + corner], memory_order_relaxed) == kUnreached) {
            atomic_store_explicit(&localDistance[nextBase + corner], nextRound, memory_order_relaxed);
            atomic_store_explicit(grew, 1u, memory_order_relaxed);
        }
    }
}

void floodLocal(const device uint* offsets, const device uint* neighbors, threadgroup atomic_uint* localDistance,
                threadgroup atomic_uint* grew, uint lights, uint tid, uint threads) {
    for (uint round = 0;; ++round) {
        for (uint light = tid; light < lights; light += threads) {
            const uint activeMask = activeMaskLocal(localDistance, light * DAY06_CORNERS, round);

            if (activeMask == 0u) {
                continue;
            }

            const uint end = offsets[light + 1];

            for (uint k = offsets[light]; k < end; ++k) {
                reachLocalNeighbor(localDistance, neighbors[k] * DAY06_CORNERS, activeMask, round + 1, grew);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool anyNew = atomic_load_explicit(grew, memory_order_relaxed) != 0;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!anyNew) {
            break;
        }

        if (tid == 0) {
            atomic_store_explicit(grew, 0u, memory_order_relaxed);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

uint activeMaskDevice(device atomic_uint* distance, uint light, uint lights, uint round) {
    uint mask = 0u;

    for (uint corner = 0; corner < DAY06_CORNERS; ++corner) {
        if (atomic_load_explicit(&distance[corner * lights + light], memory_order_relaxed) == round) {
            mask |= 1u << corner;
        }
    }

    return mask;
}

void reachDeviceNeighbor(device atomic_uint* distance, uint nextLight, uint lights, uint activeMask, uint nextRound,
                         threadgroup atomic_uint* grew) {
    for (uint corner = 0; corner < DAY06_CORNERS; ++corner) {
        if ((activeMask & (1u << corner)) == 0u) {
            continue;
        }

        const uint slot = corner * lights + nextLight;

        if (atomic_load_explicit(&distance[slot], memory_order_relaxed) == kUnreached) {
            atomic_store_explicit(&distance[slot], nextRound, memory_order_relaxed);
            atomic_store_explicit(grew, 1u, memory_order_relaxed);
        }
    }
}

void floodDevice(const device uint* offsets, const device uint* neighbors, device atomic_uint* distance,
                 threadgroup atomic_uint* grew, uint lights, uint tid, uint threads) {
    for (uint round = 0;; ++round) {
        for (uint light = tid; light < lights; light += threads) {
            const uint activeMask = activeMaskDevice(distance, light, lights, round);

            if (activeMask == 0u) {
                continue;
            }

            const uint end = offsets[light + 1];

            for (uint k = offsets[light]; k < end; ++k) {
                reachDeviceNeighbor(distance, neighbors[k], lights, activeMask, round + 1, grew);
            }
        }

        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        const bool anyNew = atomic_load_explicit(grew, memory_order_relaxed) != 0;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!anyNew) {
            break;
        }

        if (tid == 0) {
            atomic_store_explicit(grew, 0u, memory_order_relaxed);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

void recordAnchorMatches(uint light, uint id, constant Day06Params& params, device Day06Result* result,
                         threadgroup atomic_uint* foundCount) {
    for (uint k = 0; k <= DAY06_ANCHORS; ++k) {
        const uint wanted = k < DAY06_ANCHORS ? params.anchor[k] : params.target;

        if (id == wanted) {
            result->part2.anchorLight[k] = light;
            atomic_fetch_add_explicit(foundCount, 1u, memory_order_relaxed);
        }
    }
}

bool copyOutAndCheckMiddle(uint light, uint lights, bool useLocal, threadgroup atomic_uint* localDistance,
                           device atomic_uint* distance) {
    if (useLocal) {
        const uint base = light * DAY06_CORNERS;
        const uint fromFirst = atomic_load_explicit(&localDistance[base], memory_order_relaxed);

        atomic_store_explicit(&distance[light], fromFirst, memory_order_relaxed);
        bool equidistant = fromFirst != kUnreached;

        for (uint corner = 1; corner < DAY06_CORNERS; ++corner) {
            const uint d = atomic_load_explicit(&localDistance[base + corner], memory_order_relaxed);

            atomic_store_explicit(&distance[corner * lights + light], d, memory_order_relaxed);
            equidistant = equidistant && d == fromFirst;
        }

        return equidistant;
    }

    const uint fromFirst = atomic_load_explicit(&distance[light], memory_order_relaxed);
    bool equidistant = fromFirst != kUnreached;

    for (uint corner = 1; corner < DAY06_CORNERS; ++corner) {
        equidistant =
            equidistant && atomic_load_explicit(&distance[corner * lights + light], memory_order_relaxed) == fromFirst;
    }

    return equidistant;
}

}  // namespace

[[kernel]] void day06_flood(const device uint* offsets [[buffer(0)]], const device uint* neighbors [[buffer(1)]],
                            const device uint* ids [[buffer(2)]], device atomic_uint* distance [[buffer(3)]],
                            device Day06Result* result [[buffer(4)]], constant Day06Params& params [[buffer(5)]],
                            uint tid [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    // 2040 * 4 * 4 = 32,640 bytes, leaving headroom inside Metal's 32 KB threadgroup memory limit.
    constexpr uint kMaxLocalLights = 2040;
    const uint lights = params.lightCount;
    const bool useLocal = lights <= kMaxLocalLights;

    threadgroup atomic_uint localDistance[kMaxLocalLights * DAY06_CORNERS];
    threadgroup atomic_uint cornerCount;
    threadgroup atomic_uint middleCount;
    threadgroup atomic_uint foundCount;
    threadgroup atomic_uint grew;

    if (tid == 0) {
        atomic_store_explicit(&cornerCount, 0u, memory_order_relaxed);
        atomic_store_explicit(&middleCount, 0u, memory_order_relaxed);
        atomic_store_explicit(&foundCount, 0u, memory_order_relaxed);
        atomic_store_explicit(&grew, 0u, memory_order_relaxed);
    }

    initDistances(localDistance, distance, lights, useLocal, tid, threads);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    seedCorners(offsets, localDistance, distance, result, &cornerCount, lights, useLocal, tid, threads);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint cornersFound = atomic_load_explicit(&cornerCount, memory_order_relaxed);

    if (tid == 0) {
        result->part1.cornerCount = cornersFound;
    }

    if (cornersFound != DAY06_CORNERS) {
        return;
    }

    if (useLocal) {
        floodLocal(offsets, neighbors, localDistance, &grew, lights, tid, threads);
    } else {
        floodDevice(offsets, neighbors, distance, &grew, lights, tid, threads);
    }

    for (uint light = tid; light < lights; light += threads) {
        const uint id = ids[light];

        recordAnchorMatches(light, id, params, result, &foundCount);

        if (copyOutAndCheckMiddle(light, lights, useLocal, localDistance, distance)) {
            atomic_fetch_add_explicit(&middleCount, 1u, memory_order_relaxed);
            result->part1.middle = id;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        result->part1.middleCount = atomic_load_explicit(&middleCount, memory_order_relaxed);
        result->part2.foundCount = atomic_load_explicit(&foundCount, memory_order_relaxed);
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

bool findNeighborCorner(const device uint* distance, device Day06Result* result, thread uint& side,
                        thread uint& neighborCorner) {
    side = kUnreached;
    neighborCorner = 1;

    for (uint corner = 1; corner < DAY06_CORNERS; ++corner) {
        const uint wires = distance[result->part1.cornerLight[corner]];

        if (wires < side) {
            side = wires;
            neighborCorner = corner;
        }
    }

    return side != kUnreached;
}

bool computeAnchorGrid(const device uint* distance, device Day06Result* result, uint lights, uint side,
                       uint neighborCorner, thread int2* grid) {
    for (uint k = 0; k <= DAY06_ANCHORS; ++k) {
        const uint light = result->part2.anchorLight[k];
        const uint rawFirst = distance[light];
        const uint rawNeighbor = distance[neighborCorner * lights + light];

        if (rawFirst == kUnreached || rawNeighbor == kUnreached) {
            return false;
        }

        const int fromFirst = int(rawFirst);
        const int fromNeighbor = int(rawNeighbor);

        grid[k] = int2(fromFirst + fromNeighbor - int(side), fromFirst - fromNeighbor + int(side)) / 2;
    }

    return true;
}

bool tryOrientation(uint orientation, const thread int2* grid, constant Day06Params& params, thread int& spacingOut,
                    thread int2& offsetOut, thread int2& targetOut) {
    const int2 firstAt = int2(params.anchorX[0], params.anchorY[0]);
    const int2 secondAt = int2(params.anchorX[1], params.anchorY[1]);
    const int2 thirdAt = int2(params.anchorX[2], params.anchorY[2]);
    const int2 first = orient(grid[0], orientation);
    const int2 step = orient(grid[1], orientation) - first;
    const int2 span = secondAt - firstAt;
    const int stepLength = step.x * step.x + step.y * step.y;

    if (stepLength == 0) {
        return false;
    }

    const int spacing = (span.x * step.x + span.y * step.y) / stepLength;
    const int2 offset = firstAt - spacing * first;

    if (spacing <= 0 || !all(spacing * step == span) ||
        !all(spacing * orient(grid[2], orientation) + offset == thirdAt)) {
        return false;
    }

    spacingOut = spacing;
    offsetOut = offset;
    targetOut = spacing * orient(grid[DAY06_ANCHORS], orientation) + offset;
    return true;
}

void searchOrientations(const thread int2* grid, constant Day06Params& params, device Day06Result* result) {
    constexpr uint kOrientations = 8;
    uint fits = 0;
    int2 placed = int2(0);
    bool ambiguous = false;

    for (uint orientation = 0; orientation < kOrientations; ++orientation) {
        int spacing = 0;
        int2 offset = int2(0);
        int2 target = int2(0);

        if (!tryOrientation(orientation, grid, params, spacing, offset, target)) {
            continue;
        }

        ambiguous = ambiguous || (fits > 0 && any(target != placed));
        placed = target;
        ++fits;
        result->grid.orientation = orientation;
        result->grid.spacing = spacing;
        result->grid.offsetX = offset.x;
        result->grid.offsetY = offset.y;
    }

    result->part2.x = placed.x;
    result->part2.y = placed.y;
    result->part2.fitCount = fits;
    result->part2.ambiguous = ambiguous ? 1u : 0u;
}

}  // namespace

[[kernel]] void day06_orient(const device uint* distance [[buffer(0)]], device Day06Result* result [[buffer(1)]],
                             constant Day06Params& params [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i != 0 || result->part1.cornerCount != DAY06_CORNERS) {
        return;
    }

    uint side = kUnreached;
    uint neighborCorner = 1;

    if (!findNeighborCorner(distance, result, side, neighborCorner)) {
        return;
    }

    result->grid.side = side;
    result->grid.neighborCorner = neighborCorner;

    if (result->part2.foundCount != DAY06_ANCHORS + 1) {
        return;
    }

    int2 grid[DAY06_ANCHORS + 1];

    if (!computeAnchorGrid(distance, result, params.lightCount, side, neighborCorner, grid)) {
        return;
    }

    searchOrientations(grid, params, result);
}
