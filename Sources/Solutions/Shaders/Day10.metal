// Day 10 — Icy Expanse (compute kernels)
//
// Robots are interchangeable, so the fewest instructions for a region is the cheapest way to give
// every robot its own shelter, each walking its shortest path: when one robot would block another,
// they swap jobs and the total stays the same.
//   * `day10_distances`  one thread per robot: BFS over its region, also numbering its compartment
//   * `day10_assign`     one threadgroup per region: DP over subsets of shelters in threadgroup SRAM
//   * `day10_product`    one thread multiplies the regions' minimums
//
// Part 2 broadcasts every instruction to all robots of a region, so the state is where every robot
// is at once. Each robot is walled into its own compartment, so the robots never meet:
//   * `day10_distances`    BFS + compact per-robot compartment indices (`compIndex`, `compSize`)
//   * `day10_pairs_small`  one threadgroup per pair (compA * compB <= 2048), backward BFS in SRAM
//   * `day10_pairs_large`  backward BFS for larger pairs, stopping early on 2-robot regions
//   * `day10_broadcast`    O(1) for <= 2 robots; IDA*-pruned layer BFS for >= 3 robots
#include "AoCKernels.h"
#include "Day10Types.h"

using namespace metal;

namespace {

constant constexpr uint kSmallPairLimit = 2048u;
constant constexpr uint kLocalSubsets = 4096u;  // 2^12 subsets in 16 KB threadgroup SRAM

/// Precomputed 4-way move destination for `cell` in `region`.
inline uint stepFrom(const device ushort* stepTo, Day10Region region, uint cell, uint move) {
    return uint(stepTo[(region.cellOffset + cell) * 4u + move]);
}

/// Cells from which `move` lands a robot on `cell`: the opposite neighbour (if open), and `cell`
/// itself if `move` is blocked there. Returns 0...2.
inline uint stepsInto(const device ushort* stepTo, Day10Region region, uint cell, uint move, thread uint* from) {
    const uint base = (region.cellOffset + cell) * 4u;
    const uint behind = uint(stepTo[base + (move ^ 2u)]);
    uint count = 0;

    if (behind != cell) {
        from[count++] = behind;
    }
    if (uint(stepTo[base + move]) == cell) {
        from[count++] = cell;
    }
    return count;
}

/// A region's worst pair: no broadcast sequence shorter than this gets every robot home.
uint worstPair(thread const ushort* cells, Day10Region region, const device Day10Robot* robots,
               const device uint* compIndex, const device uint* compSize, const device uint* pairTable) {
    const uint pairStride = region.openCount * region.openCount;
    uint worst = 0;
    uint pairIndex = 0;

    for (uint a = 0; a < region.robotCount; ++a) {
        const uint robotA = region.robotOffset + a;
        const uint idxA = compIndex[robots[robotA].distanceOffset + cells[a]];

        for (uint b = a + 1; b < region.robotCount; ++b) {
            const uint robotB = region.robotOffset + b;
            const uint idxB = compIndex[robots[robotB].distanceOffset + cells[b]];
            const uint sizeB = compSize[robotB];
            const uint pairDistance = pairTable[region.pairOffset + pairIndex * pairStride + idxA * sizeB + idxB];

            worst = max(worst, pairDistance);
            pairIndex += 1;
        }
    }
    return worst;
}

uint hashState(const device ushort* cells, uint count) {
    constexpr uint kFnvOffset = 2166136261u;
    constexpr uint kFnvPrime = 16777619u;
    uint hash = kFnvOffset;

    for (uint k = 0; k < count; ++k) {
        hash = (hash ^ cells[k]) * kFnvPrime;
    }
    return aoc::hash(hash);
}

bool sameState(const device ushort* first, const device ushort* second, uint count) {
    for (uint k = 0; k < count; ++k) {
        if (first[k] != second[k]) {
            return false;
        }
    }
    return true;
}

}  // namespace

/// Shortest walking distance from each robot to every cell of its region, plus compact per-robot
/// compartment indexing (`compIndex`, `compSize`, and `queue` as the compartment cell list).
///
/// Inputs (from `Day10.part1` and `Day10.part2`):
///   map            [buffer(0)]  `DAY10_WALL`, `DAY10_PATH` or `DAY10_SHELTER` per cell.
///   stepTo         [buffer(1)]  4-way movement lookup table per cell.
///   regions        [buffer(2)]  `Day10Region` per region.
///   robots         [buffer(3)]  `Day10Robot` per robot.
///   distance       [buffer(4)]  Scratch: shortest distance per cell of each robot's region.
///   queue          [buffer(5)]  Scratch: BFS queue; holds the robot's reachable cells on exit.
///   compIndex      [buffer(6)]  Scratch: dense 0..<compSize index for each reachable cell.
///   compSize       [buffer(7)]  Output: reachable cells per robot.
///   minShelterDist [buffer(8)]  Output: shortest distance to any shelter per robot.
///   params         [buffer(9)]  `Day10Params { robotCount }`.
///
/// GPU computation (one thread per robot):
///   Marks every cell unreached, then runs a plain BFS from the robot's starting cell.
///
/// Output -> `day10_assign` (part 1), `day10_pairs_*` and `day10_broadcast` (part 2).
[[kernel]] void day10_distances(const device uchar* map [[buffer(0)]], const device ushort* stepTo [[buffer(1)]],
                                const device Day10Region* regions [[buffer(2)]],
                                const device Day10Robot* robots [[buffer(3)]], device uint* distance [[buffer(4)]],
                                device uint* queue [[buffer(5)]], device uint* compIndex [[buffer(6)]],
                                device uint* compSize [[buffer(7)]], device uint* minShelterDist [[buffer(8)]],
                                constant Day10Params& params [[buffer(9)]], uint i [[thread_position_in_grid]]) {
    if (i >= params.robotCount) {
        return;
    }

    const Day10Robot robot = robots[i];
    const Day10Region region = regions[robot.region];
    const uint cellCount = region.width * region.height;
    const device uchar* cells = map + region.cellOffset;
    device uint* distances = distance + robot.distanceOffset;
    device uint* pending = queue + robot.distanceOffset;
    device uint* compact = compIndex + robot.distanceOffset;

    for (uint cell = 0; cell < cellCount; ++cell) {
        distances[cell] = DAY10_UNREACHED;
        compact[cell] = DAY10_UNREACHED;
    }

    distances[robot.cell] = 0;
    compact[robot.cell] = 0;
    pending[0] = robot.cell;
    uint head = 0;
    uint tail = 1;
    uint bestShelter = cells[robot.cell] == DAY10_SHELTER ? 0u : DAY10_UNREACHED;

    while (head < tail) {
        const uint cell = pending[head++];
        const uint nextDistance = distances[cell] + 1;

        for (uint move = 0; move < 4; ++move) {
            const uint next = stepFrom(stepTo, region, cell, move);

            if (distances[next] == DAY10_UNREACHED) {
                distances[next] = nextDistance;
                compact[next] = tail;
                pending[tail++] = next;
                if (cells[next] == DAY10_SHELTER && nextDistance < bestShelter) {
                    bestShelter = nextDistance;
                }
            }
        }
    }

    compSize[i] = tail;
    minShelterDist[i] = bestShelter;
}

/// Assignment DP for every region in one dispatch: cheapest way to assign all robots of a region
/// to distinct shelters.
///
/// Inputs (from `Day10.part1`):
///   regions    [buffer(0)]  `Day10Region` per region.
///   robots     [buffer(1)]  `Day10Robot` per robot.
///   shelters   [buffer(2)]  Each region's shelter cells.
///   distance   [buffer(3)]  From `day10_distances`.
///   table      [buffer(4)]  Device-memory DP fallback for regions with > 13 shelters.
///   regionBest [buffer(5)]  Output: fewest instructions per region.
///   params     [buffer(6)]  `Day10Params { regionCount }`.
///
/// GPU computation (one threadgroup per region):
///   Runs all layers `assigned = 1...robotCount` inside threadgroup SRAM (or device `table` when
///   `shelterCount > 13`), then reduces the final layer to `regionBest[regionIndex]`.
///
/// Output -> `day10_product` multiplies `regionBest`.
[[kernel]] void day10_assign(const device Day10Region* regions [[buffer(0)]],
                             const device Day10Robot* robots [[buffer(1)]], const device uint* shelters [[buffer(2)]],
                             const device uint* distance [[buffer(3)]], device uint* table [[buffer(4)]],
                             device uint* regionBest [[buffer(5)]], constant Day10Params& params [[buffer(6)]],
                             uint regionIndex [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    if (regionIndex >= params.regionCount) {
        return;
    }

    const Day10Region region = regions[regionIndex];

    if (region.robotCount == 0) {
        if (lane == 0) {
            regionBest[regionIndex] = 0;
        }
        return;
    }

    threadgroup uint localCosts[kLocalSubsets];
    threadgroup atomic_uint groupBest;

    const bool useLocal = region.shelterCount <= 12u;
    const uint subsetCount = 1u << region.shelterCount;
    device uint* devCosts = table + region.subsetOffset;

    if (lane == 0) {
        atomic_store_explicit(&groupBest, DAY10_UNREACHED, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint assigned = 1; assigned <= region.robotCount; ++assigned) {
        const Day10Robot robot = robots[region.robotOffset + assigned - 1];
        const device uint* distances = distance + robot.distanceOffset;
        uint laneBest = DAY10_UNREACHED;

        for (uint subset = lane; subset < subsetCount; subset += threads) {
            if (popcount(subset) != assigned) {
                continue;
            }

            uint best = DAY10_UNREACHED;

            for (uint remaining = subset; remaining != 0; remaining &= remaining - 1) {
                const uint shelter = ctz(remaining);
                const uint others = subset & ~(1u << shelter);
                const uint othersCost = others == 0 ? 0u : (useLocal ? localCosts[others] : devCosts[others]);
                const uint walk = distances[shelters[region.shelterOffset + shelter]];

                if (othersCost != DAY10_UNREACHED && walk != DAY10_UNREACHED) {
                    best = min(best, othersCost + walk);
                }
            }

            if (useLocal) {
                localCosts[subset] = best;
            } else {
                devCosts[subset] = best;
            }

            if (assigned == region.robotCount) {
                laneBest = min(laneBest, best);
            }
        }

        if (assigned == region.robotCount) {
            const uint simdBest = simd_min(laneBest);

            if (simd_is_first() && simdBest != DAY10_UNREACHED) {
                atomic_fetch_min_explicit(&groupBest, simdBest, memory_order_relaxed);
            }
        }

        if (useLocal) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
    }

    if (lane == 0) {
        regionBest[regionIndex] = atomic_load_explicit(&groupBest, memory_order_relaxed);
    }
}

/// Multiplies the fewest instructions of every region.
///
/// Inputs (from `Day10.part1` and `Day10.part2`):
///   regions    [buffer(0)]  `Day10Region` per region.
///   regionBest [buffer(1)]  From `day10_assign` (part 1) or `day10_broadcast` (part 2).
///   failure    [buffer(2)]  A `DAY10_*` status an earlier kernel gave up with, or 0.
///   result     [buffer(3)]  `Day10Result` to fill.
///   params     [buffer(4)]  `Day10Params { regionCount }`.
///
/// GPU computation (one thread):
///   A region without robots needs no instructions. The product is checked for 64-bit overflow.
///
/// Output -> Final answer (both parts): `result.product`, unless `result.status` says otherwise.
[[kernel]] void day10_product(const device Day10Region* regions [[buffer(0)]],
                              const device uint* regionBest [[buffer(1)]], const device uint* failure [[buffer(2)]],
                              device Day10Result* result [[buffer(3)]], constant Day10Params& params [[buffer(4)]],
                              uint i [[thread_position_in_grid]]) {
    if (i != 0) {
        return;
    }

    ulong product = 1;
    uint status = failure[0];

    if (status != DAY10_SOLVED) {
        result->product = 0;
        result->status = status;
        return;
    }

    for (uint regionIndex = 0; regionIndex < params.regionCount; ++regionIndex) {
        const uint fewest = regions[regionIndex].robotCount == 0 ? 0 : regionBest[regionIndex];

        if (fewest == DAY10_UNREACHED) {
            status = DAY10_UNREACHABLE;
            break;
        }

        if (mulhi(product, ulong(fewest)) != 0) {
            status = DAY10_OVERFLOW;
            break;
        }

        product *= fewest;
    }

    result->product = product;
    result->status = status;
}

// MARK: - Part 2

/// Exact backward pair BFS in threadgroup SRAM for every pair whose compartment product fits in
/// `kSmallPairLimit` (all pairs of Regions 1–3 on real input), one threadgroup per pair in parallel.
///
/// Inputs (from `Day10.part2`):
///   stepTo    [buffer(0)]  4-way movement lookup table per cell.
///   regions   [buffer(1)]  `Day10Region` per region.
///   robots    [buffer(2)]  `Day10Robot` per robot.
///   shelters  [buffer(3)]  Each region's shelter cells.
///   pairs     [buffer(4)]  `Day10Pair` per pair of robots in one region.
///   distance  [buffer(5)]  From `day10_distances`.
///   queue     [buffer(6)]  From `day10_distances`: compartment cell lists per robot.
///   compIndex [buffer(7)]  From `day10_distances`: cell -> compact index within compartment.
///   compSize  [buffer(8)]  From `day10_distances`: compartment size per robot.
///   pairTable [buffer(9)]  Output: compact `compA * compB` distance table at `pair.tableOffset`.
///   failure   [buffer(10)] Set to `DAY10_SHARED` if one robot can reach another.
///   params    [buffer(11)] `Day10Params { pairCount }`.
///
/// GPU computation (one threadgroup per pair):
///   Validates disjoint compartments, seeds reachable shelter pairs, runs backward BFS in SRAM
///   with lock-free `atomic_fetch_min`, and writes the finished table to `pairTable`.
///
/// Output -> `day10_broadcast` bounds whole states by their worst pair.
[[kernel]] void day10_pairs_small(const device ushort* stepTo [[buffer(0)]],
                                  const device Day10Region* regions [[buffer(1)]],
                                  const device Day10Robot* robots [[buffer(2)]],
                                  const device uint* shelters [[buffer(3)]],
                                  const device Day10Pair* pairs [[buffer(4)]],
                                  const device uint* distance [[buffer(5)]], const device uint* queue [[buffer(6)]],
                                  const device uint* compIndex [[buffer(7)]], const device uint* compSize [[buffer(8)]],
                                  device uint* pairTable [[buffer(9)]], device atomic_uint* failure [[buffer(10)]],
                                  constant Day10Params& params [[buffer(11)]],
                                  uint pairIndex [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    if (pairIndex >= params.pairCount) {
        return;
    }

    const Day10Pair pair = pairs[pairIndex];
    const Day10Region region = regions[pair.region];
    const Day10Robot first = robots[pair.first];
    const Day10Robot second = robots[pair.second];
    const device uint* firstReach = distance + first.distanceOffset;
    const device uint* secondReach = distance + second.distanceOffset;

    if (firstReach[second.cell] != DAY10_UNREACHED) {
        if (lane == 0) {
            atomic_store_explicit(failure, DAY10_SHARED, memory_order_relaxed);
        }
        return;
    }

    const uint sizeA = compSize[pair.first];
    const uint sizeB = compSize[pair.second];
    const uint pairStates = sizeA * sizeB;

    if (pairStates > kSmallPairLimit) {
        return;
    }

    threadgroup atomic_uint tgTable[kSmallPairLimit];
    threadgroup ushort tgFrontierA[kSmallPairLimit];
    threadgroup ushort tgFrontierB[kSmallPairLimit];
    threadgroup atomic_uint queued;

    for (uint s = lane; s < pairStates; s += threads) {
        atomic_store_explicit(&tgTable[s], DAY10_UNREACHED, memory_order_relaxed);
    }
    if (lane == 0) {
        atomic_store_explicit(&queued, 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uint* firstCells = queue + first.distanceOffset;
    const device uint* secondCells = queue + second.distanceOffset;
    const device uint* firstIdx = compIndex + first.distanceOffset;
    const device uint* secondIdx = compIndex + second.distanceOffset;
    const uint shelterCount = region.shelterCount;
    const device uint* regionShelters = shelters + region.shelterOffset;

    for (uint seed = lane; seed < shelterCount * shelterCount; seed += threads) {
        const uint firstCell = regionShelters[seed / shelterCount];
        const uint secondCell = regionShelters[seed % shelterCount];

        if (firstReach[firstCell] == DAY10_UNREACHED || secondReach[secondCell] == DAY10_UNREACHED) {
            continue;
        }

        const uint state = firstIdx[firstCell] * sizeB + secondIdx[secondCell];

        atomic_store_explicit(&tgTable[state], 0, memory_order_relaxed);
        tgFrontierA[atomic_fetch_add_explicit(&queued, 1, memory_order_relaxed)] = ushort(state);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup ushort* current = tgFrontierA;
    threadgroup ushort* next = tgFrontierB;
    uint level = 0;
    uint levelCount = atomic_load_explicit(&queued, memory_order_relaxed);

    while (levelCount != 0) {
        if (region.robotCount == 2 && atomic_load_explicit(&tgTable[0], memory_order_relaxed) != DAY10_UNREACHED) {
            break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lane == 0) {
            atomic_store_explicit(&queued, 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint work = lane; work < levelCount * 4; work += threads) {
            const uint state = uint(current[work / 4]);
            const uint move = work % 4;
            const uint firstCell = firstCells[state / sizeB];
            const uint secondCell = secondCells[state % sizeB];
            uint firstFrom[2];
            uint secondFrom[2];
            const uint firstCount = stepsInto(stepTo, region, firstCell, move, firstFrom);
            const uint secondCount = stepsInto(stepTo, region, secondCell, move, secondFrom);

            for (uint a = 0; a < firstCount; ++a) {
                const uint idxA = firstIdx[firstFrom[a]] * sizeB;

                for (uint b = 0; b < secondCount; ++b) {
                    const uint previous = idxA + secondIdx[secondFrom[b]];

                    if (atomic_fetch_min_explicit(&tgTable[previous], level + 1, memory_order_relaxed) ==
                        DAY10_UNREACHED) {
                        next[atomic_fetch_add_explicit(&queued, 1, memory_order_relaxed)] = ushort(previous);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        levelCount = atomic_load_explicit(&queued, memory_order_relaxed);
        level += 1;

        threadgroup ushort* swap = current;
        current = next;
        next = swap;
    }

    device uint* outTable = pairTable + pair.tableOffset;

    for (uint s = lane; s < pairStates; s += threads) {
        outTable[s] = atomic_load_explicit(&tgTable[s], memory_order_relaxed);
    }
}

/// Backward pair BFS in device memory for large pairs (`compA * compB > kSmallPairLimit`).
///
/// Inputs (from `Day10.part2`, after `day10_pairs_small`):
///   stepTo    [buffer(0)]  4-way movement lookup table per cell.
///   regions   [buffer(1)]  `Day10Region` per region.
///   robots    [buffer(2)]  `Day10Robot` per robot.
///   shelters  [buffer(3)]  Each region's shelter cells.
///   pairs     [buffer(4)]  `Day10Pair` per pair of robots in one region.
///   distance  [buffer(5)]  From `day10_distances`.
///   queue     [buffer(6)]  From `day10_distances`: compartment cell lists per robot.
///   compIndex [buffer(7)]  From `day10_distances`: cell -> compact index within compartment.
///   compSize  [buffer(8)]  From `day10_distances`: compartment size per robot.
///   pairTable [buffer(9)]  Output: compact `compA * compB` distance table at `pair.tableOffset`.
///   frontier  [buffer(10)] Scratch: two levels of up to `largestPairStates` states.
///   failure   [buffer(11)] Set to `DAY10_SHARED` if one robot can reach another.
///   params    [buffer(12)] `Day10Params { pairCount }`.
///
/// GPU computation (one threadgroup, large pairs only):
///   Clears only `compA * compB` entries, seeds reachable shelter pairs, and runs backward BFS
///   with lock-free `atomic_fetch_min`. On 2-robot regions, stops as soon as start state `0` is
///   reached.
///
/// Output -> `day10_broadcast` reads the finished pair tables.
[[kernel]] void day10_pairs_large(const device ushort* stepTo [[buffer(0)]],
                                  const device Day10Region* regions [[buffer(1)]],
                                  const device Day10Robot* robots [[buffer(2)]],
                                  const device uint* shelters [[buffer(3)]],
                                  const device Day10Pair* pairs [[buffer(4)]],
                                  const device uint* distance [[buffer(5)]], const device uint* queue [[buffer(6)]],
                                  const device uint* compIndex [[buffer(7)]], const device uint* compSize [[buffer(8)]],
                                  device atomic_uint* pairTable [[buffer(9)]], device uint* frontier [[buffer(10)]],
                                  device atomic_uint* failure [[buffer(11)]],
                                  constant Day10Params& params [[buffer(12)]],
                                  uint lane [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    threadgroup atomic_uint queued;

    for (uint pairIndex = 0; pairIndex < params.pairCount; ++pairIndex) {
        if (atomic_load_explicit(failure, memory_order_relaxed) != DAY10_SOLVED) {
            return;
        }

        const Day10Pair pair = pairs[pairIndex];
        const Day10Region region = regions[pair.region];
        const Day10Robot first = robots[pair.first];
        const Day10Robot second = robots[pair.second];
        const device uint* firstReach = distance + first.distanceOffset;
        const device uint* secondReach = distance + second.distanceOffset;

        if (firstReach[second.cell] != DAY10_UNREACHED) {
            if (lane == 0) {
                atomic_store_explicit(failure, DAY10_SHARED, memory_order_relaxed);
            }
            return;
        }

        const uint sizeA = compSize[pair.first];
        const uint sizeB = compSize[pair.second];
        const uint pairStates = sizeA * sizeB;

        if (pairStates <= kSmallPairLimit) {
            continue;
        }

        device atomic_uint* table = pairTable + pair.tableOffset;
        device uint* current = frontier;
        device uint* next = frontier + pairStates;

        for (uint s = lane; s < pairStates; s += threads) {
            atomic_store_explicit(&table[s], DAY10_UNREACHED, memory_order_relaxed);
        }
        if (lane == 0) {
            atomic_store_explicit(&queued, 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        const device uint* firstCells = queue + first.distanceOffset;
        const device uint* secondCells = queue + second.distanceOffset;
        const device uint* firstIdx = compIndex + first.distanceOffset;
        const device uint* secondIdx = compIndex + second.distanceOffset;
        const uint shelterCount = region.shelterCount;
        const device uint* regionShelters = shelters + region.shelterOffset;

        for (uint seed = lane; seed < shelterCount * shelterCount; seed += threads) {
            const uint firstCell = regionShelters[seed / shelterCount];
            const uint secondCell = regionShelters[seed % shelterCount];

            if (firstReach[firstCell] == DAY10_UNREACHED || secondReach[secondCell] == DAY10_UNREACHED) {
                continue;
            }

            const uint state = firstIdx[firstCell] * sizeB + secondIdx[secondCell];

            atomic_store_explicit(&table[state], 0, memory_order_relaxed);
            current[atomic_fetch_add_explicit(&queued, 1, memory_order_relaxed)] = state;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        uint level = 0;
        uint levelCount = atomic_load_explicit(&queued, memory_order_relaxed);

        while (levelCount != 0) {
            if (region.robotCount == 2 && atomic_load_explicit(&table[0], memory_order_relaxed) != DAY10_UNREACHED) {
                break;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (lane == 0) {
                atomic_store_explicit(&queued, 0, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint work = lane; work < levelCount * 4; work += threads) {
                const uint state = current[work / 4];
                const uint move = work % 4;
                const uint firstCell = firstCells[state / sizeB];
                const uint secondCell = secondCells[state % sizeB];
                uint firstFrom[2];
                uint secondFrom[2];
                const uint firstCount = stepsInto(stepTo, region, firstCell, move, firstFrom);
                const uint secondCount = stepsInto(stepTo, region, secondCell, move, secondFrom);

                for (uint a = 0; a < firstCount; ++a) {
                    const uint idxA = firstIdx[firstFrom[a]] * sizeB;

                    for (uint b = 0; b < secondCount; ++b) {
                        const uint previous = idxA + secondIdx[secondFrom[b]];

                        if (atomic_fetch_min_explicit(&table[previous], level + 1, memory_order_relaxed) ==
                            DAY10_UNREACHED) {
                            next[atomic_fetch_add_explicit(&queued, 1, memory_order_relaxed)] = previous;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

            levelCount = atomic_load_explicit(&queued, memory_order_relaxed);
            level += 1;

            device uint* swap = current;
            current = next;
            next = swap;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/// The fewest broadcast instructions that put every robot of each region in a shelter at once.
///
/// Inputs (from `Day10.part2`):
///   map            [buffer(0)]  `DAY10_WALL`, `DAY10_PATH` or `DAY10_SHELTER` per cell.
///   stepTo         [buffer(1)]  4-way movement lookup table per cell.
///   regions        [buffer(2)]  `Day10Region` per region.
///   robots         [buffer(3)]  `Day10Robot` per robot.
///   compIndex      [buffer(4)]  From `day10_distances`: cell -> compact index within compartment.
///   compSize       [buffer(5)]  From `day10_distances`: compartment size per robot.
///   minShelterDist [buffer(6)]  From `day10_distances`: shortest single-robot distance to shelter.
///   pairTable      [buffer(7)]  From `day10_pairs_*`.
///   layers         [buffer(8)]  Scratch: two layers of `stateCapacity` states + children buffer.
///   owner          [buffer(9)]  Scratch hash table, 2 * `stateCapacity` slots.
///   regionBest     [buffer(10)] Output: the fewest instructions per region.
///   failure        [buffer(11)] Set to `DAY10_CAPACITY` if a layer does not fit.
///   params         [buffer(12)] `Day10Params { regionCount, stateStride, stateCapacity }`.
///
/// GPU computation (one threadgroup, region after region):
///   Regions with 0, 1, or 2 robots finish in O(1) directly from `minShelterDist` / `pairTable`.
///   Regions with >= 3 robots run IDA*-bounded layer BFS pruned by `worstPair`, deduplicating each
///   layer through a hash table.
///
/// Output -> `day10_product` multiplies `regionBest`.
[[kernel]] void day10_broadcast(const device uchar* map [[buffer(0)]], const device ushort* stepTo [[buffer(1)]],
                                const device Day10Region* regions [[buffer(2)]],
                                const device Day10Robot* robots [[buffer(3)]],
                                const device uint* compIndex [[buffer(4)]], const device uint* compSize [[buffer(5)]],
                                const device uint* minShelterDist [[buffer(6)]],
                                const device uint* pairTable [[buffer(7)]], device ushort* layers [[buffer(8)]],
                                device atomic_uint* owner [[buffer(9)]], device uint* regionBest [[buffer(10)]],
                                device atomic_uint* failure [[buffer(11)]], constant Day10Params& params [[buffer(12)]],
                                uint lane [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    constexpr uint kMoves = 4;
    constexpr uint kEmpty = DAY10_UNREACHED;

    if (atomic_load_explicit(failure, memory_order_relaxed) != DAY10_SOLVED) {
        return;
    }

    threadgroup atomic_uint childCount;
    threadgroup atomic_uint keptCount;
    threadgroup atomic_uint nextBound;
    threadgroup atomic_uint goalReached;

    const uint stride = params.stateStride;
    const uint capacity = params.stateCapacity;
    device ushort* children = layers + 2 * capacity * stride;

    for (uint regionIndex = 0; regionIndex < params.regionCount; ++regionIndex) {
        const Day10Region region = regions[regionIndex];
        const uint robotCount = region.robotCount;

        if (robotCount == 0) {
            if (lane == 0) {
                regionBest[regionIndex] = 0;
            }
            continue;
        }
        if (robotCount == 1) {
            if (lane == 0) {
                regionBest[regionIndex] = minShelterDist[region.robotOffset];
            }
            continue;
        }
        if (robotCount == 2) {
            if (lane == 0) {
                regionBest[regionIndex] = pairTable[region.pairOffset];
            }
            continue;
        }

        const device uchar* cells = map + region.cellOffset;
        ushort start[DAY10_MAX_ROBOTS];
        bool startHome = true;

        for (uint k = 0; k < robotCount; ++k) {
            start[k] = ushort(robots[region.robotOffset + k].cell);
            startHome = startHome && cells[start[k]] == DAY10_SHELTER;
        }

        uint bound = worstPair(start, region, robots, compIndex, compSize, pairTable);
        uint answer = startHome ? 0 : DAY10_UNREACHED;

        while (answer == DAY10_UNREACHED && bound != DAY10_UNREACHED) {
            device ushort* current = layers;
            device ushort* next = layers + capacity * stride;
            uint currentCount = 1;
            uint depth = 0;

            if (lane == 0) {
                for (uint k = 0; k < robotCount; ++k) {
                    current[k] = start[k];
                }
                atomic_store_explicit(&nextBound, DAY10_UNREACHED, memory_order_relaxed);
                atomic_store_explicit(&goalReached, 0, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

            while (currentCount != 0 && depth < bound) {
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (lane == 0) {
                    atomic_store_explicit(&childCount, 0, memory_order_relaxed);
                    atomic_store_explicit(&keptCount, 0, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint work = lane; work < currentCount * kMoves; work += threads) {
                    const device ushort* parent = current + (work / kMoves) * stride;
                    const uint move = work % kMoves;
                    ushort child[DAY10_MAX_ROBOTS];

                    for (uint k = 0; k < robotCount; ++k) {
                        child[k] = ushort(stepFrom(stepTo, region, parent[k], move));
                    }

                    const uint worst = worstPair(child, region, robots, compIndex, compSize, pairTable);

                    if (worst == DAY10_UNREACHED) {
                        continue;
                    }

                    const uint estimate = depth + 1 + worst;

                    if (estimate > bound) {
                        atomic_fetch_min_explicit(&nextBound, estimate, memory_order_relaxed);
                        continue;
                    }

                    const uint slot = atomic_fetch_add_explicit(&childCount, 1, memory_order_relaxed);

                    if (slot >= capacity) {
                        atomic_store_explicit(failure, DAY10_CAPACITY, memory_order_relaxed);
                        continue;
                    }

                    for (uint k = 0; k < robotCount; ++k) {
                        children[slot * stride + k] = child[k];
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

                const uint childTotal = min(atomic_load_explicit(&childCount, memory_order_relaxed), capacity);
                const uint tableSize = max(2u, 1u << (32 - clz(max(2 * childTotal, 1u) - 1)));
                const uint tableMask = tableSize - 1;

                for (uint slot = lane; slot < tableSize; slot += threads) {
                    atomic_store_explicit(&owner[slot], kEmpty, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_device);

                for (uint index = lane; index < childTotal; index += threads) {
                    const device ushort* state = children + index * stride;
                    uint slot = hashState(state, robotCount) & tableMask;
                    bool keep = false;

                    while (true) {
                        uint holder = kEmpty;

                        if (atomic_compare_exchange_weak_explicit(&owner[slot], &holder, index, memory_order_relaxed,
                                                                  memory_order_relaxed)) {
                            keep = true;
                            break;
                        }

                        if (holder == kEmpty) {
                            continue;  // Spurious failure of the weak exchange: try the same slot again.
                        }

                        if (sameState(children + holder * stride, state, robotCount)) {
                            break;
                        }
                        slot = (slot + 1) & tableMask;
                    }

                    if (!keep) {
                        continue;
                    }

                    const uint kept = atomic_fetch_add_explicit(&keptCount, 1, memory_order_relaxed);
                    bool home = true;

                    for (uint k = 0; k < robotCount; ++k) {
                        next[kept * stride + k] = state[k];
                        home = home && cells[state[k]] == DAY10_SHELTER;
                    }

                    if (home) {
                        atomic_store_explicit(&goalReached, 1, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

                currentCount = atomic_load_explicit(&keptCount, memory_order_relaxed);
                depth += 1;

                device ushort* swap = current;
                current = next;
                next = swap;

                if (atomic_load_explicit(&goalReached, memory_order_relaxed) != 0) {
                    answer = depth;
                    break;
                }

                if (atomic_load_explicit(failure, memory_order_relaxed) != DAY10_SOLVED) {
                    bound = DAY10_UNREACHED;
                    break;
                }
            }

            if (answer == DAY10_UNREACHED && bound != DAY10_UNREACHED) {
                const uint dropped = atomic_load_explicit(&nextBound, memory_order_relaxed);
                bound = currentCount != 0 ? min(dropped, bound + 1) : dropped;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane == 0) {
            regionBest[regionIndex] = answer;
        }
    }
}
