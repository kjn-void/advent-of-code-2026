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
//   * `day10_distances`    BFS + compact per-robot compartment indices (`compartmentIndex`, `compartmentSize`)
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

/// Cells from which `move` lands a robot on `cell`: the opposite neighbor (if open), and `cell`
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

/// A region's worst pair: no broadcast sequence shorter than this gets every robot into a shelter.
uint worstPairDistance(thread const ushort* cells, Day10Region region, const device Day10Robot* robots,
                       const device uint* compartmentIndex, const device uint* compartmentSize,
                       const device uint* pairTable) {
    const uint pairStride = region.openCount * region.openCount;
    uint worst = 0;
    uint pairIndex = 0;

    for (uint a = 0; a < region.robotCount; ++a) {
        const uint robotA = region.robotOffset + a;
        const uint indexA = compartmentIndex[robots[robotA].distanceOffset + cells[a]];

        for (uint b = a + 1; b < region.robotCount; ++b) {
            const uint robotB = region.robotOffset + b;
            const uint indexB = compartmentIndex[robots[robotB].distanceOffset + cells[b]];
            const uint sizeB = compartmentSize[robotB];
            const uint pairDistance = pairTable[region.pairOffset + pairIndex * pairStride + indexA * sizeB + indexB];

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
/// compartment indexing (`compartmentIndex`, `compartmentSize`, and `queue` as the compartment cell list).
///
/// Inputs (from `Day10.part1` and `Day10.part2`):
///   map                    [buffer(0)]  `DAY10_CRYSTAL`, `DAY10_PATH` or `DAY10_SHELTER` per cell.
///   stepTo                 [buffer(1)]  4-way movement lookup table per cell.
///   regions                [buffer(2)]  `Day10Region` per region.
///   robots                 [buffer(3)]  `Day10Robot` per robot.
///   distance               [buffer(4)]  Scratch: shortest distance per cell of each robot's region.
///   queue                  [buffer(5)]  Scratch: BFS queue; holds the robot's reachable cells on exit.
///   compartmentIndex       [buffer(6)]  Scratch: dense 0..<compartmentSize index for each reachable cell.
///   compartmentSize        [buffer(7)]  Output: reachable cells per robot.
///   nearestShelterDistance [buffer(8)]  Output: shortest distance to any shelter per robot.
///   params                 [buffer(9)]  `Day10Params { robotCount }`.
///
/// GPU computation (one thread per robot):
///   Marks every cell unreached, then runs a plain BFS from the robot's starting cell.
///
/// Output -> `day10_assign` (part 1), `day10_pairs_*` and `day10_broadcast` (part 2).
[[kernel]] void day10_distances(const device uchar* map [[buffer(0)]], const device ushort* stepTo [[buffer(1)]],
                                const device Day10Region* regions [[buffer(2)]],
                                const device Day10Robot* robots [[buffer(3)]], device uint* distance [[buffer(4)]],
                                device uint* queue [[buffer(5)]], device uint* compartmentIndex [[buffer(6)]],
                                device uint* compartmentSize [[buffer(7)]],
                                device uint* nearestShelterDistance [[buffer(8)]],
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
    device uint* compact = compartmentIndex + robot.distanceOffset;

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

    compartmentSize[i] = tail;
    nearestShelterDistance[i] = bestShelter;
}

/// Assignment DP for every region in one dispatch: cheapest way to assign all robots of a region
/// to distinct shelters.
///
/// Inputs (from `Day10.part1`):
///   regions            [buffer(0)]  `Day10Region` per region.
///   robots             [buffer(1)]  `Day10Robot` per robot.
///   shelters           [buffer(2)]  Each region's shelter cells.
///   distance           [buffer(3)]  From `day10_distances`.
///   subsetCosts        [buffer(4)]  Device-memory DP fallback for regions with more than 12 shelters.
///   fewestInstructions [buffer(5)]  Output: fewest instructions per region.
///   params             [buffer(6)]  `Day10Params { regionCount }`.
///
/// GPU computation (one dispatch, one threadgroup per region):
///   Runs all layers `assigned = 1...robotCount` inside threadgroup SRAM (or device `subsetCosts` when
///   `shelterCount > 12`), then reduces the final layer to `fewestInstructions[regionIndex]`.
///
/// Output -> `day10_product` multiplies `fewestInstructions`.
namespace {

uint bestSubsetCost(uint subset, Day10Region region, const device uint* shelters, const device uint* distances,
                    bool useLocal, threadgroup uint* localCosts, device uint* deviceCosts) {
    uint best = DAY10_UNREACHED;

    for (uint remaining = subset; remaining != 0; remaining &= remaining - 1) {
        const uint shelter = ctz(remaining);
        const uint others = subset & ~(1u << shelter);
        const uint othersCost = others == 0 ? 0u : (useLocal ? localCosts[others] : deviceCosts[others]);
        const uint walk = distances[shelters[region.shelterOffset + shelter]];

        if (othersCost != DAY10_UNREACHED && walk != DAY10_UNREACHED) {
            best = min(best, othersCost + walk);
        }
    }

    return best;
}

uint assignLayer(uint assigned, uint subsetCount, Day10Region region, const device Day10Robot* robots,
                 const device uint* shelters, const device uint* distance, bool useLocal, threadgroup uint* localCosts,
                 device uint* deviceCosts, uint lane, uint threads) {
    const Day10Robot robot = robots[region.robotOffset + assigned - 1];
    const device uint* distances = distance + robot.distanceOffset;
    uint laneBest = DAY10_UNREACHED;

    for (uint subset = lane; subset < subsetCount; subset += threads) {
        if (popcount(subset) != assigned) {
            continue;
        }

        const uint best = bestSubsetCost(subset, region, shelters, distances, useLocal, localCosts, deviceCosts);

        if (useLocal) {
            localCosts[subset] = best;
        } else {
            deviceCosts[subset] = best;
        }

        laneBest = min(laneBest, best);
    }

    return laneBest;
}

void reduceGroupMin(uint laneBest, threadgroup atomic_uint* groupBest) {
    const uint simdBest = simd_min(laneBest);

    if (simd_is_first() && simdBest != DAY10_UNREACHED) {
        atomic_fetch_min_explicit(groupBest, simdBest, memory_order_relaxed);
    }
}

}  // namespace

[[kernel]] void day10_assign(const device Day10Region* regions [[buffer(0)]],
                             const device Day10Robot* robots [[buffer(1)]], const device uint* shelters [[buffer(2)]],
                             const device uint* distance [[buffer(3)]], device uint* subsetCosts [[buffer(4)]],
                             device uint* fewestInstructions [[buffer(5)]], constant Day10Params& params [[buffer(6)]],
                             uint regionIndex [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    if (regionIndex >= params.regionCount) {
        return;
    }

    const Day10Region region = regions[regionIndex];

    if (region.robotCount == 0) {
        if (lane == 0) {
            fewestInstructions[regionIndex] = 0;
        }

        return;
    }

    threadgroup uint localCosts[kLocalSubsets];
    threadgroup atomic_uint groupBest;

    const bool useLocal = region.shelterCount <= 12u;
    const uint subsetCount = 1u << region.shelterCount;
    device uint* deviceCosts = subsetCosts + region.subsetOffset;

    if (lane == 0) {
        atomic_store_explicit(&groupBest, DAY10_UNREACHED, memory_order_relaxed);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint assigned = 1; assigned <= region.robotCount; ++assigned) {
        const uint laneBest = assignLayer(assigned, subsetCount, region, robots, shelters, distance, useLocal,
                                          localCosts, deviceCosts, lane, threads);

        if (assigned == region.robotCount) {
            reduceGroupMin(laneBest, &groupBest);
        }

        // Constant flags in each branch: the Metal compiler on CI's macOS 26 rejects a barrier whose
        // flags are picked at run time.
        if (useLocal) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
    }

    if (lane == 0) {
        fewestInstructions[regionIndex] = atomic_load_explicit(&groupBest, memory_order_relaxed);
    }
}

/// Multiplies the fewest instructions of every region.
///
/// Inputs (from `Day10.part1` and `Day10.part2`):
///   regions            [buffer(0)]  `Day10Region` per region.
///   fewestInstructions [buffer(1)]  From `day10_assign` (part 1) or `day10_broadcast` (part 2).
///   failure            [buffer(2)]  A `DAY10_*` status an earlier kernel gave up with, or 0.
///   result             [buffer(3)]  `Day10Result` to fill.
///   params             [buffer(4)]  `Day10Params { regionCount }`.
///
/// GPU computation (one thread):
///   A region without robots needs no instructions. The product is checked for 64-bit overflow.
///
/// Output -> Final answer (both parts): `result.product`, unless `result.status` says otherwise.
[[kernel]] void day10_product(const device Day10Region* regions [[buffer(0)]],
                              const device uint* fewestInstructions [[buffer(1)]],
                              const device uint* failure [[buffer(2)]], device Day10Result* result [[buffer(3)]],
                              constant Day10Params& params [[buffer(4)]], uint i [[thread_position_in_grid]]) {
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
        const uint fewest = regions[regionIndex].robotCount == 0 ? 0 : fewestInstructions[regionIndex];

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
///   stepTo           [buffer(0)]   4-way movement lookup table per cell.
///   regions          [buffer(1)]   `Day10Region` per region.
///   robots           [buffer(2)]   `Day10Robot` per robot.
///   shelters         [buffer(3)]   Each region's shelter cells.
///   pairs            [buffer(4)]   `Day10Pair` per pair of robots in one region.
///   distance         [buffer(5)]   From `day10_distances`.
///   queue            [buffer(6)]   From `day10_distances`: compartment cell lists per robot.
///   compartmentIndex [buffer(7)]   From `day10_distances`: cell -> compact index within compartment.
///   compartmentSize  [buffer(8)]   From `day10_distances`: compartment size per robot.
///   pairTable        [buffer(9)]   Output: compact `compA * compB` distance table at `pair.tableOffset`.
///   failure          [buffer(10)]  Set to `DAY10_SHARED_COMPARTMENT` if one robot can reach another.
///   params           [buffer(11)]  `Day10Params { pairCount }`.
///
/// GPU computation (one threadgroup per pair):
///   Validates disjoint compartments, seeds reachable shelter pairs, runs backward BFS in SRAM
///   with lock-free `atomic_fetch_min`, and writes the finished table to `pairTable`.
///
/// Output -> `day10_broadcast` bounds whole states by their worst pair.
namespace {

template <typename TablePtr, typename FrontierPtr, typename FrontierElem>
inline void seedPairShelters(Day10Region region, const device uint* shelters, const device uint* firstReach,
                             const device uint* secondReach, const device uint* firstIndex,
                             const device uint* secondIndex, uint sizeB, TablePtr table, FrontierPtr frontier,
                             threadgroup atomic_uint* queued, uint lane, uint threads) {
    const uint shelterCount = region.shelterCount;
    const device uint* regionShelters = shelters + region.shelterOffset;

    for (uint seed = lane; seed < shelterCount * shelterCount; seed += threads) {
        const uint firstCell = regionShelters[seed / shelterCount];
        const uint secondCell = regionShelters[seed % shelterCount];

        if (firstReach[firstCell] == DAY10_UNREACHED || secondReach[secondCell] == DAY10_UNREACHED) {
            continue;
        }

        const uint state = firstIndex[firstCell] * sizeB + secondIndex[secondCell];

        atomic_store_explicit(&table[state], 0, memory_order_relaxed);
        frontier[atomic_fetch_add_explicit(queued, 1, memory_order_relaxed)] = FrontierElem(state);
    }
}

template <typename TablePtr, typename FrontierPtr, typename FrontierElem>
inline void relaxPairWork(uint state, uint move, uint level, Day10Region region, const device ushort* stepTo,
                          const device uint* firstCells, const device uint* secondCells, const device uint* firstIndex,
                          const device uint* secondIndex, uint sizeB, TablePtr table, FrontierPtr next,
                          threadgroup atomic_uint* queued) {
    uint firstFrom[2];
    uint secondFrom[2];
    const uint firstCount = stepsInto(stepTo, region, firstCells[state / sizeB], move, firstFrom);
    const uint secondCount = stepsInto(stepTo, region, secondCells[state % sizeB], move, secondFrom);

    for (uint a = 0; a < firstCount; ++a) {
        const uint indexA = firstIndex[firstFrom[a]] * sizeB;

        for (uint b = 0; b < secondCount; ++b) {
            const uint previous = indexA + secondIndex[secondFrom[b]];

            if (atomic_fetch_min_explicit(&table[previous], level + 1, memory_order_relaxed) == DAY10_UNREACHED) {
                next[atomic_fetch_add_explicit(queued, 1, memory_order_relaxed)] = FrontierElem(previous);
            }
        }
    }
}

template <typename TablePtr, typename FrontierPtr, typename FrontierElem>
inline void runPairBfs(Day10Region region, const device ushort* stepTo, const device uint* firstCells,
                       const device uint* secondCells, const device uint* firstIndex, const device uint* secondIndex,
                       uint sizeB, TablePtr table, FrontierPtr current, FrontierPtr next,
                       threadgroup atomic_uint* queued, mem_flags fence, uint lane, uint threads) {
    uint level = 0;
    uint levelCount = atomic_load_explicit(queued, memory_order_relaxed);

    while (levelCount != 0) {
        if (region.robotCount == 2 && atomic_load_explicit(&table[0], memory_order_relaxed) != DAY10_UNREACHED) {
            break;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lane == 0) {
            atomic_store_explicit(queued, 0, memory_order_relaxed);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint work = lane; work < levelCount * 4; work += threads) {
            relaxPairWork<TablePtr, FrontierPtr, FrontierElem>(uint(current[work / 4]), work % 4, level, region, stepTo,
                                                               firstCells, secondCells, firstIndex, secondIndex, sizeB,
                                                               table, next, queued);
        }

        threadgroup_barrier(fence);

        levelCount = atomic_load_explicit(queued, memory_order_relaxed);
        level += 1;
        FrontierPtr swap = current;

        current = next;
        next = swap;
    }
}

void runLargePair(Day10Pair pair, Day10Region region, Day10Robot first, Day10Robot second, const device ushort* stepTo,
                  const device uint* shelters, const device uint* distance, const device uint* queue,
                  const device uint* compartmentIndex, uint sizeA, uint sizeB, device atomic_uint* pairTable,
                  device uint* frontier, threadgroup atomic_uint* queued, uint lane, uint threads) {
    const uint pairStates = sizeA * sizeB;
    device atomic_uint* table = pairTable + pair.tableOffset;
    device uint* current = frontier;
    device uint* next = frontier + pairStates;

    for (uint s = lane; s < pairStates; s += threads) {
        atomic_store_explicit(&table[s], DAY10_UNREACHED, memory_order_relaxed);
    }

    if (lane == 0) {
        atomic_store_explicit(queued, 0, memory_order_relaxed);
    }

    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    seedPairShelters<device atomic_uint*, device uint*, uint>(
        region, shelters, distance + first.distanceOffset, distance + second.distanceOffset,
        compartmentIndex + first.distanceOffset, compartmentIndex + second.distanceOffset, sizeB, table, current,
        queued, lane, threads);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    runPairBfs<device atomic_uint*, device uint*, uint>(
        region, stepTo, queue + first.distanceOffset, queue + second.distanceOffset,
        compartmentIndex + first.distanceOffset, compartmentIndex + second.distanceOffset, sizeB, table, current, next,
        queued, mem_flags::mem_device | mem_flags::mem_threadgroup, lane, threads);
}

}  // namespace

[[kernel]] void day10_pairs_small(
    const device ushort* stepTo [[buffer(0)]], const device Day10Region* regions [[buffer(1)]],
    const device Day10Robot* robots [[buffer(2)]], const device uint* shelters [[buffer(3)]],
    const device Day10Pair* pairs [[buffer(4)]], const device uint* distance [[buffer(5)]],
    const device uint* queue [[buffer(6)]], const device uint* compartmentIndex [[buffer(7)]],
    const device uint* compartmentSize [[buffer(8)]], device uint* pairTable [[buffer(9)]],
    device atomic_uint* failure [[buffer(10)]], constant Day10Params& params [[buffer(11)]],
    uint pairIndex [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
    if (pairIndex >= params.pairCount) {
        return;
    }

    const Day10Pair pair = pairs[pairIndex];
    const Day10Region region = regions[pair.region];
    const Day10Robot first = robots[pair.first];
    const Day10Robot second = robots[pair.second];
    const device uint* firstReach = distance + first.distanceOffset;

    if (firstReach[second.cell] != DAY10_UNREACHED) {
        if (lane == 0) {
            atomic_store_explicit(failure, DAY10_SHARED_COMPARTMENT, memory_order_relaxed);
        }

        return;
    }

    const uint sizeB = compartmentSize[pair.second];
    const uint pairStates = compartmentSize[pair.first] * sizeB;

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

    seedPairShelters<threadgroup atomic_uint*, threadgroup ushort*, ushort>(
        region, shelters, firstReach, distance + second.distanceOffset, compartmentIndex + first.distanceOffset,
        compartmentIndex + second.distanceOffset, sizeB, tgTable, tgFrontierA, &queued, lane, threads);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    runPairBfs<threadgroup atomic_uint*, threadgroup ushort*, ushort>(
        region, stepTo, queue + first.distanceOffset, queue + second.distanceOffset,
        compartmentIndex + first.distanceOffset, compartmentIndex + second.distanceOffset, sizeB, tgTable, tgFrontierA,
        tgFrontierB, &queued, mem_flags::mem_threadgroup, lane, threads);

    device uint* outTable = pairTable + pair.tableOffset;

    for (uint s = lane; s < pairStates; s += threads) {
        outTable[s] = atomic_load_explicit(&tgTable[s], memory_order_relaxed);
    }
}

[[kernel]] void day10_pairs_large(
    const device ushort* stepTo [[buffer(0)]], const device Day10Region* regions [[buffer(1)]],
    const device Day10Robot* robots [[buffer(2)]], const device uint* shelters [[buffer(3)]],
    const device Day10Pair* pairs [[buffer(4)]], const device uint* distance [[buffer(5)]],
    const device uint* queue [[buffer(6)]], const device uint* compartmentIndex [[buffer(7)]],
    const device uint* compartmentSize [[buffer(8)]], device atomic_uint* pairTable [[buffer(9)]],
    device uint* frontier [[buffer(10)]], device atomic_uint* failure [[buffer(11)]],
    constant Day10Params& params [[buffer(12)]], uint lane [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
    threadgroup atomic_uint queued;

    for (uint pairIndex = 0; pairIndex < params.pairCount; ++pairIndex) {
        if (atomic_load_explicit(failure, memory_order_relaxed) != DAY10_SOLVED) {
            return;
        }

        const Day10Pair pair = pairs[pairIndex];
        const Day10Robot first = robots[pair.first];
        const Day10Robot second = robots[pair.second];

        if ((distance + first.distanceOffset)[second.cell] != DAY10_UNREACHED) {
            if (lane == 0) {
                atomic_store_explicit(failure, DAY10_SHARED_COMPARTMENT, memory_order_relaxed);
            }

            return;
        }

        const uint sizeA = compartmentSize[pair.first];
        const uint sizeB = compartmentSize[pair.second];

        if (sizeA * sizeB <= kSmallPairLimit) {
            continue;
        }

        runLargePair(pair, regions[pair.region], first, second, stepTo, shelters, distance, queue, compartmentIndex,
                     sizeA, sizeB, pairTable, frontier, &queued, lane, threads);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

namespace {

bool tryInsertState(uint index, uint robotCount, uint stride, uint tableMask, const device ushort* children,
                    device atomic_uint* slotOwner) {
    const device ushort* state = children + index * stride;
    uint slot = hashState(state, robotCount) & tableMask;

    while (true) {
        uint holder = DAY10_UNREACHED;

        if (atomic_compare_exchange_weak_explicit(&slotOwner[slot], &holder, index, memory_order_relaxed,
                                                  memory_order_relaxed)) {
            return true;
        }

        if (holder == DAY10_UNREACHED) {
            continue;
        }

        if (sameState(children + holder * stride, state, robotCount)) {
            return false;
        }

        slot = (slot + 1) & tableMask;
    }
}

void expandBroadcastChildren(uint currentCount, uint depth, uint bound, Day10Region region, const device ushort* stepTo,
                             const device Day10Robot* robots, const device uint* compartmentIndex,
                             const device uint* compartmentSize, const device uint* pairTable,
                             const device ushort* current, device ushort* children, uint stride, uint capacity,
                             threadgroup atomic_uint* childCount, threadgroup atomic_uint* nextBound,
                             device atomic_uint* failure, uint lane, uint threads) {
    constexpr uint kMoves = 4;
    const uint robotCount = region.robotCount;

    for (uint work = lane; work < currentCount * kMoves; work += threads) {
        const device ushort* parent = current + (work / kMoves) * stride;
        const uint move = work % kMoves;
        ushort child[DAY10_MAX_ROBOTS];

        for (uint k = 0; k < robotCount; ++k) {
            child[k] = ushort(stepFrom(stepTo, region, parent[k], move));
        }

        const uint worst = worstPairDistance(child, region, robots, compartmentIndex, compartmentSize, pairTable);

        if (worst == DAY10_UNREACHED) {
            continue;
        }

        const uint estimate = depth + 1 + worst;

        if (estimate > bound) {
            atomic_fetch_min_explicit(nextBound, estimate, memory_order_relaxed);
            continue;
        }

        const uint slot = atomic_fetch_add_explicit(childCount, 1, memory_order_relaxed);

        if (slot >= capacity) {
            atomic_store_explicit(failure, DAY10_LAYER_FULL, memory_order_relaxed);
            continue;
        }

        for (uint k = 0; k < robotCount; ++k) {
            children[slot * stride + k] = child[k];
        }
    }
}

void deduplicateBroadcastLayer(uint childTotal, uint robotCount, uint stride, uint tableMask, const device uchar* cells,
                               const device ushort* children, device ushort* next, device atomic_uint* slotOwner,
                               threadgroup atomic_uint* keptCount, threadgroup atomic_uint* goalReached, uint lane,
                               uint threads) {
    for (uint index = lane; index < childTotal; index += threads) {
        if (!tryInsertState(index, robotCount, stride, tableMask, children, slotOwner)) {
            continue;
        }

        const device ushort* state = children + index * stride;
        const uint kept = atomic_fetch_add_explicit(keptCount, 1, memory_order_relaxed);
        bool allSheltered = true;

        for (uint k = 0; k < robotCount; ++k) {
            next[kept * stride + k] = state[k];
            allSheltered = allSheltered && cells[state[k]] == DAY10_SHELTER;
        }

        if (allSheltered) {
            atomic_store_explicit(goalReached, 1, memory_order_relaxed);
        }
    }
}

uint searchBroadcastBound(const thread ushort* start, uint bound, Day10Region region, const device uchar* cells,
                          const device ushort* stepTo, const device Day10Robot* robots,
                          const device uint* compartmentIndex, const device uint* compartmentSize,
                          const device uint* pairTable, device ushort* layers, device ushort* children,
                          device atomic_uint* slotOwner, uint stride, uint capacity,
                          threadgroup atomic_uint* childCount, threadgroup atomic_uint* keptCount,
                          threadgroup atomic_uint* nextBound, threadgroup atomic_uint* goalReached,
                          device atomic_uint* failure, uint lane, uint threads, thread uint& outNextBound) {
    device ushort* current = layers;
    device ushort* next = layers + capacity * stride;
    uint currentCount = 1;
    uint depth = 0;

    if (lane == 0) {
        for (uint k = 0; k < region.robotCount; ++k) {
            current[k] = start[k];
        }

        atomic_store_explicit(nextBound, DAY10_UNREACHED, memory_order_relaxed);
        atomic_store_explicit(goalReached, 0, memory_order_relaxed);
    }

    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    while (currentCount != 0 && depth < bound) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lane == 0) {
            atomic_store_explicit(childCount, 0, memory_order_relaxed);
            atomic_store_explicit(keptCount, 0, memory_order_relaxed);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        expandBroadcastChildren(currentCount, depth, bound, region, stepTo, robots, compartmentIndex, compartmentSize,
                                pairTable, current, children, stride, capacity, childCount, nextBound, failure, lane,
                                threads);
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        const uint childTotal = min(atomic_load_explicit(childCount, memory_order_relaxed), capacity);
        const uint tableSize = max(2u, 1u << (32 - clz(max(2 * childTotal, 1u) - 1)));

        for (uint slot = lane; slot < tableSize; slot += threads) {
            atomic_store_explicit(&slotOwner[slot], DAY10_UNREACHED, memory_order_relaxed);
        }

        threadgroup_barrier(mem_flags::mem_device);

        deduplicateBroadcastLayer(childTotal, region.robotCount, stride, tableSize - 1, cells, children, next,
                                  slotOwner, keptCount, goalReached, lane, threads);
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        currentCount = atomic_load_explicit(keptCount, memory_order_relaxed);
        depth += 1;
        device ushort* swap = current;

        current = next;
        next = swap;

        if (atomic_load_explicit(goalReached, memory_order_relaxed) != 0) {
            return depth;
        }

        if (atomic_load_explicit(failure, memory_order_relaxed) != DAY10_SOLVED) {
            outNextBound = DAY10_UNREACHED;
            return DAY10_UNREACHED;
        }
    }

    const uint dropped = atomic_load_explicit(nextBound, memory_order_relaxed);

    outNextBound = currentCount != 0 ? min(dropped, bound + 1) : dropped;
    return DAY10_UNREACHED;
}

uint solveRegionBroadcast(Day10Region region, const device uchar* map, const device ushort* stepTo,
                          const device Day10Robot* robots, const device uint* compartmentIndex,
                          const device uint* compartmentSize, const device uint* nearestShelterDistance,
                          const device uint* pairTable, device ushort* layers, device ushort* children,
                          device atomic_uint* slotOwner, uint stride, uint capacity,
                          threadgroup atomic_uint* childCount, threadgroup atomic_uint* keptCount,
                          threadgroup atomic_uint* nextBound, threadgroup atomic_uint* goalReached,
                          device atomic_uint* failure, uint lane, uint threads) {
    if (region.robotCount == 0) {
        return 0;
    }

    if (region.robotCount == 1) {
        return nearestShelterDistance[region.robotOffset];
    }

    if (region.robotCount == 2) {
        return pairTable[region.pairOffset];
    }

    const device uchar* cells = map + region.cellOffset;
    ushort start[DAY10_MAX_ROBOTS];
    bool startSheltered = true;

    for (uint k = 0; k < region.robotCount; ++k) {
        start[k] = ushort(robots[region.robotOffset + k].cell);
        startSheltered = startSheltered && cells[start[k]] == DAY10_SHELTER;
    }

    uint bound = worstPairDistance(start, region, robots, compartmentIndex, compartmentSize, pairTable);
    uint answer = startSheltered ? 0 : DAY10_UNREACHED;

    while (answer == DAY10_UNREACHED && bound != DAY10_UNREACHED) {
        uint nextLimit = DAY10_UNREACHED;

        answer = searchBroadcastBound(start, bound, region, cells, stepTo, robots, compartmentIndex, compartmentSize,
                                      pairTable, layers, children, slotOwner, stride, capacity, childCount, keptCount,
                                      nextBound, goalReached, failure, lane, threads, nextLimit);
        bound = nextLimit;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    return answer;
}

}  // namespace

[[kernel]] void day10_broadcast(const device uchar* map [[buffer(0)]], const device ushort* stepTo [[buffer(1)]],
                                const device Day10Region* regions [[buffer(2)]],
                                const device Day10Robot* robots [[buffer(3)]],
                                const device uint* compartmentIndex [[buffer(4)]],
                                const device uint* compartmentSize [[buffer(5)]],
                                const device uint* nearestShelterDistance [[buffer(6)]],
                                const device uint* pairTable [[buffer(7)]], device ushort* layers [[buffer(8)]],
                                device atomic_uint* slotOwner [[buffer(9)]],
                                device uint* fewestInstructions [[buffer(10)]],
                                device atomic_uint* failure [[buffer(11)]], constant Day10Params& params [[buffer(12)]],
                                uint lane [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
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
        const uint answer =
            solveRegionBroadcast(regions[regionIndex], map, stepTo, robots, compartmentIndex, compartmentSize,
                                 nearestShelterDistance, pairTable, layers, children, slotOwner, stride, capacity,
                                 &childCount, &keptCount, &nextBound, &goalReached, failure, lane, threads);

        if (lane == 0) {
            fewestInstructions[regionIndex] = answer;
        }
    }
}
