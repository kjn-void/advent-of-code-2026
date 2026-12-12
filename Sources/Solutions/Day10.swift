import AoCKit
import AoCShared
import Metal

/// Day 10 — Icy Expanse (https://adventofcode.com/2026/day/10)
///
/// In each region, get every robot (`@`) onto a separate shelter (`S`) at the same time.
/// Multiply the minimum instruction counts for all regions.
///
/// Part 1 moves one robot one tile. If another robot blocks the way, they can swap destinations
/// without adding moves. Find the shortest walks, then assign robots to distinct shelters by
/// keeping the cheapest cost for each subset of shelters.
///
/// Part 2 broadcasts one direction to every robot, even those already in shelters. A blocked
/// robot stays put. Any sequence that shelters the whole group must also shelter each pair.
/// The slowest pair gives a lower bound on the number of moves the group still needs.
///
/// On the GPU, `day10_distances` computes walking distances for both parts. Part 1 uses
/// `day10_assign`. Part 2 builds pair distances with `day10_pairs_small` and `day10_pairs_large`
/// before `day10_broadcast` searches the group. Both finish with `day10_product`.
public final class Day10: Solution, Sendable {
    public static let id = PuzzleID.day(10)
    public static let title = "Icy Expanse"

    public static func algorithm(part: PuzzlePart) -> String? {
        part == .two
            ? """
            **Broadcast one direction to every robot. They must all be sheltered at once.**

            A robot facing a wall stays put. A robot in a shelter can still move out.

            • **Solve pairs first.** Each robot has its own walled compartment. A sequence that \
            shelters all robots must also work for each pair, so the slowest pair sets the initial \
            search limit for the group.
            • **Search backward** from pairs of shelters to find how many broadcasts each pair \
            needs from its current positions.
            • **Search forward** one broadcast at a time for the whole group. Skip positions where \
            the broadcasts already sent plus the slowest pair’s remaining count exceed the limit. \
            If the search fails, raise the limit to the smallest total skipped and try again.
            • **On the GPU**, `day10_pairs_small` and `day10_pairs_large` compute pair distances, \
            `day10_broadcast` solves each region and `day10_product` multiplies the minimums.
            """
            : """
            **Move one robot one tile per instruction. Each robot needs its own shelter.**

            • **Robots can trade destinations.** When one robot blocks another, it can take over \
            the blocked robot’s route. The total distance stays the same. We can assign shelters \
            using each robot’s shortest walking distances, ignoring other robots.
            • **Assign one robot at a time.** For each set of shelters, try giving the new robot \
            each shelter in turn. Add its walking distance to the cheapest cost of filling the \
            remaining shelters with the previous robots. Keep the lowest total.
            • **On the GPU**, `day10_distances` runs a breadth-first search per robot, \
            `day10_assign` finds each region’s cheapest assignment and `day10_product` \
            multiplies the minimums.
            """
    }

    let gpu: GPU
    let map: GPUBuffer<UInt8>
    let stepTo: GPUBuffer<UInt16>
    let regions: GPUBuffer<Day10Region>
    let robots: GPUBuffer<Day10Robot>
    let shelters: GPUBuffer<UInt32>
    let pairs: GPUBuffer<Day10Pair>
    let params: Day10Params
    let distance: GPUBuffer<UInt32>
    let queue: GPUBuffer<UInt32>
    let compartmentIndex: GPUBuffer<UInt32>
    let compartmentSize: GPUBuffer<UInt32>
    let nearestShelterDistance: GPUBuffer<UInt32>
    private let subsetCosts: GPUBuffer<UInt32>
    let fewestInstructions: GPUBuffer<UInt32>
    private let result: GPUBuffer<Day10Result>
    private let failure: GPUBuffer<UInt32>
    let pairTable: GPUBuffer<UInt32>
    private let pairFrontier: GPUBuffer<UInt32>
    private let layers: GPUBuffer<UInt16>
    private let slotOwner: GPUBuffer<UInt32>
    private let distances: any MTLComputePipelineState
    private let assign: any MTLComputePipelineState
    private let product: any MTLComputePipelineState
    private let pairsSmall: any MTLComputePipelineState
    private let pairsLarge: any MTLComputePipelineState
    private let broadcast: any MTLComputePipelineState

    /// Search states one layer of `day10_broadcast` may hold.
    static let stateCapacity = 1 << 18
    /// Its hash table's slots: at most half full.
    static let ownerSlots = 2 * stateCapacity

    private static func params(for layout: Day10Layout) -> Day10Params {
        Day10Params(
            regionCount: UInt32(layout.regions.count),
            robotCount: UInt32(layout.robots.count),
            pairCount: UInt32(layout.pairs.count),
            stateStride: UInt32(max(layout.mostRobots, 1)),
            stateCapacity: UInt32(stateCapacity),
            pad: 0
        )
    }

    public init(input: Input, gpu: GPU) throws {
        self.gpu = gpu
        let layout = try Day10Layout(input.text)

        map = gpu.buffer(layout.cells, label: "map")
        stepTo = gpu.buffer(layout.stepTo, label: "stepTo")
        regions = gpu.buffer(layout.regions, label: "regions")
        robots = gpu.buffer(layout.robots, label: "robots")
        shelters = gpu.buffer(layout.shelters, label: "shelters")
        pairs = gpu.buffer(layout.pairs, label: "pairs")
        params = Self.params(for: layout)
        distance = gpu.buffer(uninitializedCount: layout.distanceCount, of: UInt32.self)
        queue = gpu.buffer(uninitializedCount: layout.distanceCount, of: UInt32.self)
        compartmentIndex = gpu.buffer(uninitializedCount: layout.distanceCount, of: UInt32.self)
        compartmentSize = gpu.buffer(uninitializedCount: layout.robots.count, of: UInt32.self)

        nearestShelterDistance = gpu.buffer(
            uninitializedCount: layout.robots.count,
            of: UInt32.self
        )

        subsetCosts = gpu.buffer(uninitializedCount: layout.subsetCount, of: UInt32.self)
        fewestInstructions = gpu.buffer(count: layout.regions.count, of: UInt32.self)
        result = gpu.buffer(count: 1, of: Day10Result.self)
        failure = gpu.buffer(count: 1, of: UInt32.self)
        pairTable = gpu.buffer(uninitializedCount: layout.pairTableSize, of: UInt32.self)
        pairFrontier = gpu.buffer(uninitializedCount: 2 * layout.largestPairStates, of: UInt32.self)

        layers = gpu.buffer(
            uninitializedCount: 3 * Self.stateCapacity * max(layout.mostRobots, 1),
            of: UInt16.self
        )

        slotOwner = gpu.buffer(uninitializedCount: Self.ownerSlots, of: UInt32.self)
        distances = try gpu.kernel("day10_distances")
        assign = try gpu.kernel("day10_assign")
        product = try gpu.kernel("day10_product")
        pairsSmall = try gpu.kernel("day10_pairs_small")
        pairsLarge = try gpu.kernel("day10_pairs_large")
        broadcast = try gpu.kernel("day10_broadcast")
    }

    public func part1() throws -> String {
        failure.clear()

        try gpu.run("Day10 part 1") { encoder in
            dispatchDistances(encoder)

            encoder.dispatch(
                assign,
                count: regions.count * assign.maxTotalThreadsPerThreadgroup,
                .buffer(regions),
                .buffer(robots),
                .buffer(shelters),
                .buffer(distance),
                .buffer(subsetCosts),
                .buffer(fewestInstructions),
                .value(params)
            )

            multiply(encoder)
        }

        return try answer()
    }

    public func part2() throws -> String {
        failure.clear()

        try gpu.run("Day10 part 2") { encoder in
            dispatchDistances(encoder)
            dispatchPairs(encoder)

            encoder.dispatch(
                broadcast,
                count: broadcast.maxTotalThreadsPerThreadgroup,
                .buffer(map),
                .buffer(stepTo),
                .buffer(regions),
                .buffer(robots),
                .buffer(compartmentIndex),
                .buffer(compartmentSize),
                .buffer(nearestShelterDistance),
                .buffer(pairTable),
                .buffer(layers),
                .buffer(slotOwner),
                .buffer(fewestInstructions),
                .buffer(failure),
                .value(params)
            )

            multiply(encoder)
        }

        return try answer()
    }

    private func dispatchPairs(_ encoder: ComputeEncoder) {
        guard !pairs.isEmpty else {
            return
        }

        encoder.dispatch(
            pairsSmall,
            count: pairs.count * pairsSmall.maxTotalThreadsPerThreadgroup,
            .buffer(stepTo),
            .buffer(regions),
            .buffer(robots),
            .buffer(shelters),
            .buffer(pairs),
            .buffer(distance),
            .buffer(queue),
            .buffer(compartmentIndex),
            .buffer(compartmentSize),
            .buffer(pairTable),
            .buffer(failure),
            .value(params)
        )

        encoder.dispatch(
            pairsLarge,
            count: pairsLarge.maxTotalThreadsPerThreadgroup,
            .buffer(stepTo),
            .buffer(regions),
            .buffer(robots),
            .buffer(shelters),
            .buffer(pairs),
            .buffer(distance),
            .buffer(queue),
            .buffer(compartmentIndex),
            .buffer(compartmentSize),
            .buffer(pairTable),
            .buffer(pairFrontier),
            .buffer(failure),
            .value(params)
        )
    }

    private func dispatchDistances(_ encoder: ComputeEncoder) {
        guard !robots.isEmpty else {
            return
        }

        encoder.dispatch(
            distances,
            count: robots.count,
            .buffer(map),
            .buffer(stepTo),
            .buffer(regions),
            .buffer(robots),
            .buffer(distance),
            .buffer(queue),
            .buffer(compartmentIndex),
            .buffer(compartmentSize),
            .buffer(nearestShelterDistance),
            .value(params)
        )
    }

    private func multiply(_ encoder: ComputeEncoder) {
        encoder.dispatch(
            product,
            count: 1,
            .buffer(regions),
            .buffer(fewestInstructions),
            .buffer(failure),
            .buffer(result),
            .value(params)
        )
    }

    private func answer() throws -> String {
        let answer = result[0]

        switch answer.status {
        case DAY10_UNREACHABLE:
            throw SolutionError.malformedInput("some robot cannot reach a shelter of its own")

        case DAY10_OVERFLOW:
            throw SolutionError.malformedInput("the product does not fit in 64 bits")

        case DAY10_SHARED_COMPARTMENT:
            throw SolutionError.malformedInput("two robots share a compartment in broadcast mode")

        case DAY10_LAYER_FULL:
            throw SolutionError.malformedInput("a broadcast search layer outgrew its buffers")

        default:
            return "\(answer.product)"
        }
    }
}

extension Day10 {
    static let exampleRegions = [
        """
        ###################
        #@#...#@....#@....#
        #.#.#.#.###.#.#####
        #...#.#.#.#.#.#...#
        #.#####.#.#.#.#.#.#
        #....S#...#S#...#S#
        ###################
        """,
        """
        #########################
        #@..#.#@....#@..#.#@....#
        #.###.#.#####.#.#.#####.#
        #.....#.#...#.#.#.#.#...#
        #####.#.#.###.###.#.#.###
        #....S#....S#....S#....S#
        #########################
        """,
        """
        #########################
        #@..#...#@....#.#@......#
        #.#.#.#.#.#####.#.#.#####
        #.#...#.#.#.....#.#.....#
        #.#######.#.###.#.#####.#
        #...#...#.#...#.#.#...#.#
        #.#.#.###.###.#.#.###.#.#
        #.#....S#.....#S#...#..S#
        #########################
        """,
    ]

    public static let exampleInput: String? = exampleRegions.joined(separator: "\n\n")
}
