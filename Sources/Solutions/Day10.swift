import AoCKit
import AoCShared
import Metal

/// Day 10 — Icy Expanse (https://adventofcode.com/2026/day/10)
///
/// Regions of maze, each with robots (`@`) and shelters (`S`). One instruction moves one robot one
/// tile; the answer multiplies, over the regions, the fewest instructions that put every robot in
/// its own shelter.
///
/// Robots are interchangeable: when one would block another, they swap jobs, so blocking never
/// costs anything and the answer is the cheapest robot-to-shelter assignment by walking distance.
/// `day10_distances` runs one BFS per robot, `day10_assign` builds the assignment DP over subsets
/// of shelters one robot at a time, and `day10_product` multiplies the regions' minimums.
public final class Day10: Solution, Sendable {
    public static let id = PuzzleID.day(10)
    public static let title = "Icy Expanse"
    public static let exampleInput: String? = """
        ###################
        #@#...#@....#@....#
        #.#.#.#.###.#.#####
        #...#.#.#.#.#.#...#
        #.#####.#.#.#.#.#.#
        #....S#...#S#...#S#
        ###################
        """

    public static func algorithm(part: Int) -> String? {
        part == 2
            ? """
            **Broadcast moves every robot at once: search whole states, pruned by pairs.**

            • **Each robot is walled into its own compartment**, so robots never meet and a state \
            is just where every robot is.
            • **Pairs first** (`day10_pairs`): for every two robots of a region, the exact number \
            of broadcast instructions from any two cells to both being in a shelter, by a BFS \
            backwards from the goal, one threadgroup claiming table entries with compare-and-swap.
            • **The worst pair is a lower bound** for the whole group. `day10_broadcast` runs a \
            BFS over whole states, layer by layer, and drops every state whose depth plus worst \
            pair exceeds a bound; duplicates in a layer are merged through a hash table.
            • **No goal within the bound?** The bound rises to the smallest depth plus worst pair \
            that was dropped (iterative deepening), and the search starts over.
            • **One thread** (`day10_product`) multiplies the regions' minimums.
            """
            : """
            **Robots are interchangeable, so blocking is free: it is an assignment problem.**

            • **When a robot would bump into another**, the two swap jobs: the one in the way walks \
            the rest of the first one's path, and the total number of instructions does not change. \
            So the fewest instructions is the cheapest way to give every robot its own shelter.
            • **One GPU thread per robot** (`day10_distances`) runs a BFS over its region.
            • **The assignment DP** (`day10_assign`) runs one dispatch per robot: for every subset of \
            shelters with that many members, the cheapest way to fill it with the first robots, one \
            thread per subset and region.
            • **One thread** (`day10_product`) multiplies the regions' minimums, checking for overflow.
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
