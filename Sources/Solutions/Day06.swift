import AoCKit
import AoCShared
import Metal

/// Day 6 — Obscured Airfield (https://adventofcode.com/2026/day/6)
///
/// The instruction manual lists, for each light, the lights it is wired to; together the wires
/// form a square grid. Part 1 wants the light exactly in the middle of the grid; part 2 places the
/// grid so lights 1, 2 and 3 land on given coordinates, and asks where light 2026 ends up.
///
/// The middle is the one light the same distance from all four corners (the only lights with two
/// wires), so one GPU threadgroup floods breadth first from the four corners at once
/// (`day06_flood`) and picks the light whose four distances agree. Two corners' distances also give
/// every light's row and column, so one thread (`day06_orient`) tries the grid's eight rotations
/// and flips against the anchors.
public final class Day06: Solution, Sendable {
    public static let id = PuzzleID.day(6)
    public static let title = "Obscured Airfield"
    public static let exampleInput: String? = """
        7-8
        6-9,8
        1-4,6
        5-7,6,2
        9-2,4
        3-1
        8-3
        """

    public static func algorithm(part: PuzzlePart) -> String? {
        part == .one
            ? """
            **Flood the grid from its four corners at once; the middle is where the four floods \
            meet at the same distance.**

            • **Parse** the manual into a compact adjacency list (CSR): each light's wires, both \
            ways, with the light IDs renumbered 0..<n.
            • **One threadgroup runs four breadth-first searches** (`day06_flood`). It first \
            finds the corners (the lights with two wires), then expands every search one ring \
            per round, with threadgroup barriers between rounds.
            • A light (r, c) in an n×n grid is r + c, r + (n−1−c), … wires from the corners; only \
            the middle has all four equal, so each thread checks its lights and the match \
            writes its ID.

            Cost: O(lights) per search, four searches, about n rounds.
            """
            : """
            **Give every light a row and column, then try the grid's eight orientations against \
            the three anchor lights.**

            • **The same flood** (`day06_flood`) gives each light its distance from every corner, \
            and notes where lights 1, 2, 3 and 2026 are.
            • **Coordinates from two corners** (`day06_orient`, one thread): with corner A at \
            (0, 0) and its neighbor corner B at (0, n−1), a light a wires from A and b from B \
            sits at row (a + b − (n−1)) / 2, column (a − b + (n−1)) / 2.
            • **Eight orientations** (swap the axes or not, mirror each axis or not): anchors 1 \
            and 2 fix the spacing and the offset, anchor 3 checks them. The one that fits \
            places light 2026.

            Cost: the flood, then 8 × 4 lights on one thread.
            """
    }

    let gpu: GPU
    /// Each light's original ID, by dense index.
    let ids: GPUBuffer<UInt32>
    /// CSR adjacency: light `v`'s neighbors are `neighbors[offsets[v]..<offsets[v + 1]]`.
    let offsets: GPUBuffer<UInt32>
    let neighbors: GPUBuffer<UInt32>
    /// Wires from each corner (`DAY06_CORNERS` rows of `ids.count`).
    let distance: GPUBuffer<UInt32>
    let result: GPUBuffer<Day06Result>
    private let floodPipeline: any MTLComputePipelineState
    private let orientPipeline: any MTLComputePipelineState

    public init(input: Input, gpu: GPU) throws {
        self.gpu = gpu
        let graph = try Self.parseGraph(input.text)

        ids = gpu.buffer(graph.ids, label: "ids")

        offsets = gpu.buffer(
            capacity: graph.ids.count + 1,
            of: UInt32.self,
            label: "offsets"
        ) { dst in
            var running: UInt32 = 0

            dst[0] = 0

            for (index, degree) in graph.degrees.enumerated() {
                running += UInt32(degree)
                dst[index + 1] = running
            }

            return graph.ids.count + 1
        }

        neighbors = gpu.buffer(
            capacity: max(graph.wireEndCount, 1),
            of: UInt32.self,
            label: "neighbors"
        ) { dst in
            var write = 0

            for light in graph.degrees.indices {
                let adj = graph.adjacent[light]

                for slot in 0..<Int(graph.degrees[light]) {
                    dst[write] = adj[slot]
                    write += 1
                }
            }

            return write
        }

        distance = gpu.buffer(
            uninitializedCount: Int(DAY06_CORNERS) * graph.ids.count,
            of: UInt32.self,
            label: "distance"
        )

        result = gpu.buffer(count: 1, of: Day06Result.self, label: "result")
        floodPipeline = try gpu.kernel("day06_flood")
        orientPipeline = try gpu.kernel("day06_orient")
    }

    private struct ParsedGraph {
        var ids: [UInt32] = []
        var adjacent: [SIMD4<UInt32>] = []
        var degrees: [UInt8] = []
        var wireEndCount = 0

        /// Direct lookup for typical AoC light IDs (< 4096) avoids dictionary hashing.
        private static let directLimit = 4096
        private var directIndex = [Int32](repeating: -1, count: directLimit)
        private var overflowIndex: [UInt32: Int] = [:]

        init(estimatedLights: Int) {
            ids.reserveCapacity(estimatedLights)
            adjacent.reserveCapacity(estimatedLights)
            degrees.reserveCapacity(estimatedLights)
        }

        mutating func index(of id: UInt32) -> Int {
            if id < UInt32(Self.directLimit) {
                let slot = Int(id)
                let existing = directIndex[slot]

                if existing >= 0 {
                    return Int(existing)
                }

                let created = ids.count

                directIndex[slot] = Int32(created)
                ids.append(id)
                adjacent.append(.zero)
                degrees.append(0)
                return created
            }

            if let existing = overflowIndex[id] {
                return existing
            }

            let created = ids.count

            overflowIndex[id] = created
            ids.append(id)
            adjacent.append(.zero)
            degrees.append(0)
            return created
        }

        mutating func addWire(_ from: UInt32, _ to: UInt32) throws {
            guard from != to else {
                throw SolutionError.malformedInput("self-wired light \(from)")
            }

            let a = index(of: from)
            let b = index(of: to)

            try insertNeighbor(UInt32(b), into: a)
            try insertNeighbor(UInt32(a), into: b)
        }

        private mutating func insertNeighbor(_ neighbor: UInt32, into light: Int) throws {
            let count = Int(degrees[light])

            for slot in 0..<count where adjacent[light][slot] == neighbor {
                return
            }

            guard count < 4 else {
                throw SolutionError.malformedInput(
                    "a light with fewer than two or more than four wires"
                )
            }

            adjacent[light][count] = neighbor
            degrees[light] = UInt8(count + 1)
            wireEndCount += 1
        }
    }

    /// Parses `a-b,c,...` lines directly from UTF-8 bytes into dense IDs and inline 4-neighbor slots.
    private static func parseGraph(_ text: String) throws -> ParsedGraph {
        let utf8 = text.utf8
        var graph = ParsedGraph(estimatedLights: max(utf8.count / 12, 16))
        var cursor = utf8.startIndex
        let end = utf8.endIndex

        while cursor < end {
            skipHorizontalSpace(&cursor, end: end, in: utf8)

            if cursor == end {
                break
            }

            if utf8[cursor] == UInt8(ascii: "\n") || utf8[cursor] == UInt8(ascii: "\r") {
                utf8.formIndex(after: &cursor)
                continue
            }

            try parseLine(&cursor, end: end, in: utf8, into: &graph)
        }

        guard graph.wireEndCount > 0 else {
            throw SolutionError.malformedInput("no wires")
        }

        guard graph.ids.count >= 4 else {
            throw SolutionError.malformedInput("too few lights for a grid")
        }

        guard graph.degrees.allSatisfy({ $0 >= 2 }) else {
            throw SolutionError.malformedInput(
                "a light with fewer than two or more than four wires"
            )
        }

        return graph
    }

    private static func parseLine(
        _ cursor: inout String.UTF8View.Index,
        end: String.UTF8View.Index,
        in utf8: String.UTF8View,
        into graph: inout ParsedGraph
    ) throws {
        let from = try parseID(&cursor, end: end, in: utf8)

        skipHorizontalSpace(&cursor, end: end, in: utf8)

        guard cursor < end, utf8[cursor] == UInt8(ascii: "-") else {
            throw SolutionError.malformedInput("missing '-' in wire line")
        }

        utf8.formIndex(after: &cursor)

        while true {
            skipHorizontalSpace(&cursor, end: end, in: utf8)
            let to = try parseID(&cursor, end: end, in: utf8)

            try graph.addWire(from, to)
            skipHorizontalSpace(&cursor, end: end, in: utf8)

            guard cursor < end, utf8[cursor] == UInt8(ascii: ",") else {
                break
            }

            utf8.formIndex(after: &cursor)
        }

        if cursor < end {
            guard utf8[cursor] == UInt8(ascii: "\n") || utf8[cursor] == UInt8(ascii: "\r") else {
                throw SolutionError.malformedInput(
                    "unexpected '\(Character(Unicode.Scalar(utf8[cursor])))' in wire line"
                )
            }

            utf8.formIndex(after: &cursor)
        }
    }

    private static func skipHorizontalSpace(
        _ cursor: inout String.UTF8View.Index,
        end: String.UTF8View.Index,
        in utf8: String.UTF8View
    ) {
        while cursor < end, utf8[cursor] == UInt8(ascii: " ") || utf8[cursor] == UInt8(ascii: "\t")
        {
            utf8.formIndex(after: &cursor)
        }
    }

    private static func parseID(
        _ cursor: inout String.UTF8View.Index,
        end: String.UTF8View.Index,
        in utf8: String.UTF8View
    ) throws -> UInt32 {
        var value: UInt64 = 0
        var digits = 0

        while cursor < end, Parse.isDigit(utf8[cursor]) {
            value = value * 10 + UInt64(utf8[cursor] - UInt8(ascii: "0"))

            guard value <= UInt64(UInt32.max) else {
                throw SolutionError.malformedInput("light ID overflows UInt32")
            }

            digits += 1
            utf8.formIndex(after: &cursor)
        }

        guard digits > 0 else {
            throw SolutionError.malformedInput("expected light ID")
        }

        return UInt32(value)
    }

    public func part1() throws -> String {
        result.clear()
        var params = Day06Params()

        params.lightCount = UInt32(ids.count)

        try gpu.run("Day06 part 1") { encoder in
            // Exactly one threadgroup: the search's rounds are separated by threadgroup barriers.
            encoder.dispatch(
                floodPipeline,
                count: floodPipeline.maxTotalThreadsPerThreadgroup,
                .buffer(offsets),
                .buffer(neighbors),
                .buffer(ids),
                .buffer(distance),
                .buffer(result),
                .value(params)
            )
        }

        guard result[0].part1.cornerCount == UInt32(DAY06_CORNERS), result[0].part1.middleCount == 1
        else {
            throw SolutionError.malformedInput("not a square grid with one middle light")
        }

        return "\(result[0].part1.middle)"
    }

    /// Part 2's question: light 2026, once lights 1, 2 and 3 are on these coordinates.
    static let target: UInt32 = 2026

    static let anchors: [(id: UInt32, x: Int32, y: Int32)] = [
        (1, 47, 30), (2, 29, 59), (3, 56, 35),
    ]

    /// The puzzle text's own part 2 example, for the example input.
    static let exampleTarget: UInt32 = 7

    static let exampleAnchors: [(id: UInt32, x: Int32, y: Int32)] = [
        (1, 11, 20), (2, 10, 22), (3, 12, 20),
    ]

    public func part2() throws -> String {
        try locate(Self.target, anchors: Self.anchors)
    }

    /// Where light `target` goes once the grid is turned so each anchor `(id, x, y)` lands on (x, y).
    func locate(_ target: UInt32, anchors: [(id: UInt32, x: Int32, y: Int32)]) throws -> String {
        guard anchors.count == Int(DAY06_ANCHORS) else {
            throw SolutionError.malformedInput("three anchors")
        }

        result.clear()

        let params = Day06Params(
            lightCount: UInt32(ids.count),
            target: target,
            anchor: (anchors[0].id, anchors[1].id, anchors[2].id),
            anchorX: (anchors[0].x, anchors[1].x, anchors[2].x),
            anchorY: (anchors[0].y, anchors[1].y, anchors[2].y)
        )

        try gpu.run("Day06 part 2") { encoder in
            encoder.dispatch(
                floodPipeline,
                count: floodPipeline.maxTotalThreadsPerThreadgroup,
                .buffer(offsets),
                .buffer(neighbors),
                .buffer(ids),
                .buffer(distance),
                .buffer(result),
                .value(params)
            )

            encoder.dispatch(
                orientPipeline,
                count: 1,
                .buffer(distance),
                .buffer(result),
                .value(params)
            )
        }

        let decoded = result[0]

        guard decoded.part1.cornerCount == UInt32(DAY06_CORNERS) else {
            throw SolutionError.malformedInput("not a square grid")
        }

        guard decoded.part2.foundCount == UInt32(DAY06_ANCHORS) + 1 else {
            throw SolutionError.malformedInput("an anchor or light \(target) is missing")
        }

        guard decoded.part2.fitCount > 0, decoded.part2.ambiguous == 0 else {
            throw SolutionError.malformedInput("no single way to place the grid on the anchors")
        }

        return "\(decoded.part2.x),\(decoded.part2.y)"
    }
}
