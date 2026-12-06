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

    public static func algorithm(part: Int) -> String? {
        part == 1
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
            (0, 0) and its neighbour corner B at (0, n−1), a light a wires from A and b from B \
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
    /// CSR adjacency: light `v`'s neighbours are `neighbors[offsets[v]..<offsets[v + 1]]`.
    let offsets: GPUBuffer<UInt32>
    let neighbors: GPUBuffer<UInt32>
    /// Wires from each corner (`DAY06_CORNERS` rows of `ids.count`).
    let distance: GPUBuffer<UInt32>
    let result: GPUBuffer<Day06Result>
    private let floodPipeline: any MTLComputePipelineState
    private let orientPipeline: any MTLComputePipelineState

    public init(input: Input, gpu: GPU) throws {
        self.gpu = gpu
        let wires = try Self.parse(input.text)
        var index: [Int: Int] = [:]
        var lightIDs: [UInt32] = []
        func light(_ id: Int) -> Int {
            if let known = index[id] {
                return known
            }
            index[id] = lightIDs.count
            lightIDs.append(UInt32(id))
            return lightIDs.count - 1
        }
        var adjacent: [Set<Int>] = []
        for (from, to) in wires {
            let a = light(from)
            let b = light(to)
            while adjacent.count < lightIDs.count { adjacent.append([]) }
            adjacent[a].insert(b)
            adjacent[b].insert(a)
        }
        guard lightIDs.count >= 4 else {
            throw SolutionError.malformedInput("too few lights for a grid")
        }
        guard adjacent.allSatisfy({ (2...4).contains($0.count) }) else {
            throw SolutionError.malformedInput(
                "a light with fewer than two or more than four wires"
            )
        }
        var starts: [UInt32] = [0]
        var flat: [UInt32] = []
        for wired in adjacent {
            flat += wired.sorted().map(UInt32.init)
            starts.append(UInt32(flat.count))
        }
        ids = gpu.buffer(lightIDs, label: "ids")
        offsets = gpu.buffer(starts, label: "offsets")
        neighbors = gpu.buffer(flat, label: "neighbors")
        distance = gpu.buffer(
            count: Int(DAY06_CORNERS) * lightIDs.count,
            of: UInt32.self,
            label: "distance"
        )
        result = gpu.buffer(count: 1, of: Day06Result.self, label: "result")
        floodPipeline = try gpu.kernel("day06_flood")
        orientPipeline = try gpu.kernel("day06_orient")
    }

    /// Every `a-b,c,...` line as wires (a, b), (a, c), ...
    static func parse(_ text: String) throws -> [(Int, Int)] {
        var wires: [(Int, Int)] = []
        for line in text.split(whereSeparator: \.isNewline) where !line.allSatisfy(\.isWhitespace) {
            let parts = line.split(separator: "-", maxSplits: 1)
            guard parts.count == 2, let from = Int(parts[0].trimmingWhitespace()) else {
                throw SolutionError.malformedInput("bad line: \(line.prefix(30))")
            }
            for to in parts[1].split(separator: ",") {
                guard let to = Int(to.trimmingWhitespace()), to != from else {
                    throw SolutionError.malformedInput("bad line: \(line.prefix(30))")
                }
                wires.append((from, to))
            }
        }
        guard !wires.isEmpty else { throw SolutionError.malformedInput("no wires") }
        return wires
    }

    public func part1() throws -> String {
        result.clear()
        var params = Day06Params()
        params.lights = UInt32(ids.count)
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
        guard result[0].corners == UInt32(DAY06_CORNERS), result[0].matches == 1 else {
            throw SolutionError.malformedInput("not a square grid with one middle light")
        }
        return "\(result[0].middle)"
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
            lights: UInt32(ids.count),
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
        guard decoded.corners == UInt32(DAY06_CORNERS) else {
            throw SolutionError.malformedInput("not a square grid")
        }
        guard decoded.found == UInt32(DAY06_ANCHORS) + 1 else {
            throw SolutionError.malformedInput("an anchor or light \(target) is missing")
        }
        guard decoded.fits > 0, decoded.disagree == 0 else {
            throw SolutionError.malformedInput("no single way to place the grid on the anchors")
        }
        return "\(decoded.x),\(decoded.y)"
    }
}
