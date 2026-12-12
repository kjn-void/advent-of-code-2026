import AoCKit
import Testing

@testable import Solutions

@Suite("Day 12 — Unfathomable Workshop", .requiresGPU)
struct Day12Tests {
    /// Every example from the puzzle text, with the answers it states. There is no part 2.
    static let examples = [
        Example("example", part1: "19472200", Day12.exampleInput ?? "")
    ]

    @Test(arguments: examples)
    func example(_ example: Example) throws {
        try check(Day12.self, example)
    }

    /// The puzzle's first map: room T deployed recursively once, then every room mundane.
    @Test func exampleWithoutExpansions() throws {
        let solution = try Day12(input: Input(Day12.exampleInput!), gpu: .shared, expansions: 0)

        #expect(try solution.part1() == "40")
    }

    /// The GPU's four-door tables against a BFS over every cell of the expanded map.
    @Test(.tags(.cpuReference), arguments: 0...2)
    func matchesWalkingEveryCell(expansions: Int) throws {
        let text = Day12.exampleInput!
        let solution = try Day12(input: Input(text), gpu: .shared, expansions: expansions)

        #expect(
            try solution.part1() == Self.walkAcross(text, expansions: expansions).map(String.init)
        )
    }

    @Test(.enabled(if: hasRealInput(Day12.id), "input/2026/day12.txt not downloaded"))
    func realInputMatchesWalkingEveryCell() throws {
        let input = try #require(realInput(Day12.id))
        let solution = try Day12(input: input, gpu: .shared, expansions: 0)

        #expect(try solution.part1() == Self.walkAcross(input.text, expansions: 0).map(String.init))
    }

    /// A room open in every direction makes the doors off the middle of a block's side matter,
    /// which the four-door tables cannot follow: the solution must refuse it, not answer wrongly.
    @Test func refusesSideDoorsThatLeadSomewhere() throws {
        let crossroads = """
            Room "T":

            TTT
            TTT
            TTT

            #.#
            ...
            #.#
            """

        let solution = try Day12(input: Input(crossroads), gpu: .shared, expansions: 1)

        #expect(throws: SolutionError.self) {
            try solution.part1()
        }
    }

    @Test(arguments: [
        "Room \"t\":\n\nt\n\n#.#\n...\n#.#\n",
        "Room \"T\":\n\nX\n\n#.#\n...\n#.#\n",
        "Room \"T\":\n\nT\n\n.##\n...\n#.#\n",
        "Room \"T\":\n\nTT\nTT\n\n#.#\n...\n#.#\n",
        "Room \"T\":\n\nT\n",
        "",
    ])
    func rejectsMalformedInput(_ text: String) {
        #expect(throws: SolutionError.self) {
            _ = try Day12(input: Input(text), gpu: .shared)
        }
    }

    @Test func hasNoPartTwo() throws {
        let input = Input(Day12.exampleInput!)
        let report = try Runner.solve(Day12.self, input: input, gpu: .shared)
        let result = try #require(report.parts[.one])

        #expect(Day12.supportedParts == [.one])
        #expect(try result.answer.get() == "19472200")
        #expect(report.parts[.two] == nil)
    }

    // MARK: - CPU reference

    /// Rooms by name: the recursive diagram, then the mundane one.
    static func rooms(_ text: String) -> [Character: (layout: [[Character]], floor: [[Character]])]
    {
        let blocks = text.split(separator: "\n", omittingEmptySubsequences: false)
            .split(whereSeparator: \.isEmpty)
            .map { $0.map(Array.init) }

        var rooms: [Character: (layout: [[Character]], floor: [[Character]])] = [:]

        for start in stride(from: 0, to: blocks.count, by: 3) {
            rooms[blocks[start][0][6]] = (blocks[start + 1], blocks[start + 2])
        }

        return rooms
    }

    /// The map of room names after `expansions` recursive expansions of room T's diagram.
    static func expand(
        _ rooms: [Character: (layout: [[Character]], floor: [[Character]])],
        expansions: Int
    )
        -> [[Character]]
    {
        var map = rooms["T"]!.layout
        let side = map.count

        for _ in 0..<expansions {
            map = map.flatMap { row in
                (0..<side)
                    .map { inner in
                        row.flatMap { rooms[$0]!.layout[inner] }
                    }
            }
        }

        return map
    }

    /// Every room of `map` deployed in mundane mode.
    static func deploy(
        _ rooms: [Character: (layout: [[Character]], floor: [[Character]])],
        _ map: [[Character]]
    )
        -> [[Bool]]
    {
        let side = rooms["T"]!.floor.count

        return map.flatMap { row in
            (0..<side)
                .map { inner in
                    row.flatMap { rooms[$0]!.floor[inner].map { $0 == "." } }
                }
        }
    }

    /// Fewest steps from any empty cell in the leftmost column to any in the rightmost, by BFS.
    static func walkAcross(_ text: String, expansions: Int) -> Int? {
        let rooms = rooms(text)
        let open = deploy(rooms, expand(rooms, expansions: expansions))
        let side = open.count
        var steps = [[Int]](repeating: [Int](repeating: -1, count: side), count: side)
        var queue = (0..<side).filter { open[$0][0] }.map { (row: $0, column: 0) }

        for start in queue {
            steps[start.row][0] = 0
        }

        var head = 0

        while head < queue.count {
            let (row, column) = queue[head]

            head += 1

            if column == side - 1 {
                return steps[row][column]
            }

            for (nextRow, nextColumn) in [
                (row - 1, column), (row + 1, column), (row, column - 1), (row, column + 1),
            ]

            where open.indices.contains(nextRow) && open.indices.contains(nextColumn)
                && open[nextRow][nextColumn] && steps[nextRow][nextColumn] < 0
            {
                steps[nextRow][nextColumn] = steps[row][column] + 1
                queue.append((nextRow, nextColumn))
            }
        }

        return nil
    }
}
