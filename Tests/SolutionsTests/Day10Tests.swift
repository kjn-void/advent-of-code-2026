import AoCKit
import AoCRender
import AoCShared
import CoreGraphics
import Testing

@testable import Solutions

@Suite("Day 10 — Icy Expanse", .requiresGPU)
struct Day10Tests {
    static let first = """
        ###################
        #@#...#@....#@....#
        #.#.#.#.###.#.#####
        #...#.#.#.#.#.#...#
        #.#####.#.#.#.#.#.#
        #....S#...#S#...#S#
        ###################
        """
    static let second = """
        #########################
        #@..#.#@....#@..#.#@....#
        #.###.#.#####.#.#.#####.#
        #.....#.#...#.#.#.#.#...#
        #####.#.#.###.###.#.#.###
        #....S#....S#....S#....S#
        #########################
        """
    static let third = """
        #########################
        #@..#...#@....#.#@......#
        #.#.#.#.#.#####.#.#.#####
        #.#...#.#.#.....#.#.....#
        #.#######.#.###.#.#####.#
        #...#...#.#...#.#.#...#.#
        #.#.#.###.###.#.#.###.#.#
        #.#....S#.....#S#...#..S#
        #########################
        """

    /// Every example from the puzzle text, with the answers it states.
    static let examples = [
        Example("first region", part1: "28", part2: "21", first),
        Example("second region", part1: "36", part2: "16", second),
        Example("third region", part1: "48", part2: "34", third),
        Example(
            "all three",
            part1: "48384",
            part2: "11424",
            [first, second, third].joined(separator: "\n\n")
        ),
    ]

    @Test(arguments: examples)
    func example(_ example: Example) throws {
        try check(Day10.self, example)
    }

    @Test(.enabled(if: hasRealInput(Day10.id), "input/2026/day10.txt not downloaded"))
    func puzzleInput() throws {
        let input = try #require(realInput(Day10.id))
        let solution = try Day10(input: input, gpu: .shared)

        #expect(try solution.part1() == "30958387200")
        #expect(try solution.part2() == "935861900")
    }

    /// Two robots in a dead-end corridor: the far one has to wait for the near one, at no cost.
    @Test func blockingIsFree() throws {
        let corridor = """
            #######
            #SS.@@#
            #######
            """
        let solution = try Day10(input: Input(corridor), gpu: .shared)

        #expect(try solution.part1() == "6")
        #expect(try solution.part1() == "\(try #require(Self.individualSearch(corridor)))")
    }

    /// Broadcast mode refuses robots that could bump into each other.
    @Test func broadcastNeedsSeparateCompartments() throws {
        let solution = try Day10(input: Input("#####\n#@S@#\n#S###\n#####"), gpu: .shared)

        #expect(throws: SolutionError.self) { try solution.part2() }
    }

    /// A lone robot walled off from its shelter must fail cleanly (not loop forever).
    @Test func unreachableSingleRobotThrows() throws {
        let walled = """
            #####
            #@#S#
            #####
            """
        let solution = try Day10(input: Input(walled), gpu: .shared)

        #expect(throws: SolutionError.self) { try solution.part1() }
        #expect(throws: SolutionError.self) { try solution.part2() }
    }

    /// A region with zero robots needs zero instructions (and does not crash on empty buffers).
    @Test func zeroRobotRegionSolvesToZero() throws {
        let solution = try Day10(input: Input("###\n#.#\n###"), gpu: .shared)

        #expect(try solution.part1() == "0")
        #expect(try solution.part2() == "0")
    }

    /// Reconstructed Part 1 and Part 2 paths land on shelters with the exact GPU lengths.
    @Test(arguments: examples)
    func replayMatchesGPUAnswers(_ example: Example) throws {
        let solution = try Day10(input: Input(example.input), gpu: .shared)
        let replay = try Day10Replay(solution: solution)

        #expect(replay.part1Answer == example.part1)
        #expect(replay.part2Answer == example.part2)

        for region in replay.regions {
            let p1Sum = region.part1Paths.reduce(0) { $0 + max($1.count - 1, 0) }

            #expect(p1Sum == region.part1Answer)
            #expect(region.part2Moves.count == region.part2Answer)

            for path in region.part2Paths {
                let endCell = Int(path[path.count - 1])

                #expect(replay.map[region.cellOffset + endCell] == UInt8(DAY10_SHELTER))
            }
        }
    }

    @Test @MainActor func sceneRendersEveryPhase() throws {
        let renderer = try Renderer(gpu: .shared)

        for example in Self.examples {
            let scene = try Day10.makeScene(input: Input(example.input), gpu: .shared)

            renderer.scene = scene
            renderer.playback.reset(for: scene)

            for part in PuzzlePart.allCases {
                renderer.playback.part = part
                let steps = Double(scene.stepCount(part: part))

                for fraction in [0, 0.15, 0.4, 0.65, 0.85, 0.999] {
                    renderer.playback.position = fraction * steps
                    #expect(!scene.caption(step: Int(fraction * steps), part: part).isEmpty)
                    #expect(try renderer.snapshot(width: 64, height: 36).width == 64)
                }
            }
        }
    }

    /// Random small regions: the GPU's assignment against a BFS over every robot's position at
    /// once, which does respect blocking.
    @Test(arguments: 0..<20)
    func assignmentMatchesSearch(seed: UInt64) throws {
        var random = Random(seed: seed)
        let region = Self.sharedRegion(&random)
        let solution = try Day10(input: Input(region), gpu: .shared)

        #expect(try solution.part1() == "\(try #require(Self.individualSearch(region)))")
    }

    /// Random walled-off compartments: the GPU's pruned broadcast search against a plain BFS over
    /// every robot's position at once.
    @Test(arguments: 0..<20)
    func broadcastMatchesSearch(seed: UInt64) throws {
        var random = Random(seed: seed)
        let region = Self.compartments(&random)
        let solution = try Day10(input: Input(region), gpu: .shared)

        #expect(try solution.part2() == "\(try #require(Self.broadcastSearch(region)))")
    }

    struct Random {
        var state: UInt64

        init(seed: UInt64) { state = seed &* 0x9E37_79B9_7F4A_7C15 | 1 }

        mutating func next(_ bound: Int) -> Int {
            state ^= state << 13
            state ^= state >> 7
            state ^= state << 17
            return Int(state % UInt64(bound))
        }
    }

    /// A 7x5 region with scattered walls and one to three robots that can reach each other.
    static func sharedRegion(_ random: inout Random) -> String {
        while true {
            var rows = box(width: 7, height: 5, &random)
            let robotCount = 1 + random.next(3)
            var free = openCells(rows)

            guard free.count >= 2 * robotCount else {
                continue
            }

            for mark in ["@", "S"] as [Character] {
                for _ in 0..<robotCount {
                    let (row, column) = free.remove(at: random.next(free.count))

                    rows[row][column] = mark
                }
            }

            let text = rows.map { String($0) }.joined(separator: "\n")

            if individualSearch(text) != nil {
                return text
            }
        }
    }

    /// One to four 5x5 compartments side by side, each with one robot and one shelter.
    static func compartments(_ random: inout Random) -> String {
        while true {
            let count = 1 + random.next(4)
            var joined = Array(repeating: [Character](), count: 5)

            for index in 0..<count {
                var rows = box(width: 5, height: 5, &random)

                while openCells(rows).count < 2 {
                    rows = box(width: 5, height: 5, &random)
                }

                var free = openCells(rows)

                for mark in ["@", "S"] as [Character] {
                    let (row, column) = free.remove(at: random.next(free.count))

                    rows[row][column] = mark
                }

                for row in rows.indices {
                    joined[row] += index == 0 ? rows[row][...] : rows[row].dropFirst()
                }
            }

            let text = joined.map { String($0) }.joined(separator: "\n")

            if broadcastSearch(text) != nil {
                return text
            }
        }
    }

    static func box(width: Int, height: Int, _ random: inout Random) -> [[Character]] {
        (0..<height)
            .map { row in
                (0..<width)
                    .map { column -> Character in
                        let edge =
                            row == 0 || column == 0 || row == height - 1 || column == width - 1

                        return edge || random.next(4) == 0 ? "#" : "."
                    }
            }
    }

    static func openCells(_ rows: [[Character]]) -> [(Int, Int)] {
        rows.indices.flatMap { row in
            rows[row].indices.filter { rows[row][$0] == "." }.map { (row, $0) }
        }
    }

    /// Walls, robots and shelters of a region, as cell indices.
    static func layout(
        _ text: String
    ) -> (width: Int, walls: Set<Int>, robots: [Int], shelters: Set<Int>) {
        let rows = text.split(separator: "\n").map(Array.init)
        let width = rows[0].count
        var walls = Set<Int>()
        var robots: [Int] = []
        var shelters = Set<Int>()

        for (row, line) in rows.enumerated() {
            for (column, character) in line.enumerated() {
                let cell = row * width + column

                switch character {
                case "#": walls.insert(cell)
                case "@": robots.append(cell)
                case "S": shelters.insert(cell)
                default: break
                }
            }
        }

        return (width, walls, robots, shelters)
    }

    /// Fewest single-robot instructions, by BFS over the set of robot positions, or nil.
    static func individualSearch(_ text: String) -> Int? {
        let (width, walls, robots, shelters) = layout(text)
        let done: ([Int]) -> Bool = { $0.allSatisfy(shelters.contains) }

        return search(from: robots.sorted(), done: done) { state in
            state.indices.flatMap { index in
                [1, -1, width, -width]
                    .compactMap { move -> [Int]? in
                        let cell = state[index] + move

                        guard !walls.contains(cell), !state.contains(cell) else {
                            return nil
                        }

                        var moved = state

                        moved[index] = cell
                        return moved.sorted()
                    }
            }
        }
    }

    /// Fewest broadcast instructions, by BFS over every robot's position at once, or nil.
    static func broadcastSearch(_ text: String) -> Int? {
        let (width, walls, robots, shelters) = layout(text)
        let done: ([Int]) -> Bool = { $0.allSatisfy(shelters.contains) }

        return search(from: robots, done: done) { state in
            [1, -1, width, -width]
                .map { move in
                    state.map { walls.contains($0 + move) ? $0 : $0 + move }
                }
        }
    }

    static func search(from start: [Int], done: ([Int]) -> Bool, next: ([Int]) -> [[Int]]) -> Int? {
        var seen: Set<[Int]> = [start]
        var frontier = [start]
        var steps = 0

        while !frontier.isEmpty {
            if frontier.contains(where: done) {
                return steps
            }

            frontier = frontier.flatMap(next).filter { seen.insert($0).inserted }
            steps += 1
        }

        return nil
    }
}
