import AoCKit
import AoCRender
import CoreGraphics
import Foundation
import Testing

@testable import Solutions

@Suite("Day 9 — Peaceful Parlor", .requiresGPU)
struct Day09Tests {
    /// Every example from the puzzle text, with the print times it states.
    static let examples = [
        Example(
            "first",
            part1: "290521",
            part2: "662985",
            """
            ...#..
            ......
            F...F.
            L..7..
            ......
            ...#..
            """
        ),
        Example("intact", part1: "50104", part2: "50104", "F-7\n|#|\nL-J"),
        Example("larger", part1: "1853455", part2: "2663193", Day09.exampleInput!),
    ]

    @Test(arguments: examples)
    func example(_ example: Example) throws {
        try check(Day09.self, example)
    }

    static let shapes = Array("|-F7LJ".utf8)

    /// Up, right, down, left for each shape.
    static let connects: [[Bool]] = [
        [true, false, true, false], [false, true, false, true], [false, true, true, false],
        [false, false, true, true], [true, true, false, false], [true, false, false, true],
    ]

    static let steps = [(-1, 0), (0, 1), (1, 0), (0, -1)]

    /// The shapes each tile can still be after applying the puzzle's rules one whole sweep at a
    /// time on the CPU. Obstructions have none.
    static func referenceOptions(_ rows: [[UInt8]]) -> [[Set<Int>]] {
        let height = rows.count
        let width = rows[0].count

        func isTrace(_ y: Int, _ x: Int) -> Bool {
            y >= 0 && x >= 0 && y < height && x < width && rows[y][x] != UInt8(ascii: "#")
        }

        var options = rows.map { row in
            row.map { tile in
                tile == UInt8(ascii: "#")
                    ? [] : shapes.firstIndex(of: tile).map { [$0] } ?? Set(0..<6)
            }
        }

        var changed = true

        while changed {
            let previous = options

            for y in 0..<height {
                for x in 0..<width where isTrace(y, x) {
                    options[y][x] = previous[y][x]
                        .filter { shape in
                            (0..<4)
                                .allSatisfy { side in
                                    let (ny, nx) = (y + steps[side].0, x + steps[side].1)

                                    guard isTrace(ny, nx) else {
                                        return !connects[shape][side]
                                    }

                                    return previous[ny][nx]
                                        .contains {
                                            connects[$0][(side + 2) % 4] == connects[shape][side]
                                        }
                                }
                        }
                }
            }

            changed = options != previous
        }

        return options
    }

    /// Part 1 on the CPU. Nil if a trace runs out of shapes.
    static func referencePrintTime(_ rows: [[UInt8]]) -> UInt64? {
        let printTimes: [UInt64] = [2, 3, 5, 7, 11, 13]
        let options = referenceOptions(rows)
        var total: UInt64 = 0

        for (y, row) in rows.enumerated() {
            for (x, tile) in row.enumerated() where tile != UInt8(ascii: "#") {
                guard let shape = options[y][x].first else {
                    return nil
                }

                if options[y][x].count == 1 {
                    total += printTimes[shape] * UInt64(1 + y + 1000 * x)
                }
            }
        }

        return total
    }

    /// A solvable board (see `LoopBoard`) with a random share of its traces damaged, the undamaged
    /// board, and whether that is a single loop.
    static func solvableBoard(
        _ random: inout SplitMix64
    ) -> (rows: [[UInt8]], intact: [[UInt8]], singleLoop: Bool) {
        var board = LoopBoard(&random)

        board.mergeLoops(&random)
        let intact = board.tiles()
        let damage = random.next() % 100

        let rows = intact.map { row in
            row.map { tile in
                tile != UInt8(ascii: "#") && random.next() % 100 < damage ? UInt8(ascii: ".") : tile
            }
        }

        return (rows, intact, board.loopCount == 1)
    }

    /// Random tiles: almost always a trace that runs out of shapes.
    static func randomBoard(_ random: inout SplitMix64) -> [[UInt8]] {
        let width = 1 + Int(random.next() % 40)
        let height = 1 + Int(random.next() % 40)
        let palette = Array("....................##|-F7LJ".utf8)

        return (0..<height)
            .map { _ in
                (0..<width).map { _ in palette[Int(random.next() % UInt64(palette.count))] }
            }
    }

    static func text(_ rows: [[UInt8]]) -> String {
        rows.map { String(bytes: $0, encoding: .ascii) ?? "" }.joined(separator: "\n")
    }

    /// Solvable and contradictory boards against the CPU rules.
    @Test(arguments: 0..<60)
    func matchesTheCPUReference(seed: Int) throws {
        var random = SplitMix64(seed: UInt64(seed))
        let rows =
            seed.isMultiple(of: 3) ? Self.randomBoard(&random) : Self.solvableBoard(&random).rows
        let solution = try Day09(input: Input(Self.text(rows)), gpu: .shared)
        let expected = Self.referencePrintTime(rows)

        if !seed.isMultiple(of: 3) {
            #expect(expected != nil, "a generated board must be solvable\n\(Self.text(rows))")
        }

        if let expected {
            #expect(try solution.part1() == "\(expected)", "\n\(Self.text(rows))")
        } else {
            #expect(throws: SolutionError.self, "\n\(Self.text(rows))") { try solution.part1() }
            #expect(throws: SolutionError.self, "\n\(Self.text(rows))") { try solution.part2() }
        }
    }

    /// Part 2 on boards built as one loop: the undamaged board must come back as itself, and a
    /// damaged one either as that same loop or as "undecided", never as another loop.
    @Test(arguments: 0..<60)
    func findsTheSingleLoop(seed: Int) throws {
        var random = SplitMix64(seed: UInt64(1000 + seed))
        let board = Self.solvableBoard(&random)

        guard board.singleLoop else {
            return
        }

        let fullPrintTime = try #require(Self.referencePrintTime(board.intact))
        let intact = try Day09(input: Input(Self.text(board.intact)), gpu: .shared)

        #expect(try intact.part2() == "\(fullPrintTime)")

        let damaged = try Day09(input: Input(Self.text(board.rows)), gpu: .shared)

        if let found = try? damaged.part2() {
            #expect(found == "\(fullPrintTime)", "\n\(Self.text(board.rows))")
        }
    }

    /// The scene replays the deduction on the CPU and refuses to load unless the replay lands on
    /// the GPU's answers, so building it is the check.
    @Test(arguments: examples)
    func sceneReplaysTheExample(_ example: Example) throws {
        let solution = try Day09(input: Input(example.input), gpu: .shared)
        let scene = try Day09Scene(solution: solution)

        #expect(scene.replay.loop != nil)
    }

    /// The same on generated boards, including damaged ones the loop rules leave undecided.
    @Test(arguments: 0..<30)
    func sceneReplaysGeneratedBoards(seed: Int) throws {
        var random = SplitMix64(seed: UInt64(2000 + seed))
        let board = Self.solvableBoard(&random)
        let solution = try Day09(input: Input(Self.text(board.rows)), gpu: .shared)
        let scene = try Day09Scene(solution: solution)

        #expect((scene.replay.loop != nil) == ((try? solution.part2()) != nil))
    }

    @Test @MainActor func sceneRendersEveryPhase() throws {
        let renderer = try Renderer(gpu: .shared)

        for example in Self.examples {
            let scene = try Day09.makeScene(input: Input(example.input), gpu: .shared)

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

    /// A board of two loops has no single loop through every trace.
    @Test func rejectsTwoLoops() throws {
        let solution = try Day09(input: Input("F7F7\nLJLJ"), gpu: .shared)

        #expect(throws: SolutionError.self) { try solution.part2() }
    }

    @Test func rejectsMalformedInput() {
        for bad in ["", "..\n...", "..x\n...", "F-7\n|#|\nL-J\n.S."] {
            #expect(throws: SolutionError.self, "\(bad)") {
                _ = try Day09(input: Input(bad), gpu: .shared)
            }
        }
    }
}

/// Every trace connected in two directions: 2×2 loops, some blocks turned into obstructions, then
/// merged by swapping two parallel edges of different loops (which keeps every degree at two).
private struct LoopBoard {
    let width: Int
    let height: Int
    /// right[y][x]: (x, y) connects to (x + 1, y). down[y][x]: (x, y) connects to (x, y + 1).
    var right: [[Bool]]
    var down: [[Bool]]
    var blocked: [[Bool]]
    /// Union-find over cells: the loop each cell is on.
    var loopOf: [Int]

    init(_ random: inout SplitMix64) {
        width = 2 * (1 + Int(random.next() % 20))
        height = 2 * (1 + Int(random.next() % 20))
        right = Array(repeating: Array(repeating: false, count: width), count: height)
        down = right
        blocked = right
        loopOf = Array(0..<(width * height))
        let block = [(0, 0), (0, 1), (1, 0), (1, 1)]

        for y in stride(from: 0, to: height, by: 2) {
            for x in stride(from: 0, to: width, by: 2) {
                if random.next().isMultiple(of: 8) {
                    for (dy, dx) in block {
                        blocked[y + dy][x + dx] = true
                    }
                } else {
                    // A 2×2 loop: all four edges of the square.
                    (right[y][x], right[y + 1][x]) = (true, true)
                    (down[y][x], down[y][x + 1]) = (true, true)

                    for (dy, dx) in block {
                        loopOf[(y + dy) * width + x + dx] = y * width + x
                    }
                }
            }
        }
    }

    /// Sets the unit square at (x, y) to its two horizontal edges or its two vertical ones.
    private mutating func setSquare(_ x: Int, _ y: Int, horizontal: Bool) {
        (right[y][x], right[y + 1][x]) = (horizontal, horizontal)
        (down[y][x], down[y][x + 1]) = (!horizontal, !horizontal)
    }

    mutating func find(_ cell: Int) -> Int {
        var cell = cell

        while loopOf[cell] != cell {
            (cell, loopOf[cell]) = (loopOf[cell], loopOf[loopOf[cell]])
        }

        return cell
    }

    mutating func mergeLoops(_ random: inout SplitMix64) {
        guard width > 1, height > 1 else {
            return
        }

        for _ in 0..<(4 * width * height) {
            let x = Int(random.next() % UInt64(width - 1))
            let y = Int(random.next() % UInt64(height - 1))

            tryMergeSquare(x: x, y: y)
        }
    }

    private mutating func tryMergeSquare(x: Int, y: Int) {
        let horizontal = hasParallelHorizontal(x: x, y: y)
        let vertical = hasParallelVertical(x: x, y: y)

        guard horizontal || vertical else {
            return
        }

        let first = find(y * width + x)
        let second = find(horizontal ? (y + 1) * width + x : y * width + x + 1)

        guard first != second else {
            return
        }

        setSquare(x, y, horizontal: vertical)
        loopOf[first] = second
    }

    private func hasParallelHorizontal(x: Int, y: Int) -> Bool {
        right[y][x] && right[y + 1][x] && !down[y][x] && !down[y][x + 1]
    }

    private func hasParallelVertical(x: Int, y: Int) -> Bool {
        down[y][x] && down[y][x + 1] && !right[y][x] && !right[y + 1][x]
    }

    var loopCount: Int {
        mutating get {
            var loops = Set<Int>()

            for cell in 0..<(width * height) where !blocked[cell / width][cell % width] {
                loops.insert(find(cell))
            }

            return loops.count
        }
    }

    func tiles() -> [[UInt8]] {
        (0..<height)
            .map { y in
                (0..<width)
                    .map { x in
                        guard !blocked[y][x] else {
                            return UInt8(ascii: "#")
                        }

                        let sides = [
                            y > 0 && down[y - 1][x], right[y][x], down[y][x],
                            x > 0 && right[y][x - 1],
                        ]

                        let shape = Day09Tests.connects.firstIndex(of: sides) ?? 0

                        return Day09Tests.shapes[shape]
                    }
            }
    }
}
