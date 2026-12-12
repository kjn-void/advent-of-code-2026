import AoCKit
import AoCRender
import AoCShared
import Testing

@testable import Solutions

@Suite("Day 11 — Sprawling Warehouse", .requiresGPU)
struct Day11Tests {
    /// Every example from the puzzle text, with the answers it states. Use `part1:` / `part2:`
    /// only for the parts an example applies to (part 2 often has its own example).
    static let examples = [
        Example(
            "example",
            part1: "3545",
            part2: "40",
            Day11.exampleInput ?? ""
        )
    ]

    @Test(arguments: examples)
    func example(_ example: Example) throws {
        try check(Day11.self, example)
    }

    @Test(.enabled(if: hasRealInput(Day11.id), "input/2026/day11.txt not downloaded"))
    func puzzleInput() throws {
        let input = try #require(realInput(Day11.id))
        let solution = try Day11(input: input, gpu: .shared)

        #expect(try solution.part1() == "8326563")
        #expect(try solution.part2() == "133540831879376")
    }

    /// Short random programs that stay within a few hundred of 2026, so every location ID that
    /// can end there can be tried.
    @Test(.tags(.cpuReference), arguments: 0..<60)
    func matchesBruteForce(seed: Int) throws {
        // A linear congruential generator, so a failing program can be run again.
        var state = UInt64(seed) &* 0x9E37_79B9_7F4A_7C15 | 1

        func random(below bound: Int) -> Int {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Int((state >> 33) % UInt64(bound))
        }

        let program = (0..<14)
            .map { _ in
                let nudge = random(below: 61) - 30
                let body = random(below: 2) == 0 ? "acc + \(nudge)" : "\(4052 + nudge) - acc"
                let limit = 2026 + random(below: 61) - 30
                let condition = ["", " if acc < \(limit)", " if acc > \(limit)"][random(below: 3)]

                return "acc = \(body)\(condition)"
            }
            .joined(separator: "\n")

        let solution = try Day11(input: Input(program), gpu: .shared)
        let instructions = solution.program.array
        // Each instruction moves the distance to 2026 by at most 30.
        let reach = Int64(14 * 30)
        let starts = (2026 - reach...2026 + reach).filter { Self.run(instructions, on: $0) == 2026 }

        #expect(try solution.part1() == "\(Self.run(instructions, on: 2026))", "\(program)")
        #expect(try solution.part2() == "\(starts.count)", "\(program)")
    }

    @Test @MainActor func sceneRendersEveryPhase() throws {
        let renderer = try Renderer(gpu: .shared)

        for example in Self.examples {
            let scene = try Day11.makeScene(input: Input(example.input), gpu: .shared)

            try renderer.checkFrames(scene) { steps in
                [0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.999].map { $0 * steps }
            }

            for part in PuzzlePart.allCases {
                let expected = try #require(part == .one ? example.part1 : example.part2)
                let finale = scene.caption(step: scene.stepCount(part: part) - 1, part: part)

                #expect(finale.split(separator: " ").contains(Substring(expected)))
            }
        }
    }

    /// The visualization replays the program on the CPU; it has to agree with the kernels.
    @Test func replayMatchesKernels() throws {
        try checkReplay(Input(Day11.exampleInput!))
    }

    @Test(.enabled(if: hasRealInput(Day11.id), "input/2026/day11.txt not downloaded"))
    func replayMatchesKernelsOnPuzzleInput() throws {
        try checkReplay(try #require(realInput(Day11.id)))
    }

    private func checkReplay(_ input: Input) throws {
        let solution = try Day11(input: input, gpu: .shared)
        let replay = Day11Replay(program: solution.program.array, item: Day11.item)
        let stacks = try #require(replay.stacks.last)

        #expect("\(replay.accumulators.last ?? 0)" == (try solution.part1()))
        #expect("\(stacks.counts(at: [Day11.item])[0])" == (try solution.part2()))
    }

    /// Every location ID that ends at 2026 stays on the colored part of the strip, and is counted
    /// on the pieces drawn under it.
    @Test func replayKeepsEveryStart() throws {
        let solution = try Day11(input: Input(Day11.exampleInput!), gpu: .shared)
        let program = solution.program.array
        let replay = Day11Replay(program: program, item: Day11.item)
        let starts = (-20_000...20_000).filter { Self.run(program, on: $0) == Day11.item }

        #expect(starts.count == 40)

        for (state, live) in replay.live.enumerated() {
            var here: [Int64: Int64] = [:]

            for start in starts {
                let acc = Self.run(Array(program.prefix(state)), on: start)

                here[acc, default: 0] += 1
                #expect(live.contains(acc), "start \(start) before line \(state + 1)")
            }

            for (acc, count) in here {
                #expect(replay.stacks[state].counts(at: [acc])[0] >= count)
            }
        }
    }

    /// The camera must not jump, neither within a line nor between two.
    @Test(.enabled(if: hasRealInput(Day11.id), "input/2026/day11.txt not downloaded"))
    func paperViewIsContinuous() throws {
        let input = try #require(realInput(Day11.id))
        let solution = try Day11(input: input, gpu: .shared)
        let replay = Day11Replay(program: solution.program.array, item: Day11.item)
        let paper = Day11Paper(replay: replay)

        for line in replay.program.indices {
            let start = Float(Day11Moment.leadIn + line)

            for seam in [start + 0.70, start + 1] {
                let views = [seam - 0.0001, seam + 0.0001]
                    .map {
                        paper.view(at: Day11Moment(time: $0, lines: replay.program.count))
                    }

                let jump = abs(views[1].center - views[0].center) * views[0].scale

                #expect(jump < 0.5, "line \(line + 1) at \(seam): \(jump)")
                #expect(abs(views[1].scale / views[0].scale - 1) < 0.01, "line \(line + 1)")
            }
        }
    }

    @Test func tickSpacings() {
        #expect(Day11Stage.tickSpacing(for: 0.3) == 1)
        #expect(Day11Stage.tickSpacing(for: 1) == 1)
        #expect(Day11Stage.tickSpacing(for: 3.8) == 5)
        #expect(Day11Stage.tickSpacing(for: 10) == 10)
        #expect(Day11Stage.tickSpacing(for: 1.2e13) == 20_000_000_000_000)
        #expect(Day11Replay.short(-50_000_000_000_000) == "-50T")
        #expect(Day11Replay.short(8_326_563) == "8,326,563")
    }

    private static func run(_ program: [Day11Instruction], on item: Int64) -> Int64 {
        program.reduce(item) { acc, line in
            switch line.condition {
            case UInt32(DAY11_IF_LESS) where acc >= line.limit: acc
            case UInt32(DAY11_IF_MORE) where acc <= line.limit: acc
            default: Int64(line.sign) * acc + line.operand
            }
        }
    }
}
