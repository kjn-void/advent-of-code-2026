import AoCKit
import AoCRender
import CoreGraphics
import Testing

@testable import Solutions

@Suite("Day 4 — Perilous Pier", .requiresGPU)
struct Day04Tests {
    /// Every example from the puzzle text, with the answers it states.
    static let examples = [
        Example(
            "part 1 example",
            part1: "16",
            part2: nil,
            """
            rgbrgbrgbr
            ?rv
            o??v???y
            ??bg?v??
            ??b?????
            ???
            """
        ),
        Example(
            "part 2 example",
            part1: nil,
            part2: "16",
            """
            rro??
            ?g
            ?g???
            ??r?????
            ??g?
            ??
            yy?v?o
            ???v
            b?g??
            ?y??v?or
            ????r?o
            ??
            ?????
            ?r??v?r
            """
        ),
        Example("rgbrgbrgbr", part1: "3", part2: "3", "rgbrgbrgbr"),
        Example("?rv", part1: "2", part2: "2", "?rv"),
        Example("o??v???y", part1: "5", part2: "5", "o??v???y"),
        Example("??bg?v??", part1: "4", part2: "4", "??bg?v??"),
        Example("??b?????", part1: "1", part2: "1", "??b?????"),
        Example("???", part1: "1", part2: "1", "???"),
        Example("conflict through an unreadable color", part1: "3", part2: "3", "r?v"),
        Example("single color", part1: "1", part2: "1", "g"),
        Example("joined lines repeat", part1: "4", part2: "2", "rg\nrg"),
    ]

    @Test(arguments: examples)
    func example(_ example: Example) throws {
        try check(Day04.self, example)
    }

    @Test func rejectsMalformedInput() {
        #expect(throws: SolutionError.self) { _ = try Day04(input: "", gpu: .shared) }
        #expect(throws: SolutionError.self) { _ = try Day04(input: "rgx", gpu: .shared) }
    }

    @Test @MainActor func sceneRendersEveryPhase() throws {
        let renderer = try Renderer(gpu: .shared)

        let inputs = [
            Self.examples[0].input, "?", "r", "rg\nrg",
            "o??v???y\n" + String(repeating: "rgb?\n", count: 30),
        ]

        for text in inputs {
            let scene = try Day04.makeScene(input: Input(text), gpu: .shared)

            renderer.scene = scene
            renderer.playback.reset(for: scene)

            for part in PuzzlePart.allCases {
                renderer.playback.part = part
                let steps = Double(scene.stepCount(part: part))

                // Slide-in, trials, repaint, lift (or wrap, marks, fill), the middle and the finale.
                for position in [
                    0, 0.05, 0.3, 0.6, 0.85, 0.95, 0.5 * steps, steps - 4.5, steps - 2.5,
                    steps - 0.1,
                ]

                where position >= 0 {
                    renderer.playback.position = position
                    _ = scene.caption(step: Int(position), part: part)
                    #expect(try renderer.snapshot(width: 64, height: 36).width == 64)
                }
            }
        }
    }

    /// The time map visits every item once, in order, and ends where the finale starts.
    @Test func paceCoversEveryItem() {
        let pace = Pace([
            .init(items: 3, stepsPerItem: 3), .init(items: 0, stepsPerItem: 1),
            .init(items: 5, stepsPerItem: 0.25),
        ])

        #expect(pace.itemCount == 8)
        #expect(pace.itemSteps == 10.25)
        var seen: [Int] = []

        for k in 0..<41 {
            let time = Double(k) * 0.25

            guard let (index, progress) = pace.item(at: time) else {
                continue
            }

            #expect((0..<1).contains(progress))

            #expect(
                pace.start(of: index) <= time
                    && time < pace.start(of: index) + pace.stepsPerItem(index)
            )

            if seen.last != index {
                seen.append(index)
            }
        }

        #expect(seen == Array(0..<8))
        #expect(pace.item(at: 10.25) == nil)
    }

    /// The dock shows every barcode exactly once, telling ones first, and the scene's periods
    /// match the solver's total.
    @Test func sceneVisitsEveryBarcodeOnce() throws {
        let text = Self.examples[0].input
        let solution = try Day04(input: Input(text), gpu: .shared)

        let codes = text.split(separator: "\n")
            .map { line in
                line.map { UInt8(Array("?roygbv").firstIndex(of: $0)!) }
            }

        let periods = codes.map(Day04Scene.shortestPeriod)

        #expect(periods.reduce(0, +) == Int(try solution.part1()))
        let order = Day04Scene.visitOrder(codes, periods: periods)

        #expect(order.sorted() == Array(codes.indices))
        #expect(periods[order[0]] >= 4 && codes[order[0]].contains(0))
    }

    /// The GPU against a brute-force CPU reference on random barcodes, long ones included.
    @Test func matchesReferenceOnRandomBarcodes() throws {
        var random = SplitMix64(seed: 2026_04)
        let alphabet = Array("?roygbv")
        var lines: [String] = []

        for _ in 0..<2000 {
            let length = Int(random.next() % 40) + 1
            let period = Int(random.next() % UInt64(length)) + 1
            let pattern = (0..<period).map { _ in alphabet[Int(random.next() % 6) + 1] }

            // Mostly periodic, then blur some colors and break a few on purpose.
            lines.append(
                String(
                    (0..<length)
                        .map { i -> Character in
                            let roll = random.next() % 10

                            return roll < 4
                                ? "?"
                                : roll == 9 ? alphabet[Int(random.next() % 7)] : pattern[i % period]
                        }
                )
            )
        }

        let solution = try Day04(input: Input(lines.joined(separator: "\n")), gpu: .shared)

        #expect(try solution.part1() == "\(lines.map(Self.shortestPeriod).reduce(0, +))")

        // Part 2 on a joined prefix: unrelated lines joined are nearly aperiodic, the brute
        // force's quadratic worst case, so keep it short.
        let prefix = Array(lines.prefix(100))
        let joined = try Day04(input: Input(prefix.joined(separator: "\n")), gpu: .shared)

        #expect(try joined.part2() == "\(Self.shortestPeriod(prefix.joined()))")
    }

    /// Part 2 on long barcodes with a planted period, blurred by `?`, sometimes broken by one
    /// stray color, split into lines at random.
    @Test func findsPlantedPeriodsInJoinedBarcodes() throws {
        var random = SplitMix64(seed: 4_2026)
        let colors = Array("roygbv")

        for round in 0..<12 {
            let period = Int(random.next() % 400) + 1
            let length = period * (Int(random.next() % 6) + 2) + Int(random.next() % UInt64(period))
            let pattern = (0..<period).map { _ in colors[Int(random.next() % 6)] }
            var barcode = (0..<length)
                .map { random.next().isMultiple(of: 3) ? "?" : pattern[$0 % period] }

            if round.isMultiple(of: 3) {
                let at = Int(random.next() % UInt64(length))

                barcode[at] = colors[((colors.firstIndex(of: pattern[at % period]) ?? 0) + 1) % 6]
            }

            var text = ""

            for (i, color) in barcode.enumerated() {
                text.append(color)

                if i + 1 < barcode.count, random.next().isMultiple(of: 7) {
                    text.append("\n")
                }
            }

            let solution = try Day04(input: Input(text), gpu: .shared)

            #expect(
                try solution.part2() == "\(Self.shortestPeriod(String(barcode)))",
                "period \(period), length \(length)"
            )
        }
    }

    @Test(.enabled(if: hasRealInput(Day04.id), "input/2026/day04.txt not downloaded"))
    func matchesReferenceOnRealInput() throws {
        let input = try #require(realInput(Day04.id))
        let lines = input.lines.filter { !$0.isEmpty }.map(String.init)
        let solution = try Day04(input: input, gpu: .shared)

        #expect(try solution.part1() == "\(lines.map(Self.shortestPeriod).reduce(0, +))")
        #expect(try solution.part2() == "\(Self.shortestPeriod(lines.joined()))")
    }

    /// Part 2's race: every lane stops where a tape of `p` instructions first disagrees with the
    /// barcode, the smallest survivor is the solver's answer, and the timeline runs demo, race,
    /// best, done in order with each thread's head moving forward.
    @Test @MainActor func raceMatchesReference() throws {
        var random = SplitMix64(seed: 2026_0402)
        let alphabet = Array("?roygbv")
        let pattern = (0..<23).map { _ in alphabet[Int(random.next() % 6) + 1] }

        let joined = String(
            (0..<400)
                .map { i -> Character in random.next().isMultiple(of: 3) ? pattern[i % 23] : "?" }
        )

        for text in [Self.examples[0].input, joined] {
            let colors = Array(text.filter { $0 != "\n" })

            let scene = try #require(
                try Day04.makeScene(input: Input(text), gpu: .shared) as? Day04Scene
            )

            let race = scene.race

            #expect(
                race.clashes
                    == (1..<colors.count)
                    .map { Self.firstClash(colors, period: $0) ?? colors.count }
            )

            let solution = try Day04(input: Input(text), gpu: .shared)

            #expect("\(race.answer)" == (try solution.part2()))

            var phases: [Day04Race.Phase] = []
            var last: (thread: Int, head: Double)?

            for k in 0...Int(race.end * 10) + 20 {
                let state = race.state(at: Double(k) / 10)

                if phases.last != state.phase {
                    phases.append(state.phase)
                }

                if let last, last.thread == state.thread {
                    #expect(state.head >= last.head)
                }

                #expect(state.head <= Double(state.clashesAt) + 0.8)
                last = (state.thread, state.head)
            }

            #expect(
                phases
                    == (race.demo == nil ? [.race, .best, .done] : [.demo, .race, .best, .done])
            )
        }
    }

    /// Where a tape of `period` instructions, built from the first readable colors, first meets a
    /// color it can't print; nil when it prints them all.
    static func firstClash(_ colors: [Character], period: Int) -> Int? {
        var instructions: [Int: Character] = [:]

        return colors.indices.first { i in
            guard colors[i] != "?" else {
                return false
            }

            if let chosen = instructions[i % period] {
                return chosen != colors[i]
            }

            instructions[i % period] = colors[i]
            return false
        }
    }

    /// Straight from the definition: the smallest `p` such that the printed sequence
    /// `instructions[i % p]` can match every readable color, checked by building it.
    static func shortestPeriod(_ barcode: String) -> Int {
        let colors = Array(barcode)

        for period in 1...colors.count {
            var instructions: [Int: Character] = [:]  // grows only as far as the check gets

            let fits = colors.indices.allSatisfy { i in
                guard colors[i] != "?" else {
                    return true
                }

                if let chosen = instructions[i % period] {
                    return chosen == colors[i]
                }

                instructions[i % period] = colors[i]
                return true
            }

            if fits {
                return period
            }
        }

        return colors.count
    }
}
