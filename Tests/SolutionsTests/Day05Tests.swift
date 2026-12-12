import AoCKit
import AoCRender
import Testing

@testable import Solutions

@Suite("Day 5 — Rhythmic Factory", .requiresGPU)
struct Day05Tests {
    /// Every example from the puzzle text, with the answers it states. Use `part1:` / `part2:`
    /// only for the parts an example applies to (part 2 often has its own example).
    static let examples = [
        Example("example", part1: "4268", part2: "35332647", Day05.exampleInput ?? ""),
        Example("appending to 0 replaces it", part1: "369", part2: "3702", "[3]"),
        Example("oct twice", part1: "1393", "[9] [oct]"),
    ]

    @Test(arguments: examples)
    func example(_ example: Example) throws {
        try check(Day05.self, example)
    }

    @Test func rejectsMalformedInput() {
        for bad in [
            "", "[x]", "[/0]", "[1->]", "[9", "[9] [oct", "[]", "[[9]]", "foo [9]", "[9] bar",
            "[9]]", "] [9]",
        ] {
            #expect(throws: SolutionError.self, "\(bad)") {
                _ = try Day05(input: Input(bad), gpu: .shared)
            }
        }
    }

    @Test func flagsOverflowAndSentinelCollision() throws {
        // Regular 64-bit overflows across append, mul, oct and replace.
        for overflowing in [
            "[999999999]",
            "[1000000000] [*1000000000] [*100]",
            "[999999999999999999] [oct]",
            "[9999999999] [9->999]",
            // Exact UInt64.max (kOverflow sentinel) via append, mul and replace must flag overflow,
            // never be silently dropped from the distinct sum.
            "[1844674407370955161] [5]",
            "[6700417] [*65537] [*42006915]",
            "[1844674407370955161] [3] [13->15]",
            "[0->2] [2->1844674407370955161] [5]",
        ] {
            let solution = try Day05(input: Input(overflowing), gpu: .shared)

            #expect(throws: SolutionError.self, "\(overflowing)") { _ = try solution.part1() }
        }
    }

    /// Sums that exceed 64 bits (the low/high 32-bit split) and displays right at `UInt64.max - 1`.
    @Test func sumsBeyond64BitsAndHandlesMaxDisplay() throws {
        // Reachable distinct values: 0, x, 4x, 5x, 7x, 16x, 20x, 25x, 28x, 35x, 49x (sum = 190 * x > 3 * UInt64.max).
        let x: UInt128 = 333_333_333_333_333_333
        let large = try Day05(input: Input("[0->333333333333333333] [*4] [*5] [*7]"), gpu: .shared)

        #expect(try large.part1() == "\(190 * x)")

        // Reaches UInt64.max - 1 via both append and replace without any sequence overflowing.
        let boundary = try Day05(input: Input("[0->2] [2->1844674407370955161] [4]"), gpu: .shared)

        let expected: [UInt128] = [
            0, 2, 4, 24, 44, 244, 444, 1_844_674_407_370_955_161, 1_844_674_427_372_955_161,
            18_446_744_073_709_551_614,
        ]

        #expect(try boundary.part1() == "\(expected.reduce(0, +))")
    }

    /// Nine buttons generate 820 sequences, ten generate 1,111. Crossing 1,024 forces the
    /// sort to span multiple threadgroups even on devices with the largest threadgroups.
    @Test(.tags(.cpuReference), arguments: [9, 10])
    func matchesReferenceAcrossSortBoundary(buttonCount: Int) throws {
        let labels = (0..<buttonCount).map(String.init)
        let text = labels.map { "[\($0)]" }.joined(separator: " ")
        let expected = Self.reachable(labels, presses: 3).reduce(0, +)
        let solution = try Day05(input: Input(text), gpu: .shared)

        #expect(try solution.part1() == "\(expected)")
    }

    /// The GPU against a CPU reference that presses buttons on the display's text, on random
    /// microwaves (leading zeros and multi-digit replacements included).
    @Test(.tags(.cpuReference))
    func matchesReferenceOnRandomButtons() throws {
        var random = SplitMix64(seed: 2026_05)

        func digits(_ count: UInt64) -> String {
            String(
                (0..<Int(random.next() % count) + 1).map { _ in Character("\(random.next() % 10)") }
            )
        }

        for _ in 0..<40 {
            let labels = (0..<Int(random.next() % 9) + 1)
                .map { _ -> String in
                    switch random.next() % 6 {
                    case 0: digits(2)
                    case 1: "*\(random.next() % 30)"
                    case 2: "/\(random.next() % 9 + 1)"
                    case 3: "\(digits(2))->\(digits(2))"
                    case 4: "oct"
                    default: "bksp"
                    }
                }

            let solution = try Day05(
                input: Input(labels.map { "[\($0)]" }.joined(separator: " ")),
                gpu: .shared
            )

            #expect(
                try solution.part1() == "\(Self.reachable(labels, presses: 3).reduce(0, +))",
                "\(labels)"
            )

            #expect(
                try solution.part2() == "\(Self.reachable(labels, screen: 10_000).reduce(0, +))",
                "\(labels)"
            )
        }
    }

    @Test(.enabled(if: hasRealInput(Day05.id), "input/2026/day05.txt not downloaded"))
    func matchesReferenceOnRealInput() throws {
        let input = try #require(realInput(Day05.id))
        let labels = input.text.split(whereSeparator: \.isWhitespace)
            .map { String($0.dropFirst().dropLast()) }
        let solution = try Day05(input: input, gpu: .shared)

        #expect(try solution.part1() == "\(Self.reachable(labels, presses: 3).reduce(0, +))")
        #expect(try solution.part2() == "\(Self.reachable(labels, screen: 10_000).reduce(0, +))")
    }

    @Test @MainActor func sceneRendersEveryPhase() throws {
        let renderer = try Renderer(gpu: .shared)

        for text in [
            Self.examples[0].input, "[3]", "[oct]", "[1] [2] [3] [4] [5] [6] [7] [8] [9] [10] [11]",
        ] {
            let scene = try Day05.makeScene(input: Input(text), gpu: .shared)

            try renderer.checkFrames(scene) { steps in
                [0, 0.05, 0.5, 1.3, 2.9, 0.5 * steps, steps - 4.5, steps - 0.1]
            }
        }
    }

    /// The scene shows every number its part finds, once, each with a press sequence that really
    /// reaches it (replayed on the CPU reference), shortest first.
    @Test @MainActor func storiesReplayOnTheReference() throws {
        let text = Self.examples[0].input
        let labels = text.split(separator: " ").map { String($0.dropFirst().dropLast()) }

        let scene = try #require(
            try Day05.makeScene(input: Input(text), gpu: .shared) as? Day05Scene
        )

        let expected = [Self.reachable(labels, presses: 3), Self.reachable(labels, screen: 10_000)]

        for (story, reachable) in zip(scene.stories, expected) {
            #expect(Set(story.items.map(\.value)) == reachable)
            #expect(story.items.count == reachable.count)
            #expect(story.items.map(\.presses.count) == story.items.map(\.presses.count).sorted())

            for item in story.items {
                var display: UInt64 = 0

                for press in item.presses {
                    display = Self.press(labels[press.button], on: display)
                    #expect(display == press.value)
                }

                #expect(display == item.value)
            }
        }
    }

    /// Every display reachable in at most `presses` presses, worked out on the display's text. On
    /// a `screen` (part 2), a press whose result doesn't fit does nothing.
    static func reachable(
        _ labels: [String],
        presses: Int = .max,
        screen: UInt64 = .max
    ) -> Set<UInt64> {
        var seen: Set<UInt64> = [0]
        var frontier: Set<UInt64> = [0]
        var pressed = 0

        while pressed < presses, !frontier.isEmpty {
            pressed += 1

            let next = frontier.flatMap { value in
                labels.map { press($0, on: value) }.filter { $0 < screen }
            }

            frontier = Set(next).subtracting(seen)
            seen.formUnion(frontier)
        }

        return seen
    }

    static func press(_ label: String, on value: UInt64) -> UInt64 {
        let display = String(value)

        if label == "oct" {
            return UInt64(String(value, radix: 8))!
        }

        if label == "bksp" {
            return value / 10
        }

        if label.hasPrefix("*") {
            return value * UInt64(label.dropFirst())!
        }

        if label.hasPrefix("/") {
            return value / UInt64(label.dropFirst())!
        }

        if let arrow = label.firstRange(of: "->") {
            let from = Array(label[..<arrow.lowerBound])
            let to = String(label[arrow.upperBound...])
            var out = ""
            var text = Array(display)[...]

            while !text.isEmpty {
                if text.starts(with: from) {
                    out += to
                    text = text.dropFirst(from.count)
                } else {
                    out.append(text.removeFirst())
                }
            }

            return UInt64(out)!
        }

        return UInt64(value == 0 ? label : display + label)!
    }
}
