import AoCKit
import AoCRender
import AoCShared
import Testing

@testable import Solutions

@Suite("Day 8 — Word Pass", .requiresGPU)
struct Day08Tests {
    /// The puzzle text's example, with the answers it states for both parts.
    static let examples = [
        Example("example", part1: "dceacbed", part2: "edebcaac", Day08.exampleInput ?? "")
    ]

    @Test(arguments: examples)
    func example(_ example: Example) throws {
        try check(Day08.self, example)
    }

    /// The string after `steps` steps, built the way the puzzle describes it.
    static func extend(_ seed: String, steps: Int) -> [UInt8] {
        var letters = Array(seed.utf8)

        for step in 1...steps {
            letters += letters[(step - 1)..<(2 * step - 1)].reversed()
        }

        return letters
    }

    /// The whole extended string, read as one long password.
    @Test(.tags(.cpuReference), arguments: ["ab", "xyz", "abcde", "qwertyuiop"])
    func matchesTheBuiltString(seed: String) throws {
        let expected = Self.extend(seed, steps: 200)
        let text = "Seed: \(seed)\nPassword start: 1\nPassword length: \(expected.count)"
        let solution = try Day08(input: Input(text), gpu: .shared)

        #expect(try Array(solution.part1().utf8) == expected)
    }

    /// Two reversals restore the original order. Choose a distant step whose last eight
    /// letters copy the last eight of step 5,500. Those came from positions 5,500...5,507,
    /// which we can read from a short string built literally on the CPU.
    @Test(.tags(.cpuReference))
    func distantPasswordMatchesTwoReversedCopies() throws {
        let seed = "qwertyuiop"
        let prefix = Self.extend(seed, steps: 110)
        let firstStep = 5_500
        let length = 8

        func lastPosition(of step: Int) -> Int {
            seed.count + step * (step + 1) / 2
        }

        let distantStep = lastPosition(of: firstStep) - length + 1
        let start = lastPosition(of: distantStep) - length + 1 - 100_000_000_000_000
        let text = "Seed: \(seed)\nPassword start: \(start)\nPassword length: \(length)"
        let solution = try Day08(input: Input(text), gpu: .shared)
        let expected = prefix.dropFirst(firstStep - 1).prefix(length)

        #expect(try Array(solution.part2().utf8) == Array(expected))
    }

    @Test func rejectsMalformedInput() {
        for bad in [
            "", "Seed: abc", "Seed: a\nPassword start: 1\nPassword length: 1",
            "Seed: abc\nPassword start: 0\nPassword length: 1",
            "Seed: abc\nPassword start: 1\nPassword length: x",
        ] {
            #expect(throws: SolutionError.self, "\(bad)") {
                _ = try Day08(input: Input(bad), gpu: .shared)
            }
        }
    }

    private static func scene(_ text: String) throws -> Day08Scene {
        try #require(try Day08.makeScene(input: Input(text), gpu: .shared) as? Day08Scene)
    }

    @Test @MainActor func sceneRendersEveryPhase() throws {
        let renderer = try Renderer(gpu: .shared)

        // The puzzle's example, a password inside the seed, and the shortest seed there is.
        let texts = [
            Day08.exampleInput!, "Seed: abcde\nPassword start: 2\nPassword length: 3",
            "Seed: ab\nPassword start: 900\nPassword length: 32",
        ]

        for text in texts {
            let scene = try Self.scene(text)

            // At time zero every tile still has zero width. Sample the opening as they pop up.
            try renderer.checkFrames(scene) { steps in
                [0.05, 0.1, 0.25, 0.5, 0.65, 0.8, 0.999].map { $0 * steps }
            }
        }
    }

    /// The scene follows the copies on the CPU; it has to end up with the kernel's passwords, and the
    /// triangle with the string the puzzle describes.
    @Test @MainActor func sceneShowsTheKernelsAnswer() throws {
        let solution = try Day08(input: Input(Day08.exampleInput!), gpu: .shared)
        let scene = try Self.scene(Day08.exampleInput!)
        let stages = [scene.triangle.stage, scene.dive.stage]

        for (stage, password) in zip(stages, [try solution.part1(), try solution.part2()]) {
            let word = stage.tiles.filter { $0.meta.flags & DAY08_FINAL != 0 }

            #expect(word.map { UInt8($0.meta.character) } == Array(password.utf8))
        }

        let letters = stages[0].tiles.filter { $0.meta.position > 0 }

        #expect(letters.map { UInt8($0.meta.character) } == Self.extend("abcde", steps: 11))
    }

    /// No step copies a letter that is still in the air.
    @Test(arguments: ["ab", "abcde"])
    @MainActor
    func stepsOnlyCopyLettersThatHaveLanded(seed: String) throws {
        let triangle = try Self.scene("Seed: \(seed)\nPassword start: 900\nPassword length: 8")
            .triangle
        let letters = triangle.stage.tiles.filter { $0.meta.position > 0 }

        for (index, step) in triangle.steps.enumerated() {
            let sources = letters[index..<(2 * index + 1)]

            #expect(sources.allSatisfy { $0.flight.start + $0.flight.duration <= step.x })
        }
    }
}
