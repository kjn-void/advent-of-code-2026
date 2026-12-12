import AoCKit
import AoCRender
import CoreGraphics
import Testing

@testable import Solutions

@Suite("Day 1 — Dusty Shed", .requiresGPU)
struct Day01Tests {
    /// Every example from the puzzle text, with the answers it states. Use `part1:` / `part2:`
    /// only for the parts an example applies to (part 2 often has its own example).
    static let examples = [
        Example(
            "example",
            part1: "186276",
            part2: "193050",
            Day01.exampleInput ?? ""
        ),
        Example(
            "only three IDs",
            part1: "\(1 * 2 * 3)",
            part2: "\(1 * 2 * 3)",
            "3\n1\n2\n3\n2\n3\n1"
        ),
        Example(
            "large IDs need 64 bits",
            part1: "\(2_000_000 * 1_999_999 * 1_999_998)",
            part2: "\(2_000_000 * 1_999_999 * 1_999_998)",
            "2000000\n2000000\n2000000\n1999999\n1999999\n1999998"
        ),
    ]

    @Test(arguments: examples)
    func example(_ example: Example) throws {
        try check(Day01.self, example)
    }

    @Test func ambiguousOrInvalidInputIsRejected() throws {
        let tie = try Day01(input: "1\n1\n2\n2\n3\n4\n", gpu: .shared)

        #expect(throws: SolutionError.self) { try tie.part1() }
        let rareTie = try Day01(input: "1\n1\n2\n2\n3\n4\n4\n", gpu: .shared)

        #expect(throws: SolutionError.self) { try rareTie.part2() }
        let tooFew = try Day01(input: "", gpu: .shared)

        #expect(throws: SolutionError.self) { try tooFew.part1() }

        #expect(throws: SolutionError.self) {
            try Day01(input: Input("\(Day01.maxID + 1)"), gpu: .shared)
        }

        #expect(throws: SolutionError.self) { try Day01(input: "-5\n", gpu: .shared) }
        #expect(throws: SolutionError.self) { try Day01(input: "12\nabc\n", gpu: .shared) }
    }

    /// The GPU histogram must match a plain CPU count on the real input.
    @Test(.enabled(if: hasRealInput(Day01.id), "input/2026/day01.txt not downloaded"))
    func matchesCPUReferenceOnRealInput() throws {
        let input = try #require(realInput(Day01.id))
        let solution = try Day01(input: input, gpu: .shared)
        let tally = Dictionary(input.integers.map { ($0, 1) }, uniquingKeysWith: +)

        let byCount = tally.sorted {
            $0.value > $1.value || ($0.value == $1.value && $0.key < $1.key)
        }

        #expect(try solution.part1() == "\(byCount.prefix(3).map(\.key).reduce(1, *))")
        #expect(try solution.part2() == "\(byCount.suffix(3).map(\.key).reduce(1, *))")
    }

    /// The scene renders mid-race and through the finale for both parts, and survives empty input.
    @Test @MainActor func sceneRendersEveryPhase() throws {
        let renderer = try Renderer(gpu: .shared)

        for text in [try #require(Day01.exampleInput), "", "7\n"] {
            let scene = try Day01.makeScene(input: Input(text), gpu: .shared)

            renderer.scene = scene
            renderer.playback.reset(for: scene)

            for part in PuzzlePart.allCases {
                renderer.playback.part = part
                // Start, mid-race, and the finale's flight, smash, impact and product.
                let steps = Double(scene.stepCount(part: part))

                for position in [0, 0.5, 0.9, 0.93, 0.95, 0.97, 0.999].map({ $0 * steps }) {
                    renderer.playback.position = position
                    _ = scene.caption(step: Int(position), part: part)
                    let image = try renderer.snapshot(width: 64, height: 36)

                    #expect(image.width == 64)
                }
            }
        }
    }
}
