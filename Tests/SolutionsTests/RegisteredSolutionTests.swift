import AoCKit
import Foundation
import Solutions
import Testing

@Suite("Registered solutions")
struct RegisteredSolutionTests {
    /// Share the day suites’ inputs and expected answers. Some puzzles have separate examples
    /// for each part, so the built-in input only needs to match one of them.
    private static let examples: [PuzzleID: [Example]] = [
        Example01.id: Example01Tests.examples,
        Example02.id: Example02Tests.examples,
        Example03.id: Example03Tests.examples,
        Day01.id: Day01Tests.examples,
        Day02.id: Day02Tests.examples,
        Day03.id: Day03Tests.examples,
        Day04.id: Day04Tests.examples,
        Day05.id: Day05Tests.examples,
        Day06.id: Day06Tests.examples,
        Day07.id: Day07Tests.examples,
        Day08.id: Day08Tests.examples,
        Day09.id: Day09Tests.examples,
        Day10.id: Day10Tests.examples,
        Day11.id: Day11Tests.examples,
        Day12.id: Day12Tests.examples,
        // new-day: insert above
    ]

    @Test(arguments: Registry.all)
    func examplesAndAlgorithms(_ type: any Solution.Type) throws {
        let cases = try #require(Self.examples[type.id], "Missing test cases for \(type.id)")
        let input = type.exampleInput ?? ""

        #expect(!input.trimmingWhitespace().isEmpty)
        #expect(cases.contains { $0.input == input }, "No test for \(type.id) --example")

        for part in PuzzlePart.allCases {
            let covered = cases.contains { $0.answer(for: part) != nil }

            #expect(
                covered == type.supportedParts.contains(part),
                "\(type.id) part \(part.rawValue)"
            )
        }

        for part in type.supportedParts {
            let explanation = type.algorithm(part: part) ?? ""

            #expect(!explanation.trimmingWhitespace().isEmpty, "\(type.id) part \(part.rawValue)")
        }
    }

    /// Keep this outside the GPU-gated suites. A runner without Metal must fail CI.
    @Test func metalComputesAKnownAnswer() throws {
        if !GPU.isAvailable && ProcessInfo.processInfo.environment["CI"] != "true" {
            return
        }

        let gpu = try GPU()
        let solution = try Example01(input: "eightwothree", gpu: gpu)

        #expect(try solution.part2() == "83")
    }
}
