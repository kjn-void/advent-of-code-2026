import AoCKit
import AoCRender
import CoreGraphics
import Testing

@testable import Solutions

@Suite("Day 2 — Fulminating Farmland", .requiresGPU)
struct Day02Tests {
    /// Every example from the puzzle text, with the answers it states.
    static let examples = [
        Example("worked example", part1: "16", part2: nil, "obbvb"),
        Example("part 2 worked example", part1: nil, part2: "32", "rybryb"),
        Example("part 2, vrvbvg", part1: nil, part2: "33", "vrvbvg"),
        Example("part 2, groovyyoyo", part1: nil, part2: "55", "groovyyoyo"),
        Example("part 2, three of each", part1: nil, part2: "103", "roygbvroygbvroygbv"),
        Example("one of each", part1: "11", part2: nil, "roygbv"),
        Example("one of each, backwards", part1: "30", part2: nil, "vbgyor"),
        Example("same color", part1: "35", part2: nil, "vvvvvv"),
    ]

    @Test(arguments: examples)
    func example(_ example: Example) throws {
        try check(Day02.self, example)
    }

    @Test func emptyProgramTravelsNowhere() throws {
        let solution = try Day02(input: Input(""), gpu: .shared)

        #expect(try solution.part1() == "0")
        #expect(try solution.part2() == "0")
    }

    /// The closed form against the greedy rule played out move by move.
    @Test func rearrangedDistanceMatchesGreedySimulation() {
        var state: UInt64 = 42

        for _ in 0..<200 {
            var counts = [Int](repeating: 0, count: 6)

            for color in 0..<6 {
                state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                counts[color] = Int(state >> 61)  // 0...7, often none
            }

            var left = counts
            var at = 0
            var total = 0

            while let next = left.indices.filter({ left[$0] > 0 })
                .max(by: {
                    Day02.distance(from: at, to: $0) < Day02.distance(from: at, to: $1)
                })
            {
                total += Day02.distance(from: at, to: next)
                left[next] -= 1
                at = next
            }

            #expect(Day02.rearrangedDistance(counts) == total)
            #expect(Day02Route(program: Day02.rearrangedProgram(counts)).total == total)
        }
    }

    @Test func strayCharactersAreRejected() {
        #expect(throws: SolutionError.self) { try Day02(input: Input("roygbx"), gpu: .shared) }
    }

    /// A program long enough for many SIMD-groups and threadgroups, against a CPU reference.
    @Test func matchesCPUReference() throws {
        var state: UInt64 = 0x2545_f491_4f6c_dd1d

        let colors = (0..<100_003)
            .map { _ in
                state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                return Int(state >> 33) % 6
            }

        let letters = Array("roygbv")
        let text = String(colors.map { letters[$0] })
        let reference = Day02Route(program: colors).total
        let expectedCounts = (0..<6).map { color in colors.count { $0 == color } }
        let solution = try Day02(input: Input(text), gpu: .shared)

        #expect(try solution.part1() == "\(reference)")
        #expect(try solution.colorCounts() == expectedCounts)
        #expect(try solution.part2() == "\(Day02.rearrangedDistance(expectedCounts))")
    }

    @Test func routeDrivesSteadily() {
        let route = Day02Route(program: [1, 4, 4, 5, 4])  // obbvb

        #expect(route.stops == [0, 1, 4, 10, 11, 16])
        #expect(route.robot(at: 7.25) == 7.25)  // one waypoint per step, no slowing at flags
        #expect(route.instruction(at: 7.25) == 2)
        #expect(route.instruction(at: 10) == 3)
        #expect(route.instruction(at: 16) == nil)
        #expect(route.robot(at: 99) == 16)
    }

    @Test func chaptersCountFlags() {
        // Stops: 0 1 4 10 11 16 18 21 26 31 (main after flag 5; ending on the way to flags 8, 9).
        let drive = Day02Drive(program: [1, 4, 4, 5, 4, 0, 3, 2, 1])

        #expect(drive.chapters.map(\.start) == [0, 16, 21])
        let short = Day02Drive(program: [1, 4, 4])

        #expect(short.chapters.map(\.name) == [.intro, .ending])
        #expect(short.chapters.map(\.start) == [0, 10])
    }

    @Test(.enabled(if: hasRealInput(Day02.id), "input/2026/day02.txt not downloaded"))
    func matchesCPUReferenceOnRealInput() throws {
        let input = try #require(realInput(Day02.id))
        let solution = try Day02(input: input, gpu: .shared)
        let colors = solution.program.array.map(Int.init)
        let counts = (0..<6).map { color in colors.count { $0 == color } }

        #expect(try solution.part1() == "\(Day02Route(program: colors).total)")
        #expect(try solution.part2() == "\(Day02.rearrangedDistance(counts))")
    }

    @Test @MainActor func scenePreferredSpeedMatchesEachPart() throws {
        let input = Input(String(repeating: "roygbv", count: 100))
        let scene = try Day02.makeScene(input: input, gpu: .shared)

        // Part 1 travels 1100 waypoints (55/s); part 2 travels 3595 waypoints (179.75/s).
        #expect(
            scene.preferredStepsPerSecond(part: .two) > scene.preferredStepsPerSecond(part: .one)
                * 3
        )
    }

    @Test @MainActor func sceneRendersEveryPhase() throws {
        let renderer = try Renderer(gpu: .shared)

        for text in ["obbvb", "", "r", String(repeating: "roygbv", count: 300)] {
            let scene = try Day02.makeScene(input: Input(text), gpu: .shared)

            renderer.scene = scene
            renderer.playback.reset(for: scene)

            // Start, under way, the last stops and the finale.
            for part in PuzzlePart.allCases {
                renderer.playback.part = part
                let steps = Double(scene.stepCount(part: part))

                for position in [0, 0.1, 0.5, 0.9, 0.97, 0.999].map({ $0 * steps }) {
                    renderer.playback.position = position
                    _ = scene.caption(step: Int(position), part: part)
                    let image = try renderer.snapshot(width: 64, height: 36)

                    #expect(image.width == 64)
                }
            }
        }
    }
}
