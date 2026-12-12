import AoCKit
import AoCRender
import CoreGraphics
import Testing

@testable import Solutions

@Suite("Day 3 — Foggy Forest", .requiresGPU)
struct Day03Tests {
    /// Every example from the puzzle text, with the answers it states.
    static let examples = [
        // Part 1: one grid-aligned square each.
        Example("corners", part1: "1", part2: "1", "#...#\n.....\n.....\n.....\n#...#"),
        Example("off-center", part1: "1", part2: nil, ".#..#\n.....\n.....\n.#..#\n....."),
        Example("small", part1: "1", part2: nil, ".....\n.....\n.##..\n.##..\n....."),
        Example("among others", part1: "1", part2: "5", "#.###\n.##.#\n##.##\n.#.#.\n.##.#"),
        // Part 1: two each.
        Example("nested", part1: "2", part2: nil, "#..#\n.##.\n.##.\n#..#"),
        Example("sharing a corner", part1: "2", part2: nil, "#...#\n.....\n..#.#\n.....\n#.#.#"),
        Example(
            "overlapping",
            part1: "2",
            part2: nil,
            "#...#..\n.......\n..#...#\n.......\n#...#..\n.......\n..#...#"
        ),
        Example("apart", part1: "2", part2: nil, ".##..\n.##.#\n.....\n#.##.\n..##."),
        Example(
            "four small, one large",
            part1: "5",
            part2: "6",
            "#.#.#\n.....\n#.#.#\n.....\n#.#.#"
        ),
        Example(
            "full 5x5",
            part1: "30",
            part2: nil,
            Array(repeating: "#####", count: 5).joined(separator: "\n")
        ),
        // Part 2: one rotated square each.
        Example("tilted", part1: nil, part2: "1", ".#...\n....#\n.....\n#....\n...#."),
        Example("diamond", part1: nil, part2: "1", "..#..\n.....\n#...#\n.....\n..#.."),
        Example(
            "long tilt",
            part1: nil,
            part2: "1",
            "....#..\n.......\n#......\n.......\n......#\n.......\n..#...."
        ),
        // Part 2: six each.
        Example(
            "3x3 lattice",
            part1: nil,
            part2: "6",
            "#..#..#\n.......\n.......\n#..#..#\n.......\n.......\n#..#..#"
        ),
        Example(
            "tilted lattice",
            part1: nil,
            part2: "6",
            "..#....\n....#..\n.#....#\n...#...\n#....#.\n..#....\n....#.."
        ),
        Example(
            "full 7x7",
            part1: nil,
            part2: "196",
            Array(repeating: "#######", count: 7).joined(separator: "\n")
        ),
    ]

    @Test(arguments: examples)
    func example(_ example: Example) throws {
        try check(Day03.self, example)
    }

    @Test func emptyMapHasNoSquares() throws {
        let solution = try Day03(input: Input(""), gpu: .shared)

        #expect(try solution.part1() == "0")
        #expect(try solution.part2() == "0")
    }

    @Test func malformedMapsAreRejected() {
        #expect(throws: SolutionError.self) { try Day03(input: Input("#.#\n.x."), gpu: .shared) }
        #expect(throws: SolutionError.self) { try Day03(input: Input("#.#\n.."), gpu: .shared) }
        #expect(throws: SolutionError.self) { try Day03(input: Input("#.#\n\n#.#"), gpu: .shared) }
    }

    /// A random map big enough for many SIMD-groups and threadgroups, against a CPU brute force.
    @Test func matchesCPUReference() throws {
        var state: UInt64 = 0x2545_f491_4f6c_dd1d
        let size = 61

        let rows = (0..<size)
            .map { _ in
                String(
                    (0..<size)
                        .map { _ -> Character in
                            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                            return state >> 61 < 2 ? "#" : "."  // about a quarter trees
                        }
                )
            }

        let solution = try Day03(input: Input(rows.joined(separator: "\n")), gpu: .shared)
        let expected = Self.bruteForce(rows)

        #expect(try solution.part1() == "\(expected.aligned)")
        #expect(try solution.part2() == "\(expected.any)")
    }

    @Test(.enabled(if: hasRealInput(Day03.id), "input/2026/day03.txt not downloaded"))
    func matchesCPUReferenceOnRealInput() throws {
        let input = try #require(realInput(Day03.id))
        let solution = try Day03(input: input, gpu: .shared)

        let expected = Self.bruteForce(
            input.text.split(whereSeparator: \.isNewline).map(String.init)
        )

        #expect(try solution.part1() == "\(expected.aligned)")
        #expect(try solution.part2() == "\(expected.any)")
    }

    /// The visualizer's own (CPU) list of squares agrees with the solver and comes in size order.
    @Test func sweepsListEverySquareBySize() throws {
        let input = Input("#.#.#\n.....\n#.#.#\n.....\n#.#.#")
        let solution = try Day03(input: input, gpu: .shared)
        let trees = solution.trees.array

        let all = Day03Sweep.allSquares(
            trees: trees,
            grid: solution.grid.array,
            width: solution.width,
            height: solution.height
        )

        let aligned = Day03Sweep(
            squares: all.filter { $0.w == 0 },
            rotated: false,
            trees: trees,
            width: solution.width,
            height: solution.height
        )

        let rotated = Day03Sweep(
            squares: all,
            rotated: true,
            trees: trees,
            width: solution.width,
            height: solution.height
        )

        #expect("\(aligned.squares.count)" == (try solution.part1()))
        #expect("\(rotated.squares.count)" == (try solution.part2()))
        #expect(aligned.groupSizes == [2, 4])  // four small, one large
        #expect(aligned.groupStarts == [0, 4, 5])
        #expect(rotated.groupSizes == [4, 8, 16])  // the diamond (area 8) between them
        #expect(rotated.focus.count == rotated.groupCount)
        // Every square has its four corner trees.
        #expect(rotated.corners.count == 4 * rotated.squares.count)
    }

    @Test func finaleScoreAgeSettlesInsteadOfRepopping() {
        let groups = 3

        let firstFinaleStep = Day03Scene.scoreAge(
            step: groups,
            progress: 0.2,
            groups: groups,
            score: 5,
            speed: 1
        )

        let secondFinaleStep = Day03Scene.scoreAge(
            step: groups + 1,
            progress: 0.2,
            groups: groups,
            score: 5,
            speed: 1
        )

        let thirdFinaleStep = Day03Scene.scoreAge(
            step: groups + 2,
            progress: 0.2,
            groups: groups,
            score: 5,
            speed: 1
        )

        #expect(secondFinaleStep > firstFinaleStep)
        #expect(thirdFinaleStep > secondFinaleStep)
        #expect(secondFinaleStep >= 1)
    }

    @Test @MainActor func sceneRendersEveryPhase() throws {
        let renderer = try Renderer(gpu: .shared)

        for text in ["#.#.#\n.....\n#.#.#\n.....\n#.#.#", "", "#", ".#..\n#..#\n..#."] {
            let scene = try Day03.makeScene(input: Input(text), gpu: .shared)

            renderer.scene = scene
            renderer.playback.reset(for: scene)

            for part in PuzzlePart.allCases {
                renderer.playback.part = part
                let steps = Double(scene.stepCount(part: part))

                // Start, mid-draw, as a size counts, the last size and the finale.
                for position in [0, 0.3, 0.7, 0.5 * steps, steps - 1.2, steps - 0.1]

                where position >= 0 {
                    renderer.playback.position = position
                    _ = scene.caption(step: Int(position), part: part)
                    #expect(try renderer.snapshot(width: 64, height: 36).width == 64)
                }
            }
        }
    }

    /// Counts squares a different way from the kernel: every square once by its top-left-most corner
    /// and an edge vector `(dx, dy)` with `dx >= 1, dy >= 0`, walking all offsets instead of tree pairs.
    static func bruteForce(_ rows: [String]) -> (aligned: Int, any: Int) {
        let cells = rows.map { $0.map { $0 == "#" } }
        let height = cells.count
        let width = cells.first?.count ?? 0

        func tree(_ x: Int, _ y: Int) -> Bool {
            x >= 0 && y >= 0 && x < width && y < height && cells[y][x]
        }

        var aligned = 0
        var any = 0

        for y in 0..<height {
            for x in 0..<width where cells[y][x] {
                for dy in 0..<height {
                    for dx in 1..<max(width, 1) {
                        guard tree(x + dx, y + dy), tree(x + dx + dy, y + dy - dx),
                            tree(x + dy, y - dx)
                        else {
                            continue
                        }

                        any += 1

                        if dy == 0 {
                            aligned += 1
                        }
                    }
                }
            }
        }

        return (aligned, any)
    }
}
