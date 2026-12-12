import AoCKit
import AoCRender
import Testing

@testable import Solutions

@Suite("Day 6 — Obscured Airfield", .requiresGPU)
struct Day06Tests {
    static let examples = [
        Example("example", part1: "6", Day06.exampleInput ?? ""),
        Example("grid with the puzzle's anchors", part1: "490", part2: "45,49", anchoredGrid()),
    ]

    @Test(arguments: examples)
    func example(_ example: Example) throws {
        try check(Day06.self, example)
    }

    /// The published grid lacks light 2026. Place it and all three anchors on a 31 × 31 grid
    /// starting at (27, 30). The center is the 481st light, with ID 490.
    private static func anchoredGrid() -> String {
        let side = 31
        var ids = Array(10..<(10 + side * side))
        var random = SplitMix64(seed: 2026_06)

        for (id, x, y) in [(1, 47, 30), (2, 29, 59), (3, 56, 35), (2026, 45, 49)] {
            ids[(y - 30) * side + (x - 27)] = id
        }

        return wiring(ids: ids, side: side, random: &random)
    }

    @Test func rejectsMalformedInput() throws {
        for bad in ["", "1-x", "1-1", "-1-2", "1-4294967296", "1-2,", "1-"] {
            #expect(throws: SolutionError.self, "\(bad)") {
                _ = try Day06(input: Input(bad), gpu: .shared)
            }
        }

        // A 2x3 grid: four corners, but no single middle.
        let notSquare = try Day06(input: "1-2,4\n2-3,5\n3-6\n4-5\n5-6", gpu: .shared)

        #expect(throws: SolutionError.self) { _ = try notSquare.part1() }
    }

    /// Shuffled square grids of every odd size, with random IDs: the GPU finds the planted middle,
    /// then places the grid with a random orientation, spacing and offset from three anchors.
    @Test(.tags(.cpuReference), arguments: [3, 5, 7, 13, 41, 63])
    func solvesRandomGrids(side: Int) throws {
        var random = SplitMix64(seed: UInt64(2026_06 + side))
        let (text, ids) = Self.shuffledGrid(side: side, random: &random)

        func id(_ cell: (Int, Int)) -> UInt32 { UInt32(ids[cell.0 * side + cell.1]) }
        let solution = try Day06(input: Input(text), gpu: .shared)

        #expect(try solution.part1() == "\(id((side / 2, side / 2)))")

        let spacing = Int(random.next() % 3) + 1
        let swapAxes = random.next().isMultiple(of: 2)

        let mirror = (
            random.next().isMultiple(of: 2) ? 1 : -1, random.next().isMultiple(of: 2) ? 1 : -1
        )

        let offset = (Int(random.next() % 200) - 100, Int(random.next() % 200) - 100)

        func place(_ cell: (Int, Int)) -> (x: Int32, y: Int32) {
            let (a, b) = swapAxes ? (cell.1, cell.0) : (cell.0, cell.1)

            return (
                Int32(offset.0 + spacing * mirror.0 * a), Int32(offset.1 + spacing * mirror.1 * b)
            )
        }

        let anchors = [(0, 1), (1, 0), (side - 1, side - 2)]
            .map { (id($0), place($0).x, place($0).y) }
        let target = (side / 2, side - 1)
        let expected = place(target)

        #expect(try solution.locate(id(target), anchors: anchors) == "\(expected.x),\(expected.y)")
    }

    /// A side x side grid's manual, lines and wire directions shuffled, and each cell's ID
    /// (row-major).
    static func shuffledGrid(side: Int, random: inout SplitMix64) -> (text: String, ids: [Int]) {
        var ids = Array(1...(side * side * 3))

        for i in ids.indices.reversed() {
            ids.swapAt(i, Int(random.next() % UInt64(i + 1)))
        }

        return (wiring(ids: ids, side: side, random: &random), ids)
    }

    private static func wiring(ids: [Int], side: Int, random: inout SplitMix64) -> String {
        var lines: [String] = []

        for row in 0..<side {
            for col in 0..<side {
                let here = ids[row * side + col]

                let next = [
                    col + 1 < side ? ids[row * side + col + 1] : nil,
                    row + 1 < side ? ids[row * side + side + col] : nil,
                ]
                .compactMap { $0 }

                // Each wire is written from one end or the other.
                let fromHere = next.filter { _ in random.next().isMultiple(of: 2) }

                if !fromHere.isEmpty {
                    lines.append("\(here)-" + fromHere.map(String.init).joined(separator: ","))
                }

                for other in next where !fromHere.contains(other) {
                    lines.append("\(other)-\(here)")
                }
            }
        }

        for i in lines.indices.reversed() {
            lines.swapAt(i, Int(random.next() % UInt64(i + 1)))
        }

        return lines.joined(separator: "\n")
    }

    @Test func part2Example() throws {
        let solution = try Day06(input: Input(Day06.exampleInput!), gpu: .shared)

        #expect(
            try solution.locate(7, anchors: [(1, 11, 20), (2, 10, 22), (3, 12, 20)]) == "12,22"
        )

        // Anchors no orientation satisfies (1 and 3 are neighbors, not two apart).
        #expect(throws: SolutionError.self) {
            _ = try solution.locate(7, anchors: [(1, 0, 0), (2, 10, 22), (3, 2, 0)])
        }

        // The real puzzle's target, 2026, is not in the example.
        #expect(throws: SolutionError.self) { _ = try solution.part2() }
    }

    @Test @MainActor func sceneRendersEveryPhase() throws {
        let renderer = try Renderer(gpu: .shared)
        var random = SplitMix64(seed: 6)

        for text in [Day06.exampleInput!, Self.shuffledGrid(side: 9, random: &random).text] {
            let scene = try Day06.makeScene(input: Input(text), gpu: .shared)

            try renderer.checkFrames(scene) { steps in
                [0, 0.5, 1.6, 2.9, 4.2, 0.5 * steps, steps - 2.5, steps - 0.1]
            }
        }
    }

    /// The jigsaw puts the four corners first, then the rest of the frame, then each ring inward,
    /// and every piece exactly once.
    @Test @MainActor func jigsawGoesFrameFirstThenInward() throws {
        var random = SplitMix64(seed: 7)

        let scene = try #require(
            try Day06.makeScene(
                input: Input(Self.shuffledGrid(side: 11, random: &random).text),
                gpu: .shared
            )
                as? Day06Scene
        )

        let rings = scene.order.map { scene.rings[$0] }

        #expect(Set(scene.order).count == 121)
        #expect(rings == rings.sorted())
        #expect(rings.prefix(40).allSatisfy { $0 == 0 })
        #expect(rings.last == 5)
    }
}
