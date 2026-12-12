import AoCKit
import AoCRender
import AoCShared
import CoreGraphics
import Testing

@testable import Solutions

@Suite("Day 7 — Lava Flows", .requiresGPU)
struct Day07Tests {
    /// Every example from the puzzle text, with the answers it states. Use `part1:` / `part2:`
    /// only for the parts an example applies to (part 2 often has its own example).
    static let examples = [
        Example("example", part1: "10185,13797", part2: nil, Day07.exampleInput!),
        // Part 2 has no example of its own: the shovel renamed must come out the same.
        Example(
            "example, shovel as X",
            part1: nil,
            part2: "10185,13797",
            Day07.exampleInput!.replacing("SHOVEL", with: "X") + "\nSHOVEL is at 0,0"
        ),
        // X = Q (P is +1,+2 from both), and Q = T (both are halfway between R and S).
        Example(
            "X through shared descriptions",
            part1: "-3,4",
            part2: "10,-20",
            """
            SHOVEL is at -3,4
            P is +1,+2 from X
            P is +1,+2 from Q
            Q is between R and S
            T is between S and R
            T is at 10,-20
            """
        ),
    ]

    @Test(arguments: examples)
    func example(_ example: Example) throws {
        try check(Day07.self, example)
    }

    @Test func rejectsMalformedInput() throws {
        for bad in [
            "", "A is at 1,2", "SHOVEL is at 1", "SHOVEL is at 1,2,3", "SHOVEL at 1,2",
            "SHOVEL is at 1,x", "SHOVEL is at 9999999,0", "SHOVEL is +1,+2 of A",
            "SHOVEL is between A or B", "shovel is at 1,2", "SHOVEL is between A and",
        ] {
            #expect(throws: SolutionError.self, "\(bad)") {
                _ = try Day07(input: Input(bad), gpu: .shared)
            }
        }
    }

    @Test(arguments: [
        ("never placed", "SHOVEL is +1,+1 from A\nX is between A and B"),
        ("contradiction", "SHOVEL is at 1,1\nSHOVEL is at 1,2\nX is +0,+0 from SHOVEL"),
        (
            "not a whole number",
            "A is at 0,0\nB is at 1,1\nSHOVEL is between A and B\nX is between B and A"
        ),
    ])
    func rejectsUnsolvable(_: String, text: String) throws {
        let solution = try Day07(input: Input(text), gpu: .shared)

        #expect(throws: SolutionError.self) { _ = try solution.part1() }
        #expect(throws: SolutionError.self) { _ = try solution.part2() }
    }

    /// Maps built around planted positions, with X reachable only backwards and through pairs of
    /// locations that no single rule can place.
    @Test(arguments: [1, 5, 40, 300])
    func findsPlantedLocations(size: Int) throws {
        for seed in 0..<3 {
            var map = PlantedMap(seed: UInt64(2026_07 + 10 * size + seed))

            for _ in 0..<size {
                map.grow()
            }

            let text = map.finish()
            let solution = try Day07(input: Input(text), gpu: .shared)

            #expect(try solution.part1() == map.shovel)
            #expect(try solution.part2() == map.barrel)
            #expect(try solution.part1() == map.shovel, "parts must be repeatable")
            #expect(try solution.part2() == map.barrel, "parts must be repeatable")
        }
    }

    private static func plantedText(size: Int) -> String {
        var map = PlantedMap(seed: UInt64(size))

        for _ in 0..<size {
            map.grow()
        }

        return map.finish()
    }

    @Test @MainActor func sceneRendersEveryPhase() throws {
        let renderer = try Renderer(gpu: .shared)

        // The puzzle's example has no X, the planted map has springs, and the last one a loose end.
        let texts = [
            Day07.exampleInput!, Self.plantedText(size: 30),
            Self.plantedText(size: 10) + "\nX is between LOOSE and OTHER",
        ]

        for text in texts {
            let scene = try Day07.makeScene(input: Input(text), gpu: .shared)

            renderer.scene = scene
            renderer.playback.reset(for: scene)

            for part in PuzzlePart.allCases {
                renderer.playback.part = part
                let steps = Double(scene.stepCount(part: part))

                for fraction in [0, 0.1, 0.25, 0.5, 0.75, 0.85, 0.999] {
                    renderer.playback.position = fraction * steps
                    let caption = scene.caption(step: Int(fraction * steps), part: part)

                    #expect(!caption.isEmpty)
                    #expect(try renderer.snapshot(width: 64, height: 36).width == 64)
                }
            }
        }
    }

    /// Streams only leave locations the lava has already reached.
    @Test @MainActor func lavaFollowsTheRounds() throws {
        let map = try Self.scene(Day07.exampleInput!).maps[0]

        #expect(map.placedByRound.map(\.count) == [3, 1, 1, 1, 1])
        #expect(!map.timeline.hasSprings)

        for arm in map.arms {
            #expect(map.nodes[Int(arm.source)].placed <= arm.start)
            #expect(arm.start < arm.arrive)
            #expect(arm.arrive <= map.timeline.found)
        }
    }

    /// The springs alone, not the snap in the last keyframe, bring every location home.
    @Test @MainActor func springsPullEverythingIntoPlace() throws {
        let map = try Self.scene(Self.plantedText(size: 60)).maps[1]
        let count = map.nodes.count

        #expect(map.timeline.hasSprings)
        #expect(map.looseCount == 0)
        #expect(map.frames.count == (Day07Map.keyframes + 1) * count)
        let beforeLast = map.frames.suffix(2 * count).prefix(count)

        for (node, position) in zip(map.nodes, beforeLast) {
            let away = node.home - position

            #expect((away * away).sum() < 1)
        }

        #expect(map.settled.last == map.pinnedCount)
    }

    private static func scene(_ text: String) throws -> Day07Scene {
        try #require(try Day07.makeScene(input: Input(text), gpu: .shared) as? Day07Scene)
    }
}

/// Grows a map one or two locations at a time, recording true rules that determine every one.
private struct PlantedMap {
    private var random: SplitMix64
    private var places: [(name: String, x: Int, y: Int)] = [("SHOVEL", 1000, -700)]
    private var rules = ["SHOVEL is at 1000,-700"]

    var shovel: String { "\(places[0].x),\(places[0].y)" }
    var barrel: String { "\(places.last!.x),\(places.last!.y)" }

    init(seed: UInt64) { random = SplitMix64(seed: seed) }

    private mutating func pick(_ range: Range<Int>) -> Int {
        range.lowerBound + Int(random.next() % UInt64(range.count))
    }

    /// Names that are unlike "SHOVEL" and "X": Q followed by base-26 digits.
    private mutating func add(x: Int, y: Int) -> String {
        var name = "Q"
        var rest = places.count

        repeat {
            name.unicodeScalars.append(UnicodeScalar(UInt8(65 + rest % 26)))
            rest /= 26
        } while rest > 0

        places.append((name, x, y))
        return name
    }

    private static func signed(_ value: Int) -> String { value < 0 ? "\(value)" : "+\(value)" }

    private static func rule(_ target: String, _ dx: Int, _ dy: Int, from source: String) -> String
    {
        "\(target) is \(signed(dx)),\(signed(dy)) from \(source)"
    }

    mutating func grow() {
        let known = places[pick(0..<places.count)]
        let (dx, dy) = (pick(-300..<300), pick(-300..<300))

        switch pick(0..<3) {
        case 0:  // forwards
            let name = add(x: known.x + dx, y: known.y + dy)

            rules.append(Self.rule(name, dx, dy, from: known.name))

        case 1:  // backwards
            let name = add(x: known.x - dx, y: known.y - dy)

            rules.append(Self.rule(known.name, dx, dy, from: name))

        default:  // two unknowns around a known midpoint, a known distance apart
            let left = add(x: known.x - dx, y: known.y - dy)
            let right = add(x: known.x + dx, y: known.y + dy)

            rules.append("\(known.name) is between \(left) and \(right)")
            rules.append(Self.rule(right, 2 * dx, 2 * dy, from: left))
        }
    }

    /// Plants X behind the last location and shuffles the rules.
    mutating func finish() -> String {
        let last = places[places.count - 1]

        places.append(("X", last.x - 5, last.y + 9))
        rules.append(Self.rule(last.name, 5, -9, from: "X"))

        for i in rules.indices.reversed() {
            rules.swapAt(i, pick(0..<i + 1))
        }

        return rules.joined(separator: "\n")
    }
}
