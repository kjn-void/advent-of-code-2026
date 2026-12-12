import AoCKit
import AoCRender
import CoreGraphics
import Testing

@testable import Solutions

@Suite("Day 12 — visualization", .requiresGPU)
struct Day12SceneTests {
    /// The traced path, cell by cell, on the expanded map: it only crosses empty space, one step
    /// at a time, from the leftmost column to the rightmost, in as many steps as the solver says.
    @Test(arguments: 0...2)
    func pathWalksThroughTheExpandedMap(expansions: Int) throws {
        try checkPath(Input(Day12.exampleInput!), expansions: expansions)
    }

    @Test(.enabled(if: hasRealInput(Day12.id)))
    func realPathWalksThroughTheExpandedMap() throws {
        try checkPath(try #require(realInput(Day12.id)), expansions: 0)
    }

    private func checkPath(_ input: Input, expansions: Int) throws {
        let schematic = try Day12Schematic(input.text)
        let replay = try Day12Replay(schematic: schematic, gpu: .shared, expansions: expansions)
        let rooms = Day12Tests.rooms(input.text)
        let open = Day12Tests.deploy(rooms, Day12Tests.expand(rooms, expansions: expansions))
        let answer = try Day12(input: input, gpu: .shared, expansions: expansions).part1()

        let path = Self.cells(
            of: .init(depth: 0, type: schematic.workshop, walk: .across),
            at: (0, 0),
            replay
        )

        #expect(String(path.count - 1) == answer)
        #expect(String(replay.links[0].steps) == answer)
        #expect(path.first?.column == 0)
        #expect(path.last?.column == open.count - 1)
        #expect(path.allSatisfy { open[$0.row][$0.column] })

        #expect(
            zip(path, path.dropFirst())
                .allSatisfy { abs($0.row - $1.row) + abs($0.column - $1.column) == 1 }
        )
    }

    /// Every cell the path visits in a block whose top-left corner is at `corner`.
    private static func cells(
        of block: Day12Replay.Block,
        at corner: (row: Int, column: Int),
        _ replay: Day12Replay
    ) -> [(row: Int, column: Int)] {
        let side = replay.side(depth: block.depth)
        let inner = replay.width(depth: block.depth) / side

        return (replay.routes[block] ?? [])
            .flatMap { passage -> [(row: Int, column: Int)] in
                let (row, column) = passage.cell.quotientAndRemainder(dividingBy: side)
                let place = (corner.row + row * inner, corner.column + column * inner)

                guard block.depth < replay.levels else {
                    return [place]
                }

                let child = Day12Replay.Block(
                    depth: block.depth + 1,
                    type: replay.schematic.child(of: block.type, at: passage.cell),
                    walk: passage.walk
                )

                return cells(of: child, at: place, replay)
            }
    }

    /// Each link is the block on the route of the one before it, and takes as many steps as that
    /// route says, so the sum on the way back out is right at every level.
    @Test func linksAddUpToTheAnswer() throws {
        let schematic = try Day12Schematic(Day12.exampleInput!)
        let replay = try Day12Replay(schematic: schematic, gpu: .shared)

        #expect(replay.links.count == Day12.expansions + 2)
        #expect(replay.links[0].steps == 19_472_200)

        for (outer, inner) in zip(replay.links, replay.links.dropFirst()) {
            let passage = outer.route[outer.next]
            let count = Float(outer.route.count)
            let next = Float(outer.next)

            #expect(schematic.child(of: outer.type, at: passage.cell) == inner.type)
            #expect(passage.steps.upperBound - passage.steps.lowerBound == inner.steps)
            #expect(outer.steps(between: SIMD2(next, next + 1)) == inner.steps)
            #expect(outer.steps(between: SIMD2(0, count)) == outer.steps)
        }
    }

    /// The zoom, the link in view and what has been added up carry over from phase to phase.
    @Test func zoomIsContinuous() {
        let levels = 9
        let end = Float(Day12Moment.length(levels: levels))
        var before = Day12Moment(time: 0, levels: levels)

        for time in stride(from: 0.01, through: end, by: 0.01) {
            let moment = Day12Moment(time: time, levels: levels)
            let moved = Float(moment.root) + moment.zoom - Float(before.root) - before.zoom

            #expect(abs(moved) < 0.03, "jumps at \(time)")
            before = moment
        }

        #expect(before.phase == .ending)
        #expect(Day12Moment(time: 20, levels: levels).root == levels)
    }

    @Test @MainActor func sceneRendersEveryPhase() throws {
        let renderer = try Renderer(gpu: .shared)
        let single = "Room \"T\":\n\nT\n\n#.#\n...\n#.#\n"
        let texts = [Day12.exampleInput!, single] + [realInput(Day12.id)?.text].compactMap(\.self)

        for text in texts {
            let scene = try Day12.makeScene(input: Input(text), gpu: .shared)

            renderer.onError = { Issue.record($0) }
            renderer.scene = scene
            renderer.playback.reset(for: scene)

            for position in [0, 2.5, 4.4, 10, 16.9, 18.5, 22, 25.4, 30, 38.2, 41.9] {
                renderer.playback.position = position
                #expect(!scene.caption(step: Int(position), part: .one).isEmpty)
                #expect(try renderer.snapshot(width: 64, height: 36).width == 64)
                #expect(scene.instanceCount > 0)
            }
        }
    }
}
