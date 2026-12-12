import AoCKit
import AoCRender
import AoCShared
import Metal

// Day 6's visualization (Day06Viz.metal). Part 1 is a jigsaw puzzle: the lights wait in a pile
// beside the board and fly in frame first (the four corners, then the edges), then ring by ring
// inward, until the last piece, the middle, drops in. Part 2 takes the finished board, flips and
// turns it until lights 1, 2 and 3 sit under their pegs on the coordinate plane, then finds the
// target light.

extension Day06: Visualizable {
    public static func makeScene(input: Input, gpu: GPU) throws -> any VisualizationScene {
        try Day06Scene(solution: Day06(input: input, gpu: gpu))
    }
}

@MainActor
final class Day06Scene: VisualizationScene {
    let instances: GPUBuffer<AoCInstance>
    var instanceCount: Int { instances.count }
    let bounds: SceneBounds
    var preferredView: CameraView { CameraView(yaw: 0, pitch: 1.0, distanceScale: 0.75) }
    var stepCount: Int { stepCount(part: .one) }
    var preferredStepsPerSecond: Double { 1 }

    func stepCount(part: PuzzlePart) -> Int {
        Int(
            (part == .one ? params.timeline.middleLands + 3 : params.timeline.revealStart + 3.5)
                .rounded(.up)
        )
    }

    /// Seconds before the first piece leaves the pile.
    nonisolated static let leadIn = 1.5

    private let solution: Day06
    private let pipeline: any MTLComputePipelineState
    private let pieces: GPUBuffer<Day06Piece>
    private let wires: GPUBuffer<SIMD2<UInt32>>
    private let lines: GPUBuffer<Day06Line>
    private var params: Day06VizParams
    /// Part 1: the order the pieces go in, and the pace they go at.
    let order: [Int]
    let pace: Pace
    let rings: [Int]
    private let answers: (middle: String, target: String?)
    private let anchors: [(id: UInt32, x: Int32, y: Int32)]
    private let target: UInt32
    private let corners: Int

    typealias Anchor = (id: UInt32, x: Int32, y: Int32)

    /// The solved grid and the order its pieces go in.
    struct Jigsaw {
        let cells: [(row: Int, col: Int)]
        let side: Int
        let order: [Int]
        let rings: [Int]
        let pace: Pace
    }

    typealias Located = (target: UInt32, anchors: [Anchor], answer: String)

    nonisolated init(solution: Day06) throws {
        self.solution = solution
        let gpu = solution.gpu
        let middle = try solution.part1()
        let located = Self.locate(solution)
        let result = solution.result[0]

        answers = (middle, located?.answer)
        anchors = located?.anchors ?? []
        target = located?.target ?? 0

        let (cells, side) = Self.cells(solution: solution, result: result)
        let lights = cells.count

        rings = cells.map { min($0.row, $0.col, side - $0.row, side - $0.col) }
        corners = cells.filter { Self.isCorner($0, side: side) }.count
        order = Self.jigsawOrder(cells: cells, rings: rings, side: side)

        pace = Pace([
            .init(items: corners, stepsPerItem: 0.7),
            .init(items: 4 * side - corners, stepsPerItem: 0.05),
            .init(items: lights - 4 * side - 1, stepsPerItem: 0.012),
            .init(items: 1, stepsPerItem: 2.5),
        ])

        let half = Float(side) / 2
        let pileWidth = Float(side + 1) * 0.75
        let jigsaw = Jigsaw(cells: cells, side: side, order: order, rings: rings, pace: pace)
        let placed = Self.pieces(jigsaw, ids: solution.ids.array, located: located)

        pieces = gpu.buffer(placed, label: "pieces")
        let edges = Self.wires(solution: solution)

        wires = gpu.buffer(edges.isEmpty ? [SIMD2(0, 0)] : edges, label: "wires")

        var params = Self.params(placed, wires: edges.count, side: side, middle: middle)
        let planeLines = Self.plane(params: &params, result: result, located: located)

        lines = gpu.buffer(planeLines.isEmpty ? [Day06Line()] : planeLines, label: "lines")
        self.params = params

        let count =
            lights + edges.count + Int(DAY06_BOARD) + Int(DAY06_LABEL_CHARS) * 35
            + Int(DAY06_ANCHORS)
            + Int(DAY06_MAX_LINES) * (1 + Int(DAY06_TICK_CHARS) * 35)

        instances = gpu.buffer(count: count, of: AoCInstance.self, label: "day06 instances")
        pipeline = try gpu.kernel("day06_instances")

        bounds = SceneBounds(
            min: SIMD3(-half - 1.5, 0, -half - 2.5),
            max: SIMD3(half + 3 + pileWidth, 2, half + 1.5)
        )
    }

    nonisolated static func params(
        _ placed: [Day06Piece],
        wires: Int,
        side: Int,
        middle: String
    ) -> Day06VizParams {
        var params = Day06VizParams()

        params.board.lights = UInt32(placed.count)
        params.board.wires = UInt32(wires)
        params.board.maxRing = UInt32(max(side / 2, 1))
        params.board.middle = UInt32(placed.firstIndex { $0.flags & DAY06_MIDDLE != 0 } ?? 0)

        params.board.target = UInt32(
            placed.firstIndex { $0.flags & DAY06_TARGET != 0 } ?? placed.count
        )

        params.board.halfSide = Float(side) / 2
        params.labels.middleText = SceneUtil.pack(middle)
        params.timeline.middleLands =
            placed.map { $0.flags & DAY06_MIDDLE != 0 ? $0.start + $0.flight : 0 }.max() ?? 0
        return params
    }

    /// Part 2 with the puzzle's anchors, or the puzzle text's example ones for its example.
    nonisolated static func locate(_ solution: Day06) -> Located? {
        for (target, anchors) in [
            (Day06.target, Day06.anchors), (Day06.exampleTarget, Day06.exampleAnchors),
        ] {
            if let answer = try? solution.locate(target, anchors: anchors) {
                return (target, anchors, answer)
            }
        }

        return nil
    }

    /// Every light's (row, column), from two neighboring corners' distances, as `day06_orient`
    /// reads them; and the wires along a side.
    nonisolated static func cells(
        solution: Day06,
        result: Day06Result
    ) -> ([(row: Int, col: Int)], Int) {
        let lights = solution.ids.count
        let side = Int(result.grid.side)
        let distance = solution.distance.array
        let neighborRow = Int(result.grid.neighborCorner) * lights

        let cells = (0..<lights)
            .map { light in
                let a = Int(distance[light])
                let b = Int(distance[neighborRow + light])

                return (row: (a + b - side) / 2, col: (a - b + side) / 2)
            }

        return (cells, side)
    }

    nonisolated static func isCorner(_ cell: (row: Int, col: Int), side: Int) -> Bool {
        (cell.row == 0 || cell.row == side) && (cell.col == 0 || cell.col == side)
    }

    /// Each light's pile and board places, and when it flies from one to the other.
    nonisolated static func pieces(
        _ jigsaw: Jigsaw,
        ids: [UInt32],
        located: Located?
    ) -> [Day06Piece] {
        let (cells, side, order, rings, pace) = (
            jigsaw.cells, jigsaw.side, jigsaw.order, jigsaw.rings, jigsaw.pace
        )

        let half = Float(side) / 2
        let pileWidth = Float(side + 1) * 0.75
        var placed = [Day06Piece](repeating: Day06Piece(), count: cells.count)

        for (rank, light) in order.enumerated() {
            let isMiddle = rank == cells.count - 1
            var piece = Day06Piece()

            piece.board = SIMD2(Float(cells[light].row) - half, Float(cells[light].col) - half)

            piece.pile = SIMD3(
                half + 2.5 + pileWidth * SceneUtil.random(light, 0),
                0.12 + 1.1 * SceneUtil.random(light, 1) * SceneUtil.random(light, 2),
                -half + Float(side) * SceneUtil.random(light, 3)
            )

            piece.start = Float(leadIn + pace.start(of: rank))
            piece.flight = Float(isMiddle ? 1.6 : min(max(pace.stepsPerItem(rank) * 5, 0.45), 1.4))
            piece.ring = UInt32(rings[light])
            piece.flags = isMiddle ? DAY06_MIDDLE : 0

            if let located, ids[light] == located.target {
                piece.flags |= DAY06_TARGET
            }

            for (k, anchor) in (located?.anchors ?? []).enumerated() where ids[light] == anchor.id {
                piece.flags |= DAY06_ANCHOR_0 << UInt32(k)
            }

            placed[light] = piece
        }

        return placed
    }

    /// Every wire's two lights, once.
    nonisolated static func wires(solution: Day06) -> [SIMD2<UInt32>] {
        let offsets = solution.offsets.array
        let neighbors = solution.neighbors.array

        return (0..<solution.ids.count)
            .flatMap { light in
                (Int(offsets[light])..<Int(offsets[light + 1]))
                    .filter { Int(neighbors[$0]) > light }
                    .map { SIMD2(UInt32(light), neighbors[$0]) }
            }
    }

    /// Part 2: how the board flips and turns, its timeline, and the coordinate lines around where
    /// it lands (board-centered).
    nonisolated static func plane(
        params: inout Day06VizParams,
        result: Day06Result,
        located: Located?
    )
        -> [Day06Line]
    {
        var planeLines: [Day06Line] = []

        params.timeline.flipStart = Float(leadIn)

        if let located {
            planeLines = applyLocatedPlane(params: &params, result: result, located: located)
        }

        let flipped = params.transform.flags & DAY06_TRANSFORM_FLIPPED != 0

        params.timeline.turnStart = params.timeline.flipStart + (flipped ? 2.5 : 0)
        params.timeline.settleStart =
            params.timeline.turnStart
            + (params.transform.turn != 0 || params.transform.spacing != 1 ? 2.5 : 0.5)
        params.timeline.revealStart = params.timeline.settleStart + 1
        params.board.lines = UInt32(planeLines.count)
        return planeLines
    }

    nonisolated private static func applyLocatedPlane(
        params: inout Day06VizParams,
        result: Day06Result,
        located: Located
    ) -> [Day06Line] {
        let (first, second) = gridBasis(orientation: result.grid.orientation)

        params.transform.flags =
            first.x * second.y - second.x * first.y < 0 ? DAY06_TRANSFORM_FLIPPED : 0
        params.transform.turn = atan2(Float(first.y), Float(first.x))
        let spacing = Float(result.grid.spacing)

        params.transform.spacing = spacing
        let center =
            SIMD2<Float>(Float(result.grid.offsetX), Float(result.grid.offsetY))
            + spacing * params.board.halfSide
            * SIMD2(Float(first.x + second.x), Float(first.y + second.y))
        let pegs = located.anchors.map { SIMD2(Float($0.x), Float($0.y)) - center }

        params.transform.pegs = (pegs[0], pegs[1], pegs[2])
        params.labels.targetText = SceneUtil.pack(located.answer)
        return gridCoordinateLines(center: center, reach: spacing * params.board.halfSide + 6)
    }

    nonisolated private static func gridBasis(
        orientation: UInt32
    ) -> (first: SIMD2<Int32>, second: SIMD2<Int32>) {
        let swapAxes = orientation & 1 != 0
        let mirror = SIMD2<Int32>(orientation & 2 != 0 ? -1 : 1, orientation & 4 != 0 ? -1 : 1)
        let first = SIMD2<Int32>(swapAxes ? 0 : 1, swapAxes ? 1 : 0) &* mirror
        let second = SIMD2<Int32>(swapAxes ? 1 : 0, swapAxes ? 0 : 1) &* mirror

        return (first, second)
    }

    nonisolated private static func gridCoordinateLines(
        center: SIMD2<Float>,
        reach: Float
    ) -> [Day06Line] {
        var lines: [Day06Line] = []

        for (axis, alongZ) in [(0, UInt32(1)), (1, UInt32(0))] {
            let low = Int(((center[axis] - reach) / 10).rounded(.up))
            let high = Int(((center[axis] + reach) / 10).rounded(.down))

            for tick in stride(from: low, through: high, by: 1)

            where lines.count < Int(DAY06_MAX_LINES) {
                let text = SceneUtil.pack(String(tick * 10).prefix(Int(DAY06_TICK_CHARS)))

                lines.append(
                    Day06Line(
                        text: text,
                        at: Float(tick * 10) - center[axis],
                        alongZ: alongZ,
                        pad: (0, 0)
                    )
                )
            }
        }

        return lines
    }

    /// Frame first (corners, then the edges), then each ring inward, each ring clockwise.
    nonisolated static func jigsawOrder(
        cells: [(row: Int, col: Int)],
        rings: [Int],
        side: Int
    ) -> [Int] {
        func walk(_ cell: (row: Int, col: Int), ring: Int) -> Int {
            let length = side - 2 * ring  // steps along one side of this ring
            let far = side - ring

            switch true {
            case cell.row == ring: return cell.col - ring
            case cell.col == far: return length + cell.row - ring
            case cell.row == far: return 2 * length + far - cell.col
            default: return 3 * length + far - cell.row
            }
        }

        return cells.indices.sorted { a, b in
            let keyA = (
                rings[a], isCorner(cells[a], side: side) ? 0 : 1, walk(cells[a], ring: rings[a])
            )

            let keyB = (
                rings[b], isCorner(cells[b], side: side) ? 0 : 1, walk(cells[b], ring: rings[b])
            )

            return keyA < keyB
        }
    }

    func update(_ frame: FrameContext) throws {
        var params = params

        params.board.part = UInt32(frame.part.rawValue)
        params.timeline.time = Float(frame.step) + frame.progress

        try frame.gpu.encode(into: frame.commandBuffer) { encoder in
            encoder.dispatch(
                pipeline,
                count: instances.count,
                .buffer(pieces),
                .buffer(wires),
                .buffer(lines),
                .buffer(instances),
                .value(params)
            )
        }
    }

    func caption(step: Int, part: PuzzlePart) -> String {
        let time = Double(step) + 0.5

        return part == .one ? jigsawCaption(time: time) : placingCaption(time: Float(time))
    }

    private func jigsawCaption(time: Double) -> String {
        let lights = order.count
        let ending = "the last piece is the middle: light \(answers.middle)"

        guard time >= Self.leadIn, let (rank, _) = pace.item(at: time - Self.leadIn) else {
            return time < Self.leadIn
                ? "\(lights) loose pieces: the corners have 2 wires, the edges 3, the rest 4"
                : ending
        }

        let ring = rings[order[rank]]
        let frame = rings.filter { $0 == 0 }.count
        let maxRing = params.board.maxRing

        switch true {
        case rank < corners: return "the frame: corner \(rank + 1) of \(corners), two wires each"
        case ring == 0: return "the frame: edge piece \(rank - corners + 1) of \(frame - corners)"
        case rank == lights - 1: return ending
        default: return "ring \(ring) of \(maxRing): fitting against the ring outside it"
        }
    }

    private func placingCaption(time t: Float) -> String {
        guard let answer = answers.target else {
            return "light \(Day06.target) isn't in this input"
        }

        let pegs = anchors.map { "\($0.id) → \($0.x),\($0.y)" }.joined(separator: "   ")
        let degrees = Int((params.transform.turn * 180 / .pi).rounded())
        let anchorIDs = anchors.map { "\($0.id)" }.joined(separator: ", ")

        switch t {
        case ..<params.timeline.flipStart:
            return "the finished board; its lights must land on the pegs: \(pegs)"

        case ..<params.timeline.turnStart: return "flip the board over"

        case ..<params.timeline.settleStart:
            return params.transform.turn == 0 ? "no turn needed" : "turn it \(degrees)°"

        case ..<params.timeline.revealStart: return "lights \(anchorIDs) sit on their pegs"

        default: return "light \(target) is at \(answer)"
        }
    }
}
