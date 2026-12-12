import AoCKit
import AoCRender
import AoCShared
import Metal

// Day 8's visualization (Day08Viz.metal). Part 1 builds the string: step N adds N letters, so it
// grows into a triangle, and the password's letters are then traced back to the seed. Part 2's
// string is far too long for that, so it follows only those traces, strip by strip.

extension Day08: Visualizable {
    public static func makeScene(input: Input, gpu: GPU) throws -> any VisualizationScene {
        try Day08Scene(solution: Day08(input: input, gpu: gpu))
    }
}

@MainActor
final class Day08Scene: VisualizationScene {
    /// The word has to fit on the screen.
    nonisolated static let maxLetters = 32

    let instances: GPUBuffer<AoCInstance>
    var instanceCount: Int { instances.count }
    let bounds = SceneBounds(min: SIMD3(-8, 0, -4), max: SIMD3(8, 2, 8))
    var preferredView: CameraView { CameraView(yaw: 0, pitch: 1.1, distanceScale: 1) }
    var stepCount: Int { stepCount(part: .one) }

    func stepCount(part: PuzzlePart) -> Int {
        Int((part == .two ? dive.end : triangle.end).rounded(.up))
    }

    let triangle: Day08Triangle
    let dive: Day08Dive
    private let passwords: [String]
    private let params: [Day08VizParams]
    private let tiles: GPUBuffer<Day08Tile>
    private let arcs: GPUBuffer<Day08Arc>
    private let steps: GPUBuffer<SIMD2<Float>>
    private let pipeline: any MTLComputePipelineState

    nonisolated init(solution: Day08) throws {
        let gpu = solution.gpu
        let seed = solution.seed.array
        let start = Int(solution.params.start)
        let length = Int(solution.params.length)

        guard length <= Self.maxLetters else {
            throw SolutionError.malformedInput("the password is too long to draw")
        }

        guard
            let triangle = Day08Triangle(
                chains: Day08Chains(seed: seed, start: start, length: length)
            )
        else {
            throw SolutionError.malformedInput("the password starts too far in to draw part 1")
        }

        let farStart = start + Int(Day08.part2Shift)

        dive = Day08Dive(chains: Day08Chains(seed: seed, start: farStart, length: length))
        self.triangle = triangle
        passwords = [try solution.part1(), try solution.part2()]

        // Both parts share the buffers, part 2's tiles and arcs after part 1's.
        let stages = [triangle.stage, dive.stage]

        tiles = gpu.buffer(stages.flatMap(\.tiles), label: "tiles")
        arcs = gpu.buffer(stages.flatMap(\.arcs), label: "arcs")
        steps = gpu.buffer(triangle.steps, label: "steps")

        params = stages.enumerated()
            .map { index, stage in
                var params = Day08VizParams()

                params.dimAt = stage.dimAt
                params.tileFirst = index == 0 ? 0 : UInt32(stages[0].tiles.count)
                params.tileCount = UInt32(stage.tiles.count)
                params.arcFirst = index == 0 ? 0 : UInt32(stages[0].arcs.count)
                params.arcCount = UInt32(stage.arcs.count)
                params.seedLength = UInt32(seed.count)
                params.firstStep = 1
                return params
            }

        let boxes = stages.map {
            $0.tiles.count * Int(DAY08_TILE_BOXES) + $0.arcs.count * Int(DAY08_ARC_BEADS)
        }

        instances = gpu.buffer(count: boxes.max() ?? 1, of: AoCInstance.self, label: "instances")
        pipeline = try gpu.kernel("day08_instances")
    }

    func update(_ frame: FrameContext) throws {
        let time = Float(frame.step) + frame.progress
        var params = params[frame.part == .two ? 1 : 0]

        params.time = time

        if frame.part == .one,
            let first = triangle.steps.firstIndex(where: { $0.x + $0.y > time }),
            let last = triangle.steps.lastIndex(where: { $0.x <= time }), first <= last
        {
            params.firstStep = UInt32(first + 1)
            params.lastStep = UInt32(last + 1)
        }

        try frame.gpu.encode(into: frame.commandBuffer) { encoder in
            encoder.dispatch(
                pipeline,
                count: instances.count,
                .buffer(tiles),
                .buffer(arcs),
                .buffer(steps),
                .buffer(instances),
                .value(params)
            )
        }
    }

    // MARK: Camera

    func cameraFocus(step: Int, progress: Float, part: PuzzlePart) -> SIMD3<Float>? {
        let time = Float(step) + progress

        return part == .two ? dive.focus(at: time) : triangle.focus(at: time)
    }

    func cameraRadius(step: Int, progress: Float, part: PuzzlePart) -> Float? {
        let time = Float(step) + progress

        return part == .two ? dive.radius(at: time) : triangle.radius(at: time)
    }

    // MARK: Captions

    /// `value` with commas between the thousands.
    nonisolated static func grouped(_ value: Int) -> String {
        let digits = Array(String(value))

        return digits.enumerated()
            .map { index, digit in
                index > 0 && (digits.count - index).isMultiple(of: 3) ? ",\(digit)" : "\(digit)"
            }
            .joined()
    }

    func caption(step: Int, part: PuzzlePart) -> String {
        let time = Float(step) + 0.5
        let answer = part == .two ? dive.answer : triangle.answer

        switch time {
        case answer.wordStart...:
            return "the password is \(passwords[part == .two ? 1 : 0])"

        case answer.returnStart...:
            return "the seed's letters run back up the copies"

        case answer.traceStart...:
            return part == .two ? diveCaption(time) : traceCaption(time)

        default:
            return part == .two
                ? "letter \(Self.grouped(dive.chains.positions[0][0])): nobody is going to build that string"
                : buildCaption(time)
        }
    }

    private func buildCaption(_ time: Float) -> String {
        let seed = String(bytes: triangle.chains.seed, encoding: .utf8) ?? ""

        guard let step = triangle.steps.lastIndex(where: { $0.x <= time }).map({ $0 + 1 }) else {
            return "the seed: \(seed)"
        }

        let length = seed.utf8.count + step * (step + 1) / 2
        let copied = step == 1 ? "letter 1" : "letters \(step) to \(2 * step - 1), reversed"

        return "step \(step) copies \(copied)   (\(Self.grouped(length)) letters)"
    }

    private func traceCaption(_ time: Float) -> String {
        let hop = min(
            Int((time - triangle.answer.traceStart) / triangle.answer.hopTime),
            max(triangle.answer.hops - 1, 0)
        )

        return "where did the password come from? copy \(hop + 1) of \(triangle.answer.hops) back"
    }

    private func diveCaption(_ time: Float) -> String {
        let hop = Int((time - dive.answer.traceStart) / dive.answer.hopTime)

        guard hop < dive.answer.hops - 1 else {
            return "hop \(dive.answer.hops): every letter lands in the seed"
        }

        // Letters one hop from the seed wait for the last hop.
        let sources = dive.chains.positions.filter { $0.count > hop + 2 }
            .map { Day08Chains.source(of: $0[hop], seedLength: dive.chains.seed.count) }
        let steps = Self.span(sources.map(\.step))
        let letters = Self.span(sources.map(\.position))

        return steps.contains(" ")
            ? "hop \(hop + 1): steps \(steps) wrote these, copying from letters \(letters)"
            : "hop \(hop + 1): step \(steps) wrote these, copying letters \(letters) in reverse"
    }

    /// "7" or "5 to 8", for the values' range.
    private static func span(_ values: [Int]) -> String {
        guard let low = values.min(), let high = values.max() else {
            return ""
        }

        return low == high ? grouped(low) : "\(grouped(low)) to \(grouped(high))"
    }
}
