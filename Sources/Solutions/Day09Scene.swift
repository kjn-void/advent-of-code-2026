import AoCKit
import AoCRender
import AoCShared
import Metal

// Day 9's visualization (Day09Viz.metal). Part 1 shows the sweeps: damaged traces start as ghosts
// of every shape and harden into copper as their neighbours rule shapes out. Part 2 starts where
// part 1 stopped, lets the loop rules settle the rest, then runs a current once round the loop.

extension Day09: Visualizable {
    public static func makeScene(input: Input, gpu: GPU) throws -> any VisualizationScene {
        try Day09Scene(solution: Day09(input: input, gpu: gpu))
    }
}

@MainActor
final class Day09Scene: VisualizationScene {
    /// Steps the current takes to go round the loop.
    nonisolated static let pulseSteps = 12
    /// Steps the last frame of each part stays on screen.
    nonisolated static let endingSteps = 2

    let instances: GPUBuffer<AoCInstance>
    var instanceCount: Int { instances.count }
    let bounds: SceneBounds
    var preferredView: CameraView { CameraView(yaw: 0, pitch: 1.0, distanceScale: 0.75) }
    var preferredStepsPerSecond: Double { 1.5 }
    var stepCount: Int { stepCount(part: 1) }

    /// How far around the focus the close-ups keep in view.
    nonisolated static let nearRadius: Float = 9

    nonisolated let replay: Day09Replay
    /// Where part 2 looks first: the middle of the densest patch of traces part 1 left undecided.
    private let loopFocus: SIMD3<Float>
    private let answers: [String?]
    private let params: [Day09VizParams]
    private let board: GPUBuffer<UInt8>
    private let frames: GPUBuffer<UInt8>
    private let order: GPUBuffer<UInt32>
    private let pipeline: any MTLComputePipelineState

    nonisolated init(solution: Day09) throws {
        let gpu = solution.gpu
        let width = Int(solution.params.width)
        let height = Int(solution.params.height)
        replay = Day09Replay(board: solution.board.array, width: width, height: height)
        answers = [try solution.part1(), try? solution.part2()]
        try Self.check(replay, answers: answers)

        let rounds = replay.loop?.rounds ?? [replay.sweeps[replay.sweeps.count - 1]]
        let cellCount = width * height
        board = solution.board
        frames = gpu.buffer((replay.sweeps + rounds).flatMap(\.self), label: "frames")
        order = gpu.buffer(
            replay.loop?.order ?? [UInt32](repeating: .max, count: cellCount),
            label: "order"
        )
        let base = Day09VizParams(
            width: UInt32(width),
            height: UInt32(height),
            firstFrame: 0,
            lastFrame: UInt32(replay.sweeps.count - 1),
            part: 1,
            loopLength: 0,
            time: 0,
            pulseStart: .infinity,
            pulseSteps: Float(Self.pulseSteps)
        )
        var loopParams = base
        loopParams.firstFrame = UInt32(replay.sweeps.count)
        loopParams.lastFrame = UInt32(rounds.count - 1)
        loopParams.part = 2
        if replay.loop != nil {
            loopParams.loopLength = UInt32(replay.traceCount)
            loopParams.pulseStart = Float(rounds.count)
        }
        params = [base, loopParams]
        loopFocus = Self.densest(rounds[0], width: width, height: height)

        let half = SIMD2(Float(width), Float(height)) * 0.5
        bounds = SceneBounds(min: SIMD3(-half.x, -0.2, -half.y), max: SIMD3(half.x, 0.6, half.y))
        instances = gpu.buffer(
            count: cellCount * Int(DAY09_CELL_BOXES) + 1,
            of: AoCInstance.self,
            label: "instances"
        )
        pipeline = try gpu.kernel("day09_instances")
    }

    /// The centre of the square of tiles around the cell with the most undecided traces in it.
    nonisolated private static func densest(
        _ cells: [UInt8],
        width: Int,
        height: Int
    ) -> SIMD3<Float> {
        let reach = 6
        let undecided = cells.map { $0 & Day09Replay.shapes != 0 && $0.nonzeroBitCount > 1 ? 1 : 0 }
        // Summed-area table, so each square is four lookups.
        var sums = [Int](repeating: 0, count: (width + 1) * (height + 1))
        for row in 0..<height {
            for column in 0..<width {
                sums[(row + 1) * (width + 1) + column + 1] =
                    undecided[row * width + column] + sums[row * (width + 1) + column + 1]
                    + sums[(row + 1) * (width + 1) + column] - sums[row * (width + 1) + column]
            }
        }
        func count(_ row: Int, _ column: Int) -> Int {
            let top = max(row - reach, 0)
            let left = max(column - reach, 0)
            let bottom = min(row + reach + 1, height)
            let right = min(column + reach + 1, width)
            return sums[bottom * (width + 1) + right] - sums[top * (width + 1) + right]
                - sums[bottom * (width + 1) + left] + sums[top * (width + 1) + left]
        }
        let best =
            (0..<width * height)
            .max { count($0 / width, $0 % width) < count($1 / width, $1 % width) } ?? 0
        let tile = SIMD2(Float(best % width), Float(best / width)) + 0.5
        return SIMD3(tile.x - Float(width) * 0.5, 0, tile.y - Float(height) * 0.5)
    }

    /// The replay only draws; it has to land on the GPU's answers. Both apply the same rules until
    /// nothing changes, so they have to agree on whether there is a loop at all.
    nonisolated private static func check(_ replay: Day09Replay, answers: [String?]) throws {
        let last = replay.sweeps[replay.sweeps.count - 1]
        guard answers[0] == "\(replay.total(last))" else {
            throw SolutionError.malformedInput("the replayed sweeps disagree with part 1")
        }
        let loopTotal = replay.loop.map { "\($0.prefix[$0.prefix.count - 1])" }
        guard answers[1] == loopTotal else {
            throw SolutionError.malformedInput("the replayed loop disagrees with part 2")
        }
    }

    func stepCount(part: Int) -> Int {
        let frames = part == 2 ? Int(params[1].lastFrame) : Int(params[0].lastFrame)
        let pulse = part == 2 && replay.loop != nil ? Self.pulseSteps : 0
        return frames + 1 + pulse + Self.endingSteps
    }

    func chapters(part: Int) -> [Chapter] {
        let lastFrame = Int(params[part == 2 ? 1 : 0].lastFrame)
        return [
            Chapter(.intro, start: 0, stepsPerSecond: 0.75),
            Chapter(.main, start: 1, stepsPerSecond: preferredStepsPerSecond),
            Chapter(.ending, start: lastFrame + 1, stepsPerSecond: 1),
        ]
    }

    func update(_ frame: FrameContext) throws {
        var params = params[frame.part == 2 ? 1 : 0]
        params.time = Float(frame.step) + frame.progress
        try frame.gpu.encode(into: frame.commandBuffer) { encoder in
            encoder.dispatch(
                pipeline,
                count: instances.count,
                .buffer(board),
                .buffer(frames),
                .buffer(order),
                .buffer(instances),
                .value(params)
            )
        }
    }

    // MARK: Camera

    /// Half the board's diagonal-ish: far enough out to see all of it.
    private var farRadius: Float { 0.6 * Float(max(replay.width, replay.height)) }

    func cameraFocus(step: Int, progress: Float, part: Int) -> SIMD3<Float>? {
        let zoom = zoomedOut(Float(step) + progress, part: part)
        let near = part == 2 ? loopFocus : SIMD3<Float>(0, 0, 0)
        return near + (SIMD3(0, 0, 0) - near) * zoom
    }

    func cameraRadius(step: Int, progress: Float, part: Int) -> Float? {
        let zoom = zoomedOut(Float(step) + progress, part: part)
        return Self.nearRadius * pow(farRadius / Self.nearRadius, zoom)
    }

    /// 0 close up, 1 the whole board. Part 1 pulls back over the first sweeps; part 2 stays close
    /// through the rounds and pulls back as the current starts.
    private func zoomedOut(_ time: Float, part: Int) -> Float {
        let (from, to): (Float, Float) =
            part == 2 && replay.loop != nil
            ? (params[1].pulseStart - 0.7, params[1].pulseStart + 1.3) : (1.5, 7)
        let t = min(max((time - from) / (to - from), 0), 1)
        return t * t * (3 - 2 * t)
    }

    // MARK: Captions

    /// `value` with commas between the thousands.
    nonisolated static func grouped(_ value: some BinaryInteger) -> String {
        let digits = Array(String(value))
        return digits.enumerated()
            .map { index, digit in
                index > 0 && (digits.count - index).isMultiple(of: 3) ? ",\(digit)" : "\(digit)"
            }
            .joined()
    }

    func caption(step: Int, part: Int) -> String {
        part == 2 ? loopCaption(step) : sweepCaption(step)
    }

    private func sweepCaption(_ step: Int) -> String {
        let sweeps = replay.sweeps
        let traces = replay.traceCount
        guard step > 0 else {
            let intact = Day09Replay.settled(sweeps[0])
            return
                "\(replay.width) × \(replay.height) board: \(Self.grouped(intact)) intact traces, "
                + "\(Self.grouped(traces - intact)) damaged ones that could be any of 6 shapes"
        }
        let cells = sweeps[min(step, sweeps.count - 1)]
        let settled = Day09Replay.settled(cells)
        guard step < sweeps.count else {
            return "no sweep changes anything: \(Self.grouped(settled)) traces known, "
                + "\(Self.grouped(traces - settled)) undecided · print time \(answers[0] ?? "")"
        }
        let changed = Day09Replay.changed(sweeps[step - 1], cells)
        return "sweep \(step): \(Self.grouped(changed)) traces lost a shape · "
            + "\(Self.grouped(settled)) of \(Self.grouped(traces)) known · "
            + "print time so far \(Self.grouped(replay.total(cells)))"
    }

    private func loopCaption(_ step: Int) -> String {
        let traces = replay.traceCount
        guard let loop = replay.loop else {
            return "the loop rules can't close one loop through every trace here"
        }
        let rounds = loop.rounds
        guard step > 0 else {
            let undecided = traces - Day09Replay.settled(rounds[0])
            return "part 1 left \(Self.grouped(undecided)) traces undecided; "
                + "one loop has to run through all \(Self.grouped(traces))"
        }
        guard step < rounds.count else {
            return pulseCaption(step, loop: loop)
        }
        let undecided = traces - Day09Replay.settled(rounds[step])
        let cuts = loop.cuts[step]
        let cut = cuts == 0 ? "" : "\(Self.grouped(cuts)) joins cut, they'd close a loop early · "
        return "round \(step): \(cut)\(Self.grouped(undecided)) traces undecided"
    }

    private func pulseCaption(_ step: Int, loop: Day09Replay.Loop) -> String {
        let traces = replay.traceCount
        let start = Float(params[1].pulseStart)
        let share = min(max((Float(step) + 0.5 - start) / Float(Self.pulseSteps), 0), 1)
        let passed = Int(share * Float(traces))
        guard passed < traces else {
            return "one loop through all \(Self.grouped(traces)) traces · "
                + "print time \(answers[1] ?? "")"
        }
        return "the current has passed \(Self.grouped(passed)) of \(Self.grouped(traces)) traces · "
            + "print time so far \(Self.grouped(loop.prefix[passed]))"
    }
}
