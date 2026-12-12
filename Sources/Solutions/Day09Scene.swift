import AoCKit
import AoCRender
import AoCShared
import Metal

// Day 9's visualization (Day09Viz.metal).
// Part 1: damaged traces hover as 3D cyan uncertainty holograms that collapse as neighbors rule
// shapes out, sending glowing heat-map solder waves across a 3D PCB before dimming to highlight
// the still-undecided cracks and revealing the 3D answer plate.
// Part 2: connected path components wear distinct rainbow hues; the camera visits hero early-loop
// cuts up close (lifting the threatening path into 3D and snipping its crimson short-circuit arc),
// then pulls back as the rainbow mosaic unifies into one Hamiltonian loop swept by racing comets.

extension Day09: Visualizable {
    public static func makeScene(input: Input, gpu: GPU) throws -> any VisualizationScene {
        try Day09Scene(solution: Day09(input: input, gpu: gpu))
    }
}

/// Planned hero cut for Part 2's close-up spotlight beats.
struct Day09HeroCut: Sendable {
    let round: Int
    let event: Day09Replay.CutEvent
    let start: Float
    let duration: Float
    var snipTime: Float { start + 1.95 }
    var end: Float { start + duration }
}

/// Single source of truth for Part 1 and Part 2 timing, frame mapping, hero cuts, and camera cues.
struct Day09Timeline: Sendable {
    static let leadIn: Float = 1.6
    static let heroDuration: Float = 3.6
    static let normalRound: Float = 0.85
    static let ribbonSteps: Float = 9.0
    static let endingSteps: Float = 3.5

    /// Timeline start time of each Part 1 sweep (`sweepStarts[0]` = leadIn).
    let sweepStarts: [Float]
    let part1End: Float
    let part1FinaleStart: Float
    let part1LabelStart: Float

    /// Timeline start time of each Part 2 round (`roundStarts[0]` = leadIn).
    let roundStarts: [Float]
    let heroCuts: [Day09HeroCut]
    let chaseSteps: Float
    let pulseStart: Float
    let pulseSteps: Float
    let part2LabelStart: Float
    let part2End: Float

    init(replay: Day09Replay) {
        let sweeps = max(replay.sweeps.count - 1, 0)

        sweepStarts = Self.buildSweepStarts(count: sweeps)
        let sweepsDone = sweepStarts.last ?? Self.leadIn

        part1FinaleStart = sweepsDone + 0.6
        part1LabelStart = part1FinaleStart + 0.5
        part1End = part1LabelStart + Self.endingSteps

        guard let loop = replay.loop else {
            roundStarts = [Self.leadIn]
            heroCuts = []
            chaseSteps = 0
            pulseStart = .infinity
            pulseSteps = Self.ribbonSteps
            part2LabelStart = .infinity
            part2End = Self.leadIn + 2.0
            return
        }

        let picked = Self.pickHeroCuts(loop: loop)

        let (starts, heroes) = Self.buildRoundSchedule(
            roundCount: max(loop.rounds.count - 1, 0),
            picked: picked
        )

        roundStarts = starts
        heroCuts = heroes
        let roundsDone = starts.last ?? Self.leadIn

        chaseSteps = max(replay.width, replay.height) >= 30 ? 4.0 : 0
        pulseStart = roundsDone + 0.5
        pulseSteps = chaseSteps + Self.ribbonSteps
        part2LabelStart = pulseStart + pulseSteps - 1.4
        part2End = pulseStart + pulseSteps + 3.0
    }

    private static func buildSweepStarts(count: Int) -> [Float] {
        var starts: [Float] = [leadIn]

        guard count > 0 else {
            return starts
        }

        var time = leadIn
        let tailCount = max(count - 10, 1)
        let tailStep = min(0.32, max(0.16, 4.5 / Float(tailCount)))

        for sweep in 1...count {
            let duration: Float =
                switch sweep {
                case 1...4: 1.05
                case 5...10: 0.72 - 0.06 * Float(sweep - 5)
                default: tailStep
                }

            time += duration
            starts.append(time)
        }

        return starts
    }

    private static func pickHeroCuts(loop: Day09Replay.Loop) -> [Int: Day09Replay.CutEvent] {
        let roundsWithCuts = (1..<loop.cutEvents.count).filter { !loop.cutEvents[$0].isEmpty }

        guard !roundsWithCuts.isEmpty else {
            return [:]
        }

        var picked: [Int: Day09Replay.CutEvent] = [:]

        // Hero 1: earliest round with cuts, picking a compact snake (~30–80 cells) that fits on screen.
        if let first = roundsWithCuts.first,
            let event = loop.cutEvents[first]
                .min(by: {
                    abs($0.pathLength - 42) < abs($1.pathLength - 42)
                })
        {
            picked[first] = event
        }

        // Hero 2: a middle round with a medium-large snake (~180–600 cells).
        if roundsWithCuts.count >= 3 {
            let mid = roundsWithCuts[min(2, roundsWithCuts.count - 2)]

            if let event = loop.cutEvents[mid]
                .min(by: {
                    abs($0.pathLength - 320) < abs($1.pathLength - 320)
                })
            {
                picked[mid] = event
            }
        }

        // Hero 3: a later round with a dramatic large-component cut.
        if roundsWithCuts.count >= 5 {
            let late = roundsWithCuts[min(5, roundsWithCuts.count - 1)]

            if let event = loop.cutEvents[late].max(by: { $0.pathLength < $1.pathLength }) {
                picked[late] = event
            }
        }

        return picked
    }

    private static func buildRoundSchedule(
        roundCount: Int,
        picked: [Int: Day09Replay.CutEvent]
    ) -> ([Float], [Day09HeroCut]) {
        var starts: [Float] = [leadIn]
        var heroes: [Day09HeroCut] = []

        guard roundCount > 0 else {
            return (starts, heroes)
        }

        var time = leadIn

        for round in 1...roundCount {
            if let event = picked[round] {
                heroes.append(
                    Day09HeroCut(round: round, event: event, start: time, duration: heroDuration)
                )

                time += heroDuration
            } else {
                time += normalRound
            }

            starts.append(time)
        }

        return (starts, heroes)
    }

    /// Continuous Part 1 frame index in `[0, sweepStarts.count - 1]`.
    func part1Frame(at time: Float) -> Float {
        Self.interpolate(time: time, starts: sweepStarts)
    }

    /// Continuous Part 2 frame index in `[0, roundStarts.count - 1]`, holding before each hero snip.
    func part2Frame(at time: Float) -> Float {
        guard roundStarts.count > 1 else {
            return 0
        }

        if time <= roundStarts[0] {
            return 0
        }

        for index in 0..<(roundStarts.count - 1) {
            let start = roundStarts[index]
            let end = roundStarts[index + 1]

            if time < end {
                if let hero = heroCuts.first(where: { $0.round == index + 1 }) {
                    // Hold previous frame until snip, then transition smoothly into the cut result.
                    let blend = simd_smoothstep(hero.snipTime + 0.05, hero.snipTime + 0.95, time)

                    return Float(index) + blend
                }

                return Float(index) + min(max((time - start) / max(end - start, 0.01), 0), 1)
            }
        }

        return Float(roundStarts.count - 1)
    }

    private static func interpolate(time: Float, starts: [Float]) -> Float {
        guard starts.count > 1 else {
            return 0
        }

        if time <= starts[0] {
            return 0
        }

        for index in 0..<(starts.count - 1) {
            let start = starts[index]
            let end = starts[index + 1]

            if time < end {
                return Float(index) + min(max((time - start) / max(end - start, 0.01), 0), 1)
            }
        }

        return Float(starts.count - 1)
    }

    /// Active hero cut at `time`, if any.
    func activeHero(at time: Float) -> Day09HeroCut? {
        heroCuts.first { time >= $0.start && time < $0.end }
    }
}

@MainActor
final class Day09Scene: VisualizationScene {
    let instances: GPUBuffer<AoCInstance>
    var instanceCount: Int { instances.count }
    let bounds: SceneBounds
    var preferredView: CameraView { CameraView(yaw: 0, pitch: 0.96, distanceScale: 0.72) }
    var preferredStepsPerSecond: Double { 1.0 }
    var stepCount: Int { stepCount(part: .one) }

    nonisolated let replay: Day09Replay
    nonisolated let timeline: Day09Timeline
    private let part1Focus: SIMD3<Float>
    private let answers: [String?]
    private let baseParams: [Day09VizParams]
    private let board: GPUBuffer<UInt8>
    private let frames: GPUBuffer<UInt8>
    private let settledTimes: GPUBuffer<Float>
    private let pathRoots: GPUBuffer<UInt32>
    private let order: GPUBuffer<UInt32>
    private let cuts: GPUBuffer<Day09Cut>
    private let pipeline: any MTLComputePipelineState

    nonisolated init(solution: Day09) throws {
        let gpu = solution.gpu
        let width = Int(solution.params.width)
        let height = Int(solution.params.height)

        replay = Day09Replay(board: solution.board.array, width: width, height: height)
        answers = [try solution.part1(), try? solution.part2()]
        try Self.check(replay, answers: answers)
        timeline = Day09Timeline(replay: replay)

        let cellCount = width * height
        let rounds = replay.loop?.rounds ?? [replay.sweeps[replay.sweeps.count - 1]]
        let rootsByRound =
            replay.loop?.pathRoots ?? [[UInt32](repeating: .max, count: cellCount)]

        board = solution.board
        frames = gpu.buffer((replay.sweeps + rounds).flatMap(\.self), label: "frames")

        settledTimes = gpu.buffer(
            Self.buildSettledTimes(replay: replay, timeline: timeline),
            label: "settledTimes"
        )

        pathRoots = gpu.buffer(rootsByRound.flatMap(\.self), label: "pathRoots")

        order = gpu.buffer(
            replay.loop?.order ?? [UInt32](repeating: .max, count: cellCount),
            label: "order"
        )

        let packedCuts = Self.buildCutBuffer(replay: replay, timeline: timeline)

        cuts = gpu.buffer(
            packedCuts.isEmpty
                ? [Day09Cut(cellA: 0, cellB: 0, pathRoot: 0, cutTime: .infinity)]
                : packedCuts,
            label: "cuts"
        )

        baseParams = Self.makeBaseParams(
            replay: replay,
            timeline: timeline,
            roundsCount: rounds.count,
            cutCount: packedCuts.count,
            answers: answers
        )

        part1Focus = Self.hottestPart1Patch(replay: replay)

        let half = SIMD2(Float(width), Float(height)) * 0.5

        bounds = SceneBounds(
            min: SIMD3(-half.x - 1, -0.3, -half.y - 1),
            max: SIMD3(half.x + 1, 3.0, half.y + 1)
        )

        let totalBoxes =
            cellCount * Int(DAY09_CELL_BOXES)
            + Int(DAY09_BOARD_BOXES + DAY09_ARC_BEADS + DAY09_SPARKS)
            + 1 + Int(DAY09_LABEL_CHARS) * 35

        instances = gpu.buffer(count: totalBoxes, of: AoCInstance.self, label: "instances")
        pipeline = try gpu.kernel("day09_instances")
    }

    nonisolated private static func buildSettledTimes(
        replay: Day09Replay,
        timeline: Day09Timeline
    ) -> [Float] {
        replay.settledSweep.map { sweep in
            if sweep < 0 {
                return .infinity
            }

            if sweep == 0 {
                return 0
            }

            let index = min(sweep, timeline.sweepStarts.count - 1)

            return timeline.sweepStarts[index - 1]
        }
    }

    nonisolated private static func buildCutBuffer(
        replay: Day09Replay,
        timeline: Day09Timeline
    ) -> [Day09Cut] {
        guard let loop = replay.loop else {
            return []
        }

        var list: [Day09Cut] = []

        for round in 1..<loop.cutEvents.count {
            let hero = timeline.heroCuts.first { $0.round == round }
            let baseTime = hero?.snipTime ?? (timeline.roundStarts[round - 1] + 0.15)

            for (idx, event) in loop.cutEvents[round].enumerated() {
                let jitter = hero == nil ? Float(idx % 7) * 0.04 : 0

                list.append(
                    Day09Cut(
                        cellA: UInt32(event.cellA),
                        cellB: UInt32(event.cellB),
                        pathRoot: event.pathRoot,
                        cutTime: baseTime + jitter
                    )
                )
            }
        }

        return list
    }

    nonisolated private static func makeBaseParams(
        replay: Day09Replay,
        timeline: Day09Timeline,
        roundsCount: Int,
        cutCount: Int,
        answers: [String?]
    ) -> [Day09VizParams] {
        let span = Float(max(replay.width, replay.height))
        let labelScale = max(span * 0.0115, 0.18)
        let labelZ = Float(replay.height) * 0.5 + 4.5 * labelScale + 1.0
        var p1 = Day09VizParams()

        p1.board.width = UInt32(replay.width)
        p1.board.height = UInt32(replay.height)
        p1.board.firstFrame = 0
        p1.board.lastFrame = UInt32(max(replay.sweeps.count - 1, 0))
        p1.board.part = 1
        p1.hero.pathRoot = .max
        p1.hero.cellA = .max
        p1.hero.cellB = .max
        p1.playback.pulseStart = .infinity
        p1.playback.pulseSteps = timeline.pulseSteps
        p1.label.start = timeline.part1LabelStart
        p1.label.z = labelZ
        p1.label.scale = labelScale
        p1.label.text = SceneUtil.pack(answers[0].map(Self.formatted) ?? "")

        var p2 = p1

        p2.board.firstFrame = UInt32(replay.sweeps.count)
        p2.board.lastFrame = UInt32(max(roundsCount - 1, 0))
        p2.board.part = 2
        p2.board.cutCount = UInt32(cutCount)
        p2.label.start = timeline.part2LabelStart
        p2.label.text = SceneUtil.pack(answers[1].map(Self.formatted) ?? "")

        if replay.loop != nil {
            p2.board.loopLength = UInt32(replay.traceCount)
            p2.playback.pulseStart = timeline.pulseStart
        }

        return [p1, p2]
    }

    nonisolated private static func formatted(_ numeric: String) -> String {
        guard let value = UInt64(numeric) else {
            return numeric
        }

        return grouped(value)
    }

    /// World position of `cell` on the board.
    nonisolated private func worldPoint(_ cell: Int) -> SIMD3<Float> {
        let x = Float(cell % replay.width) + 0.5 - Float(replay.width) * 0.5
        let z = Float(cell / replay.width) + 0.5 - Float(replay.height) * 0.5

        return SIMD3(x, 0, z)
    }

    /// Center of the patch where the most traces settle during early Part 1 sweeps (1...4).
    nonisolated private static func hottestPart1Patch(replay: Day09Replay) -> SIMD3<Float> {
        let (width, height) = (replay.width, replay.height)
        let reach = min(6, max(min(width, height) / 4, 1))
        let early = replay.settledSweep.map { (1...4).contains($0) ? 1 : 0 }
        var sums = [Int](repeating: 0, count: (width + 1) * (height + 1))

        for row in 0..<height {
            for col in 0..<width {
                sums[(row + 1) * (width + 1) + col + 1] =
                    early[row * width + col] + sums[row * (width + 1) + col + 1]
                    + sums[(row + 1) * (width + 1) + col] - sums[row * (width + 1) + col]
            }
        }

        func score(_ row: Int, _ col: Int) -> Int {
            let (top, left) = (max(row - reach, 0), max(col - reach, 0))
            let (bottom, right) = (min(row + reach + 1, height), min(col + reach + 1, width))

            return sums[bottom * (width + 1) + right] - sums[top * (width + 1) + right]
                - sums[bottom * (width + 1) + left] + sums[top * (width + 1) + left]
        }

        let best =
            (0..<(width * height))
            .max { score($0 / width, $0 % width) < score($1 / width, $1 % width) }
            ?? 0
        let x = Float(best % width) + 0.5 - Float(width) * 0.5
        let z = Float(best / width) + 0.5 - Float(height) * 0.5

        return SIMD3(x, 0, z)
    }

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

    func stepCount(part: PuzzlePart) -> Int {
        Int((part == .two ? timeline.part2End : timeline.part1End).rounded(.up))
    }

    func update(_ frame: FrameContext) throws {
        let time = Float(frame.step) + frame.progress
        var params = baseParams[frame.part == .two ? 1 : 0]

        params.playback.time = time

        if frame.part == .one {
            params.playback.framePos = timeline.part1Frame(at: time)

            params.playback.part1Dim = simd_smoothstep(
                timeline.part1FinaleStart,
                timeline.part1FinaleStart + 1.2,
                time
            )
        } else {
            params.playback.framePos = timeline.part2Frame(at: time)
            applyHeroParams(&params, at: time)
        }

        try frame.gpu.encode(into: frame.commandBuffer) { encoder in
            encoder.dispatch(
                pipeline,
                count: instances.count,
                .buffer(board),
                .buffer(frames),
                .buffer(settledTimes),
                .buffer(pathRoots),
                .buffer(order),
                .buffer(cuts),
                .buffer(instances),
                .value(params)
            )
        }
    }

    private func applyHeroParams(_ params: inout Day09VizParams, at time: Float) {
        guard let hero = timeline.activeHero(at: time) else {
            return
        }

        let local = time - hero.start
        let focusIn = simd_smoothstep(0.0, 0.65, local)
        let focusOut = 1.0 - simd_smoothstep(hero.duration - 0.75, hero.duration, local)

        params.hero.pathRoot = hero.event.pathRoot
        params.hero.cellA = UInt32(hero.event.cellA)
        params.hero.cellB = UInt32(hero.event.cellB)
        params.hero.focus = min(focusIn, focusOut)
        let snipLocal = hero.snipTime - hero.start
        let arcIn = simd_smoothstep(0.85, 1.25, local)
        let arcOff = local < snipLocal ? Float(1.0) : Float(0.0)

        params.hero.arc = arcIn * arcOff
        params.hero.snipAge = time - hero.snipTime
    }

    // MARK: Camera

    private var farRadius: Float { 0.62 * Float(max(replay.width, replay.height)) }

    private var nearRadius: Float {
        min(max(Float(max(replay.width, replay.height)) * 0.12, 6.5), 11)
    }

    func cameraFocus(step: Int, progress: Float, part: PuzzlePart) -> SIMD3<Float>? {
        let time = Float(step) + progress

        return part == .two ? part2Camera(at: time).focus : part1Camera(at: time).focus
    }

    func cameraRadius(step: Int, progress: Float, part: PuzzlePart) -> Float? {
        let time = Float(step) + progress

        return part == .two ? part2Camera(at: time).radius : part1Camera(at: time).radius
    }

    private func part1Camera(at time: Float) -> (focus: SIMD3<Float>, radius: Float) {
        let pullStart = timeline.sweepStarts[min(3, timeline.sweepStarts.count - 1)]
        let pullEnd = timeline.sweepStarts[min(9, timeline.sweepStarts.count - 1)] + 1.2
        let zoom = simd_smoothstep(pullStart, max(pullEnd, pullStart + 2.0), time)

        let labelPull = simd_smoothstep(
            timeline.part1LabelStart - 0.6,
            timeline.part1LabelStart + 0.8,
            time
        )

        let endFocus = SIMD3<Float>(0, 0, baseParams[0].label.z * 0.12)

        let focus = simd_mix(
            part1Focus,
            simd_mix(.zero, endFocus, SIMD3(repeating: labelPull)),
            SIMD3(repeating: zoom)
        )

        let radius = nearRadius * pow(farRadius / max(nearRadius, 1), zoom) * (1 + 0.06 * labelPull)

        return (focus, radius)
    }

    private func part2Camera(at time: Float) -> (focus: SIMD3<Float>, radius: Float) {
        let overviewFocus = SIMD3<Float>(0, 0, 0)

        // 1. Glide into and out of each hero cut close-up.
        for hero in timeline.heroCuts {
            let enter = simd_smoothstep(hero.start - 0.7, hero.start + 0.55, time)
            let exit = 1.0 - simd_smoothstep(hero.end - 0.65, hero.end + 0.6, time)
            let weight = min(enter, exit)

            if weight > 0.001 {
                let mid = (worldPoint(hero.event.cellA) + worldPoint(hero.event.cellB)) * 0.5

                let targetRadius = min(
                    max(nearRadius, Float(hero.event.pathLength).squareRoot() * 1.15),
                    farRadius * 0.55
                )

                let focus = simd_mix(overviewFocus, mid, SIMD3(repeating: weight))
                let radius = farRadius * pow(targetRadius / max(farRadius, 1), weight)

                return (focus, radius)
            }
        }

        // 2. Chase-cam along the leading Hamiltonian comet before pulling out for the full ribbon.
        if let loop = replay.loop, timeline.chaseSteps > 0, time >= timeline.pulseStart - 0.6 {
            let chaseIn = simd_smoothstep(
                timeline.pulseStart - 0.6,
                timeline.pulseStart + 0.5,
                time
            )

            let chaseOut =
                1.0
                - simd_smoothstep(
                    timeline.pulseStart + timeline.chaseSteps - 1.0,
                    timeline.pulseStart + timeline.chaseSteps + 1.4,
                    time
                )

            let weight = min(chaseIn, chaseOut)

            if weight > 0.001 {
                let frac = min(max((time - timeline.pulseStart) / timeline.pulseSteps, 0), 1)
                let place = min(Int(frac * Float(loop.loopCells.count)), loop.loopCells.count - 1)
                let headPos = worldPoint(loop.loopCells[place])
                let chaseRadius = min(max(nearRadius * 1.6, 15), farRadius * 0.5)
                let focus = simd_mix(overviewFocus, headPos, SIMD3(repeating: weight))
                let radius = farRadius * pow(chaseRadius / max(farRadius, 1), weight)

                return (focus, radius)
            }
        }

        let labelPull = simd_smoothstep(
            timeline.part2LabelStart - 0.6,
            timeline.part2LabelStart + 0.8,
            time
        )

        let focus = SIMD3<Float>(0, 0, baseParams[1].label.z * 0.12 * labelPull)

        return (focus, farRadius * (1 + 0.06 * labelPull))
    }

    // MARK: Captions

    nonisolated static func grouped(_ value: some BinaryInteger) -> String {
        let digits = Array(String(value))

        return digits.enumerated()
            .map { index, digit in
                index > 0 && (digits.count - index).isMultiple(of: 3) ? ",\(digit)" : "\(digit)"
            }
            .joined()
    }

    func caption(step: Int, part: PuzzlePart) -> String {
        let time = Float(step) + 0.5

        return part == .two ? loopCaption(at: time) : sweepCaption(at: time)
    }

    private func sweepCaption(at time: Float) -> String {
        let sweeps = replay.sweeps
        let traces = replay.traceCount

        if time < Day09Timeline.leadIn {
            let intact = Day09Replay.settled(sweeps[0])

            return
                "\(replay.width) × \(replay.height) board: \(Self.grouped(intact)) intact traces, "
                + "\(Self.grouped(traces - intact)) damaged holograms"
        }

        if time >= timeline.part1FinaleStart {
            let settled = Day09Replay.settled(sweeps[sweeps.count - 1])

            return "waves stop: \(Self.grouped(settled)) settled, "
                + "\(Self.grouped(traces - settled)) undecided cracks · print time \(answers[0].map(Self.formatted) ?? "")"
        }

        let frame = min(Int(timeline.part1Frame(at: time).rounded(.up)), sweeps.count - 1)
        let cells = sweeps[max(frame, 1)]
        let settled = Day09Replay.settled(cells)
        let changed = Day09Replay.changed(sweeps[max(frame - 1, 0)], cells)

        return "sweep \(frame): \(Self.grouped(changed)) traces narrowed · "
            + "\(Self.grouped(settled)) of \(Self.grouped(traces)) settled · "
            + "print time \(Self.grouped(replay.total(cells)))"
    }

    private func loopCaption(at time: Float) -> String {
        let traces = replay.traceCount

        guard let loop = replay.loop else {
            return "the loop rules can't close one loop through every trace here"
        }

        if time < Day09Timeline.leadIn {
            let paths = loop.pathCounts.first ?? 0
            let undecided = traces - Day09Replay.settled(loop.rounds[0])

            return
                "\(Self.grouped(paths)) separate colored paths, \(Self.grouped(undecided)) traces undecided"
        }

        if let hero = timeline.activeHero(at: time) {
            if time < hero.snipTime {
                return
                    "round \(hero.round): this \(Self.grouped(hero.event.pathLength))-trace path "
                    + "would close a mini-loop early — snipping the forbidden join!"
            }

            return
                "round \(hero.round): join snipped — forced traces lock in and fuse neighboring paths"
        }

        if time < timeline.pulseStart {
            let frame = min(Int(timeline.part2Frame(at: time).rounded(.up)), loop.rounds.count - 1)
            let paths = loop.pathCounts[frame]
            let cuts = loop.cuts[frame]
            let cutText = cuts > 0 ? "\(Self.grouped(cuts)) early joins snipped · " : ""

            return
                "round \(frame): \(cutText)\(Self.grouped(paths)) colored path\(paths == 1 ? "" : "s") remaining"
        }

        let share = min(max((time - timeline.pulseStart) / timeline.pulseSteps, 0), 1)
        let passed = Int(share * Float(traces))

        if passed >= traces {
            return "one single loop through all \(Self.grouped(traces)) traces · "
                + "print time \(answers[1].map(Self.formatted) ?? "")"
        }

        return "powering the \(Self.grouped(traces))-trace loop: \(Self.grouped(passed)) lit · "
            + "print time \(Self.grouped(loop.prefix[passed]))"
    }
}
