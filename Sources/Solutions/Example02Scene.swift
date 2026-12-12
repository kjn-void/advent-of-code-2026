import AoCKit
import AoCRender
import AoCShared
import Metal
import simd

extension Example02: Visualizable {
    public static func makeScene(input: Input, gpu: GPU) throws -> any VisualizationScene {
        try Example02Scene(solution: Example02(input: input, gpu: gpu))
    }

    /// The guard's original walk, read back from the GPU for drawing.
    struct Walk {
        /// State after every tick; `ticks[0]` is the start, the last one is her final cell.
        let ticks: [UInt32]
        /// Tick at which each cell is first entered, or `EXAMPLE02_NONE`.
        let firstVisit: [UInt32]
        /// Visited cells in the order she first reaches them, the start first.
        let order: [UInt32]

        init(_ patrol: Patrol, startState: UInt32) {
            ticks = Array(patrol.ticks.array.prefix(Int(patrol.summary.ticks)))
            firstVisit = patrol.firstVisit.array
            order =
                [startState >> 2]
                + patrol.candidates.array.prefix(Int(patrol.summary.candidateCount))
        }
    }

    /// The loop search per candidate, read back from the GPU for drawing.
    struct LoopSearch {
        /// Candidate cells, in the order the guard first reaches them.
        let candidates: [UInt32]
        /// State the guard is in just before stepping onto each candidate (facing it).
        let starts: [UInt32]
        /// 1 where the candidate traps the guard.
        let loops: GPUBuffer<UInt32>
        let total: Int

        init(_ patrol: Patrol) {
            let count = Int(patrol.summary.candidateCount)

            candidates = Array(patrol.candidates.array.prefix(count))
            starts = Array(patrol.starts.array.prefix(count))
            loops = patrol.loops
            total = patrol.total
        }
    }
}

/// A 2.5D arcade take on the guard's patrol, with the camera following her.
///
/// Part 1, one timeline step per tick: she walks the map leaving a glowing trail (horizontal and
/// vertical bars, so crossings and corners read as "+" like the puzzle's drawings). The score is
/// the number of distinct tiles visited. Stepping onto an already visited tile scores nothing:
/// the tile flashes, a shockwave ripples out and the score shakes and grays out.
///
/// Part 2, one step per candidate obstruction, in the order she reaches them: she walks up to the
/// cell, a crate drops onto it, and a ghost guard runs the altered route. If the ghost gets stuck
/// in a loop, the loop lights up magenta, the crate stays as a magenta marker and the score (loops
/// found) pops; otherwise the ghost walks off the map and the crate sinks.
///
/// Phases are listed in Example02Viz.metal.
@MainActor
final class Example02Scene: VisualizationScene {
    /// Camera pitch; the score is drawn facing it. Must match `kPitch` in Example02Viz.metal.
    nonisolated static let pitch: Float = 1.05
    /// Ticks a ripple lives. Must match `kRippleLife` in Example02Viz.metal.
    nonisolated static let rippleLife = 8.0

    let instances: GPUBuffer<AoCInstance>
    let bounds: SceneBounds
    var instanceCount: Int { instances.count }
    var stepCount: Int { walk.ticks.count }
    var preferredView: CameraView { CameraView(yaw: 0, pitch: Self.pitch, distanceScale: 0.8) }

    private let solution: Example02
    private let walk: Example02.Walk
    private let loopSearch: Example02.LoopSearch
    private let timeline: Example02Timeline

    private let blocked: GPUBuffer<UInt8>
    private let firstHorizontal: GPUBuffer<UInt32>
    private let firstVertical: GPUBuffer<UInt32>
    private let candidateOf: GPUBuffer<UInt32>
    private let route: GPUBuffer<Example02Route>
    private let segments: GPUBuffer<Example02Segment>
    private let seen: GPUBuffer<SIMD2<UInt32>>
    private let drawPipeline: any MTLComputePipelineState
    private let routePipeline: any MTLComputePipelineState
    private var stamp: UInt32 = 0

    /// Score placement relative to the guard: up the screen by `scoreOffset`, voxels `scoreVoxel`.
    private let scoreOffset: Float
    private let scoreVoxel: Float

    nonisolated init(solution: Example02) throws {
        self.solution = solution
        let gpu = solution.gpu
        let patrol = try solution.solve(searchLoops: true)

        walk = Example02.Walk(patrol, startState: solution.startState)
        loopSearch = Example02.LoopSearch(patrol)
        timeline = Example02Timeline(walk: walk, loops: loopSearch, width: solution.width)

        let cells = solution.cellCount

        blocked = solution.blocked
        firstHorizontal = gpu.buffer(timeline.firstHorizontal, label: "firstHorizontal")
        firstVertical = gpu.buffer(timeline.firstVertical, label: "firstVertical")
        var candidateOf = [UInt32](repeating: EXAMPLE02_NONE, count: cells)

        for (index, cell) in loopSearch.candidates.enumerated() {
            candidateOf[Int(cell)] = UInt32(index)
        }

        self.candidateOf = gpu.buffer(candidateOf, label: "candidateOf")
        route = gpu.buffer(count: 1, of: Example02Route.self, label: "route")

        segments = gpu.buffer(
            count: Int(EXAMPLE02_MAX_SEGMENTS),
            of: Example02Segment.self,
            label: "segments"
        )

        seen = gpu.buffer(count: 4 * cells, of: SIMD2<UInt32>.self, label: "seen")
        drawPipeline = try gpu.kernel("example02_instances")
        routePipeline = try gpu.kernel("example02_route")

        let slotCount =
            3 * cells + Int(EXAMPLE02_MAX_SEGMENTS) + Int(EXAMPLE02_ACTOR_SLOTS)
            + Int(EXAMPLE02_RIPPLES * EXAMPLE02_RIPPLE_CUBES)
            + Int(EXAMPLE02_SCORE_DIGITS * EXAMPLE02_GLYPH_PIXELS)

        instances = gpu.buffer(count: slotCount, of: AoCInstance.self, label: "instances")

        // Frame a window around the guard (the camera then follows her), not the whole map.
        let span = Float(min(max(solution.width, solution.height), 24))

        let start = Self.world(
            Int(solution.startState >> 2),
            width: solution.width,
            height: solution.height
        )

        bounds = SceneBounds(
            min: start - SIMD3(span / 2, 0, span / 2),
            max: start + SIMD3(span / 2, 2, span / 2)
        )

        // Put the score near the top of the initial view, at a size that reads at that distance.
        let fieldOfView = Float.pi / 4
        let distance = max(bounds.radius / sin(fieldOfView / 2), 1) * 1.05 * 0.8
        let halfHeight = distance * tan(fieldOfView / 2)

        scoreOffset = halfHeight * 0.66
        scoreVoxel = halfHeight * 0.04
    }

    func stepCount(part: PuzzlePart) -> Int {
        part == .two ? max(loopSearch.candidates.count, 1) : walk.ticks.count
    }

    func preferredStepsPerSecond(part: PuzzlePart) -> Double {
        part == .two
            ? (loopSearch.candidates.count <= 60 ? 0.6 : 3) : (walk.ticks.count <= 200 ? 6 : 15)
    }

    func cameraFocus(step: Int, progress: Float, part: PuzzlePart) -> SIMD3<Float>? {
        guardPose(at: guardTime(step: step, progress: progress, part: part)).position
            * SIMD3(1, 0, 1)
    }

    func update(_ frame: FrameContext) throws {
        var params = makeParams(step: frame.step, progress: frame.progress, part: frame.part)
        let candidate = Int(params.candidate.index)

        try frame.gpu.encode(into: frame.commandBuffer) { encoder in
            if frame.part == .two, candidate < loopSearch.candidates.count {
                stamp = stamp == .max ? 1 : stamp + 1

                let routeParams = Example02RouteParams(
                    size: solution.size,
                    startState: loopSearch.starts[candidate],
                    extra: loopSearch.candidates[candidate],
                    stamp: stamp
                )

                encoder.dispatch(
                    routePipeline,
                    count: 1,
                    .buffer(solution.jumps),
                    .buffer(seen),
                    .buffer(route),
                    .buffer(segments),
                    .value(routeParams)
                )

                encoder.barrier()
            } else {
                params.candidate.cell = EXAMPLE02_NONE
            }

            encoder.dispatch(
                drawPipeline,
                count: instances.count,
                .buffer(blocked),
                .buffer(firstHorizontal),
                .buffer(firstVertical),
                .buffer(candidateOf),
                .buffer(loopSearch.loops),
                .buffer(route),
                .buffer(segments),
                .buffer(instances),
                .value(params)
            )
        }
    }

    func caption(step: Int, part: PuzzlePart) -> String {
        part == .two ? partTwoCaption(candidate: step) : partOneCaption(tick: step)
    }

    // MARK: Frame parameters

    private func makeParams(step: Int, progress: Float, part: PuzzlePart) -> Example02VizParams {
        var params = Example02VizParams()

        params.frame.size = solution.size
        params.frame.part = UInt32(part.rawValue)
        let time = guardTime(step: step, progress: progress, part: part)

        params.frame.time = Float(time)
        let pose = guardPose(at: time)

        params.guard.position = pose.position
        params.guard.direction = pose.direction
        let up = SIMD3<Float>(0, cos(Self.pitch), -sin(Self.pitch))

        params.score.anchor = pose.position * SIMD3(1, 0, 1) + up * scoreOffset
        params.score.voxel = scoreVoxel
        params.guard.bumpCell = EXAMPLE02_NONE
        params.candidate.cell = EXAMPLE02_NONE
        let never: Float = 1e6

        params.score.sinceIncrement = never
        params.score.sinceRevisit = never
        params.score.sinceMilestone = never
        var ripples: [(cell: UInt32, age: Float)] = []

        if part == .two {
            fillPart2Params(
                &params,
                step: step,
                progress: progress,
                ripples: &ripples
            )
        } else {
            fillPart1Params(&params, time: time, ripples: &ripples)
        }

        Self.packRipples(ripples, never: never, into: &params.ripples)
        return params
    }

    private func fillPart2Params(
        _ params: inout Example02VizParams,
        step: Int,
        progress: Float,
        ripples: inout [(cell: UInt32, age: Float)]
    ) {
        let candidate = min(step, max(loopSearch.candidates.count - 1, 0))

        params.candidate.index = UInt32(candidate)
        params.candidate.progress = progress

        guard candidate < loopSearch.candidates.count else {
            return
        }

        params.candidate.cell = loopSearch.candidates[candidate]
        let loops = loopSearch.loops[candidate] != 0

        params.candidate.flags = loops ? EXAMPLE02_CANDIDATE_LOOPS : 0
        let verdict = loops && progress >= 0.8

        params.score.value = UInt32(timeline.loopsBefore[candidate] + (verdict ? 1 : 0))

        if verdict {
            let age = (progress - 0.8) * 40  // the 0.8...1 verdict phase spans one ripple life

            params.score.sinceIncrement = age
            params.score.sinceMilestone = age
            ripples.append((params.candidate.cell, age))
        }
    }

    private func fillPart1Params(
        _ params: inout Example02VizParams,
        time: Double,
        ripples: inout [(cell: UInt32, age: Float)]
    ) {
        let event = timeline.events(at: time)

        params.score.value = event.score
        params.score.sinceIncrement = event.sinceIncrement
        params.score.sinceRevisit = event.sinceRevisit
        params.score.sinceMilestone = event.sinceMilestone

        if let bump = event.bump {
            params.guard.bumpCell = bump.cell
            params.guard.bumpAge = bump.age
        }

        ripples = event.ripples
    }

    private static func packRipples(
        _ ripples: [(cell: UInt32, age: Float)],
        never: Float,
        into target: inout Example02VizRipples
    ) {
        withUnsafeMutableBytes(of: &target.cell) { raw in
            let cells = raw.bindMemory(to: UInt32.self)

            for index in cells.indices {
                cells[index] = index < ripples.count ? ripples[index].cell : EXAMPLE02_NONE
            }
        }

        withUnsafeMutableBytes(of: &target.age) { raw in
            let ages = raw.bindMemory(to: Float.self)

            for index in ages.indices {
                ages[index] = index < ripples.count ? ripples[index].age : never
            }
        }
    }

    /// Where the guard is on her original walk, in ticks. In part 2 she walks from one candidate's
    /// start to the next during the first 15 % of a step.
    private func guardTime(step: Int, progress: Float, part: PuzzlePart) -> Double {
        guard part == .two else {
            return Double(step) + Double(progress)
        }

        let starts = timeline.candidateStartTicks

        guard !starts.isEmpty else {
            return 0
        }

        let candidate = min(step, starts.count - 1)
        let from = Double(candidate > 0 ? starts[candidate - 1] : 0)
        let to = Double(starts[candidate])
        let t = Double(min(max(progress / 0.15, 0), 1))

        return from + (to - from) * t * t * (3 - 2 * t)
    }

    /// Guard position (with a small hop per step) and facing at `time` ticks into her walk.
    private func guardPose(at time: Double) -> (position: SIMD3<Float>, direction: UInt32) {
        let ticks = walk.ticks
        let index = min(max(Int(time.rounded(.down)), 0), ticks.count - 1)
        let fraction = Float(min(max(time - Double(index), 0), 1))
        let current = ticks[index]
        let from = world(Int(current >> 2))
        let to: SIMD3<Float>
        let nextDirection: UInt32

        if index + 1 < ticks.count {
            to = world(Int(ticks[index + 1] >> 2))
            nextDirection = ticks[index + 1] & 3
        } else {  // the last tick: she walks off the map
            let step = Direction.four[Int(current & 3)]

            to = from + SIMD3(Float(step.x), 0, Float(step.y))
            nextDirection = current & 3
        }

        var position = from + (to - from) * fraction

        if to != from {
            position.y = 0.15 * sin(.pi * fraction)
        }

        return (position, fraction < 0.5 ? current & 3 : nextDirection)
    }

    // MARK: Captions

    private func partOneCaption(tick: Int) -> String {
        let ticks = walk.ticks

        guard tick < ticks.count else {
            return ""
        }

        let state = ticks[tick]
        let (x, y) = (Int(state >> 2) % solution.width, Int(state >> 2) / solution.width)
        let arrow = ["→", "↓", "←", "↑"][Int(state & 3)]
        var text = "Tick \(tick + 1)/\(ticks.count)   guard at (\(x), \(y)) facing \(arrow)"

        text += "   ·   score \(timeline.scoreAt[tick])/\(walk.order.count)"

        if timeline.streakAt[tick] > 0 {
            text += "   ·   already visited, no points (×\(timeline.streakAt[tick]))"
        }

        if tick == ticks.count - 1 {
            text += "   ·   walks off the map"
        }

        return text
    }

    private func partTwoCaption(candidate: Int) -> String {
        guard candidate < loopSearch.candidates.count else {
            return "No cells to obstruct"
        }

        let cell = Int(loopSearch.candidates[candidate])
        let loops = loopSearch.loops[candidate] != 0

        return "Obstruction \(candidate + 1)/\(loopSearch.candidates.count) at "
            + "(\(cell % solution.width), \(cell / solution.width))   ·   "
            + (loops ? "the guard is stuck in a loop!" : "the guard still escapes")
            + "   ·   loops found \(timeline.loopsBefore[candidate] + (loops ? 1 : 0))/\(loopSearch.total)"
    }

    // MARK: Geometry

    private func world(_ cell: Int) -> SIMD3<Float> {
        Self.world(cell, width: solution.width, height: solution.height)
    }

    /// Center of `cell` in world units: the map is centered on the origin, rows run toward +z.
    nonisolated static func world(_ cell: Int, width: Int, height: Int) -> SIMD3<Float> {
        SIMD3(
            Float(cell % width) - Float(width) / 2 + 0.5,
            0,
            Float(cell / width) - Float(height) / 2 + 0.5
        )
    }
}

/// Per-tick bookkeeping for the part 1 effects (score, revisits, bumps), precomputed once so a
/// frame anywhere on the timeline is a few binary searches.
struct Example02Timeline {
    /// Tick each cell is first crossed horizontally / vertically (trail bars), or EXAMPLE02_NONE.
    var firstHorizontal: [UInt32]
    var firstVertical: [UInt32]
    /// Distinct tiles visited after each tick.
    var scoreAt: [UInt32] = []
    /// Tick of the latest score increase at or before each tick.
    var lastIncrease: [Int] = []
    /// Consecutive moves onto already visited tiles ending at each tick (0 if this tick scored or
    /// was not a move).
    var streakAt: [Int] = []
    /// Moves onto an already visited tile, and the tile.
    var revisits: [Int] = []
    var revisitCells: [UInt32] = []
    /// Ticks where the score reached a multiple of 100.
    var milestones: [Int] = []
    /// Turn ticks and the obstacle the guard turned at.
    var turns: [Int] = []
    var turnObstacles: [UInt32] = []
    /// Part 2: tick at which the guard stands just before each candidate, and loops found before it.
    var candidateStartTicks: [Int]
    var loopsBefore: [Int]

    init(walk: Example02.Walk, loops: Example02.LoopSearch, width: Int) {
        let cells = walk.firstVisit.count

        firstHorizontal = [UInt32](repeating: EXAMPLE02_NONE, count: cells)
        firstVertical = firstHorizontal
        candidateStartTicks = loops.candidates.map { Int(walk.firstVisit[Int($0)]) - 1 }
        var found = 0

        loopsBefore = (0..<loops.candidates.count)
            .map { index in
                defer {
                    found += Int(loops.loops[index])
                }

                return found
            }

        var score: UInt32 = 0

        for (tick, state) in walk.ticks.enumerated() {
            recordTick(
                tick: tick,
                state: state,
                walk: walk,
                width: width,
                score: &score
            )
        }
    }

    private mutating func recordTick(
        tick: Int,
        state: UInt32,
        walk: Example02.Walk,
        width: Int,
        score: inout UInt32
    ) {
        let cell = Int(state >> 2)
        let previous = tick > 0 ? walk.ticks[tick - 1] : state

        recordOrientation(cell: cell, tick: UInt32(tick), horizontal: state & 1 == 0)
        let moved = tick > 0 && previous >> 2 != state >> 2

        if walk.firstVisit[cell] == UInt32(tick) {
            score += 1

            if score.isMultiple(of: 100) {
                milestones.append(tick)
            }
        }

        scoreAt.append(score)

        lastIncrease.append(
            walk.firstVisit[cell] == UInt32(tick) ? tick : lastIncrease.last ?? 0
        )

        recordRevisit(tick: tick, cell: cell, moved: moved, firstVisit: walk.firstVisit[cell])

        if tick > 0, !moved {
            let step = Direction.four[Int(previous & 3)]
            let from = Int(previous >> 2)

            turns.append(tick)
            turnObstacles.append(UInt32(from + step.y * width + step.x))
        }
    }

    private mutating func recordOrientation(cell: Int, tick: UInt32, horizontal: Bool) {
        if horizontal {
            if firstHorizontal[cell] == EXAMPLE02_NONE {
                firstHorizontal[cell] = tick
            }
        } else if firstVertical[cell] == EXAMPLE02_NONE {
            firstVertical[cell] = tick
        }
    }

    private mutating func recordRevisit(tick: Int, cell: Int, moved: Bool, firstVisit: UInt32) {
        if moved, firstVisit < UInt32(tick) {
            revisits.append(tick)
            revisitCells.append(UInt32(cell))
            streakAt.append((streakAt.last ?? 0) + 1)
        } else {
            streakAt.append(moved ? 0 : (streakAt.last ?? 0))
        }
    }

    /// What is going on at `time` ticks into part 1.
    struct Events {
        var score: UInt32
        var sinceIncrement: Float
        var sinceRevisit: Float
        var sinceMilestone: Float
        var bump: (cell: UInt32, age: Float)?
        var ripples: [(cell: UInt32, age: Float)]
    }

    /// Events are dated half a tick before their tick: that is when the guard crosses into the cell.
    func events(at time: Double) -> Events {
        let tick = min(max(Int((time + 0.5).rounded(.down)), 0), scoreAt.count - 1)
        let since = { (eventTick: Int) in Float(time - (Double(eventTick) - 0.5)) }

        var events = Events(
            score: scoreAt[tick],
            sinceIncrement: since(lastIncrease[tick]),
            sinceRevisit: 1e6,
            sinceMilestone: 1e6,
            bump: nil,
            ripples: []
        )

        var index = Self.lastIndex(in: revisits, atMost: time + 0.5)

        if let latest = index {
            events.sinceRevisit = since(revisits[latest])
        }

        while let current = index, events.ripples.count < Int(EXAMPLE02_RIPPLES) {
            let age = since(revisits[current])

            guard Double(age) < Example02Scene.rippleLife else {
                break
            }

            events.ripples.append((revisitCells[current], age))
            index = current > 0 ? current - 1 : nil
        }

        if let latest = Self.lastIndex(in: milestones, atMost: time + 0.5) {
            events.sinceMilestone = since(milestones[latest])
        }

        // A bump starts when the turn tick starts animating, a whole tick before the turn.
        if let latest = Self.lastIndex(in: turns, atMost: time + 1) {
            events.bump = (turnObstacles[latest], Float(time - Double(turns[latest] - 1)))
        }

        return events
    }

    /// Index of the last element `<= limit` in sorted `array`.
    static func lastIndex(in array: [Int], atMost limit: Double) -> Int? {
        var low = 0
        var high = array.count

        while low < high {
            let mid = (low + high) / 2

            if Double(array[mid]) <= limit {
                low = mid + 1
            } else {
                high = mid
            }
        }

        return low > 0 ? low - 1 : nil
    }
}
