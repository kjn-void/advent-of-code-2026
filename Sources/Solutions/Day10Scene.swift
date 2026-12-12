import AoCKit
import AoCRender
import AoCShared
import Metal
import simd

// Day 10's visualization — "Glacier Expedition & Radio Broadcast" (Day10Viz.metal).
//
// All regions float as crystalline ice slabs in a glacial archipelago.
// Part 1: a cyan BFS frost wave ripples out from each robot through its ice canyon, then robots
//   race their shortest paths to their assigned warm shelters while per-region counters tick up
//   and combine into the final 3D product banner.
// Part 2: a 3D radio broadcast tower beside the active region pulses expanding directional rings
//   (↑ → ↓ ←) while every robot moves in lockstep — slamming into ice walls with squash bounces,
//   wall flashes, and bursts of ice shards to synchronize until all robots hit their shelters on
//   the exact same broadcast tick.

extension Day10: Visualizable {
    public static func makeScene(input: Input, gpu: GPU) throws -> any VisualizationScene {
        try Day10Scene(solution: Day10(input: input, gpu: gpu))
    }
}

/// Chapter schedule and camera framing for one part of Day 10.
struct Day10PartPlan: Sendable {
    static let leadIn: Float = 1.2
    static let finaleSteps: Float = 3.8

    let regions: [Day10VizRegion]
    let robots: [Day10VizRobot]
    let robotCells: [UInt16]
    let moves: [UInt8]
    let shelters: [Day10VizShelter]
    let firstVisit: [UInt16]
    let finaleStart: Float
    let endTime: Float
    let answerText: String
}

/// Keep the camera and captions on the same timeline as the buffers the shader reads.
private struct PartScene: Sendable {
    let plan: Day10PartPlan
    let regions: GPUBuffer<Day10VizRegion>
    let robots: GPUBuffer<Day10VizRobot>
    let robotCells: GPUBuffer<UInt16>
    let moves: GPUBuffer<UInt8>
    let shelters: GPUBuffer<Day10VizShelter>
    let firstVisit: GPUBuffer<UInt16>

    init(plan: Day10PartPlan, gpu: GPU) {
        self.plan = plan
        regions = gpu.buffer(plan.regions)
        firstVisit = gpu.buffer(plan.firstVisit)

        // Metal needs a buffer even when the plan has no elements for that input.
        robots = gpu.buffer(plan.robots.isEmpty ? [Day10VizRobot()] : plan.robots)
        robotCells = gpu.buffer(plan.robotCells.isEmpty ? [0] : plan.robotCells)
        moves = gpu.buffer(plan.moves.isEmpty ? [0] : plan.moves)
        shelters = gpu.buffer(plan.shelters.isEmpty ? [Day10VizShelter()] : plan.shelters)
    }
}

@MainActor
final class Day10Scene: VisualizationScene {
    let instances: GPUBuffer<AoCInstance>
    var instanceCount: Int { instances.count }
    let bounds: SceneBounds
    var preferredView: CameraView { CameraView(yaw: 0.0, pitch: 0.92, distanceScale: 0.88) }
    var stepCount: Int { stepCount(part: .one) }
    var preferredStepsPerSecond: Double { 1.0 }

    private let pipeline: any MTLComputePipelineState
    private let replay: Day10Replay
    private let individual: PartScene
    private let broadcast: PartScene
    private let mapBuffer: GPUBuffer<UInt8>
    private let cellRegionBuffer: GPUBuffer<UInt16>
    private let bfsBuffer: GPUBuffer<UInt16>
    private let labelZ: Float
    private let labelScale: Float
    private let overviewRadius: Float

    nonisolated init(solution: Day10) throws {
        let gpu = solution.gpu
        let replay = try Day10Replay(solution: solution)

        self.replay = replay

        let (origins, worldMin, worldMax) = Self.layoutRegions(replay.regions)

        let spanX = worldMax.x - worldMin.x
        let spanZ = worldMax.y - worldMin.y
        let span = max(spanX, spanZ, 16)

        labelScale = max(span * 0.014, 0.24)
        labelZ = worldMax.y + 4.8 * labelScale + 6.0
        overviewRadius = max(span * 0.62, 14)

        individual = PartScene(
            plan: Self.buildPlan(replay: replay, origins: origins, part: .one),
            gpu: gpu
        )

        broadcast = PartScene(
            plan: Self.buildPlan(replay: replay, origins: origins, part: .two),
            gpu: gpu
        )

        mapBuffer = gpu.buffer(replay.map, label: "day10 viz map")
        cellRegionBuffer = gpu.buffer(Self.buildCellRegions(replay), label: "day10 cellRegion")
        bfsBuffer = gpu.buffer(replay.bfsDist, label: "day10 bfsDist")

        let totalInstances = Self.totalInstanceCount(replay: replay)

        instances = gpu.buffer(count: totalInstances, of: AoCInstance.self, label: "day10 inst")
        pipeline = try gpu.kernel("day10_instances")

        bounds = SceneBounds(
            min: SIMD3(worldMin.x - 4, -1.5, worldMin.y - 4),
            max: SIMD3(worldMax.x + 4, 8.0, labelZ + 5.0 * labelScale)
        )
    }

    private func scene(for part: PuzzlePart) -> PartScene {
        part == .one ? individual : broadcast
    }

    func stepCount(part: PuzzlePart) -> Int {
        let plan = scene(for: part).plan

        return max(Int(plan.endTime.rounded(.up)), 1)
    }

    func update(_ frame: FrameContext) throws {
        let current = scene(for: frame.part)
        let plan = current.plan
        let time = Float(frame.step) + frame.progress
        let active = Self.activeRegionIndex(in: plan, at: time)
        let finale = simd_smoothstep(plan.finaleStart, plan.finaleStart + 1.1, time)

        let params = Day10VizParams(
            label: Day10VizLabel(
                text: SceneUtil.pack(plan.answerText),
                start: plan.finaleStart + 0.5,
                z: labelZ,
                scale: labelScale,
                pad: 0
            ),
            counts: Day10VizCounts(
                part: UInt32(frame.part.rawValue),
                regionCount: UInt32(replay.regions.count),
                totalCells: UInt32(replay.map.count),
                shelterCount: UInt32(replay.shelters.count),
                totalRobots: UInt32(plan.robots.count),
                activeRegion: active.map(UInt32.init) ?? DAY10_UNREACHED,
                time: time,
                finale: finale
            )
        )

        try frame.gpu.encode(into: frame.commandBuffer) { encoder in
            encoder.dispatch(
                pipeline,
                count: instances.count,
                .buffer(mapBuffer),
                .buffer(cellRegionBuffer),
                .buffer(bfsBuffer),
                .buffer(current.firstVisit),
                .buffer(current.regions),
                .buffer(current.robots),
                .buffer(current.robotCells),
                .buffer(current.moves),
                .buffer(current.shelters),
                .buffer(instances),
                .value(params)
            )
        }
    }

    // MARK: Camera

    func cameraFocus(step: Int, progress: Float, part: PuzzlePart) -> SIMD3<Float>? {
        cameraPose(at: Float(step) + progress, part: part).focus
    }

    func cameraRadius(step: Int, progress: Float, part: PuzzlePart) -> Float? {
        cameraPose(at: Float(step) + progress, part: part).radius
    }

    private func cameraPose(
        at time: Float,
        part: PuzzlePart
    ) -> (focus: SIMD3<Float>, radius: Float) {
        let plan = scene(for: part).plan
        let overviewFocus = SIMD3<Float>(0, 0, 0)

        if plan.regions.isEmpty {
            return (overviewFocus, overviewRadius)
        }

        if plan.regions.count == 1 {
            let pose = Self.regionPose(plan.regions[0].grid, part: part)
            let labelPull = simd_smoothstep(plan.finaleStart, plan.finaleStart + 1.2, time)
            let target = pose.focus + SIMD3<Float>(0, 0, labelZ * 0.14 * labelPull)
            let radius = pose.radius * (1 + 0.12 * labelPull)

            return (target, radius)
        }

        return multiRegionCamera(plan: plan, part: part, at: time)
    }

    private func multiRegionCamera(
        plan: Day10PartPlan,
        part: PuzzlePart,
        at time: Float
    ) -> (focus: SIMD3<Float>, radius: Float) {
        let overview = (focus: SIMD3<Float>(0, 0, 0), radius: overviewRadius)
        let first = plan.regions[0]

        if time < first.chapter.enterTime {
            let t = simd_smoothstep(0.25, first.chapter.enterTime, time)

            return Self.blendPose(overview, Self.regionPose(first.grid, part: part), weight: t)
        }

        if time >= plan.finaleStart {
            let t = simd_smoothstep(plan.finaleStart, plan.finaleStart + 1.25, time)
            let lastPose = Self.regionPose(plan.regions[plan.regions.count - 1].grid, part: part)

            let endOverview = (
                focus: SIMD3<Float>(0, 0, labelZ * 0.10),
                radius: overviewRadius * 1.04
            )

            return Self.blendPose(lastPose, endOverview, weight: t)
        }

        for idx in plan.regions.indices {
            let cur = plan.regions[idx]
            let nextStart =
                idx + 1 < plan.regions.count
                ? plan.regions[idx + 1].chapter.enterTime : plan.finaleStart

            guard time < nextStart else {
                continue
            }

            let curPose = Self.regionPose(cur.grid, part: part)

            if idx + 1 < plan.regions.count {
                let blendStart = max(cur.chapter.runEnd + 0.35, nextStart - 0.85)

                if time > blendStart {
                    let t = simd_smoothstep(blendStart, nextStart, time)
                    let nextPose = Self.regionPose(plan.regions[idx + 1].grid, part: part)

                    return Self.blendPose(curPose, nextPose, weight: t)
                }
            }

            return curPose
        }

        return overview
    }

    // MARK: Captions

    func caption(step: Int, part: PuzzlePart) -> String {
        let plan = scene(for: part).plan
        let time = Float(step) + 0.5

        if part == .two, replay.part2Answer == nil {
            return "Broadcast mode requires crystal-walled compartments for each robot"
        }

        if time < Day10PartPlan.leadIn {
            let totalRobots = replay.regions.reduce(0) { $0 + $1.robotCount }

            return "\(replay.regions.count) frozen region\(replay.regions.count == 1 ? "" : "s")"
                + " · \(totalRobots) harvesting robots"
        }

        if time >= plan.finaleStart {
            let factors = plan.regions.map { "\($0.chapter.answer)" }.joined(separator: " × ")

            return part == .one
                ? "Individual control: \(factors) = \(plan.answerText)"
                : "Broadcast control: \(factors) = \(plan.answerText)"
        }

        guard let idx = Self.activeRegionIndex(in: plan, at: time) else {
            return ""
        }

        return regionCaption(idx: idx, plan: plan, part: part, time: time)
    }

    private func regionCaption(
        idx: Int,
        plan: Day10PartPlan,
        part: PuzzlePart,
        time: Float
    ) -> String {
        let region = replay.regions[idx]
        let chapter = plan.regions[idx].chapter
        let label = "Region \(idx + 1)/\(replay.regions.count)"

        if part == .one {
            if time < chapter.runStart {
                return
                    "\(label): BFS frost wave scanning \(region.robotCount) robots' shortest paths"
            }

            if time < chapter.runEnd {
                return "\(label): \(region.robotCount) robots navigating to shelters"
                    + " · target \(chapter.answer) instructions"
            }

            return "\(label) complete: \(chapter.answer) instructions"
        }

        if time < chapter.runStart {
            return "\(label): powering radio mast for \(region.robotCount) synchronized robots"
        }

        if time < chapter.runEnd {
            let frac = min(
                max((time - chapter.runStart) / max(chapter.runEnd - chapter.runStart, 0.01), 0),
                1
            )

            let shown = Int(
                (Self.warpedStep(frac: frac, count: Int(chapter.moveCount))).rounded(.down)
            )

            return
                "\(label): broadcast \(min(shown + 1, Int(chapter.moveCount)))/\(chapter.moveCount)"
                + " · \(region.robotCount) robots moving in lockstep"
        }

        return "\(label) sheltered simultaneously: \(chapter.answer) broadcasts"
    }
}

// MARK: - Layout & Timeline Helpers

extension Day10Scene {
    nonisolated static func totalInstanceCount(replay: Day10Replay) -> Int {
        let cells = replay.map.count
        let slabs = replay.regions.count * Int(DAY10_SLAB_BOXES)
        let pillars = replay.shelters.count
        let robots = replay.regions.reduce(0) { $0 + $1.robotCount } * Int(DAY10_ROBOT_BOXES)
        let counters = replay.regions.count * Int(DAY10_REGION_DIGITS) * 35
        let label = 1 + Int(DAY10_LABEL_CHARS) * 35

        return cells + slabs + pillars + robots + Int(DAY10_TOWER_BOXES) + Int(DAY10_SPARKS)
            + counters + label
    }

    nonisolated static func buildCellRegions(_ replay: Day10Replay) -> [UInt16] {
        var out = [UInt16](repeating: 0, count: replay.map.count)

        for (idx, r) in replay.regions.enumerated() {
            let count = r.width * r.height

            for c in 0..<count {
                out[r.cellOffset + c] = UInt16(idx)
            }
        }

        return out
    }

    /// Packs all regions into balanced centered rows (shelf layout) in world (x, z).
    nonisolated static func layoutRegions(
        _ regions: [Day10Replay.RegionData]
    ) -> (origins: [SIMD2<Float>], min: SIMD2<Float>, max: SIMD2<Float>) {
        guard !regions.isEmpty else {
            return ([], .zero, .zero)
        }

        let gapX: Float = 10.0
        let gapZ: Float = 11.0
        let widest = regions.map(\.width).max() ?? 1
        let maxRowWidth = Float(max(widest, 118))

        var rows: [[Int]] = []
        var current: [Int] = []
        var currentWidth: Float = 0

        for (idx, r) in regions.enumerated() {
            let w = Float(r.width)

            if !current.isEmpty && currentWidth + gapX + w > maxRowWidth {
                rows.append(current)
                current = [idx]
                currentWidth = w
            } else {
                currentWidth += (current.isEmpty ? 0 : gapX) + w
                current.append(idx)
            }
        }

        if !current.isEmpty {
            rows.append(current)
        }

        let rowHeights = rows.map { row in Float(row.map { regions[$0].height }.max() ?? 1) }
        let totalH = rowHeights.reduce(0, +) + gapZ * Float(max(rows.count - 1, 0))
        var origins = [SIMD2<Float>](repeating: .zero, count: regions.count)
        var minPt = SIMD2<Float>(repeating: .greatestFiniteMagnitude)
        var maxPt = SIMD2<Float>(repeating: -.greatestFiniteMagnitude)

        var z = -totalH * 0.5

        for (rowIdx, row) in rows.enumerated() {
            let rowW =
                row.reduce(Float(0)) { $0 + Float(regions[$1].width) }
                + gapX * Float(max(row.count - 1, 0))
            var x = -rowW * 0.5
            let rowH = rowHeights[rowIdx]

            for idx in row {
                let rw = Float(regions[idx].width)
                let rh = Float(regions[idx].height)
                let origin = SIMD2<Float>(x, z + (rowH - rh) * 0.5)

                origins[idx] = origin
                minPt = simd_min(minPt, origin)
                maxPt = simd_max(maxPt, origin + SIMD2(rw, rh))
                x += rw + gapX
            }

            z += rowH + gapZ
        }

        return (origins, minPt, maxPt)
    }

    private struct PlanBuilder {
        let part: PuzzlePart
        let rawShelters: [UInt32]
        var regions: [Day10VizRegion] = []
        var robots: [Day10VizRobot] = []
        var robotCells: [UInt16] = []
        var moves: [UInt8] = []
        var shelters: [Day10VizShelter] = []
        var cursor: Float = Day10PartPlan.leadIn
    }

    nonisolated static func buildPlan(
        replay: Day10Replay,
        origins: [SIMD2<Float>],
        part: PuzzlePart
    ) -> Day10PartPlan {
        var builder = PlanBuilder(part: part, rawShelters: replay.shelters)

        for (idx, r) in replay.regions.enumerated() {
            appendRegion(idx: idx, region: r, origin: origins[idx], into: &builder)
        }

        let answerText =
            part == .one
            ? Self.grouped(replay.part1Answer) : (replay.part2Answer.map(Self.grouped) ?? "")

        return Day10PartPlan(
            regions: builder.regions,
            robots: builder.robots,
            robotCells: builder.robotCells,
            moves: builder.moves,
            shelters: builder.shelters,
            firstVisit: part == .one ? replay.part1FirstVisit : replay.part2FirstVisit,
            finaleStart: builder.cursor,
            endTime: builder.cursor + Day10PartPlan.finaleSteps,
            answerText: answerText
        )
    }

    nonisolated private static func appendRegion(
        idx: Int,
        region r: Day10Replay.RegionData,
        origin: SIMD2<Float>,
        into builder: inout PlanBuilder
    ) {
        let isP1 = builder.part == .one
        let paths = isP1 ? r.part1Paths : r.part2Paths
        let answer = isP1 ? r.part1Answer : (r.part2Answer ?? 0)
        let maxPath = paths.map { max($0.count - 1, 0) }.max() ?? 0
        let moveOffset = builder.moves.count

        if !isP1 {
            builder.moves.append(contentsOf: r.part2Moves)
        }

        let runStart = builder.cursor + (isP1 ? 1.25 : 0.85)
        let runDur: Float =
            isP1
            ? min(max(Float(maxPath) * 0.14, 2.2), 6.2)
            : min(max(Float(r.part2Moves.count) * 0.24, 2.6), 8.0)
        let runEnd = runStart + runDur

        let grid = Day10VizGrid(
            origin: origin,
            width: UInt32(r.width),
            height: UInt32(r.height),
            cellOffset: UInt32(r.cellOffset),
            robotOffset: UInt32(builder.robots.count),
            robotCount: UInt32(paths.count),
            maxDistance: UInt32(r.maxDistance)
        )

        let chapter = Day10VizChapter(
            enterTime: builder.cursor,
            runStart: runStart,
            runEnd: runEnd,
            moveOffset: UInt32(moveOffset),
            moveCount: UInt32(isP1 ? answer : r.part2Moves.count),
            maxPath: UInt32(max(maxPath, 1)),
            answer: UInt32(answer),
            viewRadius: Self.regionPose(grid, part: builder.part).radius
        )

        builder.regions.append(Day10VizRegion(grid: grid, chapter: chapter))

        appendRobotsAndShelters(
            idx: idx,
            region: r,
            origin: origin,
            window: (runStart, runEnd, maxPath),
            into: &builder
        )

        builder.cursor = runEnd + (isP1 ? 0.95 : 1.25)
    }

    nonisolated private static func appendRobotsAndShelters(
        idx: Int,
        region r: Day10Replay.RegionData,
        origin: SIMD2<Float>,
        window: (start: Float, end: Float, maxPath: Int),
        into builder: inout PlanBuilder
    ) {
        let isP1 = builder.part == .one
        let paths = isP1 ? r.part1Paths : r.part2Paths
        let runDur = window.end - window.start
        var arrivalByCell: [Int: Float] = [:]

        for (k, path) in paths.enumerated() {
            let pOff = builder.robotCells.count
            let steps = max(path.count - 1, 0)

            builder.robotCells.append(contentsOf: path)
            let endCell = Int(path.last ?? 0)

            builder.robots.append(
                Day10VizRobot(
                    region: UInt32(idx),
                    colorIndex: UInt32(k),
                    pathOffset: UInt32(pOff),
                    pathLength: UInt32(steps),
                    startCell: UInt32(path.first ?? 0),
                    shelterCell: UInt32(endCell),
                    pad: (0, 0)
                )
            )

            let arrive =
                isP1 && window.maxPath > 0
                ? window.start + runDur * Float(steps) / Float(window.maxPath) : window.end

            arrivalByCell[endCell] = min(arrivalByCell[endCell] ?? .infinity, arrive)
        }

        for s in 0..<r.shelterCount {
            let cell = Int(builder.rawShelters[r.shelterOffset + s])
            let pos = origin + SIMD2(Float(cell % r.width) + 0.5, Float(cell / r.width) + 0.5)

            builder.shelters.append(
                Day10VizShelter(
                    worldPos: pos,
                    arriveTime: arrivalByCell[cell] ?? .infinity,
                    region: UInt32(idx)
                )
            )
        }
    }

    /// Mirrors the shader's step warp so captions and visuals stay in sync on Part 2's intro ramp.
    nonisolated static func warpedStep(frac: Float, count: Int) -> Float {
        guard count > 0 else {
            return 0
        }

        let u = min(max(frac, 0), 1)
        let slow = min(Float(count), 4.0)

        if count <= 6 {
            return u * Float(count)
        }

        let split: Float = 0.22

        if u < split {
            return (u / split) * slow
        }

        return slow + ((u - split) / (1.0 - split)) * (Float(count) - slow)
    }

    nonisolated static func activeRegionIndex(in plan: Day10PartPlan, at time: Float) -> Int? {
        guard time >= Day10PartPlan.leadIn, time < plan.finaleStart else {
            return nil
        }

        for idx in plan.regions.indices {
            let nextStart =
                idx + 1 < plan.regions.count
                ? plan.regions[idx + 1].chapter.enterTime : plan.finaleStart

            if time >= plan.regions[idx].chapter.enterTime && time < nextStart {
                return idx
            }
        }

        return nil
    }

    /// Frames one region so it fills most of the view: the old fit left every board at about 45%
    /// of the frame width, which made the 7x73 strip a sliver. Part 2 also frames the radio mast
    /// that stands to the region's left (`towerBox` in Day10Viz.metal).
    nonisolated static func regionPose(
        _ grid: Day10VizGrid,
        part: PuzzlePart
    ) -> (focus: SIMD3<Float>, radius: Float) {
        let widthFit: Float = 0.34
        let depthFit: Float = 0.50
        let margin: Float = 7  // room for the beacons, which lean outward in perspective
        let counterRoom: Float = 6
        let right = grid.origin.x + Float(grid.width)
        let left = grid.origin.x - (part == .two ? towerReach(grid) : 0)
        let centerZ = grid.origin.y + Float(grid.height) * 0.5

        let radius = max(
            (right - left + margin) * widthFit,
            (Float(grid.height) + counterRoom) * depthFit,
            11
        )

        return (SIMD3((left + right) * 0.5, 0, centerZ), radius)
    }

    /// How far left of a region its part 2 radio mast and arrow reach, matching `towerBox`: the
    /// mast stands 2.6 tower units out and the 7-pixel arrow spans about 2.2 units either side.
    nonisolated static func towerReach(_ grid: Day10VizGrid) -> Float {
        let span = Float(max(grid.width, grid.height))
        let towerUnit = min(max(span / 38, 1), 2.25)

        return (2.6 + 2.4) * towerUnit
    }

    nonisolated static func blendPose(
        _ a: (focus: SIMD3<Float>, radius: Float),
        _ b: (focus: SIMD3<Float>, radius: Float),
        weight: Float
    ) -> (focus: SIMD3<Float>, radius: Float) {
        let focus = simd_mix(a.focus, b.focus, SIMD3(repeating: weight))
        let radius = a.radius * pow(b.radius / max(a.radius, 1), weight)

        return (focus, radius)
    }

    nonisolated static func grouped(_ numeric: String) -> String {
        guard UInt64(numeric) != nil else {
            return numeric
        }

        let digits = Array(numeric)

        return digits.enumerated()
            .map { index, digit in
                index > 0 && (digits.count - index).isMultiple(of: 3) ? ",\(digit)" : "\(digit)"
            }
            .joined()
    }
}
