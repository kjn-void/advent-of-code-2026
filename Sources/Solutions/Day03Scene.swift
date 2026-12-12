import AoCKit
import AoCRender
import AoCShared
import Metal

extension Day03: Visualizable {
    public static func makeScene(input: Input, gpu: GPU) throws -> any VisualizationScene {
        try Day03Scene(solution: Day03(input: input, gpu: gpu))
    }
}

/// Marks every square, one size per step, smallest first: all squares of the size draw at once.
/// A close-up follows one of them (left), a minimap shows them all on the whole forest (right),
/// and the running count sits on top.
@MainActor
final class Day03Scene: VisualizationScene {
    /// Progress within a step at which the squares are complete and count (`kCountAt` in Day03Viz.metal).
    nonisolated static let countAt: Float = 0.6
    nonisolated static let popSeconds = 0.6

    let instances: GPUBuffer<AoCInstance>
    let bounds: SceneBounds
    var instanceCount: Int { mainCount }
    var stepCount: Int { stepCount(part: .one) }
    var preferredView: CameraView { CameraView(yaw: 0, pitch: 1.0, distanceScale: 0.5) }
    let mainRect = ViewRect(x: 0, y: 0.13, width: 0.6, height: 0.87)
    let sideViews: [SideView]
    var cameraGlideSeconds: Double { 0.15 }

    private let trees: GPUBuffer<SIMD2<Int32>>
    private let width: Int
    private let height: Int
    private let pipeline: any MTLComputePipelineState
    /// Part 1 (grid-aligned) and part 2 (any rotation).
    private let sweeps: [Day03Sweep]
    private let buffers:
        [(squares: GPUBuffer<SIMD4<Int32>>, offsets: GPUBuffer<UInt32>, corners: GPUBuffer<UInt32>)]
    /// Squares the bead ranges have room for: the most that are on screen at once in either part.
    private let beadSquares: Int
    private let mainCount: Int
    private let mapRadius: Float

    nonisolated init(solution: Day03) throws {
        trees = solution.trees
        (width, height) = (solution.width, solution.height)
        let gpu = solution.gpu

        pipeline = try gpu.kernel("day03_instances")
        let sweeps = Self.makeSweeps(solution: solution)

        self.sweeps = sweeps
        buffers = sweeps.map { Self.packSweep($0, gpu: gpu) }

        beadSquares = max(
            sweeps.flatMap { sweep in (0..<sweep.groupCount).map(sweep.pairCount) }.max() ?? 0,
            1
        )

        let treeCount = solution.trees.count
        let beads = beadSquares * 4 * Int(DAY03_BEADS)

        mainCount = 1 + 2 * treeCount + beads
        let miniCount = 1 + treeCount + beads + 4

        instances = gpu.buffer(
            count: mainCount + miniCount + Int(DAY03_BOARD_COUNT),
            of: AoCInstance.self,
            label: "forest"
        )

        let size = SIMD2(Float(max(width, 1)), Float(max(height, 1)))

        mapRadius = simd_length(size) * 0.5
        bounds = SceneBounds(min: SIMD3(-0.5, 0, -0.5), max: SIMD3(size.x - 0.5, 2, size.y - 0.5))
        sideViews = Self.makeSideViews(size: size, mainCount: mainCount, miniCount: miniCount)
    }

    nonisolated private static func makeSweeps(solution: Day03) -> [Day03Sweep] {
        let treePoints = solution.trees.array

        let all = Day03Sweep.allSquares(
            trees: treePoints,
            grid: solution.grid.array,
            width: solution.width,
            height: solution.height
        )

        return [
            Day03Sweep(
                squares: all.filter { $0.w == 0 },
                rotated: false,
                trees: treePoints,
                width: solution.width,
                height: solution.height
            ),
            Day03Sweep(
                squares: all,
                rotated: true,
                trees: treePoints,
                width: solution.width,
                height: solution.height
            ),
        ]
    }

    nonisolated private static func packSweep(
        _ sweep: Day03Sweep,
        gpu: GPU
    ) -> (squares: GPUBuffer<SIMD4<Int32>>, offsets: GPUBuffer<UInt32>, corners: GPUBuffer<UInt32>)
    {
        // Metal buffers can't be empty; the kernel never reads past the counts it is given.
        (
            gpu.buffer(sweep.squares.isEmpty ? [.zero] : sweep.squares, label: "squares"),
            gpu.buffer(sweep.offsets, label: "corner offsets"),
            gpu.buffer(sweep.corners.isEmpty ? [0] : sweep.corners, label: "corners")
        )
    }

    nonisolated private static func makeSideViews(
        size: SIMD2<Float>,
        mainCount: Int,
        miniCount: Int
    ) -> [SideView] {
        [
            SideView(
                rect: ViewRect(x: 0.6, y: 0.13, width: 0.4, height: 0.87),
                bounds: SceneBounds(
                    min: SIMD3(-1.5, 0, -1.5),
                    max: SIMD3(size.x + 0.5, 1, size.y + 0.5)
                ),
                view: CameraView(yaw: 0, pitch: 1.5, distanceScale: 1.02),
                range: mainCount..<(mainCount + miniCount)
            ),
            SideView(
                rect: ViewRect(x: 0, y: 0, width: 1, height: 0.13),
                bounds: SceneBounds(min: SIMD3(-57, -6.5, -1), max: SIMD3(57, 6.5, 1)),
                view: CameraView(yaw: 0, pitch: 0),
                range: (mainCount + miniCount)..<(mainCount + miniCount + Int(DAY03_BOARD_COUNT))
            ),
        ]
    }

    // MARK: Timeline

    /// One size per step: about a minute for part 1's few sizes, faster for part 2's many.
    func preferredStepsPerSecond(part: PuzzlePart) -> Double {
        part == .one ? 1.2 : max(1.2, Double(sweep(part).groupCount) / 120)
    }

    /// Steps of the finale after the last size: zooming out over the whole map for ~4 s.
    private func finaleSteps(part: PuzzlePart) -> Int {
        max(1, Int((preferredStepsPerSecond(part: part) * 4).rounded()))
    }

    func stepCount(part: PuzzlePart) -> Int {
        sweep(part).groupCount + finaleSteps(part: part)
    }

    func chapters(part: PuzzlePart) -> [Chapter] {
        let groups = sweep(part).groupCount
        let speed = preferredStepsPerSecond(part: part)
        let intro = min(3, groups)

        return [Chapter(.intro, start: 0, stepsPerSecond: 0.6)]
            + (intro < groups ? [Chapter(.main, start: intro, stepsPerSecond: speed)] : [])
            + [Chapter(.ending, start: groups, stepsPerSecond: speed)]
    }

    private func sweep(_ part: PuzzlePart) -> Day03Sweep { sweeps[part == .two ? 1 : 0] }

    // MARK: Camera

    /// Smoothstep-eased fraction of the way `x` is through [from, to].
    private static func smooth(_ x: Float, from: Float, to: Float) -> Float {
        let t = min(max((x - from) / (to - from), 0), 1)

        return t * t * (3 - 2 * t)
    }

    /// Where the close-up looks for group `group`: its focus square with some forest around it; the
    /// whole map past the last group.
    private func shot(of group: Int, part: PuzzlePart) -> (center: SIMD2<Float>, radius: Float) {
        let sweep = sweep(part)

        guard (0..<sweep.groupCount).contains(group) else {
            return (SIMD2(Float(width), Float(height)) * 0.5 - 0.5, mapRadius)
        }

        let s = sweep.squares[sweep.focus[group]]

        return (Day03Sweep.center(s), max(simd_length(SIMD2(Float(s.z), Float(s.w))) * 1.1, 7))
    }

    /// The close-up stays on one square of the size being drawn, then flies on to the next size's
    /// once they count, pulling back a little on long flights; in the finale, out to the whole map.
    private func framing(
        step: Int,
        progress: Float,
        part: PuzzlePart
    ) -> (center: SIMD2<Float>, radius: Float) {
        let groups = sweep(part).groupCount
        let (from, to, blend): (Int, Int, Float)

        if step < groups {
            (from, to, blend) = (
                step, min(step + 1, groups - 1), Self.smooth(progress, from: Self.countAt, to: 1)
            )
        } else {
            let finale = (Float(step - groups) + progress) / Float(finaleSteps(part: part))

            (from, to, blend) = (groups - 1, groups, Self.smooth(finale, from: 0, to: 0.6))
        }

        let a = shot(of: from, part: part)
        let b = shot(of: to, part: part)
        let flight =
            step < groups
            ? min(simd_distance(a.center, b.center) * 0.3, mapRadius * 0.4) * sin(blend * .pi) : 0

        return (
            a.center + (b.center - a.center) * blend,
            a.radius + (b.radius - a.radius) * blend + flight
        )
    }

    func cameraFocus(step: Int, progress: Float, part: PuzzlePart) -> SIMD3<Float>? {
        let center = framing(step: step, progress: progress, part: part).center

        return SIMD3(center.x, 1, center.y)
    }

    func cameraRadius(step: Int, progress: Float, part: PuzzlePart) -> Float? {
        framing(step: step, progress: progress, part: part).radius
    }

    // MARK: Frame

    /// Age of the score's last increment in pop durations (>= 1: settled).
    nonisolated static func scoreAge(
        step: Int,
        progress: Float,
        groups: Int,
        score: Int,
        speed: Double
    ) -> Float {
        guard score > 0 else {
            return 2
        }

        let counted = step < groups && progress >= Self.countAt
        let lastCount = counted ? Double(step) : Double(min(step - 1, groups - 1))
        let sinceCount = Double(step) + Double(progress) - (lastCount + Double(Self.countAt))

        return Float(sinceCount / (Self.popSeconds * speed))
    }

    func update(_ frame: FrameContext) throws {
        let part = frame.part
        let params = makeParams(frame: frame, part: part, sweep: sweep(part))
        let buffers = buffers[part == .one ? 0 : 1]

        try frame.gpu.encode(into: frame.commandBuffer) { encoder in
            encoder.dispatch(
                pipeline,
                count: instances.count,
                .buffer(trees),
                .buffer(buffers.squares),
                .buffer(buffers.offsets),
                .buffer(buffers.corners),
                .buffer(instances),
                .value(params)
            )
        }
    }

    private func makeParams(
        frame: FrameContext,
        part: PuzzlePart,
        sweep: Day03Sweep
    ) -> Day03VizParams {
        let groups = sweep.groupCount
        let (step, progress) = (frame.step, frame.progress)
        let drawing = step < groups
        let group = min(step, groups)
        let counted = drawing && progress >= Self.countAt
        let score = drawing ? sweep.groupStarts[group + (counted ? 1 : 0)] : sweep.squares.count

        // The pop lasts a fixed time whatever the speed, and softens when sizes come faster than that.
        let speed = max(frame.stepsPerSecond, 0.01)

        let scoreAge = Self.scoreAge(
            step: step,
            progress: progress,
            groups: groups,
            score: score,
            speed: speed
        )

        let scorePop = Float(min(1, 3 / max(0.75, Self.popSeconds * speed)))
        let framing = framing(step: step, progress: progress, part: part)
        let finale =
            drawing ? 0 : min((Float(step - groups) + progress) / Float(finaleSteps(part: part)), 1)

        return Day03VizParams(
            view: Day03VizView(
                center: framing.center,
                halfSize: SIMD2(framing.radius * 1.2, framing.radius * 1.05)
            ),
            map: Day03VizMap(
                treeCount: UInt32(trees.count),
                width: Int32(width),
                height: Int32(height),
                beadSquares: UInt32(beadSquares)
            ),
            sweep: Day03VizSweep(
                previousStart: UInt32(sweep.groupStarts[max(group - 1, 0)]),
                groupStart: UInt32(sweep.groupStarts[group]),
                groupEnd: UInt32(drawing ? sweep.groupStarts[group + 1] : sweep.squares.count),
                flags: drawing ? DAY03_SWEEP_DRAWING : 0,
                progress: progress,
                sizeAge: Float(Double(progress) / (1.2 * speed)),
                size: UInt32(drawing ? sweep.groupSizes[group] : 0),
                finale: finale
            ),
            hud: Day03VizHud(
                score: UInt32(score),
                scoreAge: scoreAge,
                scorePop: scorePop,
                time: frame.time,
                part: UInt32(part.rawValue),
                pad: 0
            )
        )
    }

    func caption(step: Int, part: PuzzlePart) -> String {
        let sweep = sweep(part)

        guard step < sweep.groupCount else {
            return part == .one
                ? "\(sweep.squares.count) grid-aligned squares"
                : "\(sweep.squares.count) squares at any angle"
        }

        let range = sweep.groupStarts[step]..<sweep.groupStarts[step + 1]
        let count = range.count
        let size =
            part == .one ? "side \(sweep.groupSizes[step])" : "area \(sweep.groupSizes[step])"
        let edgeDetail: String

        if part == .two {
            var edges: [SIMD2<Int32>] = []

            for s in sweep.squares[range] {
                let edge = SIMD2(s.z, s.w)

                if !edges.contains(edge) {
                    edges.append(edge)
                }
            }

            edgeDetail =
                edges.count == 1
                ? " (edge \(edges[0].x), \(edges[0].y))"
                : " (edges \(edges.map { "(\($0.x), \($0.y))" }.joined(separator: ", ")))"
        } else {
            edgeDetail = ""
        }

        return "\(size)\(edgeDetail): \(count) square\(count == 1 ? "" : "s")"
            + " · \(sweep.groupStarts[step + 1]) of \(sweep.squares.count) · size \(step + 1) of \(sweep.groupCount)"
    }
}
