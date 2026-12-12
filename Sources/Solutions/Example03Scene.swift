import AoCKit
import AoCRender
import AoCShared
import Metal
import simd

extension Example03: Visualizable {
    public static func makeScene(input: Input, gpu: GPU) throws -> any VisualizationScene {
        try Example03Scene(solution: Example03(input: input, gpu: gpu))
    }
}

/// GPU-driven 3D visualization of Pyroclastic Flow: translucent obsidian chamber, pulsing jet vents,
/// wind streaks, falling mineral rocks, impact embers, and Part 2's cycle-match + 10^12 warp jump.
@MainActor
final class Example03Scene: VisualizationScene {
    let instances: GPUBuffer<AoCInstance>
    let bounds: SceneBounds
    var instanceCount: Int { instances.count }
    var stepCount: Int { Int(Example03.part1Rocks) }
    var preferredView: CameraView { CameraView(yaw: 0.28, pitch: 0.20, distanceScale: 0.80) }

    private let recording: PyroclasticSim.Recording
    private let cellsBuffer: GPUBuffer<Example03Cell>
    private let rocksBuffer: GPUBuffer<Example03RockInfo>
    private let fallStepsBuffer: GPUBuffer<Example03FallStep>
    private let pipeline: any MTLComputePipelineState

    private let part2JumpStep: Int
    private let part2SkippedCycles: UInt64
    private let part2Remainder: Int
    private let part2TotalSteps: Int

    nonisolated init(solution: Example03) throws {
        let gpu = solution.gpu

        let rec = try PyroclasticSim.record(
            jets: solution.jets,
            part1Rocks: Int(Example03.part1Rocks),
            part2Target: Example03.part2Rocks
        )

        recording = rec
        cellsBuffer = gpu.buffer(rec.cells, label: "chamberCells")
        rocksBuffer = gpu.buffer(rec.rocks, label: "rocks")
        fallStepsBuffer = gpu.buffer(rec.fallSteps, label: "fallSteps")
        pipeline = try gpu.kernel("example03_instances")
        let slotCount =
            Int(EXAMPLE03_WINDOW_ROWS * EXAMPLE03_WIDTH) + Int(EXAMPLE03_ROCK_CELLS)
            + Int(EXAMPLE03_FRAME_SLOTS) + Int(EXAMPLE03_JET_STREAKS)
            + Int(EXAMPLE03_PARTICLES) + Int(EXAMPLE03_SCORE_DIGITS * EXAMPLE03_GLYPH_PIXELS)

        instances = gpu.buffer(count: slotCount, of: AoCInstance.self, label: "instances")

        let c = rec.cycle

        part2JumpStep = c.cycleStart + 2 * c.cycleLength
        let remaining = Example03.part2Rocks - UInt64(c.cycleStart)
        let fullCycles = remaining / UInt64(c.cycleLength)

        part2SkippedCycles = fullCycles >= 2 ? fullCycles - 2 : 0
        part2Remainder = Int(remaining % UInt64(c.cycleLength))
        part2TotalSteps = part2JumpStep + 1 + part2Remainder

        bounds = SceneBounds(min: SIMD3(-7.5, -1.0, -4.0), max: SIMD3(7.5, 25.0, 4.0))
    }

    func stepCount(part: PuzzlePart) -> Int {
        part == .two ? part2TotalSteps : Int(Example03.part1Rocks)
    }

    func preferredStepsPerSecond(part: PuzzlePart) -> Double {
        part == .two ? (part2TotalSteps <= 150 ? 2.5 : 24) : 4
    }

    func cameraFocus(step: Int, progress: Float, part: PuzzlePart) -> SIMD3<Float>? {
        let state = timelineState(step: step, progress: progress, part: part)

        return SIMD3(0, state.cameraY, 0)
    }

    func update(_ frame: FrameContext) throws {
        let state = timelineState(step: frame.step, progress: frame.progress, part: frame.part)
        let windowBottom = UInt32(max(0, Int(state.cameraY.rounded(.down)) - 18))

        let params = Example03VizParams(
            counter: Example03VizCounter(
                displayHeight: state.displayHeight,
                previousHeight: state.previousHeight,
                impactAge: state.impactAge,
                popAmount: state.popAmount
            ),
            window: Example03VizWindow(
                part: UInt32(frame.part.rawValue),
                totalRows: UInt32(recording.rows),
                windowBottom: windowBottom,
                settledCount: UInt32(state.settledCount)
            ),
            motion: Example03VizMotion(
                activeRock: state.activeRock,
                progress: frame.progress,
                cameraY: state.cameraY,
                time: frame.time
            ),
            cycle: Example03VizCycle(
                start: UInt32(recording.cycle.cycleStart),
                length: UInt32(recording.cycle.cycleLength),
                flags: state.isHyperJump ? EXAMPLE03_VIZ_HYPER_JUMP : 0,
                pad: 0
            )
        )

        try frame.gpu.encode(into: frame.commandBuffer) { encoder in
            encoder.dispatch(
                pipeline,
                count: instances.count,
                .buffer(cellsBuffer),
                .buffer(rocksBuffer),
                .buffer(fallStepsBuffer),
                .buffer(instances),
                .value(params)
            )
        }
    }

    func caption(step: Int, part: PuzzlePart) -> String {
        if part == .two {
            return partTwoCaption(step: step)
        }

        let idx = min(step, recording.rocks.count - 1)
        let rock = recording.rocks[idx]
        let names = ["-", "+", "J", "|", "o"]

        return "Rock \(idx + 1)/\(Example03.part1Rocks) (\(names[Int(rock.shape)]))"
            + "   ·   lands at (\(rock.finalX), \(rock.finalY))"
            + "   ·   tower height \(rock.towerHeight)"
    }

    private func partTwoCaption(step: Int) -> String {
        let c = recording.cycle
        let c2Start = c.cycleStart + c.cycleLength

        if step < c.cycleStart {
            let h = recording.rocks[step].towerHeight

            return "Prefix rock \(step + 1)/\(c.cycleStart)   ·   height \(h)"
        }

        if step < c2Start {
            let h = recording.rocks[step].towerHeight

            return
                "Cycle 1 (cyan) rock \(step - c.cycleStart + 1)/\(c.cycleLength)   ·   height \(h)"
        }

        if step < part2JumpStep {
            let h = recording.rocks[step].towerHeight

            return "Cycle 2 match (magenta) \(step - c2Start + 1)/\(c.cycleLength)"
                + "   ·   +\(c.cycleHeight) rows / \(c.cycleLength) rocks   ·   height \(h)"
        }

        if step == part2JumpStep {
            let jumped =
                UInt64(recording.rocks[part2JumpStep - 1].towerHeight) + part2SkippedCycles
                * c.cycleHeight

            return
                "HYPER-JUMP × \(part2SkippedCycles) cycles (+\(part2SkippedCycles * c.cycleHeight) rows)"
                + "   ·   height \(jumped)"
        }

        let rockIdx = step - 1
        let tailPos = step - part2JumpStep
        let h = UInt64(recording.rocks[rockIdx].towerHeight) + part2SkippedCycles * c.cycleHeight

        return
            "Remainder rock \(tailPos)/\(part2Remainder)   ·   height \(h) / \(recording.part2Height)"
    }

    private struct TimelineState {
        let settledCount: Int
        let activeRock: UInt32
        let isHyperJump: Bool
        let cameraY: Float
        let displayHeight: UInt64
        let previousHeight: UInt64
        let impactAge: Float
        let popAmount: Float
    }

    private func timelineState(step: Int, progress: Float, part: PuzzlePart) -> TimelineState {
        if part == .two, step == part2JumpStep {
            return hyperJumpState(progress: progress)
        }

        return rockDropState(
            step: step,
            progress: progress,
            afterJump: part == .two && step > part2JumpStep
        )
    }

    private func hyperJumpState(progress: Float) -> TimelineState {
        let baseHeight = UInt64(recording.rocks[part2JumpStep - 1].towerHeight)
        let added = part2SkippedCycles * recording.cycle.cycleHeight
        let clamped = min(max(progress, 0), 1)
        let t = 1.0 - Double(clamped)
        let eased = 1.0 - t * t * t
        let current = baseHeight + UInt64(Double(added) * eased)

        return TimelineState(
            settledCount: part2JumpStep,
            activeRock: EXAMPLE03_NONE,
            isHyperJump: true,
            cameraY: max(10, Float(baseHeight) - 3),
            displayHeight: progress >= 0.999 ? baseHeight + added : current,
            previousHeight: baseHeight,
            impactAge: progress,
            popAmount: sin(.pi * clamped)
        )
    }

    private func rockDropState(step: Int, progress: Float, afterJump: Bool) -> TimelineState {
        let landAt: Float = 0.86
        let rocks = recording.rocks
        let rockIdx = min(afterJump ? step - 1 : step, rocks.count - 1)
        let landed = progress >= landAt
        let prevSimHeight = rockIdx > 0 ? UInt64(rocks[rockIdx - 1].towerHeight) : 0
        let curSimHeight = UInt64(rocks[rockIdx].towerHeight)
        let offset: UInt64 = afterJump ? part2SkippedCycles * recording.cycle.cycleHeight : 0
        let impactAge = landed ? (progress - landAt) / (1 - landAt) : 1
        let smoothHeight =
            Float(prevSimHeight) + Float(curSimHeight - prevSimHeight) * (landed ? impactAge : 0)

        return TimelineState(
            settledCount: landed ? rockIdx + 1 : rockIdx,
            activeRock: UInt32(rockIdx),
            isHyperJump: false,
            cameraY: max(10, smoothHeight - 3),
            displayHeight: (landed ? curSimHeight : prevSimHeight) + offset,
            previousHeight: prevSimHeight + offset,
            impactAge: impactAge,
            popAmount: Self.landingPop(
                landed: landed,
                previous: prevSimHeight,
                current: curSimHeight,
                impactAge: impactAge
            )
        )
    }

    private static func landingPop(
        landed: Bool,
        previous: UInt64,
        current: UInt64,
        impactAge: Float
    ) -> Float {
        guard landed else {
            return 0
        }

        if current / 100 > previous / 100 {
            return sin(.pi * impactAge)
        }

        return current > previous ? 0.18 * sin(.pi * impactAge) : 0
    }
}
