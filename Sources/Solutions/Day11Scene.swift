import AoCKit
import AoCRender
import AoCShared
import Metal
import simd

// Day 11's visualization (Day11Viz.metal): the warehouse's endless aisle, seen from the front, with
// the line of the program being run above it. The view zooms to whatever size matters right now,
// from 10^14 values across to a handful.
//
// Part 1: a crate slides along the aisle (acc + X) or swings over a hinge at X / 2 (X - acc), and
// stays put if it isn't on the lit side of the condition.
// Part 2: the aisle is a strip of paper, as high as the number of location IDs with each value
// (on a log scale). Conditional lines fold or cut it; the colored stretch is all that can still end
// at the item number.

extension Day11: Visualizable {
    public static func makeScene(input: Input, gpu: GPU) throws -> any VisualizationScene {
        try Day11Scene(solution: Day11(input: input, gpu: gpu))
    }
}

@MainActor
final class Day11Scene: VisualizationScene {
    let instances: GPUBuffer<AoCInstance>
    var instanceCount: Int { instances.count }
    let bounds = SceneBounds(min: SIMD3(-11, -4, -2), max: SIMD3(11, 10, 3))
    var preferredView: CameraView { CameraView(yaw: 0, pitch: 0.4, distanceScale: 1) }
    var stepCount: Int { Day11Moment.leadIn + replay.program.count + Day11Moment.ending }
    var preferredStepsPerSecond: Double { 1.5 }

    private let gpu: GPU
    private let item: Int64
    private let replay: Day11Replay
    private let paper: Day11Paper
    private let crateViews: [Day11View]
    private let answers: [String]
    private let pieces: GPUBuffer<Day11Piece>
    /// How many of `instances` each kernel draws.
    private let boxCapacity: Int
    nonisolated private static let labelCapacity = 24
    private let drawStrip: any MTLComputePipelineState
    private let drawBoxes: any MTLComputePipelineState
    private let drawLabels: any MTLComputePipelineState

    nonisolated init(solution: Day11) throws {
        gpu = solution.gpu
        item = Day11.item
        replay = Day11Replay(program: solution.program.array, item: Day11.item)
        paper = Day11Paper(replay: replay)
        crateViews = Self.crateViews(replay.accumulators)
        answers = [try solution.part1(), try solution.part2()]
        pieces = gpu.buffer(paper.pieces, label: "pieces")
        boxCapacity = replay.program.count + 600
        let glyphs = Self.labelCapacity * Int(DAY11_LABEL_CHARS) * Int(DAY11_GLYPH_BOXES)

        instances = gpu.buffer(
            count: paper.mostPieces + boxCapacity + glyphs,
            of: AoCInstance.self,
            label: "instances"
        )

        drawStrip = try gpu.kernel("day11_strip")
        drawBoxes = try gpu.kernel("day11_boxes")
        drawLabels = try gpu.kernel("day11_labels")
    }

    /// Wide enough to see where the crate is and where it goes next, always around 0. The
    /// view starts widening a few lines ahead of a long way, and narrows slowly.
    nonisolated static func crateViews(_ accumulators: [Int64]) -> [Day11View] {
        var reach = accumulators.map { Double($0.magnitude) }

        reach = zip(reach, reach.dropFirst() + [0]).map { max($0, $1, 4) }

        for state in reach.indices.dropFirst() {
            reach[state] = max(reach[state], reach[state - 1] / 3)
        }

        for state in reach.indices.dropLast().reversed() {
            reach[state] = max(reach[state], reach[state + 1] / 8)
        }

        return reach.map { Day11View(center: 0, scale: 9 / $0) }
    }

    private func moment(at time: Float) -> Day11Moment {
        Day11Moment(time: time, lines: replay.program.count)
    }

    // MARK: Drawing

    func update(_ frame: FrameContext) throws {
        let moment = moment(at: Float(frame.step) + frame.progress)
        var stage = Day11Stage()
        var strip = Day11StripParams()

        if frame.part == .two {
            let view = paper.view(at: moment)

            strip = paper.params(at: moment, view: view)
            stage.aisle(view)
            paperStage(&stage, moment, view)
        } else {
            let view = crateView(at: moment)

            stage.aisle(view)
            stage.shelves(view)
            crateStage(&stage, moment, view)
        }

        try encode(stage, strip, into: frame)
    }

    private func encode(
        _ stage: Day11Stage,
        _ strip: Day11StripParams,
        into frame: FrameContext
    ) throws {
        let boxes = gpu.buffer(stage.boxes)
        let labels = gpu.buffer(stage.labels)
        let stride = MemoryLayout<AoCInstance>.stride
        let firstBox = paper.mostPieces
        let firstLabel = firstBox + boxCapacity

        try gpu.encode(into: frame.commandBuffer) { encoder in
            encoder.dispatch(
                drawStrip,
                count: firstBox,
                .buffer(pieces),
                .buffer(instances),
                .value(strip)
            )

            encoder.dispatch(
                drawBoxes,
                count: boxCapacity,
                .buffer(boxes),
                .buffer(instances.raw, offset: firstBox * stride),
                .value(UInt32(stage.boxes.count))
            )

            encoder.dispatch(
                drawLabels,
                count: instances.count - firstLabel,
                .buffer(labels),
                .buffer(instances.raw, offset: firstLabel * stride),
                .value(UInt32(min(stage.labels.count, Self.labelCapacity)))
            )
        }
    }

    private func isRunning(_ moment: Day11Moment) -> Bool {
        moment.time >= Float(Day11Moment.leadIn) && moment.ended == 0
    }

    // MARK: Part 1

    private func crateView(at moment: Day11Moment) -> Day11View {
        let line = moment.line
        let view = Day11View.between(crateViews[line], crateViews[line + 1], moment.panned)

        guard moment.ended > 0 else {
            return view
        }

        let destination = Day11View(center: Double(replay.accumulators[line + 1]), scale: 2.2)

        return .between(view, destination, simd_smoothstep(0.3, 3, moment.ended))
    }

    private func crateStage(_ stage: inout Day11Stage, _ moment: Day11Moment, _ view: Day11View) {
        let instruction = replay.program[moment.line]
        let start = replay.accumulators[moment.line]
        let runs = instruction.applies(to: start)
        let color = runs ? Day11Stage.runs : Day11Stage.skips
        var base = SIMD3<Float>(view.x(Double(start)), 0, 0)

        if runs {
            base.x = view.x(instruction.partway(Double(start), moment.moved))

            if instruction.mirrors {
                let pivot = view.x(instruction.pivot)
                let reach = view.x(Double(start)) - pivot
                let angle = Float.pi * moment.moved

                base.y = Day11Stage.swing(reach, angle).y

                if isRunning(moment), moment.highlight > 0.5 {
                    stage.crane(pivot: pivot, reach: reach, angle: angle)
                }
            }
        } else {
            base.x += 0.16 * sin(40 * moment.progress) * moment.highlight
        }

        base.y += 8 * (1 - simd_smoothstep(0.2, 1.2, moment.time))
        stage.crate(at: base, number: item)

        if isRunning(moment) {
            stage.condition(instruction, view: view, color: color, strength: moment.highlight)
            stage.sign(instruction, color: color)
        }

        crateSigns(&stage, moment)
    }

    private func crateSigns(_ stage: inout Day11Stage, _ moment: Day11Moment) {
        let place = SIMD3<Float>(0, -2.25, 3)

        if moment.ended > 0 {
            let place = SIMD3<Float>(0, 7.6, -2)
            let text = "location " + Day11Replay.grouped(replay.accumulators[moment.line + 1])

            stage.text(text, at: place, pixel: 0.15, color: Day11Stage.runs)
        }

        let acc = replay.accumulators[moment.hasLanded ? moment.line + 1 : moment.line]

        stage.text("acc " + Day11Replay.grouped(acc), at: place, pixel: 0.10)

        stage.progressBar(
            replay.program.indices.map { line in
                let instruction = replay.program[line]
                let runs = instruction.applies(to: replay.accumulators[line])

                return lineColor(
                    runs
                        ? (instruction.mirrors ? Day11Stage.folds : Day11Stage.runs)
                        : Day11Stage.skips,
                    line: line,
                    moment
                )
            },
            current: isRunning(moment) ? moment.line : nil
        )
    }

    /// `color` for a line that has run, and hardly any for one still to come.
    private func lineColor(_ color: SIMD4<Float>, line: Int, _ moment: Day11Moment) -> SIMD4<Float>
    {
        let isDone = line < moment.line || moment.ended > 0

        return isDone ? 0.65 * color + SIMD4(0, 0, 0, 0.35) : SIMD4(0.07, 0.08, 0.11, 1)
    }

    // MARK: Part 2

    private func paperStage(_ stage: inout Day11Stage, _ moment: Day11Moment, _ view: Day11View) {
        let instruction = replay.program[moment.line]

        if isRunning(moment) {
            stage.condition(
                instruction,
                view: view,
                color: Day11Stage.folds,
                strength: moment.highlight
            )

            stage.sign(instruction, color: Day11Stage.folds)
        }

        if moment.ended > 0 {
            stage.text(
                Day11Replay.grouped(Int64(answers[1]) ?? 0),
                at: SIMD3(0, 8, -2),
                pixel: 0.15,
                color: SIMD4(0.98, 0.85, 0.25, 1)
            )
        }

        let state = moment.hasLanded ? moment.line + 1 : moment.line
        let tallest = Day11Replay.grouped(replay.stacks[state].tallest)

        stage.text("tallest " + tallest, at: SIMD3(0, -2.25, 3), pixel: 0.10)

        stage.progressBar(
            replay.program.indices.map { line in
                let instruction = replay.program[line]

                return lineColor(
                    instruction.isConditional ? Day11Stage.folds : Day11Stage.quiet,
                    line: line,
                    moment
                )
            },
            current: isRunning(moment) ? moment.line : nil
        )
    }

    // MARK: Camera

    func cameraFocus(step _: Int, progress _: Float, part _: PuzzlePart) -> SIMD3<Float>? {
        SIMD3(0, 3.1, 0)
    }

    func cameraRadius(step _: Int, progress _: Float, part _: PuzzlePart) -> Float? { 8.3 }

    // MARK: Captions

    func caption(step: Int, part: PuzzlePart) -> String {
        let moment = moment(at: Float(step) + 0.5)
        let line = moment.line

        if step < Day11Moment.leadIn {
            return part == .two
                ? "one location ID at every value, as far as you can see"
                : "item \(Day11Replay.grouped(item)) arrives"
        }

        if moment.ended > 0 {
            return part == .two
                ? "\(answers[1]) location IDs all end at \(Day11Replay.grouped(item))"
                : "item \(Day11Replay.grouped(item)) belongs at location \(answers[0])"
        }

        let text = part == .two ? paperCaption(line) : crateCaption(line)

        return "line \(line + 1) of \(replay.program.count): \(text)"
    }

    private func crateCaption(_ line: Int) -> String {
        let instruction = replay.program[line]
        let acc = replay.accumulators[line]

        guard instruction.applies(to: acc) else {
            return "\(instruction.guardText)? No, it is at \(Day11Replay.grouped(acc))"
        }

        let goal = Day11Replay.grouped(replay.accumulators[line + 1])

        return instruction.mirrors ? "swings over to \(goal)" : "slides to \(goal)"
    }

    private func paperCaption(_ line: Int) -> String {
        let instruction = replay.program[line]
        let amount = Day11Replay.grouped(instruction.operand)

        guard instruction.isConditional else {
            return instruction.mirrors ? "turn the strip around" : "shift the strip by \(amount)"
        }

        let side = instruction.condition == DAY11_IF_LESS ? "below" : "above"
        let half = "everything \(side) \(Day11Replay.grouped(instruction.limit))"

        return instruction.mirrors ? "fold over \(half)" : "cut, and slide \(half) by \(amount)"
    }
}
