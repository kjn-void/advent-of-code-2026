import AoCKit
import AoCRender
import AoCShared
import Metal

// Day 5's visualization: the microwave's front panel plays one press sequence per number found,
// with the result on a seven-segment LED (Day05Viz.metal).

extension Day05: Visualizable {
    public static func makeScene(input: Input, gpu: GPU) throws -> any VisualizationScene {
        try Day05Scene(solution: Day05(input: input, gpu: gpu))
    }
}

/// The numbers a part finds, in the order the scene shows them, each with the press sequence
/// that reaches it and the display after every press.
struct Day05Story {
    struct Item {
        let value: UInt64
        /// (button, display after it) for every press.
        let presses: [(button: Int, value: UInt64)]
    }

    let items: [Item]
    /// `sums[k]`: the sum of the first k items' values.
    let sums: [UInt64]
    let pace: Pace

    init(items: [Item], pace: Pace) {
        self.items = items
        self.pace = pace
        sums = items.reduce(into: [0]) { $0.append($0.last! &+ $1.value) }
    }

    var maxPresses: Int { items.map(\.presses.count).max() ?? 0 }

    /// Part 1: every sequence of up to three presses, played by `day05_play`; each distinct
    /// number with the first (so shortest) sequence that reaches it. A prefix of a sequence is a
    /// sequence too, so its index gives the display after each press.
    static func part1(values: [UInt64], buttons: Int) -> Self {
        var seen: Set<UInt64> = []
        var items: [Item] = []
        var start = 0
        var width = 1

        for length in 0...3 {
            for index in 0..<width

            where values[start + index] != .max && seen.insert(values[start + index]).inserted {
                var presses: [(button: Int, value: UInt64)] = []
                var prefixStart = 0
                var prefixWidth = 1

                for _ in 0..<length {
                    // Press p (0-based) is digit p of the index, base `buttons`, least significant first.
                    prefixStart += prefixWidth
                    prefixWidth *= buttons
                    let button = index / (prefixWidth / buttons) % buttons

                    presses.append((button, values[prefixStart + index % prefixWidth]))
                }

                items.append(Item(value: values[start + index], presses: presses))
            }

            start += width
            width *= buttons
        }

        return Self(
            items: items,
            pace: Pace([
                .init(items: min(items.count, 6), stepsPerItem: 2),
                .init(items: min(max(items.count - 6, 0), 20), stepsPerItem: 0.6),
                .init(items: max(items.count - 26, 0), stepsPerItem: 0.25),
            ])
        )
    }

    /// Part 2: every display `day05_flood` reached, round by round (then by value), each with the
    /// path the search first reached it by.
    static func part2(reachedRound: [UInt32], reachedFrom: [SIMD2<UInt32>]) -> Self {
        let reached = reachedRound.indices.filter { reachedRound[$0] != 0 }
            .sorted { (reachedRound[$0], $0) < (reachedRound[$1], $1) }

        let items = reached.map { screen in
            // Round r is r - 1 presses from 0: walk `reachedFrom` back that far.
            var presses: [(button: Int, value: UInt64)] = []
            var at = screen

            for _ in 1..<Int(reachedRound[screen]) {
                presses.append((Int(reachedFrom[at].y), UInt64(at)))
                at = Int(reachedFrom[at].x)
            }

            return Item(value: UInt64(screen), presses: presses.reversed())
        }

        let count = items.count

        return Self(
            items: items,
            pace: Pace([
                .init(items: min(count, 8), stepsPerItem: 2),
                .init(items: min(max(count - 8, 0), 40), stepsPerItem: 0.5),
                .init(items: min(max(count - 48, 0), 400), stepsPerItem: 0.1),
                .init(items: max(count - 448, 0), stepsPerItem: 0.02),
            ])
        )
    }
}

@MainActor
final class Day05Scene: VisualizationScene {
    /// Where the panel's parts go, in world units (x right, y up, the panel's top at y = 0).
    struct Layout {
        var panel: SIMD4<Float>
        var rightX: Float
        var ledY: Float
        var keyTop: Float
        var sumY: Float
        var countY: Float
        var tapeLeft: Float
        var tapeTop: Float
        var tapePitch: Float
        var columns: Int
        var keyWidth: Float
        var digits: Int
        var sumDigits: Int

        init(labels: [String], digits: Int, sumDigits: Int, maxPresses: Int) {
            let buttons = max(labels.count, 1)

            columns = buttons <= 3 ? buttons : Int(Double(buttons).squareRoot().rounded(.up))
            let rows = (buttons + columns - 1) / columns
            let longest = min(labels.map(\.count).max() ?? 1, Int(DAY05_LABEL_CHARS))

            keyWidth = max(2.4, Float(longest) * 6 * 0.15 + 0.8)
            self.digits = digits
            self.sumDigits = sumDigits
            let keypad = Float(columns) * (keyWidth + 0.5) + 0.5
            let counters = Float(sumDigits) * 1.1 + 5 * 6 * 0.16 + 1.6
            let left = max(keypad, Float(digits) * 1.9 + 1.2, counters) + 1.6

            rightX = left / 2 - 0.9
            ledY = -2.4
            keyTop = -4.7
            sumY = keyTop - Float(rows) * 2.0 - 1.4
            countY = sumY - 1.9
            let bottom = countY - 1.5

            tapeLeft = left / 2 + 0.9
            tapeTop = -0.9

            tapePitch = min(
                1.1,
                (tapeTop - bottom - 1.0) / Float(max(min(maxPresses, Int(DAY05_TAPE)), 1))
            )

            let tapeWidth = Float(DAY05_TAPE_CHARS) * 6 * tapePitch * 0.11 + 0.8

            panel = SIMD4(-left / 2, bottom, tapeLeft + tapeWidth + 0.5, 0)
        }
    }

    let instances: GPUBuffer<AoCInstance>
    var instanceCount: Int { mainCount }  // the minimap's cells follow (sideViews)
    let bounds: SceneBounds
    var preferredView: CameraView { CameraView(yaw: 0, pitch: 0.1, distanceScale: 0.7) }
    var stepCount: Int { stepCount(part: .one) }
    var preferredStepsPerSecond: Double { 1.5 }

    func stepCount(part: PuzzlePart) -> Int {
        Int(story(part).pace.itemSteps.rounded(.up)) + Self.finaleSteps
    }

    func preferredStepsPerSecond(part: PuzzlePart) -> Double { part == .two ? 2 : 1.5 }
    let mainRect = ViewRect(x: 0, y: 0, width: 0.7, height: 1)

    var sideViews: [SideView] {
        [
            SideView(
                rect: ViewRect(x: 0.7, y: 0.12, width: 0.3, height: 0.76),
                bounds: SceneBounds(min: SIMD3(-1, 0, -1), max: SIMD3(100, 0.5, 100)),
                view: CameraView(yaw: 0, pitch: 1.5, distanceScale: 1),
                range: mainCount..<instances.count
            )
        ]
    }

    static let finaleSteps = 4
    /// How long the sum glows after it changes, in seconds.
    static let popSeconds = 0.35

    private let solution: Day05
    let stories: [Day05Story]
    private let layout: Layout
    private let mainCount: Int
    private let pipeline: any MTLComputePipelineState
    private let labels: GPUBuffer<UInt8>
    /// Per part: items, steps and which item each display 0...9999 is.
    private let items: [GPUBuffer<Day05Item>]
    private let steps: [GPUBuffer<Day05Step>]
    private let orders: [GPUBuffer<UInt32>]

    nonisolated init(solution: Day05) throws {
        self.solution = solution
        let gpu = solution.gpu
        let buttonCount = solution.buttons.count

        stories = try Self.buildStories(solution: solution)

        let largest = stories.flatMap(\.items).map(\.value).max() ?? 0
        let digits = max(4, String(largest).count)

        let sumDigits = min(
            max(5, String(stories.compactMap(\.sums.last).max() ?? 0).count),
            Int(DAY05_SUM_DIGITS)
        )

        layout = Layout(
            labels: solution.labels,
            digits: digits,
            sumDigits: sumDigits,
            maxPresses: stories.map(\.maxPresses).max() ?? 0
        )

        mainCount =
            Int(DAY05_PANEL) + digits * 7 + buttonCount * Int(DAY05_KEY)
            + Int(DAY05_TAPE * DAY05_TAPE_ROW)
            + Int(DAY05_SUM_DIGITS + DAY05_COUNT_DIGITS) * 7 + Int(DAY05_TEXT_CHARS) * 35

        instances = gpu.buffer(
            count: mainCount + Int(DAY05_MINI),
            of: AoCInstance.self,
            label: "panel"
        )

        pipeline = try gpu.kernel("day05_instances")
        labels = Self.packLabels(solution.labels, gpu: gpu)
        (items, steps, orders) = Self.packStories(stories, gpu: gpu)

        let panel = layout.panel

        bounds = SceneBounds(min: SIMD3(panel.x, panel.y, -0.8), max: SIMD3(panel.z, panel.w, 0.8))
    }

    nonisolated private static func buildStories(solution: Day05) throws -> [Day05Story] {
        let gpu = solution.gpu
        let buttonCount = solution.buttons.count
        // Part 1: every sequence's display, unsorted (part1() sorts its own copy).
        let values = gpu.buffer(count: solution.paddedCount, of: UInt64.self, label: "scene values")
        let scratch = gpu.buffer(count: MemoryLayout<Day05Result>.stride / 4, of: UInt32.self)

        let params = Day05Params(
            buttonCount: UInt32(buttonCount),
            sequenceCount: UInt32(solution.sequenceCount),
            paddedCount: UInt32(solution.paddedCount),
            runLength: 0,
            swapDistance: 0
        )

        try gpu.run("Day05 scene presses") { encoder in
            encoder.dispatch(
                solution.playPipeline,
                count: solution.paddedCount,
                .buffer(solution.buttons),
                .buffer(values),
                .buffer(scratch),
                .value(params)
            )
        }

        // Part 2: the flood leaves each display's round and parent behind.
        _ = try solution.part2()

        return [
            Day05Story.part1(
                values: Array(values.array.prefix(solution.sequenceCount)),
                buttons: buttonCount
            ),
            Day05Story.part2(
                reachedRound: solution.reachedRound.array,
                reachedFrom: solution.reachedFrom.array
            ),
        ]
    }

    nonisolated private static func packLabels(_ labels: [String], gpu: GPU) -> GPUBuffer<UInt8> {
        gpu.buffer(
            labels.flatMap { label in
                let bytes = Array(label.utf8.prefix(Int(DAY05_LABEL_CHARS)))

                return bytes + Array(repeating: 0, count: Int(DAY05_LABEL_CHARS) - bytes.count)
            },
            label: "labels"
        )
    }

    nonisolated private static func packStories(
        _ stories: [Day05Story],
        gpu: GPU
    ) -> ([GPUBuffer<Day05Item>], [GPUBuffer<Day05Step>], [GPUBuffer<UInt32>]) {
        var items: [GPUBuffer<Day05Item>] = []
        var steps: [GPUBuffer<Day05Step>] = []
        var orders: [GPUBuffer<UInt32>] = []

        for story in stories {
            var flat: [Day05Step] = []
            var order = [UInt32](repeating: DAY05_NONE, count: Int(DAY05_SCREEN))

            let records = story.items.enumerated()
                .map { k, item in
                    if item.value < UInt64(DAY05_SCREEN) {
                        order[Int(item.value)] = UInt32(k)
                    }

                    let record = Day05Item(
                        value: item.value,
                        first: UInt32(flat.count),
                        presses: UInt32(item.presses.count)
                    )

                    flat += item.presses.map {
                        Day05Step(value: $0.value, button: UInt32($0.button), pad: 0)
                    }

                    return record
                }

            items.append(gpu.buffer(records.isEmpty ? [Day05Item()] : records, label: "items"))
            steps.append(gpu.buffer(flat.isEmpty ? [Day05Step()] : flat, label: "steps"))
            orders.append(gpu.buffer(order, label: "order"))
        }

        return (items, steps, orders)
    }

    private func story(_ part: PuzzlePart) -> Day05Story { stories[part == .one ? 0 : 1] }

    /// What the panel shows at timeline position `time`.
    private func state(
        at time: Double,
        part: PuzzlePart
    ) -> (item: Int, presses: Float, found: Int, bankedAt: Double?) {
        let story = story(part)

        guard let (k, progress) = story.pace.item(at: time) else {
            let last = story.items.count - 1
            let presses = last >= 0 ? Float(story.items[last].presses.count) : 0

            return (last, presses, story.items.count, last >= 0 ? bankTime(last, story) : nil)
        }

        let phases = Self.phases(story.pace.stepsPerItem(k))
        let pressed =
            phases.pressed > phases.reset ? Self.linear(progress, phases.reset, phases.pressed) : 1
        let presses = Float(story.items[k].presses.count) * pressed
        let banked = progress >= phases.bank

        return (
            k, presses, k + (banked ? 1 : 0),
            banked ? bankTime(k, story) : k > 0 ? bankTime(k - 1, story) : nil
        )
    }

    /// Within an item: the screen shows 0 until `reset`, the keys are pressed until `pressed`, and
    /// the number joins the sum at `bank`. Slow items take their time; quicker ones skip the pause on
    /// 0, and the fastest (a frame or two each) show the whole sequence and its result at once, so
    /// the LED doesn't flicker back to 0.
    private static func phases(
        _ stepsPerItem: Double
    ) -> (reset: Float, pressed: Float, bank: Float) {
        stepsPerItem >= 1 ? (0.12, 0.8, 0.85) : stepsPerItem >= 0.5 ? (0, 0.5, 0.6) : (0, 0, 0)
    }

    private func bankTime(_ k: Int, _ story: Day05Story) -> Double {
        let length = story.pace.stepsPerItem(k)

        return story.pace.start(of: k) + Double(Self.phases(length).bank) * length
    }

    private static func linear(_ x: Float, _ from: Float, _ to: Float) -> Float {
        min(max((x - from) / (to - from), 0), 1)
    }

    func update(_ frame: FrameContext) throws {
        let part = frame.part
        let params = makeParams(frame: frame, part: part)

        try frame.gpu.encode(into: frame.commandBuffer) { encoder in
            encoder.dispatch(
                pipeline,
                count: instances.count,
                .buffer(items[part == .one ? 0 : 1]),
                .buffer(steps[part == .one ? 0 : 1]),
                .buffer(orders[part == .one ? 0 : 1]),
                .buffer(labels),
                .buffer(instances),
                .value(params)
            )
        }
    }

    private func makeParams(frame: FrameContext, part: PuzzlePart) -> Day05VizParams {
        let story = story(part)
        let time = Double(frame.step) + Double(frame.progress)
        let now = state(at: time, part: part)
        let speed = max(frame.stepsPerSecond, 1e-3)
        let sumAge = now.bankedAt.map { Float((time - $0) / speed / Self.popSeconds) } ?? 9

        return Day05VizParams(
            panel: Day05VizPanel(
                bounds: layout.panel,
                buttonCount: UInt32(solution.buttons.count),
                columns: UInt32(layout.columns),
                digits: UInt32(layout.digits),
                mainCount: UInt32(mainCount),
                sumDigits: UInt32(layout.sumDigits),
                keyWidth: layout.keyWidth,
                centerX: 0,
                rightX: layout.rightX
            ),
            state: Day05VizState(
                sum: story.sums[now.found],
                part: UInt32(part.rawValue),
                item: now.item >= 0 ? UInt32(now.item) : DAY05_NONE,
                found: UInt32(now.found),
                maxPresses: UInt32(story.maxPresses),
                presses: now.presses,
                sumAge: sumAge,
                finale: Float(
                    min(max((time - story.pace.itemSteps) / Double(Self.finaleSteps), 0), 1)
                ),
                time: frame.time
            ),
            metrics: Day05VizMetrics(
                ledY: layout.ledY,
                keyTop: layout.keyTop,
                sumY: layout.sumY,
                countY: layout.countY,
                tapeLeft: layout.tapeLeft,
                tapeTop: layout.tapeTop,
                tapePitch: layout.tapePitch,
                pad: 0
            ),
            pad: (0, 0)
        )
    }

    func caption(step: Int, part: PuzzlePart) -> String {
        let story = story(part)
        let time = Double(step)
        let now = state(at: time, part: part)

        guard now.item >= 0 else {
            return ""
        }

        let item = story.items[now.item]
        let total = story.items.count
        let sum = story.sums[now.found]

        if time >= story.pace.itemSteps {
            return part == .one
                ? "\(total) different numbers in at most three presses; their sum is \(sum)"
                : "the search runs out of new displays: \(total) of 0…9999 are reachable; their sum is \(sum)"
        }

        let keys = item.presses.map { "[\(solution.labels[$0.button])]" }.joined()
        let sequence = item.presses.isEmpty ? "no presses" : keys
        let position =
            part == .one
            ? "number \(now.item + 1) of \(total)"
            : "round \(item.presses.count), number \(now.item + 1) of \(total)"
        let intro =
            now.item == 0
            ? (part == .one
                ? "Every sequence starts from 0. "
                : "Four digits at most: a press that would need a fifth does nothing. ")
            : ""

        return "\(intro)\(sequence) → \(item.value) · \(position) · sum \(sum)"
    }
}
