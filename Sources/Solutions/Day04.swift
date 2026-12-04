import AoCKit
import AoCRender
import AoCShared
import Metal

/// Day 4 — Perilous Pier (https://adventofcode.com/2026/day/4)
///
/// Every barcode is a list of colors (`r o y g b v`) with unreadable ones (`?`). The printer
/// repeats its instructions until the barcode is long enough, so the fewest instructions for a
/// barcode is its shortest period: the smallest `p` where all readable colors `p` apart agree.
/// Part 1 sums those periods. Part 2 joins all lines into one giant barcode and asks for its period.
///
/// `init` parses every barcode into one flat GPU buffer of color codes plus an
/// `(offset, length)` record per barcode. Part 1 runs one GPU thread per barcode and sums the
/// periods. The flat buffer already is part 2's giant barcode (newlines are skipped), so part 2
/// runs one GPU thread per candidate period and keeps the smallest that fits with an atomic min.
public final class Day04: Solution, Sendable {
    public static let id = PuzzleID.day(4)
    public static let title = "Perilous Pier"

    public static func algorithm(part: Int) -> String? {
        part == 1
            ? """
            **Sum the shortest repeating period of every barcode.**

            The printer repeats its instructions, so `p` instructions can print a barcode exactly \
            when every readable color matches the readable colors `p`, `2p`, … positions before \
            it. Unreadable `?` positions match anything.

            • **Parse** the list into one shared GPU buffer of color codes (0 for `?`) and an \
            `(offset, length)` record per barcode.
            • **One GPU thread per barcode** (`day04_periods`) tries `p = 1, 2, …` and keeps the \
            first that fits. A period fits when each readable color equals the nearest readable \
            color a whole number of periods back, so `r?v` with `p = 2` is caught too.
            • **Reduce:** `simd_sum` per SIMD-group and one 64-bit atomic add per group give the \
            total.

            Cost: O(length² log length) per barcode, all barcodes in parallel.
            """
            : """
            **Join every line into one giant barcode and find its shortest period.**

            The parsed color buffer already holds the barcodes back to back without newlines, so \
            it *is* the giant barcode; no extra work.

            • **One GPU thread per candidate period** `p = 1 … length` (`day04_giant`) runs the \
            same test as part 1 over the whole barcode.
            • **Atomic min:** a thread whose period fits lowers `best` with \
            `atomic_fetch_min`. Threads check `best` first and skip periods longer than one that \
            already fits, and most others stop at their first clash.

            Cost: O(length) per candidate at worst, usually far less, all candidates in parallel.
            """
    }

    let gpu: GPU
    /// Color codes of all barcodes back to back: 0 for `?`, then `r o y g b v` as 1...6.
    let colors: GPUBuffer<UInt8>
    /// One `(offset into colors, length)` per barcode, in input order.
    let barcodes: GPUBuffer<SIMD2<UInt32>>
    /// Colors in all barcodes together: the length of part 2's giant barcode.
    let length: Int
    private let total: GPUBuffer<UInt32>
    private let best: GPUBuffer<UInt32>
    private let periods: any MTLComputePipelineState
    private let giant: any MTLComputePipelineState

    public init(input: Input, gpu: GPU) throws {
        self.gpu = gpu
        let bytes = input.text.utf8
        // Parse straight into .storageModeShared GPU buffers in one pass.
        let colors = gpu.buffer(uninitializedCount: max(bytes.count, 1), of: UInt8.self, label: "colors")
        let codes = colors.contents
        var used = 0
        barcodes = try gpu.buffer(capacity: bytes.count / 2 + 1, of: SIMD2<UInt32>.self, label: "barcodes") { dst in
            var count = 0
            var start = 0
            func finishLine() {
                if used > start {
                    dst[count] = SIMD2(UInt32(start), UInt32(used - start))
                    count += 1
                }
                start = used
            }
            for byte in bytes {
                let code: UInt8
                switch byte {
                case UInt8(ascii: "?"): code = 0
                case UInt8(ascii: "r"): code = 1
                case UInt8(ascii: "o"): code = 2
                case UInt8(ascii: "y"): code = 3
                case UInt8(ascii: "g"): code = 4
                case UInt8(ascii: "b"): code = 5
                case UInt8(ascii: "v"): code = 6
                case UInt8(ascii: "\n"):
                    finishLine()
                    continue
                case UInt8(ascii: "\r"), UInt8(ascii: " "), UInt8(ascii: "\t"):
                    continue
                default:
                    throw SolutionError.malformedInput("unexpected '\(Character(Unicode.Scalar(byte)))' in a barcode")
                }
                codes[used] = code
                used += 1
            }
            finishLine()
            return count
        }
        guard !barcodes.isEmpty else { throw SolutionError.malformedInput("no barcodes") }
        self.colors = colors
        length = used
        total = gpu.buffer(count: 2, of: UInt32.self, label: "total")  // {lo, hi} for 64-bit sums
        best = gpu.buffer(count: 1, of: UInt32.self, label: "best")
        periods = try gpu.kernel("day04_periods")
        giant = try gpu.kernel("day04_giant")
    }

    public func part1() throws -> String {
        total.clear()
        let params = Day04Params(count: UInt32(barcodes.count))
        try gpu.run("Day04 part 1") { encoder in
            encoder.dispatch(
                periods, count: barcodes.count, .buffer(colors), .buffer(barcodes), .buffer(total), .value(params))
        }
        return "\(total.uint64())"
    }

    public func part2() throws -> String {
        best[0] = UInt32(length)  // the whole barcode always works as its own instructions
        let params = Day04Params(count: UInt32(length))
        try gpu.run("Day04 part 2") { encoder in
            encoder.dispatch(giant, count: length, .buffer(colors), .buffer(best), .value(params))
        }
        return "\(best[0])"
    }
}

// MARK: - Visualization

extension Day04: Visualizable {
    public static func makeScene(input: Input, gpu: GPU) throws -> any VisualizationScene {
        try Day04Scene(solution: Day04(input: input, gpu: gpu))
    }
}

/// Maps a part's timeline onto its items (barcodes in part 1, periods in part 2). Each segment of
/// items gets its own number of steps per item, so one playback speed shows a slow, readable intro,
/// a fast middle and, in part 2, a slow approach to the answer.
struct Day04Pace {
    struct Segment {
        let items: Int
        let stepsPerItem: Double
    }

    let segments: [Segment]

    init(_ segments: [Segment]) {
        self.segments = segments.filter { $0.items > 0 }
    }

    var itemCount: Int { segments.reduce(0) { $0 + $1.items } }
    /// Timeline steps until the last item ends.
    var itemSteps: Double { segments.reduce(0) { $0 + Double($1.items) * $1.stepsPerItem } }

    /// The item at timeline position `time` (in steps) and the progress through it, or nil past the
    /// last item.
    func item(at time: Double) -> (index: Int, progress: Float)? {
        var time = max(time, 0)
        var first = 0
        for segment in segments {
            let span = Double(segment.items) * segment.stepsPerItem
            if time < span {
                let position = time / segment.stepsPerItem
                let index = min(Int(position), segment.items - 1)
                return (first + index, Float(position - Double(index)))
            }
            time -= span
            first += segment.items
        }
        return nil
    }

    /// Timeline steps one item takes.
    func stepsPerItem(_ index: Int) -> Double {
        var first = 0
        for segment in segments {
            if index < first + segment.items { return segment.stepsPerItem }
            first += segment.items
        }
        return segments.last?.stepsPerItem ?? 1
    }

    /// Timeline position where item `index` starts.
    func start(of index: Int) -> Double {
        var time = 0.0
        var first = 0
        for segment in segments {
            if index < first + segment.items { return time + Double(index - first) * segment.stepsPerItem }
            time += Double(segment.items) * segment.stepsPerItem
            first += segment.items
        }
        return time
    }
}

/// Part 1 on a dock beside a pier, part 2 as a raster that re-wraps until its columns line up.
///
/// Part 1, one barcode after another: its container slides onto the dock (left), and a tape of `p`
/// instructions drops above it for `p = 1, 2, …`, printing its repeats below. A clash draws a red
/// arc between the two colors `p` apart that disagree, and the tape goes; the tape that fits
/// repaints the rusty `?` stripes, the total pops, and the container lifts off to the pier
/// (right), where piles of four fill the yard.
///
/// Part 2: the joined barcode is laid out `p` colors per row, so a period that fits turns every
/// column into one color. The close-up (left) shows the raster's top-left corner shearing from
/// `p - 1` columns to `p`, then marks each column red (two colors clash) or green; the minimap
/// (right) shows the whole raster. At the answer every column agrees, and the `?` cells fill
/// with their column's color.
///
/// Phases are listed in Day04Viz.metal. The answers come from the solver's kernels; the per-trial
/// clashes and the time map are drawing data prepared on the CPU.
@MainActor
final class Day04Scene: VisualizationScene {
    nonisolated static let finaleSteps = 4
    nonisolated static let popSeconds = 0.5

    let instances: GPUBuffer<AoCInstance>
    var instanceCount: Int { mainCount }
    var stepCount: Int { stepCount(part: 1) }
    var preferredView: CameraView { CameraView(yaw: 0, pitch: 0.32, distanceScale: 0.8) }
    let mainRect = ViewRect(x: 0, y: 0.13, width: 0.6, height: 0.87)
    var cameraGlideSeconds: Double { 0.35 }
    let bounds: SceneBounds

    private let solution: Day04
    private let codes: [[UInt8]]
    private let periods: [Int]
    /// Barcodes in the order they visit the dock: a few telling ones first (slowly), then the rest
    /// in input order. The total is a sum, so the order doesn't change it.
    private let order: [Int]
    /// Total of the periods before each visit, plus the grand total.
    private let totals: [Int]
    private let answer: Int
    private let paces: [Day04Pace]
    private let maxLength: Int
    private let bays: Int
    private let mainCount: Int
    private let miniCount: Int
    /// Containers on the pier last frame, so the minimap can follow the pier as it fills.
    private var placed: Float = 0
    private let rasterSize: SIMD2<Float>
    private let columns: GPUBuffer<SIMD4<UInt32>>
    private let clashes: GPUBuffer<UInt32>
    private let periodsBuffer: GPUBuffer<UInt32>
    private let orderBuffer: GPUBuffer<UInt32>
    private let clearPipeline: any MTLComputePipelineState
    private let columnsPipeline: any MTLComputePipelineState
    private let instancesPipeline: any MTLComputePipelineState
    /// The part last drawn, for the minimap (`sideViews` is read after `update`).
    private var part = 1

    nonisolated init(solution: Day04) throws {
        self.solution = solution
        let gpu = solution.gpu
        let colors = solution.colors.array
        let codes = solution.barcodes.array.map { Array(colors[Int($0.x)..<Int($0.x + $0.y)]) }
        self.codes = codes
        let periods = codes.map(Self.shortestPeriod)
        self.periods = periods
        let order = Self.visitOrder(codes, periods: periods)
        self.order = order
        totals = order.reduce(into: [0]) { $0.append($0.last! + periods[$1]) }
        answer = Int(try solution.part2()) ?? solution.length
        maxLength = codes.map(\.count).max() ?? 1

        // Part 1: a few barcodes slowly, then faster; ~90 steps for the rest.
        let count = codes.count
        let rest = max(count - 10, 0)
        let part1 = Day04Pace([
            .init(items: min(3, count), stepsPerItem: 3),
            .init(items: min(7, max(count - 3, 0)), stepsPerItem: 1),
            .init(items: rest, stepsPerItem: min(1, 90 / Double(max(rest, 1)))),
        ])
        // Part 2: the first periods slowly, ~80 steps through the middle, slow again near the answer.
        var left = answer
        func take(_ n: Int) -> Int {
            let taken = min(n, left)
            left -= taken
            return taken
        }
        let first = take(4)
        let next = take(8)
        let approach = min(6, max(left - 1, 0))
        let middle = max(left - approach - 1, 0)
        let part2 = Day04Pace([
            .init(items: first, stepsPerItem: 2),
            .init(items: next, stepsPerItem: 1),
            .init(items: middle, stepsPerItem: min(1, 80 / Double(max(middle, 1)))),
            .init(items: approach, stepsPerItem: 1),
            .init(items: answer > 12 ? 1 : 0, stepsPerItem: 4),
        ])
        paces = [part1, part2]

        // Layout (see Day04Types.h): the larger of the two parts' main views and minimaps.
        let length = maxLength
        mainCount = 1 + max(3 * length + Int(DAY04_ARC_BEADS), solution.length + Int(DAY04_WINDOW_COLS))
        miniCount = 1 + max(count * length, solution.length + 4)
        instances = gpu.buffer(
            count: mainCount + miniCount + Int(DAY04_BOARD_COUNT), of: AoCInstance.self, label: "pier")

        // The pier: piles of four in a yard about as deep as it is wide.
        let piles = (count + Int(DAY04_STACK) - 1) / Int(DAY04_STACK)
        let bays = max(1, Int((Double(piles) * 2.4 / Double(length + 1)).squareRoot().rounded()))
        self.bays = bays
        rasterSize = SIMD2(52, 64)

        columns = gpu.buffer(count: max(solution.length, 1), of: SIMD4<UInt32>.self, label: "columns")
        clashes = gpu.buffer(count: 1, of: UInt32.self, label: "clashes")
        periodsBuffer = gpu.buffer(periods.map(UInt32.init), label: "periods")
        orderBuffer = gpu.buffer(order.map(UInt32.init), label: "order")
        clearPipeline = try gpu.kernel("day04_clear")
        columnsPipeline = try gpu.kernel("day04_columns")
        instancesPipeline = try gpu.kernel("day04_instances")
        let half = Float(length) * 0.5 + 1
        bounds = SceneBounds(min: SIMD3(-half, 0, -2), max: SIMD3(half, 4.5, 2))
    }

    /// Three barcodes that need several instructions and have `?` stripes to repaint, then seven
    /// more that need at least two, then the rest in input order.
    nonisolated static func visitOrder(_ codes: [[UInt8]], periods: [Int]) -> [Int] {
        let indices = codes.indices
        let showcase = indices.filter { periods[$0] >= 4 && codes[$0].contains(0) && codes[$0].contains { $0 != 0 } }
        let first = Set(showcase.prefix(3))
        let chosen =
            Array(showcase.prefix(3))
            + indices.lazy.filter { periods[$0] >= 2 && !first.contains($0) }.prefix(10 - first.count)
        let picked = Set(chosen)
        return chosen + indices.filter { !picked.contains($0) }
    }

    /// The fewest instructions for one barcode (drawing data: the answer comes from `day04_periods`).
    nonisolated static func shortestPeriod(_ codes: [UInt8]) -> Int {
        (1..<max(codes.count, 1)).first { firstClash(codes, period: $0) == nil } ?? max(codes.count, 1)
    }

    /// The first readable color that disagrees with the nearest readable color a whole number of
    /// periods before it, as `(before, at)`; nil when `period` fits (`repeatsEvery` in Day04.metal).
    nonisolated static func firstClash(_ codes: [UInt8], period: Int) -> (Int, Int)? {
        guard period < codes.count else { return nil }
        for i in period..<codes.count where codes[i] != 0 {
            var j = i - period
            while true {
                if codes[j] != 0 {
                    if codes[j] != codes[i] { return (j, i) }
                    break
                }
                if j < period { break }
                j -= period
            }
        }
        return nil
    }

    var sideViews: [SideView] {
        let miniRange = mainCount..<(mainCount + miniCount)
        let mini =
            part == 2
            ? SideView(
                rect: ViewRect(x: 0.6, y: 0.13, width: 0.4, height: 0.87),
                bounds: SceneBounds(
                    min: SIMD3(-1, 0, -1), max: SIMD3(rasterSize.x + 1, 0.5, rasterSize.y + 1)),
                view: CameraView(yaw: 0, pitch: 1.5, distanceScale: 1), range: miniRange)
            : SideView(
                rect: ViewRect(x: 0.6, y: 0.13, width: 0.4, height: 0.87), bounds: pierBounds(),
                view: CameraView(yaw: 0, pitch: 0.95, distanceScale: 1), range: miniRange)
        let boardStart = mainCount + miniCount
        return [
            mini,
            SideView(
                rect: ViewRect(x: 0, y: 0, width: 1, height: 0.13),
                bounds: SceneBounds(min: SIMD3(-57, -6.5, -1), max: SIMD3(57, 6.5, 1)),
                view: CameraView(yaw: 0, pitch: 0), range: boardStart..<(boardStart + Int(DAY04_BOARD_COUNT))),
        ]
    }

    /// The part of the pier with containers on it (at least a few piles' worth).
    private func pierBounds() -> SceneBounds {
        let piles = max(placed / Float(DAY04_STACK), 4)
        let slot = Float(maxLength + 1)
        let width = min(piles, Float(bays)) * slot
        let depth = max(piles / Float(bays), 1) * 2.4
        return SceneBounds(min: SIMD3(-1.5, 0, -1.5), max: SIMD3(width + 0.5, 4.5, depth + 0.5))
    }

    // MARK: Timeline

    private func pace(_ part: Int) -> Day04Pace { paces[part == 2 ? 1 : 0] }

    func stepCount(part: Int) -> Int { Int(pace(part).itemSteps.rounded(.up)) + Self.finaleSteps }

    func preferredStepsPerSecond(part _: Int) -> Double { 1.5 }

    func chapters(part: Int) -> [Chapter] {
        let pace = pace(part)
        let speed = preferredStepsPerSecond(part: part)
        let main = Int(pace.start(of: part == 2 ? 12 : 10).rounded(.down))
        let ending = Int(pace.itemSteps.rounded(.up))
        return [Chapter(.intro, start: 0, stepsPerSecond: speed)]
            + (main > 0 && main < ending ? [Chapter(.main, start: main, stepsPerSecond: speed)] : [])
            + [Chapter(.ending, start: ending, stepsPerSecond: speed)]
    }

    // MARK: Camera

    /// Part 2's screen leans back by this angle (the view's pitch) so it faces the camera
    /// (`kScreenTilt` in Day04Viz.metal).
    nonisolated static let screenTilt: Float = 0.32

    func cameraFocus(step: Int, progress: Float, part: Int) -> SIMD3<Float>? {
        guard part == 2 else { return SIMD3(0, 2.1, 0.3) }
        // The columns and rows in use, up to the window's size (row 0 is on top).
        let p = pace(2).item(at: Double(step) + Double(progress)).map { $0.index + 1 } ?? answer
        let x = Float(min(p, Int(DAY04_WINDOW_COLS))) * 0.5 - 0.5
        let rows = min((solution.length + p - 1) / max(p, 1), Int(DAY04_WINDOW_ROWS))
        let height = Float(DAY04_WINDOW_ROWS) - Float(rows) * 0.5 + 1
        return SIMD3(x, height * cos(Self.screenTilt), -height * sin(Self.screenTilt))
    }

    func cameraRadius(step _: Int, progress _: Float, part: Int) -> Float? {
        part == 2 ? 14.5 : max(Float(maxLength) * 0.6, 4.4)
    }

    // MARK: Frame

    private static func ease(_ x: Float) -> Float {
        let t = min(max(x, 0), 1)
        return t * t * (3 - 2 * t)
    }

    private static func linear(_ x: Float, from: Float, to: Float) -> Float {
        min(max((x - from) / (to - from), 0), 1)
    }

    /// Part 1's phases within a barcode (`kTrials...` in Day04Viz.metal).
    nonisolated static let trialsStart: Float = 0.1
    nonisolated static let trialsEnd: Float = 0.78
    nonisolated static let scored: Float = 0.82
    nonisolated static let landing: Float = 0.92

    func update(_ frame: FrameContext) throws {
        part = frame.part == 2 ? 2 : 1
        let time = Double(frame.step) + Double(frame.progress)
        let speed = max(frame.stepsPerSecond, 0.01)
        var params = Day04VizParams()
        params.part = UInt32(part)
        params.mainCount = UInt32(mainCount)
        params.miniCount = UInt32(miniCount)
        params.barcodeCount = UInt32(codes.count)
        params.maxLength = UInt32(maxLength)
        params.colorCount = UInt32(solution.length)
        params.bays = UInt32(bays)
        params.time = frame.time
        params.miniSize = rasterSize
        params.clashFrom = DAY04_NONE
        params.clashTo = DAY04_NONE
        if part == 1 {
            fillPartOne(&params, time: time, speed: speed)
            placed = Float(params.placed)
        } else {
            fillPartTwo(&params, time: time, speed: speed)
        }

        try frame.gpu.encode(into: frame.commandBuffer) { encoder in
            if part == 2 {
                encoder.dispatch(clearPipeline, count: 1, .buffer(clashes))
                encoder.dispatch(
                    columnsPipeline, count: Int(params.p),
                    .buffer(solution.colors), .buffer(columns), .buffer(clashes), .value(params))
            }
            encoder.dispatch(
                instancesPipeline, count: instances.count,
                .buffer(solution.colors), .buffer(solution.barcodes), .buffer(periodsBuffer), .buffer(orderBuffer),
                .buffer(columns),
                .buffer(clashes), .buffer(instances), .value(params))
        }
    }

    /// How long ago (in pop durations) the score changed at timeline position `changed`, and how
    /// hard it pops when items come `itemSteps` apart.
    private static func pop(time: Double, changed: Double, itemSteps: Double, speed: Double) -> (Float, Float) {
        let age = Float((time - changed) / speed / popSeconds)
        let strength = Float(min(1, itemSteps / speed / popSeconds))
        return (max(age, 0), strength)
    }

    private func fillPartOne(_ params: inout Day04VizParams, time: Double, speed: Double) {
        let pace = pace(1)
        guard let (visit, t) = pace.item(at: time) else {
            params.barcode = DAY04_NONE
            params.placed = UInt32(codes.count)
            params.placedDrop = 1
            params.score = UInt32(totals.last ?? 0)
            params.finale = Self.linear(Float(time - pace.itemSteps), from: 0, to: Float(Self.finaleSteps) * 0.5)
            params.scoreAge = 2
            return
        }
        let barcode = order[visit]
        let period = periods[barcode]
        params.barcode = UInt32(barcode)
        params.period = UInt32(period)
        params.slideIn = Self.ease(Self.linear(t, from: 0, to: Self.trialsStart))
        if t >= Self.trialsStart {
            let x = min((t - Self.trialsStart) / (Self.trialsEnd - Self.trialsStart), 1) * Float(period)
            let trial = min(Int(x), period - 1) + 1
            params.trial = UInt32(trial)
            params.trialProgress = t >= Self.trialsEnd ? 1 : x - Float(trial - 1)
            if let (from, to) = Self.firstClash(codes[barcode], period: trial) {
                params.clashFrom = UInt32(from)
                params.clashTo = UInt32(to)
            }
        }
        params.repaint = Self.linear(t, from: Self.trialsEnd, to: Self.landing - 0.02)
        params.lift = Self.linear(t, from: Self.landing - 0.02, to: 1)
        let landed = t >= Self.landing
        params.placed = UInt32(visit + (landed ? 1 : 0))
        params.placedDrop = landed ? Self.linear(t, from: Self.landing, to: 1) : 1
        let scored = t >= Self.scored
        params.score = UInt32(totals[visit] + (scored ? period : 0))
        let item = pace.stepsPerItem(visit)
        let changed =
            scored
            ? pace.start(of: visit) + Double(Self.scored) * item
            : pace.start(of: max(visit - 1, 0)) + Double(Self.scored) * pace.stepsPerItem(max(visit - 1, 0))
        (params.scoreAge, params.scorePop) = Self.pop(time: time, changed: changed, itemSteps: item, speed: speed)
        if visit == 0 && !scored { params.scoreAge = 2 }
    }

    private func fillPartTwo(_ params: inout Day04VizParams, time: Double, speed: Double) {
        let pace = pace(2)
        guard let (index, t) = pace.item(at: time) else {
            params.p = UInt32(answer)
            params.wrap = 1
            params.marks = 1
            params.fill = 1
            params.score = UInt32(answer)
            params.scoreAge = 2
            params.finale = Self.linear(Float(time - pace.itemSteps), from: 0, to: Float(Self.finaleSteps) * 0.5)
            return
        }
        let p = index + 1
        params.p = UInt32(p)
        params.wrap = p == 1 ? 1 : Self.ease(Self.linear(t, from: 0, to: 0.3))
        params.marks = Self.linear(t, from: 0.3, to: 0.45)
        params.fill = p == answer ? Self.ease(Self.linear(t, from: 0.45, to: 0.95)) : 0
        params.score = UInt32(p)
        (params.scoreAge, params.scorePop) = Self.pop(
            time: time, changed: pace.start(of: index), itemSteps: pace.stepsPerItem(index), speed: speed)
    }

    // MARK: Caption

    private static let letters: [Character] = ["?", "r", "o", "y", "g", "b", "v"]

    private static func text(_ codes: [UInt8]) -> String { String(codes.map { letters[Int($0)] }) }

    func caption(step: Int, part: Int) -> String {
        let pace = pace(part)
        if part == 2 {
            guard let (index, _) = pace.item(at: Double(step)) else {
                return
                    "Every column agrees at p = \(answer): \(answer) instructions print all \(solution.length) colors"
            }
            let p = index + 1
            let clashing = clashingColumns(p)
            return clashing == 0
                ? "p = \(p): every column agrees, so \(p) instructions print the joined barcode"
                : "p = \(p): \(clashing) of \(p) column\(p == 1 ? "" : "s") \(clashing == 1 ? "holds" : "hold")"
                    + " two different colors"
        }
        guard let (visit, _) = pace.item(at: Double(step)) else {
            return "\(codes.count) barcodes reprinted with \(totals.last ?? 0) instructions"
        }
        let barcode = order[visit]
        let codes = codes[barcode]
        let period = periods[barcode]
        let tape: [Character] = (0..<period).map { c in
            let code = stride(from: c, to: codes.count, by: period).lazy.map { codes[$0] }.first { $0 != 0 }
            return code.map { Self.letters[Int($0)] } ?? "*"
        }
        return "Barcode \(barcode + 1) (\(visit + 1) of \(self.codes.count)): \(Self.text(codes))"
            + " · \(period) instruction\(period == 1 ? "" : "s") (\(String(tape)))"
            + " · total \(totals[visit + 1])"
    }

    /// Columns of the raster `p` wide that hold two different readable colors (caption only; the
    /// board counts them on the GPU).
    private func clashingColumns(_ p: Int) -> Int {
        let colors = solution.colors.contents
        var first = [UInt8](repeating: 0, count: p)
        var clash = [Bool](repeating: false, count: p)
        for k in 0..<solution.length where colors[k] != 0 {
            let c = k % p
            if first[c] == 0 {
                first[c] = colors[k]
            } else if first[c] != colors[k] {
                clash[c] = true
            }
        }
        return clash.count { $0 }
    }
}
