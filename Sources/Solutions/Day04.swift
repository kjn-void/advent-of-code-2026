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
/// runs one SIMD-group per candidate period, its lanes checking consecutive positions together and
/// stopping together at the first clash, and keeps the smallest period that fits with an atomic min.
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

            • **One SIMD-group per candidate period** `p = 1 … length − 1` (`day04_giant_period`) checks \
            positions in coalesced 32-byte waves over the whole barcode, bailing together via \
            `simd_any` at the first clash.
            • **Atomic min:** when a period fits, lane 0 lowers `shortestPeriod` with `atomic_fetch_min`. \
            Groups broadcast it and skip periods longer than one that already fits.

            Cost: O(length) per candidate at worst, usually far less, all candidates in parallel.
            """
    }

    let gpu: GPU
    /// Color codes of all barcodes back to back: 0 for `?`, then `r o y g b v` as 1...6.
    let colors: GPUBuffer<UInt8>
    /// One `(offset into colors, length)` per barcode, in input order.
    let barcodes: GPUBuffer<SIMD2<UInt32>>
    /// Colors in all barcodes together: the length of part 2's giant barcode.
    let giantLength: Int
    private let total: GPUBuffer<UInt32>
    private let shortestPeriod: GPUBuffer<UInt32>
    private let periods: any MTLComputePipelineState
    private let giantPeriod: any MTLComputePipelineState

    public init(input: Input, gpu: GPU) throws {
        self.gpu = gpu
        let parsed = try Self.parseBarcodes(input.text, gpu: gpu)
        colors = parsed.colors
        barcodes = parsed.barcodes
        giantLength = parsed.length
        total = gpu.buffer(count: 2, of: UInt32.self, label: "total")  // {lo, hi} for 64-bit sums
        shortestPeriod = gpu.buffer(count: 1, of: UInt32.self, label: "shortestPeriod")
        periods = try gpu.kernel("day04_periods")
        giantPeriod = try gpu.kernel("day04_giant_period")
    }

    private static func parseBarcodes(
        _ text: String,
        gpu: GPU
    ) throws -> (colors: GPUBuffer<UInt8>, barcodes: GPUBuffer<SIMD2<UInt32>>, length: Int) {
        let bytes = text.utf8
        // Parse straight into .storageModeShared GPU buffers in one pass.
        let colors = gpu.buffer(
            uninitializedCount: max(bytes.count, 1),
            of: UInt8.self,
            label: "colors"
        )
        let codes = colors.contents
        var used = 0
        let barcodes = try gpu.buffer(
            capacity: bytes.count / 2 + 1,
            of: SIMD2<UInt32>.self,
            label: "barcodes"
        ) { dst in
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
                if let code = Self.colorCode(byte) {
                    codes[used] = code
                    used += 1
                } else if byte == UInt8(ascii: "\n") {
                    finishLine()
                } else if byte == UInt8(ascii: "\r") || byte == UInt8(ascii: " ")
                    || byte == UInt8(ascii: "\t")
                {
                    continue
                } else {
                    throw SolutionError.malformedInput(
                        "unexpected '\(Character(Unicode.Scalar(byte)))' in a barcode"
                    )
                }
            }
            finishLine()
            return count
        }
        guard !barcodes.isEmpty else { throw SolutionError.malformedInput("no barcodes") }
        return (colors, barcodes, used)
    }

    private static func colorCode(_ byte: UInt8) -> UInt8? {
        switch byte {
        case UInt8(ascii: "?"): 0

        case UInt8(ascii: "r"): 1

        case UInt8(ascii: "o"): 2

        case UInt8(ascii: "y"): 3

        case UInt8(ascii: "g"): 4

        case UInt8(ascii: "b"): 5

        case UInt8(ascii: "v"): 6

        default: nil
        }
    }

    public func part1() throws -> String {
        total.clear()
        let params = Day04Params(count: UInt32(barcodes.count))
        try gpu.run("Day04 part 1") { encoder in
            encoder.dispatch(
                periods,
                count: barcodes.count,
                .buffer(colors),
                .buffer(barcodes),
                .buffer(total),
                .value(params)
            )
        }
        return "\(total.uint64())"
    }

    public func part2() throws -> String {
        // The whole barcode always works as its own instructions.
        shortestPeriod[0] = UInt32(giantLength)
        let params = Day04Params(count: UInt32(giantLength))
        // One SIMD-group per candidate period 1..<giantLength checks positions in coalesced 32-byte waves.
        let candidates = max(giantLength - 1, 0)
        try gpu.run("Day04 part 2") { encoder in
            encoder.dispatch(
                giantPeriod,
                count: candidates * giantPeriod.threadExecutionWidth,
                .buffer(colors),
                .buffer(shortestPeriod),
                .value(params)
            )
        }
        return "\(shortestPeriod[0])"
    }
}

// MARK: - Visualization

extension Day04: Visualizable {
    public static func makeScene(input: Input, gpu: GPU) throws -> any VisualizationScene {
        try Day04Scene(solution: Day04(input: input, gpu: gpu))
    }
}

/// Part 1 on a dock beside a pier; part 2 as one thread's tape beside a race of every thread.
///
/// Part 1, one barcode after another: its container slides onto the dock (left), and a tape of `p`
/// instructions drops above it for `p = 1, 2, …`, printing its repeats below. A clash draws a red
/// arc between the two colors `p` apart that disagree, and the tape goes; the tape that fits
/// repaints the rusty `?` stripes, the total pops, and the container lifts off to the pier
/// (right), where piles of four fill the yard.
///
/// Part 2 follows `day04_giant_period`, which runs one GPU thread per candidate period. The close-up
/// (left) is one thread's tape of `p` instructions: each color of the joined barcode drops onto
/// instruction `i mod p` and writes it (first readable color), matches it, is skipped (`?`) or
/// clashes, which ends the thread. The race (right) has a lane per period, all growing at once
/// as the threads check colors; each stops at its first clash, so wrong periods leave a diagonal,
/// and the periods that fit run to the end. Then `atomic_fetch_min`'s line rises to the smallest.
///
/// Phases are listed in Day04Viz.metal. The answers come from the solver's kernels; the per-trial
/// clashes, first clashes and the time map are drawing data prepared for the scene.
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
    private let pace: Pace
    let race: Day04Race
    private let maxLength: Int
    private let bays: Int
    private let mainCount: Int
    private let miniCount: Int
    /// Containers on the pier last frame, so the minimap can follow the pier as it fills.
    private var placed: Float = 0
    private let raceSize = SIMD2<Float>(40, 48)
    private let periodsBuffer: GPUBuffer<UInt32>
    private let orderBuffer: GPUBuffer<UInt32>
    private let clashBuffer: GPUBuffer<UInt32>
    private let rowClashes: GPUBuffer<UInt32>
    private let survivors: GPUBuffer<UInt32>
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
        maxLength = codes.map(\.count).max() ?? 1

        // Part 1: a few barcodes slowly, then faster; ~90 steps for the rest.
        let count = codes.count
        let rest = max(count - 10, 0)
        pace = Pace([
            .init(items: min(3, count), stepsPerItem: 3),
            .init(items: min(7, max(count - 3, 0)), stepsPerItem: 1),
            .init(items: rest, stepsPerItem: min(1, 90 / Double(max(rest, 1)))),
        ])

        // Part 2: where every candidate period first clashes, from the same check as `day04_giant_period`.
        let length = solution.giantLength
        let lanes = max(length - 1, 0)
        let (clashBuffer, clashes) = try Self.computeFirstClashes(solution: solution, lanes: lanes)
        self.clashBuffer = clashBuffer
        race = Day04Race(count: length, clashes: clashes, colors: Array(colors.prefix(length)))
        let raceRows = Int(DAY04_RACE_ROWS)
        rowClashes = Self.makeRaceRows(clashes: clashes, length: length, lanes: lanes, gpu: gpu)
        survivors = gpu.buffer(
            Array(race.fits.prefix(Int(DAY04_SURVIVORS)).map(UInt32.init)) + [0],
            label: "survivors"
        )

        // Layout (see Day04Types.h): the larger of the two parts' main views and minimaps.
        mainCount =
            1
            + max(
                3 * maxLength + Int(DAY04_ARC_BEADS),
                3 + Int(DAY04_CLOSE_COLS + DAY04_CLOSE_CELLS)
            )
        miniCount = 1 + max(count * maxLength, 2 * raceRows + Int(DAY04_SURVIVORS) + 3)
        instances = gpu.buffer(
            count: mainCount + miniCount + Int(DAY04_BOARD_COUNT),
            of: AoCInstance.self,
            label: "pier"
        )

        // The pier: piles of four in a yard about as deep as it is wide.
        let piles = (count + Int(DAY04_STACK) - 1) / Int(DAY04_STACK)
        bays = max(1, Int((Double(piles) * 2.4 / Double(maxLength + 1)).squareRoot().rounded()))

        periodsBuffer = gpu.buffer(periods.map(UInt32.init), label: "periods")
        orderBuffer = gpu.buffer(order.map(UInt32.init), label: "order")
        instancesPipeline = try gpu.kernel("day04_instances")
        let half = Float(maxLength) * 0.5 + 1
        bounds = SceneBounds(min: SIMD3(-half, 0, -2), max: SIMD3(half, 4.5, 2))
    }

    nonisolated private static func computeFirstClashes(
        solution: Day04,
        lanes: Int
    ) throws -> (GPUBuffer<UInt32>, [Int]) {
        let gpu = solution.gpu
        let clashBuffer = gpu.buffer(count: max(lanes, 1), of: UInt32.self, label: "first clashes")
        if lanes > 0 {
            let firstClash = try gpu.kernel("day04_first_clash")
            let params = Day04Params(count: UInt32(solution.giantLength))
            try gpu.run("Day04 first clashes") { encoder in
                encoder.dispatch(
                    firstClash,
                    count: lanes,
                    .buffer(solution.colors),
                    .buffer(clashBuffer),
                    .value(params)
                )
            }
        }
        return (clashBuffer, lanes > 0 ? clashBuffer.array.map(Int.init) : [])
    }

    /// Both race axes are logarithmic (every wrong period clashes near color p, so the dead lanes
    /// still form a diagonal). Each row covers the periods whose log falls in it, at least the one
    /// nearest its middle, and ends where its last wrong period clashes (periods that fit are drawn
    /// apart).
    nonisolated private static func makeRaceRows(
        clashes: [Int],
        length: Int,
        lanes: Int,
        gpu: GPU
    ) -> GPUBuffer<UInt32> {
        let raceRows = Int(DAY04_RACE_ROWS)
        let rows = (0..<raceRows)
            .map { row in
                Self.rowPeriods(row, rows: raceRows, lanes: lanes).lazy.map { clashes[$0 - 1] }
                    .filter { $0 < length }.max()
                    ?? 0
            }
        return gpu.buffer(rows.map(UInt32.init), label: "race rows")
    }

    /// The periods race row `row` of `rows` draws: those in `[lanes^(row / rows), lanes^((row + 1) /
    /// rows))`, or the one nearest the row's middle (`raceZ` in Day04Viz.metal).
    nonisolated static func rowPeriods(_ row: Int, rows: Int, lanes: Int) -> Range<Int> {
        guard lanes > 0 else {
            return 1..<1
        }
        let scale = log(Double(lanes) + 1)
        func period(_ fraction: Double) -> Double { exp(fraction * scale) }
        let low = Int(period(Double(row) / Double(rows)).rounded(.up))
        let high = Int(period(Double(row + 1) / Double(rows)).rounded(.up)) - 1
        let middle = min(max(Int(period((Double(row) + 0.5) / Double(rows)).rounded()), 1), lanes)
        return low <= high ? max(low, 1)..<(min(high, lanes) + 1) : middle..<(middle + 1)
    }

    /// Three barcodes that need several instructions and have `?` stripes to repaint, then seven
    /// more that need at least two, then the rest in input order.
    nonisolated static func visitOrder(_ codes: [[UInt8]], periods: [Int]) -> [Int] {
        let indices = codes.indices
        let showcase = indices.filter {
            periods[$0] >= 4 && codes[$0].contains(0) && codes[$0].contains { $0 != 0 }
        }
        let first = Set(showcase.prefix(3))
        let chosen =
            Array(showcase.prefix(3))
            + indices.lazy.filter { periods[$0] >= 2 && !first.contains($0) }
            .prefix(10 - first.count)
        let picked = Set(chosen)
        return chosen + indices.filter { !picked.contains($0) }
    }

    /// The fewest instructions for one barcode (drawing data: the answer comes from `day04_periods`).
    nonisolated static func shortestPeriod(_ codes: [UInt8]) -> Int {
        (1..<max(codes.count, 1)).first { firstClash(codes, period: $0) == nil }
            ?? max(codes.count, 1)
    }

    /// The first readable color that disagrees with the nearest readable color a whole number of
    /// periods before it, as `(before, at)`; nil when `period` fits (`repeatsEvery` in Day04.metal).
    nonisolated static func firstClash(_ codes: [UInt8], period: Int) -> (Int, Int)? {
        guard period < codes.count else {
            return nil
        }
        for i in period..<codes.count where codes[i] != 0 {
            var j = i - period
            while true {
                if codes[j] != 0 {
                    if codes[j] != codes[i] {
                        return (j, i)
                    }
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
        let rect = ViewRect(x: 0.6, y: 0.13, width: 0.4, height: 0.87)
        let mini =
            part == 2
            ? SideView(
                rect: rect,
                bounds: SceneBounds(
                    min: SIMD3(-1.5, 0, -1.5),
                    max: SIMD3(raceSize.x + 1.5, 0.5, raceSize.y + 1.5)
                ),
                view: CameraView(yaw: 0, pitch: 1.5, distanceScale: 1),
                range: miniRange
            )
            : SideView(
                rect: rect,
                bounds: pierBounds(),
                view: CameraView(yaw: 0, pitch: 0.95, distanceScale: 1),
                range: miniRange
            )
        let boardStart = mainCount + miniCount
        return [
            mini,
            SideView(
                rect: ViewRect(x: 0, y: 0, width: 1, height: 0.13),
                bounds: SceneBounds(min: SIMD3(-57, -6.5, -1), max: SIMD3(57, 6.5, 1)),
                view: CameraView(yaw: 0, pitch: 0),
                range: boardStart..<(boardStart + Int(DAY04_BOARD_COUNT))
            ),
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

    func stepCount(part: Int) -> Int {
        Int((part == 2 ? race.end : pace.itemSteps).rounded(.up)) + Self.finaleSteps
    }

    func preferredStepsPerSecond(part: Int) -> Double { part == 2 ? 2 : 1.5 }

    func chapters(part: Int) -> [Chapter] {
        let speed = preferredStepsPerSecond(part: part)
        let main = Int((part == 2 ? race.raceStart : pace.start(of: 10)).rounded(.down))
        let ending = Int((part == 2 ? race.bestStart : pace.itemSteps).rounded(.up))
        return [Chapter(.intro, start: 0, stepsPerSecond: speed)]
            + (main > 0 && main < ending
                ? [Chapter(.main, start: main, stepsPerSecond: speed)] : [])
            + [Chapter(.ending, start: ending, stepsPerSecond: speed)]
    }

    // MARK: Camera

    /// Part 2's close-up leans back by this angle (the view's pitch) so it faces the camera
    /// (`kTapeTilt` in Day04Viz.metal).
    nonisolated static let tapeTilt: Float = 0.32
    /// Rows between the tape and the raster under it (`kRasterGap` in Day04Viz.metal).
    nonisolated static let rasterGap: Float = 1.8

    /// The close-up's window on a thread's raster: columns, and the rows from `start` (the rows it
    /// reads before its clash or the end, scrolling with the head when there are more).
    private func closeUp(_ state: Day04Race.State) -> (columns: Int, start: Int, rows: Int) {
        let p = max(state.thread, 1)
        let columns = min(p, Int(DAY04_CLOSE_COLS))
        let last = min(state.clashesAt, race.count - 1) / p
        let rows = min(last + 1, Int(DAY04_CLOSE_ROWS))
        let headRow = Int(max(state.head, 0)) / p
        let start = min(max(headRow - rows / 2, 0), last + 1 - rows)
        return (columns, max(start, 0), rows)
    }

    func cameraFocus(step: Int, progress: Float, part: Int) -> SIMD3<Float>? {
        guard part == 2 else {
            return SIMD3(0, 2.1, 0.3)
        }
        let (columns, _, rows) = closeUp(race.state(at: Double(step) + Double(progress)))
        let row = (Self.rasterGap + Float(rows) - 1) * 0.5
        return SIMD3(
            Float(columns - 1) * 0.5,
            -row * cos(Self.tapeTilt) + 1,
            row * sin(Self.tapeTilt)
        )
    }

    func cameraRadius(step: Int, progress: Float, part: Int) -> Float? {
        guard part == 2 else {
            return max(Float(maxLength) * 0.6, 4.4)
        }
        let (columns, _, rows) = closeUp(race.state(at: Double(step) + Double(progress)))
        return max(Float(columns) * 0.4, (Self.rasterGap + Float(rows)) * 0.62, 2.5) + 1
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
        params.layout.part = UInt32(part)
        params.layout.mainCount = UInt32(mainCount)
        params.layout.miniCount = UInt32(miniCount)
        params.layout.barcodeCount = UInt32(codes.count)
        params.layout.maxLength = UInt32(maxLength)
        params.layout.colorCount = UInt32(solution.giantLength)
        params.pier.bays = UInt32(bays)
        params.board.time = frame.time
        params.race.size = raceSize
        params.trial.clashFrom = DAY04_NONE
        params.trial.clashTo = DAY04_NONE
        params.race.bestLane = -1
        if part == 1 {
            fillPartOne(&params, time: time, speed: speed)
            placed = Float(params.pier.placed)
        } else {
            fillPartTwo(&params, time: time, speed: speed)
        }

        try frame.gpu.encode(into: frame.commandBuffer) { encoder in
            encoder.dispatch(
                instancesPipeline,
                count: instances.count,
                .buffer(solution.colors),
                .buffer(solution.barcodes),
                .buffer(periodsBuffer),
                .buffer(orderBuffer),
                .buffer(clashBuffer),
                .buffer(rowClashes),
                .buffer(survivors),
                .buffer(instances),
                .value(params)
            )
        }
    }
}

// MARK: - Day04Scene Frame Parameters

extension Day04Scene {
    /// How long ago (in pop durations) the score changed at timeline position `changed`, and how
    /// hard it pops when items come `itemSteps` apart.
    private static func pop(
        time: Double,
        changed: Double,
        itemSteps: Double,
        speed: Double
    ) -> (Float, Float) {
        let age = Float((time - changed) / speed / popSeconds)
        let strength = Float(min(1, itemSteps / speed / popSeconds))
        return (max(age, 0), strength)
    }

    private func fillPartOne(_ params: inout Day04VizParams, time: Double, speed: Double) {
        guard let (visit, t) = pace.item(at: time) else {
            params.trial.barcode = DAY04_NONE
            params.pier.placed = UInt32(codes.count)
            params.pier.placedDrop = 1
            params.board.score = UInt32(totals.last ?? 0)
            params.board.finale = Self.linear(
                Float(time - pace.itemSteps),
                from: 0,
                to: Float(Self.finaleSteps) * 0.5
            )
            params.board.scoreAge = 2
            params.board.labelWord = UInt32(DAY04_LABEL_DONE)
            return
        }
        let barcode = order[visit]
        let period = periods[barcode]
        params.trial.barcode = UInt32(barcode)
        params.trial.period = UInt32(period)
        params.pier.slideIn = Self.ease(Self.linear(t, from: 0, to: Self.trialsStart))
        if t >= Self.trialsStart {
            fillPartOneTrial(&params, barcode: barcode, period: period, t: t)
        }
        params.pier.repaint = Self.linear(t, from: Self.trialsEnd, to: Self.landing - 0.02)
        params.pier.lift = Self.linear(t, from: Self.landing - 0.02, to: 1)
        let landed = t >= Self.landing
        params.pier.placed = UInt32(visit + (landed ? 1 : 0))
        params.pier.placedDrop = landed ? Self.linear(t, from: Self.landing, to: 1) : 1
        let scored = t >= Self.scored
        params.board.score = UInt32(totals[visit] + (scored ? period : 0))
        let item = pace.stepsPerItem(visit)
        let changed =
            scored
            ? pace.start(of: visit) + Double(Self.scored) * item
            : pace.start(of: max(visit - 1, 0)) + Double(Self.scored)
                * pace.stepsPerItem(max(visit - 1, 0))
        (params.board.scoreAge, params.board.scorePop) = Self.pop(
            time: time,
            changed: changed,
            itemSteps: item,
            speed: speed
        )
        if visit == 0 && !scored { params.board.scoreAge = 2 }
    }

    private func fillPartOneTrial(
        _ params: inout Day04VizParams,
        barcode: Int,
        period: Int,
        t: Float
    ) {
        let x = min((t - Self.trialsStart) / (Self.trialsEnd - Self.trialsStart), 1) * Float(period)
        let trial = min(Int(x), period - 1) + 1
        params.trial.trial = UInt32(trial)
        params.trial.progress = t >= Self.trialsEnd ? 1 : x - Float(trial - 1)
        let clash = Self.firstClash(codes[barcode], period: trial)
        if let (from, to) = clash {
            params.trial.clashFrom = UInt32(from)
            params.trial.clashTo = UInt32(to)
        }
        params.board.labelWord = UInt32(DAY04_LABEL_TAPE)
        params.board.labelNumber = UInt32(trial)
        params.board.labelTone = clash == nil ? 1 : 2
    }

    private func fillPartTwo(_ params: inout Day04VizParams, time: Double, speed: Double) {
        let state = race.state(at: time)
        params.tape.period = UInt32(state.thread)
        params.tape.clashesAt = UInt32(state.clashesAt)
        params.tape.head = Float(state.head)
        params.tape.flags = state.stepping ? DAY04_TAPE_STEPPING : 0
        let window = closeUp(state)
        params.tape.closeCols = UInt32(window.columns)
        params.tape.rowStart = UInt32(window.start)
        params.tape.rowCount = UInt32(window.rows)
        params.race.clock = Float(state.clock)
        params.race.lanes = UInt32(race.clashes.count)
        params.race.rows = UInt32(DAY04_RACE_ROWS)
        params.race.survivorCount = UInt32(race.fits.count)
        params.race.best = UInt32(race.answer)
        params.race.bestLane = state.bestLane.map(Float.init) ?? -1
        params.board.finale = state.finale
        params.board.scoreAge = 2
        switch state.phase {
        case .demo:
            // Colors checked so far; each lands halfway through its slot.
            params.board.score = UInt32(min(Int(state.head + 0.5), state.clashesAt + 1))
            params.board.labelWord = UInt32(DAY04_LABEL_THREAD)
            params.board.labelNumber = UInt32(state.thread)
            params.board.labelTone = state.head >= Double(state.clashesAt) + 0.5 ? 2 : 0

        case .race:
            params.board.score = UInt32(state.clock)
            params.board.labelWord = UInt32(DAY04_LABEL_ALIVE)
            params.board.labelNumber = UInt32(race.alive(after: state.clock))

        case .best, .done:
            let arrived = (state.bestLane ?? 0) <= Double(race.answer) + 0.01
            params.board.score = UInt32(arrived ? race.answer : race.count)
            params.board.labelWord = arrived ? UInt32(DAY04_LABEL_BEST) : UInt32(DAY04_LABEL_FIT)
            params.board.labelNumber = UInt32(race.fits.count)
            params.board.labelTone = 1
            if arrived {
                (params.board.scoreAge, params.board.scorePop) = Self.pop(
                    time: time,
                    changed: race.bestStart + 2.5,
                    itemSteps: 2,
                    speed: speed
                )
            }
        }
    }
}

// MARK: - Day04Scene Captions

extension Day04Scene {
    private static let letters: [Character] = ["?", "r", "o", "y", "g", "b", "v"]

    private static func text(_ codes: [UInt8]) -> String { String(codes.map { letters[Int($0)] }) }

    func caption(step: Int, part: Int) -> String {
        part == 2 ? raceCaption(step: step) : dockCaption(step: step)
    }

    private func dockCaption(step: Int) -> String {
        guard let (visit, _) = pace.item(at: Double(step)) else {
            return "\(codes.count) barcodes reprinted with \(totals.last ?? 0) instructions"
        }
        let barcode = order[visit]
        let codes = codes[barcode]
        let period = periods[barcode]
        let tape: [Character] = (0..<period)
            .map { c in
                let code = stride(from: c, to: codes.count, by: period).lazy.map { codes[$0] }
                    .first { $0 != 0 }
                return code.map { Self.letters[Int($0)] } ?? "*"
            }
        return "Barcode \(barcode + 1) (\(visit + 1) of \(self.codes.count)): \(Self.text(codes))"
            + " · \(period) instruction\(period == 1 ? "" : "s") (\(String(tape)))"
            + " · total \(totals[visit + 1])"
    }

    private func raceCaption(step: Int) -> String {
        let state = race.state(at: Double(step) + 0.99)
        let p = state.thread
        switch state.phase {
        case .demo:
            let i = Int(state.head)
            guard Double(step) >= 1 else {
                return "One GPU thread per period. Thread \(p) keeps a tape of \(p) instructions;"
                    + " color i must match instruction i mod \(p)"
            }
            return demoEvent(thread: p, color: i)

        case .race:
            let clock = Int(state.clock)
            if let nearMiss = race.nearMiss, p == nearMiss, state.stepping {
                return state.head >= Double(state.clashesAt) + 0.5
                    ? "Thread \(nearMiss) clashes at color \(state.clashesAt), in its second row;"
                        + " thread \(race.answer) keeps going"
                    : "Thread \(nearMiss), the near miss, checks its second row. "
                        + demoEvent(thread: nearMiss, color: Int(state.head))
            }
            guard clock > 0 else {
                return "All \(race.clashes.count) threads run at once, one per period"
            }
            return
                "\(race.alive(after: state.clock)) of \(race.clashes.count) threads still running after"
                + " \(clock) colors; each stops at its first clash"

        case .best:
            return "\(race.fits.count) periods survive all \(race.count) colors;"
                + " atomic_fetch_min keeps the smallest: \(race.answer)"

        case .done:
            return
                "\(race.answer) instructions print all \(race.count) colors of the joined barcode"
        }
    }

    /// What thread `thread` does with color `color` of the joined barcode.
    private func demoEvent(thread p: Int, color i: Int) -> String {
        let colors = solution.colors.contents
        guard i < solution.giantLength else {
            return "Thread \(p) fits"
        }
        let code = colors[i]
        let slot = i % p
        let letter = Self.letters[Int(code)]
        if code == 0 {
            return "Color \(i) is ?: it matches anything, so thread \(p) moves on"
        }
        let prior = stride(from: slot, to: i, by: p).lazy.map { colors[$0] }.first { $0 != 0 }
        guard let prior else {
            return
                "Color \(i) (\(letter)) is the first readable color for instruction \(slot): it goes on the tape"
        }
        return prior == code
            ? "Color \(i) (\(letter)) matches instruction \(slot)"
            : "Color \(i) (\(letter)) clashes with instruction \(slot) (\(Self.letters[Int(prior)])):"
                + " period \(p) can't print the barcode"
    }
}
