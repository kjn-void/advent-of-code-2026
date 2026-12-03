import AoCKit
import AoCRender
import AoCShared
import Metal

/// Day 1 — Dusty Shed (https://adventofcode.com/2026/day/1)
///
/// Multiply the three IDs that occur most often (part 1) and least often (part 2). The IDs are
/// parsed straight into a shared GPU buffer and counted with one atomic increment per ID into a
/// histogram indexed by ID. A top-k reduction on the GPU then shrinks the histogram to its best
/// four (count, ID) pairs, and one GPU thread checks for a tie and multiplies the top three.
public final class Day01: Solution, Sendable {
    public static let id = PuzzleID.day(1)
    public static let title = "Dusty Shed"
    /// The example from the puzzle text (part 1: 186276, part 2: 193050).
    public static let exampleInput: String? = """
        57
        57
        55
        57
        76
        78
        57
        45
        43
        78
        43
        76
        43
        78
        57
        45
        57
        76
        43
        43
        76
        """

    public static func algorithm(part: Int) -> String? {
        let pick = part == 1 ? "most" : "least"
        return """
            **Find the three IDs drawn \(pick) often and multiply them.**

            • **Parse** the IDs straight into a shared GPU buffer (no intermediate Swift array).
            • **Histogram on the GPU:** `day01_histogram` runs one thread per ID, and each does a \
            single `atomic_fetch_add` on `counts[id]`. The table is indexed by the ID itself, so \
            there is no hashing and no sorting.
            • **Top four on the GPU:** `day01_rank` gives every SIMD-group of 32 entries to \
            four rounds of `simd_max`, keeping its best four (count, ID) pairs. Each pass \
            shrinks the list eightfold; passes repeat until four are left.
            • **Answer on the GPU:** `day01_answer` (one thread) rejects a tie for third place \
            (the fourth pair has the third one's count: the answer would be ambiguous) and \
            multiplies the three IDs.

            Cost: O(lines) for the histogram, then O(largest ID) for the reduction, all of it \
            parallel. The counting is done once in `init`; \(part == 1 ? "part 2 reuses the same histogram" : "part 1 used the same histogram"), \
            ranking it by the \(part == 1 ? "lowest" : "highest") counts instead.
            """
    }

    /// Largest ID accepted: 2^21 keeps the histogram at 8 MiB and the product of three IDs
    /// below 2^63, so it fits in an Int. Anything above is rejected as malformed input.
    static let maxID = 1 << 21

    let gpu: GPU
    let values: GPUBuffer<UInt32>
    /// `counts[id]` = occurrences of `id`; filled once in `init`, read by both parts.
    let counts: GPUBuffer<UInt32>
    /// Ping-pong buffers for the top-k passes: the first pass's output, and the second's.
    private let keys: (GPUBuffer<SIMD2<UInt32>>, GPUBuffer<SIMD2<UInt32>>)
    private let rank: any MTLComputePipelineState
    private let finish: any MTLComputePipelineState

    public init(input: Input, gpu: GPU) throws {
        self.gpu = gpu
        var largest = 0
        // Parse directly into a .storageModeShared GPU buffer (no intermediate Swift array copy).
        values = try gpu.buffer(capacity: input.text.utf8.count / 2 + 1, of: UInt32.self, label: "ids") { dst in
            var count = 0
            var value = 0
            var inNumber = false
            for byte in input.text.utf8 {
                if Parse.isDigit(byte) {
                    if !inNumber {
                        inNumber = true
                        value = 0
                    }
                    value = value &* 10 &+ Int(byte &- UInt8(ascii: "0"))
                    guard value <= Self.maxID else {
                        throw SolutionError.malformedInput("ID \(value) exceeds \(Self.maxID)")
                    }
                } else if byte == UInt8(ascii: " ") || byte == UInt8(ascii: "\t")
                    || byte == UInt8(ascii: "\n") || byte == UInt8(ascii: "\r")
                {
                    if inNumber {
                        largest = max(largest, value)
                        dst[count] = UInt32(value)
                        count += 1
                        inNumber = false
                    }
                } else {
                    throw SolutionError.malformedInput("unexpected '\(Character(Unicode.Scalar(byte)))' in input")
                }
            }
            if inNumber {
                largest = max(largest, value)
                dst[count] = UInt32(value)
                count += 1
            }
            return count
        }
        counts = gpu.buffer(count: values.isEmpty ? 0 : largest + 1, of: UInt32.self, label: "counts")
        rank = try gpu.kernel("day01_rank")
        finish = try gpu.kernel("day01_answer")
        // Each pass keeps 4 keys per SIMD-group: size the two buffers for the first two passes.
        let width = rank.threadExecutionWidth
        let firstPass = max((counts.count + width - 1) / width * 4, 4)
        keys = (
            gpu.buffer(count: firstPass, of: SIMD2<UInt32>.self, label: "rank keys A"),
            gpu.buffer(count: max((firstPass + width - 1) / width * 4, 4), of: SIMD2<UInt32>.self, label: "rank keys B")
        )
        guard !values.isEmpty else { return }
        let histogram = try gpu.kernel("day01_histogram")
        let params = Day01Params(count: UInt32(values.count))
        try gpu.run("Day01 histogram") { encoder in
            encoder.dispatch(histogram, count: values.count, .buffer(values), .buffer(counts), .value(params))
        }
    }

    /// The `n` IDs ranked first when present IDs are ordered by count (`ascending` = rarest
    /// first). Throws if a tie at the cut-off makes the choice ambiguous.
    /// The three IDs drawn most (or fewest) often, best first, and their product: all on the GPU.
    /// `day01_rank` passes shrink the histogram to its best 4 (count, ID) pairs, eightfold per
    /// pass, then `day01_answer` checks for a tie for third place and multiplies.
    func topThree(mostOften: Bool) throws -> (ids: [Int], product: UInt64) {
        guard !counts.isEmpty else { throw SolutionError.malformedInput("fewer than 3 distinct IDs") }
        let width = rank.threadExecutionWidth
        let answer = gpu.buffer(count: 1, of: Day01Answer.self, label: "answer")
        try gpu.run("Day01 part \(mostOften ? 1 : 2)") { encoder in
            // Pass k writes keys.0 (even k) or keys.1 (odd k) and reads the other one.
            var count = counts.count
            var pass = 0
            repeat {
                let params = Day01RankParams(
                    count: UInt32(count), mostOften: mostOften ? 1 : 0, fromCounts: pass == 0 ? 1 : 0)
                let (input, output) = pass.isMultiple(of: 2) ? (keys.1, keys.0) : (keys.0, keys.1)
                encoder.dispatch(
                    rank, count: count, .buffer(counts), .buffer(input), .buffer(output), .value(params))
                count = (count + width - 1) / width * 4
                pass += 1
            } while count > 4
            encoder.dispatch(finish, count: 1, .buffer(pass.isMultiple(of: 2) ? keys.1 : keys.0), .buffer(answer))
        }
        let result = answer[0]
        let ids = [Int(result.ids.0), Int(result.ids.1), Int(result.ids.2)]
        switch result.status {
        case 1: throw SolutionError.malformedInput("fewer than 3 distinct IDs")
        case 2: throw SolutionError.malformedInput("IDs \(ids[2]) and \(result.tied) tie for place 3")
        default: return (ids, UInt64(result.productHi) << 32 | UInt64(result.productLo))
        }
    }

    public func part1() throws -> String {
        "\(try topThree(mostOften: true).product)"
    }

    public func part2() throws -> String {
        "\(try topThree(mostOften: false).product)"
    }
}

// MARK: - Visualization

extension Day01: Visualizable {
    public static func makeScene(input: Input, gpu: GPU) throws -> any VisualizationScene {
        try Day01Scene(solution: Day01(input: input, gpu: gpu))
    }
}

/// Part 1 is a race between the IDs, one input line per step: standings by count, ties to whoever
/// reached that count first. The board starts empty and IDs enter on their first draw. Each row is
/// an ID, a bar as long as its count, and the count. When a count ticks, the old number bursts and
/// the new one drops in; climbing rows swing toward the viewer and pass in front of the rows they
/// overtake. Part 2 tours the final standings: it starts on the front of the field, then pans down
/// to the end of the line, where the last three (dark gray) are the answer. (The standings scroll
/// past a fixed camera: a following camera lags behind at fast speeds and shows empty space.)
///
/// Both parts end with a finale: the three answer IDs fly to the top as "a x b x c", smash together
/// and become the product. A mini-map beside the board shows the whole field.
///
/// Everything is a function of the timeline position (standings are precomputed per line, rank
/// changes and pops are eased over a fixed number of steps), so scrubbing works both ways.
@MainActor
final class Day01Scene: VisualizationScene {
    /// Places on the board.
    nonisolated static let boardSize = 7
    /// World units between rows.
    nonisolated static let rowHeight: Float = 12
    /// Baseline of the finale's equation, above the board.
    nonisolated static let equationY: Float = 22
    /// Places table entries above which the mini-map is left out (64 MiB).
    nonisolated static let maxPlaceEntries = 1 << 24
    nonisolated static let minimapOrigin = SIMD2<Float>(7, 7)  // x past the board, top y
    nonisolated static let minimapSize = SIMD2<Float>(36, 79)  // bar length of the top count, height

    let instances: GPUBuffer<AoCInstance>
    let bounds: SceneBounds
    var instanceCount: Int { instances.count }
    var stepCount: Int { stepCount(part: 1) }
    func stepCount(part: Int) -> Int { (part == 1 ? lines : tour.end) + finaleSteps }
    var preferredStepsPerSecond: Double { speeds.main }

    /// Intro (the first lines, or a look at the front of the field), main (the race, or the pan
    /// down the field) and ending (the finale).
    func chapters(part: Int) -> [Chapter] {
        [
            Chapter(.intro, start: 0, stepsPerSecond: speeds.intro),
            Chapter(.main, start: part == 1 ? introLines : tour.hold, stepsPerSecond: speeds.main),
            Chapter(.ending, start: part == 1 ? lines : tour.end, stepsPerSecond: speeds.ending),
        ]
    }
    var preferredView: CameraView { CameraView(yaw: 0, pitch: 0.1, distanceScale: 0.68) }

    private let pipeline: any MTLComputePipelineState
    private let lines: Int
    /// Slot drawn on each input line (for O(1) caption lookups).
    private let lineSlots: [Int]
    /// Distinct IDs ("slots") in order of first appearance.
    private let slotIDs: [UInt32]
    /// Lines on which each slot is drawn, ascending.
    private let occurrences: [[Int]]
    /// The front of the standings after each line, `boardSize` slots per line (-1 = empty place).
    private let boards: [Int32]
    /// Distinct IDs drawn so far, after each line (the number of places in the race).
    private let field: [Int]
    /// Final standings, first place first, and each slot's final count.
    private let finalOrder: [Int]
    private let finalCounts: [Int]
    /// Per part: the slots of the three answer IDs (empty when a tie leaves no unique answer).
    private let winners: [Set<Int>]
    private let answers: [String]
    private let idDigits: Int
    private let maxCount: Int
    /// Default speed of each chapter, in steps per second.
    private let speeds: (intro: Double, main: Double, ending: Double)
    /// Part 1's intro: the first lines, played slowly.
    private let introLines: Int
    /// Steps of the finale (a fixed time at the ending's speed).
    private let finaleSteps: Int
    /// Seconds a rank change takes to ease in, and a count increment's pop, at the default speeds.
    nonisolated static let overtakeSeconds: Float = 0.45
    nonisolated static let popSeconds: Float = 0.7
    /// Part 2's timeline before its finale.
    private let tour: Tour
    /// Per part: the answer IDs, their places and the product (nil when a tie leaves no unique answer).
    private let finales: [Finale?]
    private let finale: any MTLComputePipelineState
    /// Instances before the finale's (board, place labels, mini-map).
    private let finaleBase: Int

    // Mini-map: a bird's-eye view of the whole field beside the board, eased on the GPU.
    private let minimap: (any MTLComputePipelineState)?
    /// Every racer's place after each line: `places[placeStart[line] + slot]` for the first
    /// `field[line]` slots (slots are numbered in order of first draw).
    private let places: GPUBuffer<UInt32>
    private let placeStart: GPUBuffer<UInt32>
    private let fieldSizes: GPUBuffer<UInt32>
    /// Lines on which each slot is drawn: `draws[drawStart[slot]..<drawStart[slot + 1]]`.
    private let draws: GPUBuffer<UInt32>
    private let drawStart: GPUBuffer<UInt32>
    /// Instances before the mini-map's (board rows and place labels).
    private let boardInstances: Int
    /// Right edge of the board (longest bar plus its count); the mini-map starts past it.
    private let boardWidth: Float

    /// Part 2: hold on the front of the final standings, pan down to the last places, settle.
    private struct Tour {
        let hold: Int
        let pan: Int
        let settle: Int
        /// Board's top place once the pan reaches the end of the line.
        let bottom: Float
        var panEnd: Int { hold + pan }
        var end: Int { hold + pan + settle }
    }

    private struct Finale {
        let ids: [UInt32]
        /// Absolute places (0 = first), where the IDs lift off from.
        let places: [Float]
        let product: UInt64
    }

    nonisolated init(solution: Day01) throws {
        pipeline = try solution.gpu.kernel("day01_instances")
        let ids = solution.values.array
        lines = ids.count

        var slotOf: [UInt32: Int] = [:]
        var slotIDs: [UInt32] = []
        var occurrences: [[Int]] = []
        let lineSlots = ids.enumerated().map { line, id in
            let slot =
                slotOf[id]
                ?? {
                    slotOf[id] = slotIDs.count
                    slotIDs.append(id)
                    occurrences.append([])
                    return slotIDs.count - 1
                }()
            occurrences[slot].append(line)
            return slot
        }
        self.lineSlots = lineSlots
        self.slotIDs = slotIDs
        self.occurrences = occurrences

        let size = Self.boardSize
        let standings = RaceStandings(
            lineSlots: lineSlots, racers: slotIDs.count, boardSize: size, maxPlaceEntries: Self.maxPlaceEntries)
        boards = standings.board
        field = standings.field
        finalOrder = standings.finalOrder
        finalCounts = standings.counts

        let ranked = [true, false].map { (try? solution.topThree(mostOften: $0).ids) ?? [] }
        let winnerSlots = ranked.map { Set($0.compactMap { slotOf[UInt32($0)] }) }
        winners = winnerSlots
        answers = ranked.map { ids in
            ids.isEmpty
                ? "no unique answer"
                : ids.map { "\($0) (\(solution.counts[$0])×)" }.joined(separator: " · ")
                    + " → \(ids.reduce(1, *))"
        }
        idDigits = max(1, String(slotIDs.max() ?? 0).count)
        maxCount = max(1, standings.counts.max() ?? 1)
        // Each part's answer IDs where the final standings put them: the front three, the last three.
        let order = standings.finalOrder
        finales = [Array(order.indices.prefix(3)), Array(order.indices.suffix(3))].enumerated().map { part, places in
            guard places.count == 3, Set(places.map { order[$0] }) == winnerSlots[part] else { return nil }
            let ids = places.map { slotIDs[order[$0]] }
            return Finale(ids: ids, places: places.map(Float.init), product: ids.reduce(1) { $0 * UInt64($1) })
        }

        // Intro: 3 s at up to 30 lines/s. Main: the rest of the race in about 10 s (slower for small
        // inputs, so they can be followed line by line). Ending: the finale, 7 s at 30 steps/s.
        let main = max(3, Double(lines) / 10)
        speeds = (min(30, main), main, 30)
        introLines = min(Int((speeds.intro * 3).rounded()), lines / 3)
        finaleSteps = Int((speeds.ending * 7).rounded())
        // Part 2: 3 s on the front of the field, then down it at up to 200 places/s (at least 1 s),
        // a moment at the end of the line, and the finale.
        let bottom = Float(max(order.count - size, 0))
        tour = Tour(
            hold: Int((speeds.intro * 3).rounded()),
            pan: Int((speeds.main * max(1, Double(bottom) / 200)).rounded()),
            settle: Int((speeds.main * 0.4).rounded()), bottom: bottom)

        let gpu = solution.gpu
        let placeTable = standings.places ?? []
        minimap = standings.places != nil && lines > 0 ? try gpu.kernel("day01_minimap") : nil
        places = gpu.buffer(placeTable, label: "places")
        placeStart = gpu.buffer(standings.placeStarts, label: "placeStart")
        fieldSizes = gpu.buffer(standings.field.map(UInt32.init), label: "field")
        draws = gpu.buffer(occurrences.flatMap { $0.map(UInt32.init) }, label: "draws")
        drawStart = gpu.buffer(
            occurrences.reduce(into: [UInt32(0)]) { $0.append($0.last! + UInt32($1.count)) }, label: "drawStart")

        boardInstances = Int(DAY01_MAX_ROWS * DAY01_ROW_ELEMENTS + Int32(size) * DAY01_RANK_LABEL_ELEMENTS)
        // One bar per racer, plus a band and a marker for the board's places.
        let minimapInstances = minimap == nil ? 0 : slotIDs.count + 2
        finale = try gpu.kernel("day01_finale")
        finaleBase = boardInstances + minimapInstances
        instances = gpu.buffer(count: finaleBase + Int(DAY01_FINALE_ELEMENTS), of: AoCInstance.self, label: "race")
        // A fixed width keeps the zoom the same whatever the digit counts (the camera fits the
        // bounding sphere, so a narrower scene would zoom in and crop the bottom rows).
        let labels = Float(String(slotIDs.count).count * 6 + 6)
        let width = max(Float(idDigits * 6 + 2 + 48 + 4 + 3 * 6), 112 - labels)
        self.boardWidth = width
        let right = minimap == nil ? width : width + Self.minimapOrigin.x + Self.minimapSize.x + 4
        // Above the board: room for the finale's equation and the product's overshoot.
        bounds = SceneBounds(
            min: SIMD3(-labels, -Float(size - 1) * Self.rowHeight - 2, -2), max: SIMD3(right, Self.equationY + 22, 4))
    }

    /// Steps a rank change starting at `line` takes, and a pop: a fixed time at that line's
    /// chapter speed, so passes look alike in the slow intro and the fast main race.
    private func overtakeSteps(at line: Int) -> Float {
        max(1.5, Self.overtakeSeconds * Float(line < introLines ? speeds.intro : speeds.main))
    }

    private func popSteps(at line: Int) -> Float {
        max(1.5, Self.popSeconds * Float(line < introLines ? speeds.intro : speeds.main))
    }

    /// Part 2: the board's top place at timeline position `time` (eased pan down the field).
    private func viewTop(_ time: Float) -> Float {
        let x = min(max((time - Float(tour.hold)) / Float(max(tour.pan, 1)), 0), 1)
        return tour.bottom * x * x * (3 - 2 * x)
    }

    /// Board row of `slot` after `line`, or `boardSize` (just below the board) when it is not on it.
    private func rank(of slot: Int, after line: Int) -> Float {
        let size = Self.boardSize
        guard line >= 0 else { return Float(size) }
        let board = boards[(line * size)..<((line + 1) * size)]
        return board.firstIndex(of: Int32(slot)).map { Float($0 - line * size) } ?? Float(size)
    }

    /// Eased rank and its rate of change at timeline position `time`; every rank change at line
    /// `j` eases in over `overtakeSteps(at: j)` starting at time `j`, overlapping changes add up.
    private func displayedRank(of slot: Int, time: Float, line: Int) -> (rank: Float, velocity: Float) {
        let window = Int(overtakeSteps(at: line).rounded(.up))
        let first = line - window
        var rank = rank(of: slot, after: first - 1)
        var velocity: Float = 0
        var previous = rank
        for j in max(first, 0)...line {
            let next = self.rank(of: slot, after: j)
            if next != previous {
                let steps = overtakeSteps(at: j)
                let x = min(max((time - Float(j)) / steps, 0), 1)
                rank += (next - previous) * x * x * (3 - 2 * x)
                velocity += (next - previous) * 6 * x * (1 - x) / steps
            }
            previous = next
        }
        return (rank, velocity)
    }

    /// Part 1: the rows on (or entering/leaving) the board at `time`.
    private func raceRows(time: Float, line: Int) -> [Day01Row] {
        let size = Self.boardSize
        let from = max(line - Int(overtakeSteps(at: line).rounded(.up)) - 1, 0)
        let board = boards[(line * size)..<((line + 1) * size)]
        var candidates: [Int] = []
        for slot in boards[(from * size)..<((line + 1) * size)] where slot >= 0 && !candidates.contains(Int(slot)) {
            candidates.append(Int(slot))
        }
        var rows: [Day01Row] = []
        for slot in candidates {
            let (rank, velocity) = displayedRank(of: slot, time: time, line: line)
            guard rank > -0.999, rank < Float(size) - 0.001 else { continue }
            let seen = occurrences[slot].partitioningIndex { $0 > line }
            guard seen > 0 else { continue }
            let place = board.firstIndex(of: Int32(slot)).map { $0 - line * size + 1 } ?? 0
            rows.append(
                Day01Row(
                    id: slotIDs[slot], count: UInt32(seen), rank: rank, velocity: velocity * overtakeSteps(at: line),
                    pop: (time - Float(occurrences[slot][seen - 1])) / popSteps(at: occurrences[slot][seen - 1]),
                    winner: winners[0].contains(slot) ? 1 : 0, place: UInt32(place)))
        }
        return Array(rows.sorted { $0.rank < $1.rank }.prefix(Int(DAY01_MAX_ROWS)))
    }

    /// Part 2: the final standings around the board's current top place.
    private func tourRows(top: Float) -> [Day01Row] {
        guard !finalOrder.isEmpty else { return [] }
        let first = max(Int(top) - 1, 0)
        let last = min(Int(top) + Self.boardSize + 1, finalOrder.count - 1)
        return (first...last).map { place in
            let slot = finalOrder[place]
            return Day01Row(
                id: slotIDs[slot], count: UInt32(finalCounts[slot]), rank: Float(place), velocity: 0, pop: 2,
                winner: winners[1].contains(slot) ? 1 : 0, place: UInt32(place + 1))
        }
    }

    func update(_ frame: FrameContext) throws {
        let time = Float(frame.step) + frame.progress
        let part = frame.part
        let line = max(min(frame.step, lines - 1), 0)
        let top = part == 2 ? viewTop(time) : 0
        var rows = lines == 0 ? [] : (part == 1 ? raceRows(time: time, line: line) : tourRows(top: top))
        let racers = lines == 0 ? 0 : (part == 1 ? field[line] : finalOrder.count)
        let finaleStart = Float(part == 1 ? lines : tour.end)
        let finaleProgress = min(max((time - finaleStart) / Float(finaleSteps), 0), 1)
        let answer = finales[part - 1]
        let params = Day01VizParams(
            rowCount: UInt32(rows.count), boardSize: UInt32(Self.boardSize),
            places: UInt32(min(racers, Self.boardSize)), firstPlace: 1, idDigits: UInt32(idDigits),
            maxCount: UInt32(maxCount), part: UInt32(part), highlight: min(finaleProgress / 0.12, 1),
            liftOff: finaleProgress >= 0.12 && answer != nil ? 1 : 0, viewTop: top, racers: UInt32(racers))
        // setBytes needs at least one element; unused rows are skipped by `rowCount`.
        if rows.isEmpty { rows.append(Day01Row()) }
        let bytes = rows.withUnsafeBytes { Array($0) }
        let stride = MemoryLayout<AoCInstance>.stride
        try frame.gpu.encode(into: frame.commandBuffer) { encoder in
            encoder.dispatch(pipeline, count: boardInstances, .bytes(bytes), .buffer(instances), .value(params))
            if let minimap {
                let mapParams = Day01MinimapParams(
                    line: UInt32(part == 1 ? line : lines - 1), racers: UInt32(racers),
                    maxField: UInt32(slotIDs.count), maxCount: UInt32(maxCount), boardSize: UInt32(Self.boardSize),
                    windowTop: top, part: UInt32(part), time: part == 1 ? time : Float(lines) + 1e6,
                    overtakeSteps: overtakeSteps(at: line), popSteps: popSteps(at: line), highlight: params.highlight,
                    origin: SIMD2(boardWidth + Self.minimapOrigin.x, Self.minimapOrigin.y),
                    size: Self.minimapSize)
                encoder.dispatch(
                    minimap, count: slotIDs.count + 2, .buffer(places), .buffer(placeStart), .buffer(fieldSizes),
                    .buffer(draws), .buffer(drawStart), .buffer(instances.raw, offset: boardInstances * stride),
                    .value(mapParams))
            }
            let ids = answer?.ids ?? [0, 0, 0]
            let from = (answer?.places ?? [0, 0, 0]).map { $0 - top }  // board rows in view
            let product = answer?.product ?? 0
            let finaleParams = Day01FinaleParams(
                progress: answer == nil ? 0 : finaleProgress, ids: (ids[0], ids[1], ids[2]),
                rows: (from[0], from[1], from[2]), medals: (0, 1, 2), idDigits: UInt32(idDigits),
                productHi: UInt32(product >> 32), productLo: UInt32(product & 0xffff_ffff),
                centerX: boardWidth * 0.5 - 6, topY: Self.equationY, rowHeight: Self.rowHeight,
                part: UInt32(part))
            encoder.dispatch(
                finale, count: Int(DAY01_FINALE_ELEMENTS), .buffer(instances.raw, offset: finaleBase * stride),
                .value(finaleParams))
        }
    }

    func caption(step: Int, part: Int) -> String {
        guard lines > 0 else { return "" }
        if part == 2 {
            let places = finalOrder.count
            if step >= tour.end { return "last three (least common): \(answers[1])" }
            if step < tour.hold { return "final standings: \(places) IDs, the front of the field" }
            let top = Int(viewTop(Float(step)))
            let shown = "places \(top + 1)–\(min(top + Self.boardSize, places)) of \(places)"
            return step < tour.panEnd ? "down the field: \(shown)" : "the end of the line: \(shown)"
        }
        guard step < lines else { return "front three (most common): \(answers[0])" }
        let slot = lineSlots[step]
        let count = occurrences[slot].partitioningIndex { $0 > step }
        return "line \(step + 1)/\(lines): ID \(slotIDs[slot]) drawn, now \(count)× · \(field[step]) IDs in the race"
    }
}

/// The race replayed line by line: who is where after each line. Buckets by count, each in the
/// order its IDs reached that count, read from the highest count down, are the standings.
private struct RaceStandings {
    /// The front of the standings after each line, `boardSize` slots per line (-1 = empty place).
    var board: [Int32] = []
    /// IDs drawn so far, after each line.
    var field: [Int] = []
    /// Final count per slot, and the final standings (slots, first place first).
    var counts: [Int]
    var finalOrder: [Int] = []
    /// Every slot's place after each line (`places[placeStarts[line] + slot]`), or nil when the
    /// table would exceed `maxPlaceEntries`.
    var places: [UInt32]?
    var placeStarts: [UInt32] = []

    init(lineSlots: [Int], racers: Int, boardSize size: Int, maxPlaceEntries: Int) {
        counts = [Int](repeating: 0, count: racers)
        var buckets: [[Int]] = [[]]
        var drawn = 0
        let totalEntries = lineSlots.indices.reduce(0) { $0 + min($1 + 1, racers) }
        var table: [UInt32]? = totalEntries <= maxPlaceEntries ? [] : nil
        table?.reserveCapacity(totalEntries)
        board.reserveCapacity(lineSlots.count * size)
        for slot in lineSlots {
            let count = counts[slot]
            if count == 0 { drawn += 1 }
            field.append(drawn)
            if count > 0, let index = buckets[count].firstIndex(of: slot) { buckets[count].remove(at: index) }
            counts[slot] = count + 1
            if buckets.count <= count + 1 { buckets.append([]) }
            buckets[count + 1].append(slot)

            var front: [Int32] = []
            for count in buckets.indices.reversed() where count > 0 && front.count < size {
                front += buckets[count].prefix(size - front.count).map(Int32.init)
            }
            board += front + [Int32](repeating: -1, count: size - front.count)

            if table != nil {
                placeStarts.append(UInt32(table?.count ?? 0))
                var standing = [UInt32](repeating: 0, count: drawn)
                var place: UInt32 = 0
                for count in buckets.indices.reversed() where count > 0 {
                    for slot in buckets[count] {
                        standing[slot] = place
                        place += 1
                    }
                }
                table? += standing
            }
        }
        places = table
        finalOrder = buckets.indices.reversed().filter { $0 > 0 }.flatMap { buckets[$0] }
    }
}
