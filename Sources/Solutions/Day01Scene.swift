import AoCKit
import AoCRender
import AoCShared
import Metal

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
    /// Minimap origin: x past the board, top y.
    nonisolated static let minimapOrigin = SIMD2<Float>(7, 7)
    /// Minimap size: bar length of the top count, height.
    nonisolated static let minimapSize = SIMD2<Float>(36, 79)

    let instances: GPUBuffer<AoCInstance>
    let bounds: SceneBounds
    var instanceCount: Int { instances.count }
    var stepCount: Int { stepCount(part: .one) }

    func stepCount(part: PuzzlePart) -> Int { (part == .one ? lines : tour.end) + finaleSteps }
    var preferredStepsPerSecond: Double { speeds.main }

    /// Intro (the first lines, or a look at the front of the field), main (the race, or the pan
    /// down the field) and ending (the finale).
    func chapters(part: PuzzlePart) -> [Chapter] {
        [
            Chapter(.intro, start: 0, stepsPerSecond: speeds.intro),
            Chapter(
                .main,
                start: part == .one ? introLines : tour.hold,
                stepsPerSecond: speeds.main
            ),
            Chapter(.ending, start: part == .one ? lines : tour.end, stepsPerSecond: speeds.ending),
        ]
    }

    var preferredView: CameraView { CameraView(yaw: 0, pitch: 0.1, distanceScale: 0.68) }

    private let pipeline: any MTLComputePipelineState
    private let lines: Int
    /// Slot of the ID on each input line (for O(1) caption lookups).
    private let lineSlots: [Int]
    /// Distinct IDs ("slots") in order of first appearance.
    private let slotIDs: [UInt32]
    /// Lines on which each slot's ID appears, ascending.
    private let occurrences: [[Int]]
    /// The front of the standings after each line, `boardSize` slots per line (-1 = empty place).
    private let boards: [Int32]
    /// Distinct IDs seen so far, after each line (the number of places in the race).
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
    private let minimapBuffers: MinimapBuffers
    /// Instances before the mini-map's (board rows and place labels).
    private let boardInstances: Int
    /// Right edge of the board (longest bar plus its count); the mini-map starts past it.
    private let boardWidth: Float

    private struct MinimapBuffers {
        /// Every racer's place after each line: `places[placeStart[line] + slot]` for the first
        /// `field[line]` slots (slots are numbered in order of first draw).
        let places: GPUBuffer<UInt32>
        let placeStart: GPUBuffer<UInt32>
        let fieldSizes: GPUBuffer<UInt32>
        /// Lines on which each slot's ID appears: `occurrenceLines[occurrenceStart[slot]..<occurrenceStart[slot + 1]]`.
        let occurrenceLines: GPUBuffer<UInt32>
        let occurrenceStart: GPUBuffer<UInt32>

        init(standings: RaceStandings, occurrences: [[Int]], gpu: GPU) {
            places = gpu.buffer(standings.places ?? [], label: "places")
            placeStart = gpu.buffer(standings.placeStarts, label: "placeStart")
            fieldSizes = gpu.buffer(standings.field.map(UInt32.init), label: "field")

            occurrenceLines = gpu.buffer(
                occurrences.flatMap { $0.map(UInt32.init) },
                label: "occurrenceLines"
            )

            occurrenceStart = gpu.buffer(
                occurrences.reduce(into: [UInt32(0)]) { $0.append($0.last! + UInt32($1.count)) },
                label: "occurrenceStart"
            )
        }
    }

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

    private struct FrameState {
        let time: Float
        let part: PuzzlePart
        let line: Int
        let top: Float
        let racers: Int
        let finaleProgress: Float
        let answer: Finale?
    }

    nonisolated init(solution: Day01) throws {
        let gpu = solution.gpu

        pipeline = try gpu.kernel("day01_instances")
        let ids = solution.ids.array

        lines = ids.count
        let indexed = Self.indexLines(ids)

        lineSlots = indexed.lineSlots
        slotIDs = indexed.slotIDs
        occurrences = indexed.occurrences

        let standings = RaceStandings(
            lineSlots: lineSlots,
            racers: slotIDs.count,
            boardSize: Self.boardSize,
            maxPlaceEntries: Self.maxPlaceEntries
        )

        boards = standings.board
        field = standings.field
        finalOrder = standings.finalOrder
        finalCounts = standings.counts

        let ranked = [true, false].map { (try? solution.topThree(mostCommon: $0).ids) ?? [] }

        winners = ranked.map { Set($0.compactMap { indexed.slotOf[UInt32($0)] }) }
        answers = Self.formatAnswers(ranked, counts: solution.counts)
        idDigits = max(1, String(slotIDs.max() ?? 0).count)
        maxCount = max(1, standings.counts.max() ?? 1)
        finales = Self.buildFinales(order: finalOrder, slotIDs: slotIDs, winners: winners)

        let pacing = Self.makePacing(lines: lines, racers: finalOrder.count)

        speeds = pacing.speeds
        introLines = pacing.introLines
        finaleSteps = pacing.finaleSteps
        tour = pacing.tour

        minimap = standings.places != nil && lines > 0 ? try gpu.kernel("day01_minimap") : nil
        minimapBuffers = MinimapBuffers(standings: standings, occurrences: occurrences, gpu: gpu)

        boardInstances = Int(
            DAY01_MAX_ROWS * DAY01_ROW_ELEMENTS + Int32(Self.boardSize) * DAY01_RANK_LABEL_ELEMENTS
        )

        let minimapInstances = minimap == nil ? 0 : slotIDs.count + 2

        finale = try gpu.kernel("day01_finale")
        finaleBase = boardInstances + minimapInstances

        instances = gpu.buffer(
            count: finaleBase + Int(DAY01_FINALE_ELEMENTS),
            of: AoCInstance.self,
            label: "race"
        )

        (boardWidth, bounds) = Self.makeBounds(
            racerCount: slotIDs.count,
            idDigits: idDigits,
            hasMinimap: minimap != nil
        )
    }

    func update(_ frame: FrameContext) throws {
        let state = makeFrameState(frame)
        var rows =
            lines == 0
            ? []
            : (state.part == .one
                ? raceRows(time: state.time, line: state.line)
                : tourRows(top: state.top))
        let params = makeBoardParams(rowCount: rows.count, state: state)

        // setBytes needs at least one element; unused rows are skipped by `rowCount`.
        if rows.isEmpty {
            rows.append(Day01Row())
        }

        let bytes = rows.withUnsafeBytes { Array($0) }
        let stride = MemoryLayout<AoCInstance>.stride

        try frame.gpu.encode(into: frame.commandBuffer) { encoder in
            encoder.dispatch(
                pipeline,
                count: boardInstances,
                .bytes(bytes),
                .buffer(instances),
                .value(params)
            )

            if let minimap {
                encoder.dispatch(
                    minimap,
                    count: slotIDs.count + 2,
                    .buffer(minimapBuffers.places),
                    .buffer(minimapBuffers.placeStart),
                    .buffer(minimapBuffers.fieldSizes),
                    .buffer(minimapBuffers.occurrenceLines),
                    .buffer(minimapBuffers.occurrenceStart),
                    .buffer(instances.raw, offset: boardInstances * stride),
                    .value(makeMinimapParams(state: state, highlight: params.highlight))
                )
            }

            encoder.dispatch(
                finale,
                count: Int(DAY01_FINALE_ELEMENTS),
                .buffer(instances.raw, offset: finaleBase * stride),
                .value(makeFinaleParams(state: state))
            )
        }
    }
}

// MARK: - Day01Scene Setup Helpers

extension Day01Scene {
    nonisolated private static func indexLines(
        _ ids: [UInt32]
    ) -> (
        slotOf: [UInt32: Int],
        slotIDs: [UInt32],
        occurrences: [[Int]],
        lineSlots: [Int]
    ) {
        var slotOf: [UInt32: Int] = [:]
        var slotIDs: [UInt32] = []
        var occurrences: [[Int]] = []

        let lineSlots = ids.enumerated()
            .map { line, id in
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

        return (slotOf, slotIDs, occurrences, lineSlots)
    }

    nonisolated private static func formatAnswers(
        _ ranked: [[Int]],
        counts: GPUBuffer<UInt32>
    ) -> [String] {
        ranked.map { ids in
            ids.isEmpty
                ? "no unique answer"
                : ids.map { "\($0) (\(counts[$0])×)" }.joined(separator: " · ")
                    + " → \(ids.reduce(1, *))"
        }
    }

    nonisolated private static func buildFinales(
        order: [Int],
        slotIDs: [UInt32],
        winners: [Set<Int>]
    ) -> [Finale?] {
        // Each part's answer IDs where the final standings put them: the front three, the last three.
        [Array(order.indices.prefix(3)), Array(order.indices.suffix(3))].enumerated()
            .map { part, places in
                guard places.count == 3, Set(places.map { order[$0] }) == winners[part] else {
                    return nil
                }

                let ids = places.map { slotIDs[order[$0]] }

                return Finale(
                    ids: ids,
                    places: places.map(Float.init),
                    product: ids.reduce(1) { $0 * UInt64($1) }
                )
            }
    }

    nonisolated private static func makePacing(
        lines: Int,
        racers: Int
    ) -> (
        speeds: (intro: Double, main: Double, ending: Double),
        introLines: Int,
        finaleSteps: Int,
        tour: Tour
    ) {
        // Intro: 3 s at up to 30 lines/s. Main: the rest of the race in about 10 s (slower for small
        // inputs, so they can be followed line by line). Ending: the finale, 7 s at 30 steps/s.
        let main = max(3, Double(lines) / 10)
        let speeds = (intro: min(30, main), main: main, ending: 30.0)
        let introLines = min(Int((speeds.intro * 3).rounded()), lines / 3)
        let finaleSteps = Int((speeds.ending * 7).rounded())
        // Part 2: 3 s on the front of the field, then down it at up to 200 places/s (at least 1 s),
        // a moment at the end of the line, and the finale.
        let bottom = Float(max(racers - Self.boardSize, 0))

        let tour = Tour(
            hold: Int((speeds.intro * 3).rounded()),
            pan: Int((speeds.main * max(1, Double(bottom) / 200)).rounded()),
            settle: Int((speeds.main * 0.4).rounded()),
            bottom: bottom
        )

        return (speeds, introLines, finaleSteps, tour)
    }

    nonisolated private static func makeBounds(
        racerCount: Int,
        idDigits: Int,
        hasMinimap: Bool
    ) -> (width: Float, bounds: SceneBounds) {
        // A fixed width keeps the zoom the same whatever the digit counts (the camera fits the
        // bounding sphere, so a narrower scene would zoom in and crop the bottom rows).
        let labels = Float(String(racerCount).count * 6 + 6)
        let width = max(Float(idDigits * 6 + 2 + 48 + 4 + 3 * 6), 112 - labels)
        let right = hasMinimap ? width + Self.minimapOrigin.x + Self.minimapSize.x + 4 : width

        // Above the board: room for the finale's equation and the product's overshoot.
        let bounds = SceneBounds(
            min: SIMD3(-labels, -Float(Self.boardSize - 1) * Self.rowHeight - 2, -2),
            max: SIMD3(right, Self.equationY + 22, 4)
        )

        return (width, bounds)
    }
}

// MARK: - Day01Scene Per-Frame Helpers & Captions

extension Day01Scene {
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

        guard line >= 0 else {
            return Float(size)
        }

        let board = boards[(line * size)..<((line + 1) * size)]

        return board.firstIndex(of: Int32(slot)).map { Float($0 - line * size) } ?? Float(size)
    }

    /// Eased rank and its rate of change at timeline position `time`; every rank change at line
    /// `j` eases in over `overtakeSteps(at: j)` starting at time `j`, overlapping changes add up.
    private func displayedRank(
        of slot: Int,
        time: Float,
        line: Int
    ) -> (rank: Float, velocity: Float) {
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

        for slot in boards[(from * size)..<((line + 1) * size)]

        where slot >= 0 && !candidates.contains(Int(slot)) {
            candidates.append(Int(slot))
        }

        var rows: [Day01Row] = []

        for slot in candidates {
            let (rank, velocity) = displayedRank(of: slot, time: time, line: line)

            guard rank > -0.999, rank < Float(size) - 0.001 else {
                continue
            }

            let seen = occurrences[slot].partitioningIndex { $0 > line }

            guard seen > 0 else {
                continue
            }

            let place = board.firstIndex(of: Int32(slot)).map { $0 - line * size + 1 } ?? 0

            rows.append(
                Day01Row(
                    id: slotIDs[slot],
                    count: UInt32(seen),
                    rank: rank,
                    velocity: velocity * overtakeSteps(at: line),
                    pop: (time - Float(occurrences[slot][seen - 1]))
                        / popSteps(at: occurrences[slot][seen - 1]),
                    winner: winners[0].contains(slot) ? 1 : 0,
                    place: UInt32(place)
                )
            )
        }

        return Array(rows.sorted { $0.rank < $1.rank }.prefix(Int(DAY01_MAX_ROWS)))
    }

    /// Part 2: the final standings around the board's current top place.
    private func tourRows(top: Float) -> [Day01Row] {
        guard !finalOrder.isEmpty else {
            return []
        }

        let first = max(Int(top) - 1, 0)
        let last = min(Int(top) + Self.boardSize + 1, finalOrder.count - 1)

        return (first...last)
            .map { place in
                let slot = finalOrder[place]

                return Day01Row(
                    id: slotIDs[slot],
                    count: UInt32(finalCounts[slot]),
                    rank: Float(place),
                    velocity: 0,
                    pop: 2,
                    winner: winners[1].contains(slot) ? 1 : 0,
                    place: UInt32(place + 1)
                )
            }
    }

    private func makeFrameState(_ frame: FrameContext) -> FrameState {
        let time = Float(frame.step) + frame.progress
        let part = frame.part
        let line = max(min(frame.step, lines - 1), 0)
        let top = part == .two ? viewTop(time) : 0
        let racers = lines == 0 ? 0 : (part == .one ? field[line] : finalOrder.count)
        let finaleStart = Float(part == .one ? lines : tour.end)
        let finaleProgress = min(max((time - finaleStart) / Float(finaleSteps), 0), 1)

        return FrameState(
            time: time,
            part: part,
            line: line,
            top: top,
            racers: racers,
            finaleProgress: finaleProgress,
            answer: finales[part == .one ? 0 : 1]
        )
    }

    private func makeBoardParams(rowCount: Int, state: FrameState) -> Day01VizParams {
        Day01VizParams(
            rowCount: UInt32(rowCount),
            boardSize: UInt32(Self.boardSize),
            places: UInt32(min(state.racers, Self.boardSize)),
            firstPlace: 1,
            idDigits: UInt32(idDigits),
            maxCount: UInt32(maxCount),
            part: UInt32(state.part.rawValue),
            highlight: min(state.finaleProgress / 0.12, 1),
            liftOff: state.finaleProgress >= 0.12 && state.answer != nil ? 1 : 0,
            viewTop: state.top,
            racers: UInt32(state.racers)
        )
    }

    private func makeMinimapParams(state: FrameState, highlight: Float) -> Day01MinimapParams {
        Day01MinimapParams(
            bounds: Day01MinimapBounds(
                origin: SIMD2(boardWidth + Self.minimapOrigin.x, Self.minimapOrigin.y),
                size: Self.minimapSize
            ),
            state: Day01MinimapState(
                line: UInt32(state.part == .one ? state.line : lines - 1),
                racers: UInt32(state.racers),
                maxField: UInt32(slotIDs.count),
                maxCount: UInt32(maxCount),
                boardSize: UInt32(Self.boardSize),
                part: UInt32(state.part.rawValue),
                windowTop: state.top,
                time: state.part == .one ? state.time : Float(lines) + 1e6
            ),
            motion: Day01MinimapMotion(
                overtakeSteps: overtakeSteps(at: state.line),
                popSteps: popSteps(at: state.line),
                highlight: highlight,
                pad: 0
            )
        )
    }

    private func makeFinaleParams(state: FrameState) -> Day01FinaleParams {
        let ids = state.answer?.ids ?? [0, 0, 0]
        let from = (state.answer?.places ?? [0, 0, 0]).map { $0 - state.top }  // board rows in view
        let product = state.answer?.product ?? 0

        return Day01FinaleParams(
            progress: state.answer == nil ? 0 : state.finaleProgress,
            ids: (ids[0], ids[1], ids[2]),
            rows: (from[0], from[1], from[2]),
            medals: (0, 1, 2),
            idDigits: UInt32(idDigits),
            productHi: UInt32(product >> 32),
            productLo: UInt32(product & 0xffff_ffff),
            centerX: boardWidth * 0.5 - 6,
            topY: Self.equationY,
            rowHeight: Self.rowHeight,
            part: UInt32(state.part.rawValue)
        )
    }

    func caption(step: Int, part: PuzzlePart) -> String {
        guard lines > 0 else {
            return ""
        }

        if part == .two {
            let places = finalOrder.count

            if step >= tour.end {
                return "last three (least common): \(answers[1])"
            }

            if step < tour.hold {
                return "final standings: \(places) IDs, the front of the field"
            }

            let top = Int(viewTop(Float(step)))
            let shown = "places \(top + 1)–\(min(top + Self.boardSize, places)) of \(places)"

            return step < tour.panEnd ? "down the field: \(shown)" : "the end of the line: \(shown)"
        }

        guard step < lines else {
            return "front three (most common): \(answers[0])"
        }

        let slot = lineSlots[step]
        let count = occurrences[slot].partitioningIndex { $0 > step }

        return
            "line \(step + 1)/\(lines): ID \(slotIDs[slot]), now \(count)× · \(field[step]) IDs in the race"
    }
}

/// The race replayed line by line: who is where after each line. Buckets by count, each in the
/// order its IDs reached that count, read from the highest count down, are the standings.
private struct RaceStandings {
    /// The front of the standings after each line, `boardSize` slots per line (-1 = empty place).
    var board: [Int32] = []
    /// IDs seen so far, after each line.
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
        var seenCount = 0
        let totalEntries = lineSlots.indices.reduce(0) { $0 + min($1 + 1, racers) }
        var table: [UInt32]? = totalEntries <= maxPlaceEntries ? [] : nil

        table?.reserveCapacity(totalEntries)
        board.reserveCapacity(lineSlots.count * size)

        for slot in lineSlots {
            let count = counts[slot]

            if count == 0 {
                seenCount += 1
            }

            field.append(seenCount)

            if count > 0, let index = buckets[count].firstIndex(of: slot) {
                buckets[count].remove(at: index)
            }

            counts[slot] = count + 1

            if buckets.count <= count + 1 {
                buckets.append([])
            }

            buckets[count + 1].append(slot)

            var front: [Int32] = []

            for count in buckets.indices.reversed() where count > 0 && front.count < size {
                front += buckets[count].prefix(size - front.count).map(Int32.init)
            }

            board += front + [Int32](repeating: -1, count: size - front.count)

            if table != nil {
                placeStarts.append(UInt32(table?.count ?? 0))
                table? += Self.standingTable(buckets: buckets, seenCount: seenCount)
            }
        }

        places = table
        finalOrder = buckets.indices.reversed().filter { $0 > 0 }.flatMap { buckets[$0] }
    }

    private static func standingTable(buckets: [[Int]], seenCount: Int) -> [UInt32] {
        var standing = [UInt32](repeating: 0, count: seenCount)
        var place: UInt32 = 0

        for count in buckets.indices.reversed() where count > 0 {
            for slot in buckets[count] {
                standing[slot] = place
                place += 1
            }
        }

        return standing
    }
}
