import AoCShared

/// Drawing data for Day 9's visualization: the deduction replayed on the CPU one whole sweep at a
/// time, so the scene can show what every sweep settled, how connected path components merge, and
/// which early-closing joins are snipped. The answers come from Day09.metal; the scene verifies
/// that this replay agrees with them.
///
/// A cell is a byte as on the GPU: bits 0-5 are the shapes it may still be (| - F 7 L J), and
/// obstructions carry `DAY09_OBSTRUCTION`.
struct Day09Replay: Sendable {
    /// The shapes that connect up, right, down and left.
    static let connects = [
        UInt8(DAY09_CONNECTS_UP), UInt8(DAY09_CONNECTS_RIGHT),
        UInt8(DAY09_CONNECTS_DOWN), UInt8(DAY09_CONNECTS_LEFT),
    ]

    static let basePrintTime: [UInt64] = [2, 3, 5, 7, 11, 13]
    static let shapes = UInt8(DAY09_SHAPES)

    let width: Int
    let height: Int
    let board: [UInt8]
    /// What every cell may still be after each sweep of part 1; frame 0 is the board.
    let sweeps: [[UInt8]]
    /// First sweep index (`0` = intact, `1..<sweeps.count`, `-1` = undecided) where each cell
    /// settled in part 1.
    let settledSweep: [Int]
    /// Part 2, or nil when the loop rules don't close exactly one loop through every trace.
    let loop: Loop?

    struct CutEvent: Sendable {
        let cellA: Int
        let cellB: Int
        let side: Int
        let pathRoot: UInt32
        let pathLength: Int
    }

    struct Loop: Sendable {
        /// What every cell may still be after each round of the loop rules; frame 0 is part 1's end.
        var rounds: [[UInt8]]
        /// Canonical component root (smallest cell index on the path) per cell for each round.
        var pathRoots: [[UInt32]]
        /// Distinct connected-component counts at the start of each round.
        var pathCounts: [Int]
        /// Joins cut in each round (`cuts[0]` is empty).
        var cutEvents: [[CutEvent]]
        /// How many joins each round cut because they would close a loop too early.
        var cuts: [Int]
        /// Each trace's place along the loop, `UInt32.max` for obstructions.
        var order: [UInt32]
        /// Cell index at each place along the loop (`loopCells[place] = cell`).
        var loopCells: [Int]
        /// The print time of the first k traces along the loop, for k = 0 ... loop length.
        var prefix: [UInt64]
    }

    init(board: [UInt8], width: Int, height: Int) {
        self.board = board
        self.width = width
        self.height = height
        let grid = Day09Grid(width: width, height: height)

        var sweeps = [board]

        while let next = grid.sweep(sweeps[sweeps.count - 1]) {
            sweeps.append(next)
        }

        self.sweeps = sweeps
        var settled = [Int](repeating: -1, count: board.count)

        for (sweepIndex, frame) in sweeps.enumerated() {
            for cell in frame.indices where settled[cell] < 0 {
                if frame[cell] & Self.shapes != 0 && frame[cell].nonzeroBitCount == 1 {
                    settled[cell] = sweepIndex
                }
            }
        }

        settledSweep = settled
        loop = grid.loop(from: sweeps[sweeps.count - 1])
    }

    var traceCount: Int { board.count { $0 & Self.shapes != 0 } }

    /// How many traces have one shape left in `cells`.
    static func settled(_ cells: [UInt8]) -> Int {
        cells.count { $0 & shapes != 0 && $0.nonzeroBitCount == 1 }
    }

    /// How many cells changed from `before` to `after`.
    static func changed(_ before: [UInt8], _ after: [UInt8]) -> Int {
        zip(before, after).count { $0 != $1 }
    }

    /// The print time of every trace with one shape left in `cells`.
    func total(_ cells: [UInt8]) -> UInt64 {
        cells.indices.reduce(0) { $0 + (printTime(cells[$1], at: $1) ?? 0) }
    }

    func printTime(_ cell: UInt8, at index: Int) -> UInt64? {
        Self.printTime(cell, at: index, width: width)
    }

    /// The print time of the trace at `index`, if it has one shape left.
    static func printTime(_ cell: UInt8, at index: Int, width: Int) -> UInt64? {
        guard cell & Self.shapes != 0, cell.nonzeroBitCount == 1 else {
            return nil
        }

        let row = UInt64(index / width)
        let column = UInt64(index % width)

        return basePrintTime[cell.trailingZeroBitCount] * (1 + row + 1000 * column)
    }
}

/// The board's geometry and the deduction rules, as the replay needs them.
struct Day09Grid {
    let width: Int
    let height: Int

    /// The cell across side `side` (0 up, 1 right, 2 down, 3 left) of `index`, if on the board.
    func neighbor(_ index: Int, _ side: Int) -> Int? {
        let column = index % width

        switch side {
        case 0:
            return index >= width ? index - width : nil

        case 1:
            return column + 1 < width ? index + 1 : nil

        case 2:
            return index + width < width * height ? index + width : nil

        default:
            return column > 0 ? index - 1 : nil
        }
    }

    /// One Jacobi sweep of arc consistency (every cell narrowed against the previous frame), or nil
    /// when nothing changes.
    func sweep(_ cells: [UInt8]) -> [UInt8]? {
        let next = cells.indices.map { narrowed(cells, $0) }

        return next == cells ? nil : next
    }

    /// The shapes `index` may still be: those that every neighbor can agree with.
    func narrowed(_ cells: [UInt8], _ index: Int) -> UInt8 {
        var kept = cells[index]

        guard kept & Day09Replay.shapes != 0 else {
            return kept
        }

        for side in 0..<4 {
            let facing = Day09Replay.connects[side]
            let toward = Day09Replay.connects[(side + 2) % 4]
            // A missing neighbor or an obstruction can only stay apart, as in `agreeWith`.
            let across = neighbor(index, side).map { cells[$0] } ?? UInt8(DAY09_OBSTRUCTION)
            let other = across & Day09Replay.shapes

            if other & toward == 0 {
                kept &= ~facing
            }

            if across & UInt8(DAY09_OBSTRUCTION) == 0 && other & ~toward == 0 {
                kept &= facing
            }
        }

        return kept
    }

    /// Whether every shape left on one side or the other of the join connects across it.
    func isJoined(_ cells: [UInt8], _ index: Int, _ side: Int, _ other: Int) -> Bool {
        let shapes = Day09Replay.shapes
        let facing = Day09Replay.connects[side]
        let toward = Day09Replay.connects[(side + 2) % 4]

        return cells[index] & shapes & ~facing == 0 || cells[other] & shapes & ~toward == 0
    }

    /// Whether no shape left on one side or the other connects across the join.
    func isApart(_ cells: [UInt8], _ index: Int, _ side: Int, _ other: Int) -> Bool {
        cells[index] & Day09Replay.connects[side] == 0
            || cells[other] & Day09Replay.connects[(side + 2) % 4] == 0
    }
}

// MARK: Part 2

extension Day09Grid {
    /// Rounds of the loop rules from part 1's end until nothing changes, then the loop itself; nil
    /// unless that leaves one closed loop through every trace.
    func loop(from start: [UInt8]) -> Day09Replay.Loop? {
        var rounds = [start]
        var pathRoots: [[UInt32]] = []
        var pathCounts: [Int] = []
        var cutEvents: [[Day09Replay.CutEvent]] = [[]]
        var cuts = [0]

        while true {
            let current = rounds[rounds.count - 1]
            let state = labelComponents(current)

            pathRoots.append(state.roots)
            pathCounts.append(state.count)

            guard let (next, events) = round(current, state: state) else {
                break
            }

            rounds.append(next)
            cutEvents.append(events)
            cuts.append(events.count)
        }

        let cells = rounds[rounds.count - 1]

        guard let (order, loopCells) = singleLoopOrder(in: cells) else {
            return nil
        }

        let replay = Day09Replay.Loop(
            rounds: rounds,
            pathRoots: pathRoots,
            pathCounts: pathCounts,
            cutEvents: cutEvents,
            cuts: cuts,
            order: order,
            loopCells: loopCells,
            prefix: []
        )

        return withPrefix(replay, cells)
    }

    private struct ComponentState {
        let roots: [UInt32]
        let sizes: [Int: Int]
        let joins: Int
        var count: Int { sizes.count }
    }

    private func labelComponents(_ cells: [UInt8]) -> ComponentState {
        var paths = Day09Paths(count: cells.count)
        var joins = 0

        forEachJoin(cells) { index, side, other in
            if isJoined(cells, index, side, other) {
                paths.union(index, other)
                joins += 1
            }
        }

        var roots = [UInt32](repeating: .max, count: cells.count)
        var sizes: [Int: Int] = [:]

        for index in cells.indices where cells[index] & Day09Replay.shapes != 0 {
            let root = paths.find(index)

            roots[index] = UInt32(root)
            sizes[root, default: 0] += 1
        }

        return ComponentState(roots: roots, sizes: sizes, joins: joins)
    }

    /// One round: a Jacobi sweep of arc consistency, and every join between two ends of the same
    /// path cut (unless it is the last join of the whole loop). Nil when nothing changes.
    private func round(
        _ cells: [UInt8],
        state: ComponentState
    ) -> ([UInt8], [Day09Replay.CutEvent])? {
        var next = cells.indices.map { narrowed(cells, $0) }
        var events: [Day09Replay.CutEvent] = []
        let traceCount = cells.count { $0 & Day09Replay.shapes != 0 }

        if state.joins + 1 < traceCount {
            forEachJoin(cells) { index, side, other in
                let isOpen =
                    !isJoined(cells, index, side, other) && !isApart(cells, index, side, other)
                let root = state.roots[index]

                if isOpen && root != .max && root == state.roots[other] {
                    next[index] &= ~Day09Replay.connects[side]
                    next[other] &= ~Day09Replay.connects[(side + 2) % 4]

                    events.append(
                        Day09Replay.CutEvent(
                            cellA: index,
                            cellB: other,
                            side: side,
                            pathRoot: root,
                            pathLength: state.sizes[Int(root)] ?? 1
                        )
                    )
                }
            }
        }

        return next == cells ? nil : (next, events)
    }

    /// Calls `body` once per pair of neighboring traces, with the side (right or down) between them.
    func forEachJoin(_ cells: [UInt8], _ body: (Int, Int, Int) -> Void) {
        for index in cells.indices where cells[index] & Day09Replay.shapes != 0 {
            for side in [1, 2] {
                if let other = neighbor(index, side), cells[other] & Day09Replay.shapes != 0 {
                    body(index, side, other)
                }
            }
        }
    }

    /// Every trace's place along the single closed loop, starting from the first trace; nil unless
    /// every trace has one shape left and they all form one loop.
    func singleLoopOrder(in cells: [UInt8]) -> (order: [UInt32], cells: [Int])? {
        let traceCount = cells.count { $0 & Day09Replay.shapes != 0 }

        guard let start = cells.firstIndex(where: { $0 & Day09Replay.shapes != 0 }),
            Day09Replay.settled(cells) == traceCount
        else {
            return nil
        }

        var order = [UInt32](repeating: .max, count: cells.count)
        var loopCells: [Int] = []

        loopCells.reserveCapacity(traceCount)
        var previous = -1
        var current = start

        for place in 0..<traceCount {
            guard order[current] == .max else {
                return nil
            }

            order[current] = UInt32(place)
            loopCells.append(current)

            guard
                let next = connectedNeighbors(of: current, in: cells)
                    .first(where: {
                        $0 != previous
                    })
            else {
                return nil
            }

            previous = current
            current = next
        }

        return current == start ? (order, loopCells) : nil
    }

    /// Adjacent board indices that `cell`'s remaining shape connects to.
    private func connectedNeighbors(of cell: Int, in cells: [UInt8]) -> [Int] {
        (0..<4).filter { cells[cell] & Day09Replay.connects[$0] != 0 }
            .compactMap { neighbor(cell, $0) }
    }

    private func withPrefix(_ loop: Day09Replay.Loop, _ cells: [UInt8]) -> Day09Replay.Loop {
        var byPlace = [UInt64](repeating: 0, count: cells.count { $0 & Day09Replay.shapes != 0 })

        for (index, place) in loop.order.enumerated() where place != .max {
            byPlace[Int(place)] = Day09Replay.printTime(cells[index], at: index, width: width) ?? 0
        }

        var loop = loop

        loop.prefix = byPlace.reduce(into: [0]) { $0.append($0[$0.count - 1] + $1) }
        return loop
    }
}

/// Union-find with path halving and canonical minimum-index roots, so component colors stay stable
/// across rounds until two components merge.
struct Day09Paths {
    private var parent: [Int]

    init(count: Int) {
        parent = Array(0..<count)
    }

    mutating func find(_ element: Int) -> Int {
        var element = element

        while parent[element] != element {
            parent[element] = parent[parent[element]]
            element = parent[element]
        }

        return element
    }

    mutating func union(_ first: Int, _ second: Int) {
        let a = find(first)
        let b = find(second)

        if a != b {
            if a < b {
                parent[b] = a
            } else {
                parent[a] = b
            }
        }
    }
}
