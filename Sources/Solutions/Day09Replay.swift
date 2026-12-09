import AoCShared

/// Drawing data for Day 9's visualization: the deduction replayed on the CPU one whole sweep at a
/// time, so the scene can show what every sweep settled. The answers come from Day09.metal; the
/// scene only checks that this replay agrees with them.
///
/// A cell is a byte as on the GPU: bits 0-5 are the shapes it may still be (| - F 7 L J), and
/// obstructions carry `DAY09_OBSTRUCTION`.
struct Day09Replay: Sendable {
    /// The shapes that connect up, right, down and left.
    static let connects: [UInt8] = [0x31, 0x16, 0x0D, 0x2A]
    static let basePrintTime: [UInt64] = [2, 3, 5, 7, 11, 13]
    static let shapes = UInt8(DAY09_SHAPES)

    let width: Int
    let height: Int
    let board: [UInt8]
    /// What every cell may still be after each sweep of part 1; frame 0 is the board.
    let sweeps: [[UInt8]]
    /// Part 2, or nil when the loop rules don't close exactly one loop through every trace.
    let loop: Loop?

    struct Loop: Sendable {
        /// What every cell may still be after each round of the loop rules; frame 0 is part 1's end.
        var rounds: [[UInt8]]
        /// How many joins each round cut because they would close a loop too early.
        var cuts: [Int]
        /// Each trace's place along the loop, `UInt32.max` for obstructions.
        var order: [UInt32]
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
    func neighbour(_ index: Int, _ side: Int) -> Int? {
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

    /// The shapes `index` may still be: those that every neighbour can agree with.
    func narrowed(_ cells: [UInt8], _ index: Int) -> UInt8 {
        var kept = cells[index]
        guard kept & Day09Replay.shapes != 0 else {
            return kept
        }
        for side in 0..<4 {
            let facing = Day09Replay.connects[side]
            let toward = Day09Replay.connects[(side + 2) % 4]
            // A missing neighbour or an obstruction can only stay apart, as in `agreeWith`.
            let across = neighbour(index, side).map { cells[$0] } ?? UInt8(DAY09_OBSTRUCTION)
            let other = across & Day09Replay.shapes
            if other & toward == 0 { kept &= ~facing }
            if across & UInt8(DAY09_OBSTRUCTION) == 0 && other & ~toward == 0 { kept &= facing }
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
        var cuts = [0]
        while let (next, cut) = round(rounds[rounds.count - 1]) {
            rounds.append(next)
            cuts.append(cut)
        }
        let cells = rounds[rounds.count - 1]
        guard let order = walk(cells) else {
            return nil
        }
        let replay = Day09Replay.Loop(rounds: rounds, cuts: cuts, order: order, prefix: [])
        return withPrefix(replay, cells)
    }

    /// One round: a Jacobi sweep of arc consistency, and every join between two ends of the same
    /// path cut (unless it is the last join of the whole loop). Nil when nothing changes.
    func round(_ cells: [UInt8]) -> ([UInt8], Int)? {
        var paths = Day09Paths(count: cells.count)
        var joins = 0
        forEachJoin(cells) { index, side, other in
            if isJoined(cells, index, side, other) {
                paths.union(index, other)
                joins += 1
            }
        }
        var next = cells.indices.map { narrowed(cells, $0) }
        var cut = 0
        let traces = cells.count { $0 & Day09Replay.shapes != 0 }
        if joins + 1 < traces {
            forEachJoin(cells) { index, side, other in
                let isOpen =
                    !isJoined(cells, index, side, other) && !isApart(cells, index, side, other)
                if isOpen && paths.find(index) == paths.find(other) {
                    next[index] &= ~Day09Replay.connects[side]
                    next[other] &= ~Day09Replay.connects[(side + 2) % 4]
                    cut += 1
                }
            }
        }
        return next == cells ? nil : (next, cut)
    }

    /// Calls `body` once per pair of neighbouring traces, with the side (right or down) between them.
    func forEachJoin(_ cells: [UInt8], _ body: (Int, Int, Int) -> Void) {
        for index in cells.indices where cells[index] & Day09Replay.shapes != 0 {
            for side in [1, 2] {
                if let other = neighbour(index, side), cells[other] & Day09Replay.shapes != 0 {
                    body(index, side, other)
                }
            }
        }
    }

    /// Every trace's place along the loop, starting from the first trace; nil unless every trace
    /// has one shape left and they all form one loop.
    func walk(_ cells: [UInt8]) -> [UInt32]? {
        let traces = cells.count { $0 & Day09Replay.shapes != 0 }
        guard let start = cells.firstIndex(where: { $0 & Day09Replay.shapes != 0 }),
            Day09Replay.settled(cells) == traces
        else {
            return nil
        }
        var order = [UInt32](repeating: .max, count: cells.count)
        var previous = -1
        var current = start
        for place in 0..<traces {
            guard order[current] == .max else {
                return nil
            }
            order[current] = UInt32(place)
            let exits = (0..<4).filter { cells[current] & Day09Replay.connects[$0] != 0 }
                .compactMap { neighbour(current, $0) }
            guard let next = exits.first(where: { $0 != previous }) else {
                return nil
            }
            previous = current
            current = next
        }
        return current == start ? order : nil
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

/// Union-find with path halving, for the paths the joined traces form.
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
        let root = find(first)
        parent[root] = find(second)
    }
}
