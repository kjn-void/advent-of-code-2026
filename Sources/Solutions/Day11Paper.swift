import AoCShared
import Foundation

/// Part 2's paper strip: the pieces it is drawn from, in every state, and what to look at.
struct Day11Paper {
    /// World x where the part that can still end at the item ends, on either side.
    static let liveReach = 7.0
    /// The fewest accumulator values shown on either side of the middle.
    static let closest = 3.5

    let replay: Day11Replay
    /// Centered on the part of the strip that can still end at the item.
    let views: [Day11View]
    let pieces: [Day11Piece]
    /// The pieces of each state, in `pieces`.
    let ranges: [Range<Int>]

    var mostPieces: Int { ranges.map(\.count).max() ?? 0 }

    init(replay: Day11Replay) {
        self.replay = replay

        let views = replay.live.map { range in
            let half = (Double(range.upperBound) - Double(range.lowerBound) + 1) / 2

            return Day11View(
                center: Double(range.lowerBound) + half - 0.5,
                scale: Self.liveReach / max(half, Self.closest)
            )
        }

        self.views = views
        var pieces: [Day11Piece] = []
        var ranges: [Range<Int>] = []

        for state in replay.stacks.indices {
            let found = Self.pieces(replay, views, state)

            ranges.append(pieces.count..<(pieces.count + found.count))
            pieces += found
        }

        self.pieces = pieces
        self.ranges = ranges
    }

    /// The accumulator values where one state's pieces meet: a fine grid over what is on screen, a coarse
    /// one over what may come into it as the view zooms, and wherever the count changes.
    private static func edges(
        _ replay: Day11Replay,
        _ views: [Day11View],
        _ state: Int
    ) -> [Int64] {
        let view = views[state]
        let neighbors = max(state - 1, 0)...min(state + 1, views.count - 1)
        let widest = neighbors.map { 1 / views[$0].scale }.max() ?? 1 / view.scale
        let near = grid(around: view.center, reach: 19 / view.scale, cells: 160)
        let far = grid(around: view.center, reach: 27 * widest, cells: 128)

        guard let first = far.first, let last = far.last else {
            return []
        }

        var edges = Set(near).union(far)

        edges.formUnion(replay.stacks[state].steps.map(\.position))
        edges.insert(replay.live[state].lowerBound)
        edges.insert(replay.live[state].upperBound + 1)

        if state < replay.program.count, let cut = replay.program[state].cut {
            edges.insert(cut)
        }

        return edges.filter { $0 >= first && $0 <= last }.sorted()
    }

    private static func grid(around center: Double, reach: Double, cells: Int) -> [Int64] {
        (0...cells)
            .map { cell in
                Int64((center + reach * (2 * Double(cell) / Double(cells) - 1)).rounded(.down))
            }
    }

    private static func pieces(
        _ replay: Day11Replay,
        _ views: [Day11View],
        _ state: Int
    ) -> [Day11Piece] {
        let edges = edges(replay, views, state)
        let counts = replay.stacks[state].counts(at: edges)
        let live = replay.live[state]
        let most = log2(Double(max(replay.stacks[replay.stacks.count - 1].tallest, 2)))
        let next = state < replay.program.count ? replay.program[state] : nil

        return zip(zip(edges, edges.dropFirst()), counts)
            .filter { $0.1 > 0 }
            .map { ends, count in
                let doublings = log2(Double(count))
                var piece = Day11Piece()

                piece.first = ends.0
                piece.end = ends.1
                piece.height = Float(0.25 + 5.4 * doublings / max(most, 40))
                piece.heat = Float(doublings / most)
                piece.moves = next?.applies(to: ends.0) == true ? 1 : 0
                piece.live = live.contains(ends.0) ? 1 : 0
                return piece
            }
    }

    /// Whether the view stays on the strip while `line` moves all of it. If not, it catches up once
    /// the strip has moved.
    func tracks(_ line: Int) -> Bool {
        let instruction = replay.program[line]

        guard !instruction.isConditional else {
            return false
        }

        return instruction.mirrors || abs(Double(instruction.operand)) * views[line].scale > 4
    }

    func view(at moment: Day11Moment) -> Day11View {
        let line = moment.line
        let (from, to) = (views[line], views[line + 1])

        guard tracks(line) else {
            return .between(from, to, moment.panned)
        }

        if moment.hasLanded {
            let arrived = Day11View(center: to.center, scale: from.scale)

            return .between(arrived, to, moment.panned)
        }

        let center = replay.program[line].partway(from.center, moment.moved)

        return Day11View(center: center, scale: from.scale)
    }

    /// How to draw the strip.
    func params(at moment: Day11Moment, view: Day11View) -> Day11StripParams {
        let state = moment.hasLanded ? moment.line + 1 : moment.line
        let anchor = views[state].center.rounded(.down)
        var params = Day11StripParams()

        params.anchor = Int64(anchor)
        params.scale = Float(view.scale)
        // A value's piece is centered on its tick, but starts at `first`.
        params.viewX = Float((view.center + 0.5 - anchor) * view.scale)
        params.grown = min(moment.time / 1.2, 1)
        params.flash = moment.flash
        params.firstPiece = UInt32(ranges[state].lowerBound)
        params.pieceCount = UInt32(ranges[state].count)

        guard !moment.hasLanded else {
            return params
        }

        let instruction = replay.program[moment.line]

        params.highlight = instruction.isConditional ? moment.highlight : 0
        params.angle = .pi * moment.moved
        params.pivot = Float((instruction.pivot + 0.5 - anchor) * view.scale)
        params.shift = Float(Double(instruction.operand) * view.scale) * moment.moved
        params.lift = instruction.isConditional ? 0.5 * moment.highlight : 0
        params.motion =
            instruction.mirrors
            ? (instruction.isConditional ? DAY11_FOLD : DAY11_SPIN) : DAY11_SLIDE
        return params
    }
}

extension Day11Instruction {
    /// Where something at `acc` is when the instruction is `amount` done.
    func partway(_ acc: Double, _ amount: Float) -> Double {
        mirrors
            ? pivot + (acc - pivot) * cos(.pi * Double(amount))
            : acc + Double(operand) * Double(amount)
    }
}
