import AoCKit
import AoCShared

extension Day11Instruction {
    /// Whether the condition lets the instruction run on `acc`.
    func applies(to acc: Int64) -> Bool {
        switch condition {
        case DAY11_IF_LESS: acc < limit
        case DAY11_IF_MORE: acc > limit
        default: true
        }
    }

    /// Where `acc` goes, if the instruction runs.
    func moved(_ acc: Int64) -> Int64 { Int64(sign) * acc + operand }

    /// The accumulator value `moved` takes to `acc`.
    func origin(of acc: Int64) -> Int64 {
        sign > 0 ? acc - operand : operand - acc
    }

    var isConditional: Bool { condition != DAY11_ALWAYS }
    var mirrors: Bool { sign < 0 }

    /// The first accumulator value of the upper half, if the condition cuts the axis in two.
    var cut: Int64? {
        isConditional ? (condition == DAY11_IF_LESS ? limit : limit + 1) : nil
    }

    /// What a mirroring instruction turns around.
    var pivot: Double { Double(operand) / 2 }

    /// "10,237 - acc".
    var body: String {
        let value = Day11Replay.grouped(operand)

        return mirrors ? "\(value) - acc" : "acc + \(value)"
    }

    /// "if acc > 4,823", or nothing.
    var guardText: String {
        guard isConditional else {
            return ""
        }

        let sign = condition == DAY11_IF_LESS ? "<" : ">"

        return "if acc \(sign) \(Day11Replay.grouped(limit))"
    }
}

/// How many location IDs have each accumulator value: the step function of `day11_count_locations`.
struct Day11Stacks {
    struct Step: Equatable {
        var position: Int64
        var delta: Int64
    }

    /// The count towards minus infinity.
    private(set) var leftmost: Int64 = 1
    /// In order, one per position.
    private(set) var steps: [Step] = []

    /// The count at and after each step.
    private var levels: [Int64] {
        var level = leftmost

        return steps.map { step in
            level += step.delta
            return level
        }
    }

    var rightmost: Int64 { levels.last ?? leftmost }
    var tallest: Int64 { max(leftmost, levels.max() ?? 0) }

    /// The count at each of `accumulators`, which are in order.
    func counts(at accumulators: [Int64]) -> [Int64] {
        var next = 0
        var level = leftmost

        return accumulators.map { acc in
            while next < steps.count, steps[next].position <= acc {
                level += steps[next].delta
                next += 1
            }

            return level
        }
    }

    func after(_ instruction: Day11Instruction) -> Self {
        func moved(_ step: Step) -> Step {
            instruction.mirrors
                ? Step(position: instruction.operand - step.position + 1, delta: -step.delta)
                : Step(position: instruction.operand + step.position, delta: step.delta)
        }

        var changes = steps.map { instruction.applies(to: $0.position) ? moved($0) : $0 }

        if let cut = instruction.cut {
            let level = counts(at: [cut - 1])[0]
            let lower = Step(position: cut, delta: -level)
            let upper = Step(position: cut, delta: level)

            changes +=
                instruction.condition == DAY11_IF_LESS
                ? [moved(lower), upper] : [lower, moved(upper)]
        }

        var result = Self()

        result.leftmost = leftmost(after: instruction)
        result.steps =
            changes.reduce(into: [Int64: Int64]()) { $0[$1.position, default: 0] += $1.delta }
            .filter { $0.value != 0 }
            .sorted { $0.key < $1.key }
            .map { Step(position: $0.key, delta: $0.value) }
        return result
    }

    private func leftmost(after instruction: Day11Instruction) -> Int64 {
        guard instruction.mirrors else {
            return leftmost
        }

        switch instruction.condition {
        case DAY11_IF_LESS: return 0
        case DAY11_IF_MORE: return leftmost + rightmost
        default: return rightmost
        }
    }
}

/// Everything that happens while the program runs, for the visualization. State s is before line s;
/// there is one more state than there are lines.
struct Day11Replay {
    let program: [Day11Instruction]
    /// Part 1: where the item is in each state.
    let accumulators: [Int64]
    /// Part 2: how many location IDs have which accumulator value, in each state.
    let stacks: [Day11Stacks]
    /// Part 2: nothing outside this range can end up at the item number any more.
    let live: [ClosedRange<Int64>]

    init(program: [Day11Instruction], item: Int64) {
        self.program = program
        var accumulators = [item]
        var stacks = [Day11Stacks()]

        for instruction in program {
            let acc = accumulators[accumulators.count - 1]

            accumulators.append(
                instruction.applies(to: acc) ? instruction.moved(acc) : acc
            )

            stacks.append(stacks[stacks.count - 1].after(instruction))
        }

        self.accumulators = accumulators
        self.stacks = stacks

        var live = [item...item]

        for instruction in program.reversed() {
            let after = live[live.count - 1]

            live.append(Self.origins(of: after, under: instruction) ?? after)
        }

        self.live = live.reversed()
    }

    /// The smallest range that holds everything `instruction` takes into `range`.
    static func origins(
        of range: ClosedRange<Int64>,
        under instruction: Day11Instruction
    ) -> ClosedRange<Int64>? {
        let ends = [
            instruction.origin(of: range.lowerBound), instruction.origin(of: range.upperBound),
        ]

        let mirrored = min(ends[0], ends[1])...max(ends[0], ends[1])

        guard let cut = instruction.cut else {
            return mirrored
        }

        let lowerMoves = instruction.condition == DAY11_IF_LESS

        let found = [
            below(cut, in: lowerMoves ? mirrored : range),
            above(cut, in: lowerMoves ? range : mirrored),
        ]
        .compactMap(\.self)

        guard let low = found.map(\.lowerBound).min(), let high = found.map(\.upperBound).max()
        else {
            return nil
        }

        return low...high
    }

    private static func below(_ cut: Int64, in range: ClosedRange<Int64>) -> ClosedRange<Int64>? {
        range.lowerBound < cut ? range.lowerBound...min(range.upperBound, cut - 1) : nil
    }

    private static func above(_ cut: Int64, in range: ClosedRange<Int64>) -> ClosedRange<Int64>? {
        range.upperBound >= cut ? max(range.lowerBound, cut)...range.upperBound : nil
    }

    // MARK: Numbers as text

    /// `value` with commas between the thousands.
    static func grouped(_ value: Int64) -> String {
        (value < 0 ? "-" : "") + Day08Scene.grouped(Int(value.magnitude))
    }

    /// `value` as short as it gets without rounding: "20M", "-500B", "8,326K".
    static func short(_ value: Int64) -> String {
        let units: [(size: Int64, name: String)] = [
            (1_000_000_000_000, "T"), (1_000_000_000, "B"), (1_000_000, "M"), (1000, "K"),
        ]

        guard value != 0, let unit = units.first(where: { value.isMultiple(of: $0.size) }) else {
            return grouped(value)
        }

        return grouped(value / unit.size) + unit.name
    }
}
