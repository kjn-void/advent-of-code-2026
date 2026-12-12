import AoCKit
import AoCShared
import Metal

/// Day 5 — Rhythmic Factory (https://adventofcode.com/2026/day/5)
///
/// Add up the distinct numbers reachable from 0 on the microwave display. Part 1 allows up to
/// three button presses. Part 2 allows any number of presses, but the display holds only four
/// digits and ignores a press that would need a fifth.
///
/// Different press sequences can reach the same number. For part 1, play every sequence and
/// sort the results so each run of equal numbers contributes once. For part 2, the displayed
/// number determines what each button does next. Search those 10,000 possible numbers breadth
/// first, trying the buttons once per newly reached number.
///
/// The GPU runs one thread per sequence in part 1 and one threadgroup for the search in part 2.
public final class Day05: Solution, Sendable {
    public static let id = PuzzleID.day(5)
    public static let title = "Rhythmic Factory"
    public static let exampleInput: String? = "[9] [*9] [/2] [1->9] [oct] [bksp]"

    public static func algorithm(part: PuzzlePart) -> String? {
        part == .one
            ? """
            **Different button sequences can produce the same number. Count it once.**

            • **Play every sequence from 0.** With n buttons and up to three presses there are \
            1 + n + n² + n³ sequences, including the empty one.
            • **Sort the displayed numbers.** Equal values now sit together, so add a number \
            only when it starts a new run.

            Each GPU thread plays one sequence. When the padded results fit in one threadgroup, \
            `day05_play_sort_sum` also sorts and sums them. Larger inputs use `day05_play`, \
            `day05_sort` and `day05_sum_distinct` for the same steps.

            Playing the sequences takes O(n³) presses. The bitonic sort takes O(n³ log² n) \
            comparisons.
            """
            : """
            **The microwave has just 10,000 possible displays, even with unlimited presses.**

            • **Start at 0.** Try each button on each newly reached number. A press that would \
            need a fifth digit leaves the display alone.
            • **Visit each number once.** The buttons always act the same way on a given number, \
            however you got there. When a round finds no new numbers, sum the ones reached.

            One GPU threadgroup runs this breadth-first search (`day05_flood`). It records the \
            numbers already visited and those to explore next in bitsets. With n buttons, it \
            tries at most 10,000 × n presses.
            """
    }

    let gpu: GPU
    let buttons: GPUBuffer<Day05Button>
    /// The buttons' labels, as written in the input (for the visualization).
    let labels: [String]
    /// Press sequences of length 0...3, and that rounded up to a power of two.
    let sequenceCount: Int
    let paddedCount: Int
    private let values: GPUBuffer<UInt64>
    private let result: GPUBuffer<Day05Result>
    let playPipeline: any MTLComputePipelineState
    private let playSortSumPipeline: any MTLComputePipelineState
    private let sortPipeline: any MTLComputePipelineState
    private let sumPipeline: any MTLComputePipelineState
    /// Part 2: the round each screen was first reached in (0: never), and what it was reached from.
    let reachedRound: GPUBuffer<UInt32>
    let reachedFrom: GPUBuffer<SIMD2<UInt32>>
    private let floodPipeline: any MTLComputePipelineState

    public init(input: Input, gpu: GPU) throws {
        self.gpu = gpu
        let parsed = try Self.parse(input.text)

        buttons = gpu.buffer(parsed.map(\.button), label: "buttons")
        labels = parsed.map(\.label)
        let buttonCount = parsed.count

        sequenceCount = 1 + buttonCount * (1 + buttonCount * (1 + buttonCount))

        guard sequenceCount <= 1 << 30 else {
            throw SolutionError.malformedInput("\(buttonCount) buttons is too many")
        }

        paddedCount = 1 << (Int.bitWidth - (sequenceCount - 1).leadingZeroBitCount)
        values = gpu.buffer(uninitializedCount: paddedCount, of: UInt64.self, label: "values")

        result = gpu.buffer(count: 1, of: Day05Result.self, label: "result")

        playPipeline = try gpu.kernel("day05_play")
        playSortSumPipeline = try gpu.kernel("day05_play_sort_sum")
        sortPipeline = try gpu.kernel("day05_sort")
        sumPipeline = try gpu.kernel("day05_sum_distinct")

        reachedRound = gpu.buffer(
            uninitializedCount: Int(DAY05_SCREEN),
            of: UInt32.self,
            label: "reachedRound"
        )

        reachedFrom = gpu.buffer(
            uninitializedCount: Int(DAY05_SCREEN),
            of: SIMD2<UInt32>.self,
            label: "reachedFrom"
        )

        floodPipeline = try gpu.kernel("day05_flood")
    }

    /// Every `[...]` in the text is a button; only whitespace is allowed outside brackets.
    static func parse(_ text: String) throws -> [(label: String, button: Day05Button)] {
        var buttons: [(label: String, button: Day05Button)] = []
        var rest = Substring(text)

        while let open = rest.firstIndex(of: "[") {
            guard rest[..<open].allSatisfy(\.isWhitespace) else {
                throw SolutionError.malformedInput("unexpected text: \(rest[..<open].prefix(20))")
            }

            guard let close = rest[open...].firstIndex(of: "]") else {
                throw SolutionError.malformedInput("unclosed button: \(rest[open...].prefix(20))")
            }

            let label = rest[rest.index(after: open)..<close]

            buttons.append((String(label), try button(label)))
            rest = rest[rest.index(after: close)...]
        }

        guard rest.allSatisfy(\.isWhitespace) else {
            throw SolutionError.malformedInput("unexpected text: \(rest.prefix(20))")
        }

        guard !buttons.isEmpty else {
            throw SolutionError.malformedInput("no buttons")
        }

        return buttons
    }

    static func button(_ label: Substring) throws -> Day05Button {
        /// A digit string as (value, digits, 10^digits).
        func number(_ digits: Substring) throws -> (UInt64, UInt32, UInt64) {
            guard (1...19).contains(digits.count), digits.allSatisfy(\.isASCIIDigit),
                let value = UInt64(digits)
            else {
                throw SolutionError.malformedInput("bad number in button [\(label)]")
            }

            var power: UInt64 = 1

            for _ in digits {
                power *= 10
            }

            return (value, UInt32(digits.count), power)
        }

        var button = Day05Button()

        switch label {
        case "oct": button.kind = UInt32(DAY05_OCT)
        case "bksp": button.kind = UInt32(DAY05_BKSP)

        default:
            if let arrow = label.firstRange(of: "->") {
                button.kind = UInt32(DAY05_REPLACE)
                (button.a, button.aDigits, button.pow10a) = try number(label[..<arrow.lowerBound])
                (button.b, button.bDigits, _) = try number(label[arrow.upperBound...])
            } else if let op = label.first, op == "*" || op == "/" {
                button.kind = UInt32(op == "*" ? DAY05_MUL : DAY05_DIV)
                (button.a, button.aDigits, button.pow10a) = try number(label.dropFirst())

                guard button.a != 0 || op == "*" else {
                    throw SolutionError.malformedInput("[/0]")
                }
            } else {
                button.kind = UInt32(DAY05_APPEND)
                (button.a, button.aDigits, button.pow10a) = try number(label)
            }
        }

        return button
    }

    public func part1() throws -> String {
        result.clear()

        let params = Day05Params(
            buttonCount: UInt32(buttons.count),
            sequenceCount: UInt32(sequenceCount),
            paddedCount: UInt32(paddedCount),
            runLength: 0,
            swapDistance: 0
        )

        try gpu.run("Day05 part 1") { encoder in
            if paddedCount <= min(1024, playSortSumPipeline.maxTotalThreadsPerThreadgroup) {
                encoder.dispatch(
                    playSortSumPipeline,
                    count: paddedCount,
                    .buffer(buttons),
                    .buffer(result),
                    .value(params)
                )
            } else {
                encodePlaySortSum(into: encoder, params: params)
            }
        }

        let sums = result[0]

        guard sums.overflow == 0 else {
            throw SolutionError.malformedInput("a reachable value overflows 64 bits")
        }

        // The low halves can sum past 32 bits. Adding preserves that carry into the high sum.
        let lowSum = UInt128(sums.lowSum)
        let highSum = UInt128(sums.highSum)

        return "\(lowSum + (highSum << 32))"
    }

    private func encodePlaySortSum(into encoder: ComputeEncoder, params: Day05Params) {
        encoder.dispatch(
            playPipeline,
            count: paddedCount,
            .buffer(buttons),
            .buffer(values),
            .buffer(result),
            .value(params)
        )

        var stage = params

        stage.runLength = 2

        while stage.runLength <= stage.paddedCount {
            stage.swapDistance = stage.runLength / 2

            while stage.swapDistance > 0 {
                encoder.dispatch(sortPipeline, count: paddedCount, .buffer(values), .value(stage))
                stage.swapDistance /= 2
            }

            stage.runLength *= 2
        }

        encoder.dispatch(
            sumPipeline,
            count: sequenceCount,
            .buffer(values),
            .buffer(result),
            .value(params)
        )
    }

    public func part2() throws -> String {
        reachedRound.clear()
        result.clear()

        let params = Day05Params(
            buttonCount: UInt32(buttons.count),
            sequenceCount: 0,
            paddedCount: 0,
            runLength: 0,
            swapDistance: 0
        )

        try gpu.run("Day05 part 2") { encoder in
            // Exactly one threadgroup: the search's rounds are separated by threadgroup barriers.
            encoder.dispatch(
                floodPipeline,
                count: floodPipeline.maxTotalThreadsPerThreadgroup,
                .buffer(buttons),
                .buffer(reachedRound),
                .buffer(result),
                .value(params),
                .buffer(reachedFrom)
            )
        }

        // Even all four-digit screens together sum to only 49,995,000.
        return "\(result[0].lowSum)"
    }
}

extension Character {
    fileprivate var isASCIIDigit: Bool { isASCII && isNumber }
}
