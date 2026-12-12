import AoCKit
import AoCShared
import Metal

/// Day 5 — Rhythmic Factory (https://adventofcode.com/2026/day/5)
///
/// A microwave display starts at 0, and each button rewrites it: append digits, multiply, divide,
/// replace digits, show it in octal, or backspace. Part 1 sums every distinct number reachable in
/// at most three presses; part 2 sums every screen reachable at all when the screen holds four
/// digits and a press that would need a fifth does nothing.
///
/// Every press sequence is independent, so one GPU thread plays each one from 0. A bitonic sort
/// lines up equal results, and each thread adds its value only when it differs from the one before
/// it. Up to 1,024 padded sequences that all happens in one threadgroup (`day05_play_sort_sum`);
/// beyond that it takes `day05_play`, one `day05_sort` dispatch per step and `day05_sum_distinct`.
/// Part 2 has only 10,000 screens, so one threadgroup floods them breadth first (`day05_flood`),
/// with `visited` and frontier bitsets in threadgroup memory and barriers between the rounds.
public final class Day05: Solution, Sendable {
    public static let id = PuzzleID.day(5)
    public static let title = "Rhythmic Factory"
    public static let exampleInput: String? = "[9] [*9] [/2] [1->9] [oct] [bksp]"

    public static func algorithm(part: PuzzlePart) -> String? {
        part == .one
            ? """
            **Play every sequence of up to three presses at once, then add up the distinct \
            results.**

            • **Parse** the buttons into a GPU buffer: kind, A and B (with their digit counts, \
            so leading zeros survive).
            • **One GPU thread per press sequence** (`day05_play_sort_sum` for ≤ 1,024 padded \
            sequences, or `day05_play` + `day05_sort` + `day05_sum_distinct` for larger inputs): \
            1 + n + n² + n³ sequences for n buttons, each played from 0 in 64 bits, flagging any \
            value that would overflow.
            • **Bitonic sort** (in threadgroup memory in one dispatch when it fits, else one \
            dispatch per step in the same encoder) puts equal values next to each other.
            • **Sum the distinct values:** a thread adds its value only if it differs from its \
            left neighbor, low and high 32 bits into separate 64-bit sums so nothing overflows.

            Cost: O(n³) presses, then O(n³ log² n³) compare-exchanges, all parallel.
            """
            : """
            **Flood the 10,000 possible screens from 0.**

            With at most four digits there are only 10,000 screens, so the question is which \
            of them 0 can reach, with any number of presses. A press that would need a fifth \
            digit does nothing, so it adds nothing new.

            • **One threadgroup runs a breadth-first search** (`day05_flood`) with `visited` and \
            frontier bitsets in on-chip threadgroup memory. Each round, every screen in the \
            frontier presses every button in 32-bit registers and claims new screens with \
            `atomic_fetch_or`. Threadgroup barriers separate the rounds, so the whole search is \
            one dispatch.
            • It stops after a round that claims nothing. Each thread then adds up its share \
            of the reached screens, and a SIMD-group sum plus one atomic add per group gives \
            the total.

            Cost: every screen presses every button at most once: O(10,000 · n).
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
    private let result: GPUBuffer<UInt32>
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

        result = gpu.buffer(
            count: MemoryLayout<Day05Result>.stride / 4,
            of: UInt32.self,
            label: "result"
        )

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

        guard result[4] == 0 else {
            throw SolutionError.malformedInput("a reachable value overflows 64 bits")
        }

        return "\(UInt128(result.uint64(at: 0)) + UInt128(result.uint64(at: 2)) << 32)"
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

        return "\(result.uint64())"
    }
}

extension Character {
    fileprivate var isASCIIDigit: Bool { isASCII && isNumber }
}
