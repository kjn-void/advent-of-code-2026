import AoCKit
import AoCShared
import Metal

/// Day 1 — Dusty Shed (https://adventofcode.com/2026/day/1)
///
/// Multiply the three most common IDs in part 1 and the three least common IDs in part 2.
///
/// Both parts use the same frequency table. Keep four candidates per group so the fourth
/// can reveal a tie for third place. Any ID ranked lower in its group also ranks lower overall.
///
/// GPU threads count occurrences in `counts[id]`, then repeatedly merge groups of candidates
/// until four remain. One thread checks for a tie and multiplies the first three IDs.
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

    public static func algorithm(part: PuzzlePart) -> String? {
        let pick = part == .one ? "most" : "least"

        return """
            **Find the three \(pick) common IDs and multiply them.**

            Why keep four? If the third and fourth counts match, the answer is ambiguous. \
            An ID outside its group's best four cannot make the final four.

            • **Count.** One GPU thread per input line increments `counts[id]` atomically \
            (`day01_histogram`). Both parts reuse these counts and ignore IDs that never occur.
            • **Rank.** Each SIMD-group keeps its best four (count, ID) pairs (`day01_rank`). \
            Repeat on the survivors until four remain.
            • **Multiply.** One thread checks for a tie and multiplies the three winning IDs \
            (`day01_answer`).

            Counting takes O(lines) work. Ranking takes O(largest ID) work.
            """
    }

    /// Largest ID accepted: 2^21 keeps the histogram at 8 MiB and the product of three IDs
    /// below 2^63, so it fits in an Int. Anything above is rejected as malformed input.
    static let maxID = 1 << 21

    let gpu: GPU
    let ids: GPUBuffer<UInt32>
    /// `counts[id]` = occurrences of `id`; filled once in `init`, read by both parts.
    let counts: GPUBuffer<UInt32>
    /// Ping-pong buffers for the top-k passes: the first pass's output, and the second's.
    private let keys: (GPUBuffer<SIMD2<UInt32>>, GPUBuffer<SIMD2<UInt32>>)
    /// `day01_answer` output, overwritten whole by every part.
    private let answer: GPUBuffer<Day01Answer>
    private let rank: any MTLComputePipelineState
    private let computeAnswer: any MTLComputePipelineState

    public init(input: Input, gpu: GPU) throws {
        self.gpu = gpu
        let (ids, largestID) = try Self.parseIDs(from: input.text, gpu: gpu)

        self.ids = ids

        counts = gpu.buffer(
            count: ids.isEmpty ? 0 : largestID + 1,
            of: UInt32.self,
            label: "counts"
        )

        rank = try gpu.kernel("day01_rank")
        computeAnswer = try gpu.kernel("day01_answer")
        // Each pass keeps 4 keys per SIMD-group: size the two buffers for the first two passes.
        let width = rank.threadExecutionWidth
        let firstPass = max((counts.count + width - 1) / width * 4, 4)

        keys = (
            gpu.buffer(count: firstPass, of: SIMD2<UInt32>.self, label: "rank keys A"),
            gpu.buffer(
                count: max((firstPass + width - 1) / width * 4, 4),
                of: SIMD2<UInt32>.self,
                label: "rank keys B"
            )
        )

        answer = gpu.buffer(count: 1, of: Day01Answer.self, label: "answer")

        guard !ids.isEmpty else {
            return
        }

        let histogram = try gpu.kernel("day01_histogram")
        let params = Day01Params(count: UInt32(ids.count))

        try gpu.run("Day01 histogram") { encoder in
            encoder.dispatch(
                histogram,
                count: ids.count,
                .buffer(ids),
                .buffer(counts),
                .value(params)
            )
        }
    }

    private static func isWhitespace(_ byte: UInt8) -> Bool {
        byte == UInt8(ascii: " ") || byte == UInt8(ascii: "\t") || byte == UInt8(ascii: "\n")
            || byte == UInt8(ascii: "\r")
    }

    private static func parseIDs(
        from text: String,
        gpu: GPU
    ) throws -> (ids: GPUBuffer<UInt32>, largestID: Int) {
        var largestID = 0

        // Parse directly into a .storageModeShared GPU buffer (no intermediate Swift array copy).
        let ids = try gpu.buffer(
            capacity: text.utf8.count / 2 + 1,
            of: UInt32.self,
            label: "ids"
        ) { dst in
            var count = 0
            var value = 0
            var inNumber = false

            for byte in text.utf8 {
                if Parse.isDigit(byte) {
                    value = (inNumber ? value &* 10 : 0) &+ Int(byte &- UInt8(ascii: "0"))
                    inNumber = true

                    guard value <= Self.maxID else {
                        throw SolutionError.malformedInput("ID \(value) exceeds \(Self.maxID)")
                    }
                } else if Self.isWhitespace(byte) {
                    if inNumber {
                        largestID = max(largestID, value)
                        dst[count] = UInt32(value)
                        count += 1
                        inNumber = false
                    }
                } else {
                    throw SolutionError.malformedInput(
                        "unexpected '\(Character(Unicode.Scalar(byte)))' in input"
                    )
                }
            }

            if inNumber {
                largestID = max(largestID, value)
                dst[count] = UInt32(value)
                count += 1
            }

            return count
        }

        return (ids, largestID)
    }

    /// The three most (or least) common IDs, best first, and their product: all on the GPU.
    /// `day01_rank` passes shrink the histogram to its best 4 (count, ID) pairs, eightfold per
    /// pass, then `day01_answer` checks for a tie for third place and multiplies.
    func topThree(mostCommon: Bool) throws -> (ids: [Int], product: UInt64) {
        guard !counts.isEmpty else {
            throw SolutionError.malformedInput("fewer than 3 distinct IDs")
        }

        let width = rank.threadExecutionWidth

        try gpu.run("Day01 part \(mostCommon ? 1 : 2)") { encoder in
            // Pass k writes keys.0 (even k) or keys.1 (odd k) and reads the other one.
            var count = counts.count
            var pass = 0

            repeat {
                var flags: UInt32 = mostCommon ? DAY01_RANK_MOST_COMMON : 0

                if pass == 0 {
                    flags |= DAY01_RANK_FROM_COUNTS
                }

                let params = Day01RankParams(count: UInt32(count), flags: flags)
                let (input, output) = pass.isMultiple(of: 2) ? (keys.1, keys.0) : (keys.0, keys.1)

                encoder.dispatch(
                    rank,
                    count: count,
                    .buffer(counts),
                    .buffer(input),
                    .buffer(output),
                    .value(params)
                )

                count = (count + width - 1) / width * 4
                pass += 1
            } while count > 4

            encoder.dispatch(
                computeAnswer,
                count: 1,
                .buffer(pass.isMultiple(of: 2) ? keys.1 : keys.0),
                .buffer(answer)
            )
        }

        let result = answer[0]
        let ids = [Int(result.ids.0), Int(result.ids.1), Int(result.ids.2)]

        switch result.status {
        case 1: throw SolutionError.malformedInput("fewer than 3 distinct IDs")

        case 2:
            throw SolutionError.malformedInput("IDs \(ids[2]) and \(result.tied) tie for place 3")

        default: return (ids, UInt64(result.productHi) << 32 | UInt64(result.productLo))
        }
    }

    public func part1() throws -> String {
        "\(try topThree(mostCommon: true).product)"
    }

    public func part2() throws -> String {
        "\(try topThree(mostCommon: false).product)"
    }
}
