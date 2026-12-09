import AoCKit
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
    /// `day01_answer` output, overwritten whole by every part.
    private let answer: GPUBuffer<Day01Answer>
    private let rank: any MTLComputePipelineState
    private let finish: any MTLComputePipelineState

    public init(input: Input, gpu: GPU) throws {
        self.gpu = gpu
        let (values, largest) = try Self.parseIDs(from: input.text, gpu: gpu)
        self.values = values
        counts = gpu.buffer(
            count: values.isEmpty ? 0 : largest + 1,
            of: UInt32.self,
            label: "counts"
        )
        rank = try gpu.kernel("day01_rank")
        finish = try gpu.kernel("day01_answer")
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
        guard !values.isEmpty else {
            return
        }
        let histogram = try gpu.kernel("day01_histogram")
        let params = Day01Params(count: UInt32(values.count))
        try gpu.run("Day01 histogram") { encoder in
            encoder.dispatch(
                histogram,
                count: values.count,
                .buffer(values),
                .buffer(counts),
                .value(params)
            )
        }
    }

    private static func parseIDs(
        from text: String,
        gpu: GPU
    ) throws -> (values: GPUBuffer<UInt32>, largest: Int) {
        var largest = 0
        // Parse directly into a .storageModeShared GPU buffer (no intermediate Swift array copy).
        let values = try gpu.buffer(
            capacity: text.utf8.count / 2 + 1,
            of: UInt32.self,
            label: "ids"
        ) { dst in
            var count = 0
            var value = 0
            var inNumber = false
            for byte in text.utf8 {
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
                    throw SolutionError.malformedInput(
                        "unexpected '\(Character(Unicode.Scalar(byte)))' in input"
                    )
                }
            }
            if inNumber {
                largest = max(largest, value)
                dst[count] = UInt32(value)
                count += 1
            }
            return count
        }
        return (values, largest)
    }

    /// The `n` IDs ranked first when present IDs are ordered by count (`ascending` = rarest
    /// first). Throws if a tie at the cut-off makes the choice ambiguous.
    /// The three IDs drawn most (or fewest) often, best first, and their product: all on the GPU.
    /// `day01_rank` passes shrink the histogram to its best 4 (count, ID) pairs, eightfold per
    /// pass, then `day01_answer` checks for a tie for third place and multiplies.
    func topThree(mostOften: Bool) throws -> (ids: [Int], product: UInt64) {
        guard !counts.isEmpty else {
            throw SolutionError.malformedInput("fewer than 3 distinct IDs")
        }
        let width = rank.threadExecutionWidth
        try gpu.run("Day01 part \(mostOften ? 1 : 2)") { encoder in
            // Pass k writes keys.0 (even k) or keys.1 (odd k) and reads the other one.
            var count = counts.count
            var pass = 0
            repeat {
                var flags: UInt32 = mostOften ? DAY01_RANK_MOST_OFTEN : 0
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
                finish,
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
        "\(try topThree(mostOften: true).product)"
    }

    public func part2() throws -> String {
        "\(try topThree(mostOften: false).product)"
    }
}
