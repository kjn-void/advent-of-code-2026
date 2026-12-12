import AoCKit
import AoCShared
import Metal

/// Day 4 — Perilous Pier (https://adventofcode.com/2026/day/4)
///
/// Every barcode is a list of colors (`r o y g b v`) with unreadable ones (`?`). The printer
/// repeats its instructions until the barcode is long enough, so the fewest instructions for a
/// barcode is its shortest period: the smallest `p` where all readable colors `p` apart agree.
/// Part 1 sums those periods. Part 2 joins all lines into one giant barcode and asks for its period.
///
/// `init` parses every barcode into one flat GPU buffer of color codes plus an
/// `(offset, length)` record per barcode. Part 1 runs one GPU thread per barcode and sums the
/// periods. The flat buffer already is part 2's giant barcode (newlines are skipped), so part 2
/// runs one SIMD-group per candidate period, its lanes checking consecutive positions together and
/// stopping together at the first clash, and keeps the smallest period that fits with an atomic min.
public final class Day04: Solution, Sendable {
    public static let id = PuzzleID.day(4)
    public static let title = "Perilous Pier"

    public static func algorithm(part: PuzzlePart) -> String? {
        part == .one
            ? """
            **Sum the shortest repeating period of every barcode.**

            The printer repeats its instructions, so `p` instructions can print a barcode exactly \
            when every readable color matches the readable colors `p`, `2p`, … positions before \
            it. Unreadable `?` positions match anything.

            • **Parse** the list into one shared GPU buffer of color codes (0 for `?`) and an \
            `(offset, length)` record per barcode.
            • **One GPU thread per barcode** (`day04_periods`) tries `p = 1, 2, …` and keeps the \
            first that fits. A period fits when each readable color equals the nearest readable \
            color a whole number of periods back, so `r?v` with `p = 2` is caught too.
            • **Reduce:** `simd_sum` per SIMD-group and one 64-bit atomic add per group give the \
            total.

            Cost: O(length² log length) per barcode, all barcodes in parallel.
            """
            : """
            **Join every line into one giant barcode and find its shortest period.**

            The parsed color buffer already holds the barcodes back to back without newlines, so \
            it *is* the giant barcode; no extra work.

            • **One SIMD-group per candidate period** `p = 1 … length − 1` (`day04_giant_period`) checks \
            positions in coalesced 32-byte waves over the whole barcode, bailing together via \
            `simd_any` at the first clash.
            • **Atomic min:** when a period fits, lane 0 lowers `shortestPeriod` with `atomic_fetch_min`. \
            Groups broadcast it and skip periods longer than one that already fits.

            Cost: O(length) per candidate at worst, usually far less, all candidates in parallel.
            """
    }

    let gpu: GPU
    /// Color codes of all barcodes back to back: 0 for `?`, then `r o y g b v` as 1...6.
    let colors: GPUBuffer<UInt8>
    /// One `(offset into colors, length)` per barcode, in input order.
    let barcodes: GPUBuffer<SIMD2<UInt32>>
    /// Colors in all barcodes together: the length of part 2's giant barcode.
    let giantLength: Int
    private let total: GPUBuffer<UInt32>
    private let shortestPeriod: GPUBuffer<UInt32>
    private let periods: any MTLComputePipelineState
    private let giantPeriod: any MTLComputePipelineState

    public init(input: Input, gpu: GPU) throws {
        self.gpu = gpu
        let parsed = try Self.parseBarcodes(input.text, gpu: gpu)

        colors = parsed.colors
        barcodes = parsed.barcodes
        giantLength = parsed.length
        total = gpu.buffer(count: 2, of: UInt32.self, label: "total")  // {lo, hi} for 64-bit sums
        shortestPeriod = gpu.buffer(count: 1, of: UInt32.self, label: "shortestPeriod")
        periods = try gpu.kernel("day04_periods")
        giantPeriod = try gpu.kernel("day04_giant_period")
    }

    private static func parseBarcodes(
        _ text: String,
        gpu: GPU
    ) throws -> (colors: GPUBuffer<UInt8>, barcodes: GPUBuffer<SIMD2<UInt32>>, length: Int) {
        let bytes = text.utf8

        // Parse straight into .storageModeShared GPU buffers in one pass.
        let colors = gpu.buffer(
            uninitializedCount: max(bytes.count, 1),
            of: UInt8.self,
            label: "colors"
        )

        let codes = colors.contents
        var used = 0

        let barcodes = try gpu.buffer(
            capacity: bytes.count / 2 + 1,
            of: SIMD2<UInt32>.self,
            label: "barcodes"
        ) { dst in
            var count = 0
            var start = 0

            func finishLine() {
                if used > start {
                    dst[count] = SIMD2(UInt32(start), UInt32(used - start))
                    count += 1
                }

                start = used
            }

            for byte in bytes {
                if let code = Self.colorCode(byte) {
                    codes[used] = code
                    used += 1
                } else if byte == UInt8(ascii: "\n") {
                    finishLine()
                } else if byte == UInt8(ascii: "\r") || byte == UInt8(ascii: " ")
                    || byte == UInt8(ascii: "\t")
                {
                    continue
                } else {
                    throw SolutionError.malformedInput(
                        "unexpected '\(Character(Unicode.Scalar(byte)))' in a barcode"
                    )
                }
            }

            finishLine()
            return count
        }

        guard !barcodes.isEmpty else {
            throw SolutionError.malformedInput("no barcodes")
        }

        return (colors, barcodes, used)
    }

    private static func colorCode(_ byte: UInt8) -> UInt8? {
        switch byte {
        case UInt8(ascii: "?"): 0

        case UInt8(ascii: "r"): 1

        case UInt8(ascii: "o"): 2

        case UInt8(ascii: "y"): 3

        case UInt8(ascii: "g"): 4

        case UInt8(ascii: "b"): 5

        case UInt8(ascii: "v"): 6

        default: nil
        }
    }

    public func part1() throws -> String {
        total.clear()
        let params = Day04Params(count: UInt32(barcodes.count))

        try gpu.run("Day04 part 1") { encoder in
            encoder.dispatch(
                periods,
                count: barcodes.count,
                .buffer(colors),
                .buffer(barcodes),
                .buffer(total),
                .value(params)
            )
        }

        return "\(total.uint64())"
    }

    public func part2() throws -> String {
        // The whole barcode always works as its own instructions.
        shortestPeriod[0] = UInt32(giantLength)
        let params = Day04Params(count: UInt32(giantLength))
        // One SIMD-group per candidate period 1..<giantLength checks positions in coalesced 32-byte waves.
        let candidates = max(giantLength - 1, 0)

        try gpu.run("Day04 part 2") { encoder in
            encoder.dispatch(
                giantPeriod,
                count: candidates * giantPeriod.threadExecutionWidth,
                .buffer(colors),
                .buffer(shortestPeriod),
                .value(params)
            )
        }

        return "\(shortestPeriod[0])"
    }
}
