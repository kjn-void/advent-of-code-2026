import AoCKit
import AoCShared
import Metal

/// Day 4 — Perilous Pier (https://adventofcode.com/2026/day/4)
///
/// Find the shortest repeating list of printer instructions that reproduces every readable color
/// of a damaged barcode. Part 1 sums the lengths for individual barcodes. Part 2 joins the lines
/// into one barcode and asks for a single length.
///
/// With `p` instructions, position `i` uses instruction `i % p`. All readable colors using that
/// instruction must agree. For `r?v` and `p = 1`, red and violet clash despite the unreadable
/// position between them. To test a period, compare each color to the previous readable one
/// using the same instruction.
///
/// The GPU tests periods in increasing order for each barcode (`day04_periods`). For the joined
/// barcode it tests periods in parallel and keeps the smallest that fits (`day04_giant_period`).
public final class Day04: Solution, Sendable {
    public static let id = PuzzleID.day(4)
    public static let title = "Perilous Pier"
    public static let exampleInput: String? = """
        rgbrgbrgbr
        ?rv
        o??v???y
        ??bg?v??
        ??b?????
        ???
        """

    public static func algorithm(part: PuzzlePart) -> String? {
        let rule = """
            With `p` instructions, position `i` uses instruction `i % p`. All readable colors that \
            use the same instruction must agree. For `r?v` with `p = 1`, the printer would need \
            one instruction to print both red and violet. The `?` between them cannot fix that.
            """

        return part == .one
            ? """
            **Sum the shortest repeating period of every barcode.**

            \(rule)

            • **Parse** the list into one shared GPU buffer of color codes (0 for `?`) and an \
            `(offset, length)` record per barcode.
            • **One GPU thread per barcode** (`day04_periods`) tries `p = 1, 2, …` and keeps the \
            first that fits. For each readable color, step back by `p` until you find another \
            readable color to compare or reach the start.
            • **Reduce:** `simd_sum` per SIMD-group and one 64-bit atomic add per group give the \
            total.

            Cost: O(length²) per barcode. For each period, each gap of unreadable colors is \
            crossed at most once per instruction.
            """
            : """
            **Join every line into one giant barcode and find its shortest period.**

            \(rule)

            • **Join** the barcodes by reading the color buffer straight through. Parsing \
            already skipped the newlines.
            • **One SIMD-group per candidate period** (`day04_giant_period`) checks several \
            positions at once. The group stops as soon as any two colors clash.
            • **Keep the shortest period** with an atomic minimum. The full length always \
            works, and groups can stop once a shorter period is known to fit.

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
