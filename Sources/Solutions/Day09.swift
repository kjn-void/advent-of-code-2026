import AoCKit
import AoCShared
import Metal

/// Day 9 — Peaceful Parlor (https://adventofcode.com/2026/day/9)
///
/// Add up the print times of the traces whose shapes are known. Part 2 adds one constraint.
/// All traces must form a single loop.
///
/// Neighbors must agree on whether they connect. For example, an `F` connects right and down,
/// so the cell to its right can only be `-`, `7` or `J`. Cross off incompatible shapes until
/// nothing changes. For part 2, also rule out joins that would close a loop too soon.
///
/// Each kernel uses one threadgroup to repeat these checks and sum the print times.
public final class Day09: Solution, Sendable {
    public static let id = PuzzleID.day(9)
    public static let title = "Peaceful Parlor"
    public static let exampleInput: String? = """
        ..........
        .|.F..|...
        ..|....-..
        ...L.F-..J
        L...#...-.
        .....-...|
        ..7#L..|..
        |.........
        ..||..-.-.
        ..........
        """

    public static func algorithm(part: PuzzlePart) -> String? {
        part == .two
            ? """
            **All traces must form one loop. Rule out any join that closes a smaller loop.**

            • **Find the paths.** Apply the neighbor checks from part 1. If every remaining \
            shape in a cell connects to the right, for example, that connection is certain. \
            Give all cells linked by certain connections the same label.
            • **Keep paths open.** Joining two ends with the same label closes a loop. Unless \
            the path already includes every trace, remove all shapes that would make that join.
            • **Repeat.** One GPU threadgroup (`day09_loop`) repeats these checks until it can \
            rule out no more joins. It then verifies the single loop and sums the print times.
            """
            : """
            **Cross off shapes that disagree with a neighbor. Sum the print times of known traces.**

            • **Each damaged trace** starts with six possible shapes (`| - F 7 L J`). Adjacent \
            traces must either connect to each other or both leave a gap. A trace can never \
            connect to an obstruction or point off the board.
            • **One threadgroup** (`day09_deduce`) narrows the board in place, each thread a \
            strided slice of cells, and stops after a sweep in which nothing changed.
            • **The same kernel** adds base time × (1 + row + 1000 × column) for every trace with \
            one shape left, as a 64-bit sum.
            """
    }

    let gpu: GPU
    let board: GPUBuffer<UInt8>
    let params: Day09Params
    private let cells: GPUBuffer<UInt8>
    private let result: GPUBuffer<UInt32>
    private let deduce: any MTLComputePipelineState
    private let pathLabel: GPUBuffer<UInt32>
    private let loopResult: GPUBuffer<UInt32>
    private let loop: any MTLComputePipelineState

    private static func tileMask(_ byte: UInt8) -> UInt8? {
        switch byte {
        case UInt8(ascii: "|"): UInt8(DAY09_VERTICAL)
        case UInt8(ascii: "-"): UInt8(DAY09_HORIZONTAL)
        case UInt8(ascii: "F"): UInt8(DAY09_BEND_F)
        case UInt8(ascii: "7"): UInt8(DAY09_BEND_7)
        case UInt8(ascii: "L"): UInt8(DAY09_BEND_L)
        case UInt8(ascii: "J"): UInt8(DAY09_BEND_J)
        case UInt8(ascii: "."): UInt8(DAY09_SHAPES)
        case UInt8(ascii: "#"): UInt8(DAY09_OBSTRUCTION)
        default: nil
        }
    }

    public init(input: Input, gpu: GPU) throws {
        self.gpu = gpu

        let (board, width, height) = try Self.parseBoard(input.text, gpu: gpu)

        self.board = board

        let cellCount = width * height

        params = Day09Params(width: UInt32(width), height: UInt32(height))
        cells = gpu.buffer(uninitializedCount: cellCount, of: UInt8.self, label: "cells")
        result = gpu.buffer(count: 3, of: UInt32.self, label: "result")
        deduce = try gpu.kernel("day09_deduce")
        pathLabel = gpu.buffer(uninitializedCount: cellCount, of: UInt32.self, label: "pathLabel")
        loopResult = gpu.buffer(count: 3, of: UInt32.self, label: "loopResult")
        loop = try gpu.kernel("day09_loop")
    }

    /// One byte of possible shapes per tile, row by row, with the board's size.
    private static func parseBoard(
        _ board: String,
        gpu: GPU
    ) throws -> (tiles: GPUBuffer<UInt8>, width: Int, height: Int) {
        var text = board
        var width = 0
        var height = 0
        let capacity = max(text.utf8.count, 1)

        let tiles = try text.withUTF8 { bytes in
            try gpu.buffer(capacity: capacity, of: UInt8.self, label: "board") { dst in
                var written = 0
                var pos = 0
                let count = bytes.count

                while pos < count {
                    while pos < count, bytes[pos] == 10 || bytes[pos] == 13 {
                        pos &+= 1
                    }

                    let rowStart = pos

                    while pos < count, bytes[pos] != 10, bytes[pos] != 13 {
                        guard let tile = tileMask(bytes[pos]) else {
                            let col = pos - rowStart

                            throw SolutionError.malformedInput(
                                "unexpected '\(UnicodeScalar(bytes[pos]))' at (\(col), \(height))"
                            )
                        }

                        dst[written] = tile
                        written &+= 1
                        pos &+= 1
                    }

                    let rowWidth = pos - rowStart

                    if rowWidth == 0 {
                        continue
                    }

                    if width == 0 {
                        width = rowWidth
                    } else if rowWidth != width {
                        throw SolutionError.malformedInput(
                            "row \(height) has length \(rowWidth), expected \(width)"
                        )
                    }

                    height &+= 1
                }

                return written
            }
        }

        guard width > 0, height > 0 else {
            throw SolutionError.malformedInput("the board is empty")
        }

        return (tiles, width, height)
    }

    public func part1() throws -> String {
        result.clear()

        try gpu.run("Day09 part 1") { encoder in
            // One threadgroup: the kernel loops until the board stops changing.
            encoder.dispatch(
                deduce,
                count: deduce.maxTotalThreadsPerThreadgroup,
                .buffer(board),
                .buffer(cells),
                .buffer(result),
                .value(params)
            )
        }

        guard result[2] == 0 else {
            throw SolutionError.malformedInput("\(result[2]) traces cannot have any shape")
        }

        return "\(result.uint64())"
    }

    public func part2() throws -> String {
        loopResult.clear()

        try gpu.run("Day09 part 2") { encoder in
            // One threadgroup: the kernel loops until a round cuts nothing.
            encoder.dispatch(
                loop,
                count: loop.maxTotalThreadsPerThreadgroup,
                .buffer(board),
                .buffer(cells),
                .buffer(pathLabel),
                .buffer(loopResult),
                .value(params)
            )
        }

        switch loopResult[2] {
        case UInt32(DAY09_SOLVED):
            return "\(loopResult.uint64())"

        case UInt32(DAY09_CONTRADICTION):
            throw SolutionError.malformedInput("no single loop runs through every trace")

        default:
            throw SolutionError.malformedInput("the rules leave the loop undecided")
        }
    }
}
