import AoCKit
import AoCShared
import Metal

/// Day 9 — Peaceful Parlor (https://adventofcode.com/2026/day/9)
///
/// A grid of obstructions, intact traces and damaged traces. Every trace connects in exactly two
/// directions and every connection is returned by the neighbor across it, so some damaged traces
/// can only have one shape. The answer is the print time of every trace whose shape is known.
///
/// `day09_deduce` crosses off shapes until nothing changes, in one threadgroup, then adds up the
/// print time in the same dispatch. Part 2 needs one closed loop through every trace:
/// `day09_loop` alternates the same narrowing with cutting every join that would close a loop
/// early, also in one threadgroup.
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
            **The same narrowing, plus: never close a loop early.**

            • **Every trace connects in two directions**, so narrowing the shapes as in part 1 \
            already rules out dead ends and forks.
            • **Joins every remaining shape agrees on** form paths. `day09_loop` labels them in \
            parallel (hook the larger root onto the smaller, then point every cell at its root).
            • **An open join between two cells with the same label** would close a loop before \
            every trace is on it, so both cells lose the shapes that use it, unless it is the last \
            join of the loop through everything.
            • **One threadgroup** repeats narrowing, labeling and cutting until a round cuts \
            nothing, then checks for exactly one loop and adds up the print time.
            """
            : """
            **Arc consistency: cross off every shape a neighbor can't agree with.**

            • **Each damaged trace** starts as any of | - F 7 L J. A shape that connects across a \
            side needs a neighbor there that can connect back; a shape that doesn't needs one that \
            can stay apart. Edges and obstructions can only stay apart.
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
        case UInt8(ascii: "|"): 1 << 0
        case UInt8(ascii: "-"): 1 << 1
        case UInt8(ascii: "F"): 1 << 2
        case UInt8(ascii: "7"): 1 << 3
        case UInt8(ascii: "L"): 1 << 4
        case UInt8(ascii: "J"): 1 << 5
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
