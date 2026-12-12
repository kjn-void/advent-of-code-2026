import AoCKit
import AoCShared
import Metal

/// Day 3 — Foggy Forest (https://adventofcode.com/2026/day/3)
///
/// Count squares with a tree at every corner. Part 1 counts grid-aligned squares. Part 2
/// includes tilted squares.
///
/// Walk around a square counterclockwise on the map. Exactly one edge goes right and either
/// stays level or goes down. In part 1 this is the bottom edge. Turn that edge a quarter turn
/// counterclockwise and add the resulting vector to both endpoints to find the other corners.
///
/// The GPU checks for trees at those corners in a byte grid. Part 1 assigns one thread to each
/// bottom-left tree (`day03_aligned_squares`). Part 2 assigns one to each pair (`day03_all_squares`).
public final class Day03: Solution {
    public static let id = PuzzleID.day(3)
    public static let title = "Foggy Forest"
    /// The "four small and one large" example (part 1: 5; part 2: 6, with the diamond through the edge middles).
    public static let exampleInput: String? = "#.#.#\n.....\n#.#.#\n.....\n#.#.#"

    public static func algorithm(part: PuzzlePart) -> String? {
        part == .one
            ? """
            **Try every pair of trees on the same row as the bottom edge of a square.**

            If the two trees are `s` columns apart, look for a tree exactly `s` rows above each \
            of them. Every grid-aligned square has just one bottom edge, so it counts once.

            • **Parse** the map into a byte grid (1 for a tree) and a list of tree positions, \
            both shared GPU buffers.
            • **One GPU thread per tree** (`day03_aligned_squares`): scan later trees on the same \
            row, left to right, and check the two cells straight above.
            • **Reduce:** `simd_sum` adds up the squares in each SIMD-group, and one 64-bit \
            atomic add per group gives the total.

            Cost: O(trees · width) checks, with each starting tree handled in parallel.
            """
            : """
            **Count each square once, even when it is tilted.**

            Walking counterclockwise around a square, exactly one edge goes right and either \
            stays level or goes down. From each tree `p`, try only trees `q` later in reading \
            order and strictly to its right (`dx > 0, dy >= 0`).

            Rows increase downward, so a quarter turn counterclockwise takes `(dx, dy)` to \
            `(dy, −dx)`. Add that offset to both trees to find the other two corners.

            • **One GPU thread per pair of trees** (`day03_all_squares`) checks the two corners in \
            the byte grid, and a SIMD-group sum plus one 64-bit atomic add per group counts the \
            squares.

            Cost: O(trees²) checks, each O(1) and all of them parallel. No square is found twice, \
            so nothing needs to be deduplicated.
            """
    }

    let gpu: GPU
    /// Tree positions `(column, row)` in reading order.
    let trees: GPUBuffer<SIMD2<Int32>>
    /// `width * height` cells, 1 for a tree.
    let grid: GPUBuffer<UInt8>
    let width: Int
    let height: Int
    private let total: GPUBuffer<UInt32>
    private let alignedSquares: any MTLComputePipelineState
    private let allSquares: any MTLComputePipelineState

    public init(input: Input, gpu: GPU) throws {
        self.gpu = gpu
        let parsed = try Self.parseMap(input.text, gpu: gpu)

        (width, height) = (parsed.width, parsed.height)
        grid = parsed.grid
        trees = parsed.trees
        total = gpu.buffer(count: 2, of: UInt32.self, label: "total")  // {lo, hi} for 64-bit sums
        alignedSquares = try gpu.kernel("day03_aligned_squares")
        allSquares = try gpu.kernel("day03_all_squares")
    }

    private static func parseMap(
        _ text: String,
        gpu: GPU
    ) throws -> (width: Int, height: Int, grid: GPUBuffer<UInt8>, trees: GPUBuffer<SIMD2<Int32>>) {
        let utf8 = text.utf8
        // Drop trailing newlines (same as `Input.lines`), keeping blank lines inside the map so
        // they fail the rectangular check.
        var end = utf8.endIndex

        while end > utf8.startIndex, utf8[utf8.index(before: end)] == UInt8(ascii: "\n") {
            end = utf8.index(before: end)
        }

        let content = utf8[..<end]

        guard !content.isEmpty else {
            return (
                0,
                0,
                gpu.buffer(uninitializedCount: 0, of: UInt8.self, label: "grid"),
                gpu.buffer(uninitializedCount: 0, of: SIMD2<Int32>.self, label: "trees")
            )
        }

        let firstNewline = content.firstIndex(of: UInt8(ascii: "\n")) ?? end
        let width = content.distance(from: content.startIndex, to: firstNewline)
        let maxCells = content.count
        let grid = gpu.buffer(uninitializedCount: maxCells, of: UInt8.self, label: "grid")
        let cells = grid.contents
        var rowCount = 0

        let trees = try gpu.buffer(
            capacity: maxCells,
            of: SIMD2<Int32>.self,
            label: "trees"
        ) { dst in
            try fillGrid(content, width: width, cells: cells, trees: dst, rowCount: &rowCount)
        }

        return (width, rowCount, grid, trees)
    }

    private static func fillGrid(
        _ content: Substring.UTF8View,
        width: Int,
        cells: UnsafeMutableBufferPointer<UInt8>,
        trees: UnsafeMutableBufferPointer<SIMD2<Int32>>,
        rowCount: inout Int
    ) throws -> Int {
        var cellIndex = 0
        var treeCount = 0
        var x = 0
        var y = 0

        for byte in content {
            switch byte {
            case UInt8(ascii: "#"):
                cells[cellIndex] = 1
                trees[treeCount] = SIMD2(Int32(x), Int32(y))
                treeCount += 1
                cellIndex += 1
                x += 1

            case UInt8(ascii: "."):
                cells[cellIndex] = 0
                cellIndex += 1
                x += 1

            case UInt8(ascii: "\n"):
                guard x == width else {
                    throw SolutionError.malformedInput("rows have different lengths")
                }

                x = 0
                y += 1

            default:
                throw SolutionError.malformedInput(
                    "unexpected '\(Character(Unicode.Scalar(byte)))' in map"
                )
            }
        }

        guard x == width else {
            throw SolutionError.malformedInput("rows have different lengths")
        }

        rowCount = y + 1
        return treeCount
    }

    public func part1() throws -> String {
        "\(try countSquares(anyRotation: false))"
    }

    public func part2() throws -> String {
        "\(try countSquares(anyRotation: true))"
    }

    /// Squares with a tree on every corner, grid-aligned only or at any rotation.
    func countSquares(anyRotation: Bool) throws -> UInt64 {
        guard trees.count >= 4 else {
            return 0
        }

        total.clear()

        let params = Day03Params(
            treeCount: UInt32(trees.count),
            width: Int32(width),
            height: Int32(height)
        )

        try gpu.run("Day03 part \(anyRotation ? 2 : 1)") { encoder in
            if anyRotation {
                encoder.dispatch(
                    allSquares,
                    width: trees.count,
                    height: trees.count,
                    .buffer(trees),
                    .buffer(grid),
                    .buffer(total),
                    .value(params)
                )
            } else {
                encoder.dispatch(
                    alignedSquares,
                    count: trees.count,
                    .buffer(trees),
                    .buffer(grid),
                    .buffer(total),
                    .value(params)
                )
            }
        }

        return total.uint64()
    }
}
