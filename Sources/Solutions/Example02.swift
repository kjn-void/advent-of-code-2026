import AoCKit
import AoCShared
import Metal

/// Example 2 — AoC 2024 day 6, "Guard Gallivant".
///
/// A guard walks the map, turning right whenever an obstacle is in front of her, until she walks
/// off it. Part 1 counts the distinct cells she visits. Part 2 counts the cells where one extra
/// obstruction would trap her in a loop instead.
///
/// Everything runs on the GPU in one encoder. A parallel sweep builds the jump table, one thread
/// walks the guard (part 1 is one sequential walk), then part 2 tests every cell of that walk
/// (except the start) at once, one thread per candidate obstruction:
/// * a jump table gives, for every cell and direction, where a straight run stops, so a thread
///   moves from turn to turn instead of cell by cell (adjusting a run for its own obstruction);
/// * Brent's cycle detection finds the loop without any per-thread memory;
/// * each thread starts where the guard first reaches its candidate, since nothing before that
///   point can change.
public final class Example02: Solution, Sendable {
    public static let id = PuzzleID.example(2, year: 2024, day: 6)
    public static let title = "Guard Gallivant"

    public static func algorithm(part: PuzzlePart) -> String? {
        part == .one
            ? """
            **Count the distinct cells the guard visits before she walks off the map.**

            One walk, step by step: turn right at an obstacle, otherwise move forward, and \
            mark each cell. Every step depends on the one before, so **one GPU thread** walks \
            it, recording when each cell is first reached (part 2 starts from those records).

            Cost: O(steps).
            """
            : """
            **Count the cells where one extra obstruction would trap the guard in a loop.**

            Only cells on her original walk can matter, so each of those cells (except the \
            start) is tested at the same time on the GPU, **one thread per candidate**:

            • **Jump table:** for every cell and direction, where a straight run stops. A \
            thread moves from turn to turn instead of cell by cell. It only corrects a run \
            when its own obstruction is in the way.
            • **Brent's cycle detection** finds a loop with no memory per thread: no visited set.
            • **Head start:** each thread begins where the guard first reaches its candidate \
            cell, because nothing before that point changes.

            Cost: candidates × turns, all candidates in parallel.
            """
    }

    public static let exampleInput: String? = """
        ....#.....
        .........#
        ..........
        ..#.......
        .......#..
        ..........
        .#..^.....
        ........#.
        #.........
        ......#...
        """

    let gpu: GPU
    let width: Int
    let height: Int
    /// 1 for obstacles ('#'), 0 for open floor.
    let blocked: GPUBuffer<UInt8>
    /// The guard's initial state, `cell * 4 + direction` (direction indexes `Direction.four`).
    let startState: UInt32
    /// `jumps[direction * cells + cell]`: the last free cell of a straight run from `cell`, with
    /// `EXAMPLE02_EXIT_BIT` set if the run then leaves the map. Filled by `example02_jumps` in
    /// every `solve`.
    let jumps: GPUBuffer<UInt32>
    /// Walk and search output, allocated once and reset by every `solve`.
    private let buffers: PatrolBuffers
    private let buildJumps: any MTLComputePipelineState
    private let walkPipeline: any MTLComputePipelineState
    private let search: any MTLComputePipelineState

    var cellCount: Int { width * height }
    var size: AoCGridSize { AoCGridSize(width: UInt32(width), height: UInt32(height)) }

    public init(input: Input, gpu: GPU) throws {
        self.gpu = gpu
        let grid = try input.grid()

        guard !grid.cells.isEmpty else {
            throw SolutionError.malformedInput("empty map")
        }

        width = grid.width
        height = grid.height

        let headings: [UInt8: UInt32] = [
            UInt8(ascii: ">"): 0, UInt8(ascii: "v"): 1, UInt8(ascii: "<"): 2, UInt8(ascii: "^"): 3,
        ]

        var start: UInt32?
        var blocked = [UInt8](repeating: 0, count: grid.count)

        for (cell, byte) in grid.cells.enumerated() {
            if byte == UInt8(ascii: "#") {
                blocked[cell] = 1
            } else if let heading = headings[byte] {
                guard start == nil else {
                    throw SolutionError.malformedInput("more than one guard")
                }

                start = UInt32(cell) * 4 + heading
            } else if byte != UInt8(ascii: ".") {
                throw SolutionError.malformedInput(
                    "unexpected '\(Character(Unicode.Scalar(byte)))' in the map"
                )
            }
        }

        guard let start else {
            throw SolutionError.malformedInput("no guard (^ > v <) on the map")
        }

        self.blocked = gpu.buffer(blocked, label: "blocked")
        startState = start
        jumps = gpu.buffer(count: 4 * grid.count, of: UInt32.self, label: "jumps")
        buffers = PatrolBuffers(cells: grid.count, gpu: gpu)
        buildJumps = try gpu.kernel("example02_jumps")
        walkPipeline = try gpu.kernel("example02_walk")
        search = try gpu.kernel("example02_search")
    }

    public func part1() throws -> String { "\(try solve(searchLoops: false).summary.visited)" }

    public func part2() throws -> String { "\(try solve(searchLoops: true).total)" }

    // MARK: Solver

    /// Everything the GPU produced, kept for the visualization.
    struct Patrol {
        let summary: Example02Walk
        /// State after every tick (`summary.ticks` of them); the first is the start.
        let ticks: GPUBuffer<UInt32>
        /// Tick at which each cell is first entered, or `EXAMPLE02_NONE`.
        let firstVisit: GPUBuffer<UInt32>
        /// Visited cells but the start, in the order she first reaches them.
        let candidates: GPUBuffer<UInt32>
        /// State the guard is in just before stepping onto each candidate (facing it).
        let starts: GPUBuffer<UInt32>
        /// 1 where the candidate traps the guard (all 0 unless loops were searched).
        let loops: GPUBuffer<UInt32>
        /// Candidates that trap the guard: the part 2 answer.
        let total: Int
    }

    /// `ticks`, `firstVisit`, `candidates` and `starts` are overwritten by the kernels before
    /// they are read; `loops`, `summary` and `total` are cleared by `reset`.
    private struct PatrolBuffers {
        let ticks: GPUBuffer<UInt32>
        let firstVisit: GPUBuffer<UInt32>
        let candidates: GPUBuffer<UInt32>
        let starts: GPUBuffer<UInt32>
        let loops: GPUBuffer<UInt32>
        let summary: GPUBuffer<Example02Walk>
        let total: GPUBuffer<UInt32>

        init(cells: Int, gpu: GPU) {
            ticks = gpu.buffer(count: 4 * cells + 1, of: UInt32.self, label: "ticks")
            firstVisit = gpu.buffer(uninitializedCount: cells, of: UInt32.self, label: "firstVisit")
            candidates = gpu.buffer(count: cells, of: UInt32.self, label: "candidates")
            starts = gpu.buffer(count: cells, of: UInt32.self, label: "starts")
            loops = gpu.buffer(count: cells, of: UInt32.self, label: "loops")
            summary = gpu.buffer(count: 1, of: Example02Walk.self, label: "walk")
            total = gpu.buffer(count: 1, of: UInt32.self, label: "total")
        }

        func reset() {
            loops.clear()
            summary.clear()
            total.clear()
        }
    }

    /// Runs the whole puzzle in one encoder: jump table, walk (part 1) and, if asked, the loop
    /// search over every candidate (part 2). The CPU only reads the final counts.
    func solve(searchLoops: Bool) throws -> Patrol {
        let cells = cellCount

        buffers.reset()
        let params = Example02Params(size: size, startState: startState)

        try gpu.run("Example02") { encoder in
            encodeWalk(into: encoder, buffers: buffers, params: params)

            if searchLoops {
                encoder.dispatch(
                    search,
                    count: cells,
                    .buffer(jumps),
                    .buffer(buffers.candidates),
                    .buffer(buffers.starts),
                    .buffer(buffers.loops),
                    .buffer(buffers.total),
                    .buffer(buffers.summary),
                    .value(params)
                )
            }
        }

        guard buffers.summary[0].status == 0 else {
            throw SolutionError.malformedInput("the guard never leaves the map")
        }

        return Patrol(
            summary: buffers.summary[0],
            ticks: buffers.ticks,
            firstVisit: buffers.firstVisit,
            candidates: buffers.candidates,
            starts: buffers.starts,
            loops: buffers.loops,
            total: Int(buffers.total[0])
        )
    }

    private func encodeWalk(
        into encoder: ComputeEncoder,
        buffers: PatrolBuffers,
        params: Example02Params
    ) {
        encoder.dispatch(
            buildJumps,
            count: 2 * (width + height),
            .buffer(blocked),
            .buffer(jumps),
            .buffer(buffers.firstVisit),
            .value(params)
        )

        encoder.dispatch(
            walkPipeline,
            count: 1,
            .buffer(blocked),
            .buffer(buffers.ticks),
            .buffer(buffers.firstVisit),
            .buffer(buffers.candidates),
            .buffer(buffers.starts),
            .buffer(buffers.summary),
            .value(params)
        )
    }
}
