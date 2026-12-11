import AoCKit
import AoCRender
import AoCShared
import Metal

/// Day 3 — Foggy Forest (https://adventofcode.com/2026/day/3)
///
/// Count squares with a tree on all four corners: grid-aligned ones in part 1, at any rotation in
/// part 2. Two trees fix a square once you say which edge they are, so the GPU tries every pair of
/// trees as the one edge that points right and not up, and looks the other two corners up in a
/// byte grid (`day03_all_squares`). Part 1 only needs horizontal edges, so one thread per tree walks the
/// later trees on its row and checks the two corners straight above (`day03_aligned_squares`).
public final class Day03: Solution {
    public static let id = PuzzleID.day(3)
    public static let title = "Foggy Forest"
    /// The "four small and one large" example (part 1: 5; part 2: 6, with the diamond through the edge middles).
    public static let exampleInput: String? = "#.#.#\n.....\n#.#.#\n.....\n#.#.#"

    public static func algorithm(part: Int) -> String? {
        let edge = """
            A square is fixed by one of its edges, so try every pair of trees as an edge and look \
            the other two corners up. Each square has four edges; to count it once, only the edge \
            that points right and not up counts (`dx > 0, dy >= 0`). With the trees in reading \
            order that is any later tree, except one straight below.
            """

        return part == 1
            ? """
            **Try every pair of trees on the same row as the bottom edge of a square.**

            \(edge) Grid-aligned squares only need the horizontal edge: \
            the other two corners are straight above, the same distance up as the edge is long.

            • **Parse** the map into a byte grid (1 for a tree) and a list of tree positions, \
            both shared GPU buffers.
            • **One GPU thread per tree** (`day03_aligned_squares`): scan later trees on the same \
            row, left to right, and check the two cells straight above.
            • **Reduce:** `simd_sum` adds up the squares in each SIMD-group, and one 64-bit \
            atomic add per group gives the total.

            Cost: O(trees · width) checks, each O(1) and all of them parallel.
            """
            : """
            **Try every pair of trees as an edge of a square, at any angle.**

            \(edge) For an edge `v = (dx, dy)` from tree `p` to tree `q`, \
            turning it a quarter gives `w = (dy, −dx)`, and the other corners are `q + w` and \
            `p + w`.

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

// MARK: - Visualization

extension Day03: Visualizable {
    public static func makeScene(input: Input, gpu: GPU) throws -> any VisualizationScene {
        try Day03Scene(solution: Day03(input: input, gpu: gpu))
    }
}

/// One part's squares grouped by size, smallest first (side in part 1, `dx² + dy²` in part 2): the
/// visualizer marks a whole size per step. Found on the CPU; the GPU only renders.
struct Day03Sweep {
    /// `(x, y, dx, dy)`: the edge from tree `p = (x, y)` to `p + v` that points right and not up.
    /// The other corners are `p + v + w` and `p + w`, with `w = (dy, -dx)`.
    let squares: [SIMD4<Int32>]
    /// Index of the first square of each size, plus `squares.count`: size `g` is
    /// `squares[groupStarts[g]..<groupStarts[g + 1]]`.
    let groupStarts: [Int]
    /// The size of each group: its side (part 1) or `dx² + dy²` (part 2).
    let groupSizes: [Int]
    /// The square of each group the close-up looks at: the one nearest the previous group's.
    let focus: [Int]
    /// For each tree, the indices (ascending) of the squares it is a corner of:
    /// `corners[offsets[t]..<offsets[t + 1]]`.
    let offsets: [UInt32]
    let corners: [UInt32]

    var groupCount: Int { groupSizes.count }

    init(
        squares unordered: [SIMD4<Int32>],
        rotated: Bool,
        trees: [SIMD2<Int32>],
        width: Int,
        height: Int
    ) {
        func size(_ s: SIMD4<Int32>) -> Int {
            rotated ? Int(s.z) * Int(s.z) + Int(s.w) * Int(s.w) : Int(s.z)
        }

        let squares = unordered.sorted { (size($0), $0.y, $0.x) < (size($1), $1.y, $1.x) }
        let sizes = squares.map(size)
        let groupStarts =
            sizes.indices.filter { $0 == 0 || sizes[$0] != sizes[$0 - 1] } + [sizes.count]

        self.squares = squares
        self.groupStarts = groupStarts
        groupSizes = groupStarts.dropLast().map { sizes[$0] }

        var focus: [Int] = []
        var previous = SIMD2<Float>(Float(width) / 2, Float(height) / 2)

        for group in 0..<groupStarts.count - 1 {
            let range = groupStarts[group]..<groupStarts[group + 1]

            let nearest = range.min {
                simd_distance(Self.center(squares[$0]), previous)
                    < simd_distance(Self.center(squares[$1]), previous)
            }!

            focus.append(nearest)
            previous = Self.center(squares[nearest])
        }

        self.focus = focus

        var treeAt: [Int: Int] = [:]

        for (index, tree) in trees.enumerated() {
            treeAt[Int(tree.y) * width + Int(tree.x)] = index
        }

        var perTree = [[UInt32]](repeating: [], count: trees.count)

        for (index, s) in squares.enumerated() {
            let p = SIMD2(s.x, s.y)
            let v = SIMD2(s.z, s.w)
            let w = SIMD2(s.w, -s.z)

            for corner in [p, p &+ v, p &+ v &+ w, p &+ w] {
                if let tree = treeAt[Int(corner.y) * width + Int(corner.x)] {
                    perTree[tree].append(UInt32(index))
                }
            }
        }

        offsets = perTree.reduce(into: [0]) { $0.append($0.last! + UInt32($1.count)) }
        corners = perTree.flatMap { $0 }
    }

    /// Center of square `s` on the map (x, z).
    static func center(_ s: SIMD4<Int32>) -> SIMD2<Float> {
        SIMD2(Float(s.x) + Float(s.z + s.w) / 2, Float(s.y) + Float(s.w - s.z) / 2)
    }

    /// Squares in group `group` and the one before it together (both are on screen at once).
    func pairCount(_ group: Int) -> Int {
        groupStarts[group + 1] - groupStarts[max(group - 1, 0)]
    }

    /// Every square on the map (any rotation), by trying each pair of trees as its edge that points
    /// right and not up, as `day03_all_squares` does.
    static func allSquares(
        trees: [SIMD2<Int32>],
        grid: [UInt8],
        width: Int,
        height: Int
    ) -> [SIMD4<Int32>] {
        func tree(_ c: SIMD2<Int32>) -> Bool {
            c.x >= 0 && c.y >= 0 && Int(c.x) < width && Int(c.y) < height
                && grid[Int(c.y) * width + Int(c.x)] != 0
        }

        var squares: [SIMD4<Int32>] = []

        for i in trees.indices {
            let p = trees[i]

            for q in trees[(i + 1)...] {
                let v = q &- p

                guard v.x > 0 else {
                    continue
                }

                let w = SIMD2(v.y, -v.x)

                if tree(q &+ w), tree(p &+ w) {
                    squares.append(SIMD4(p.x, p.y, v.x, v.y))
                }
            }
        }

        return squares
    }
}

/// Marks every square, one size per step, smallest first: all squares of the size draw at once.
/// A close-up follows one of them (left), a minimap shows them all on the whole forest (right),
/// and the running count sits on top.
@MainActor
final class Day03Scene: VisualizationScene {
    /// Progress within a step at which the squares are complete and count (`kCountAt` in Day03Viz.metal).
    nonisolated static let countAt: Float = 0.6
    nonisolated static let popSeconds = 0.6

    let instances: GPUBuffer<AoCInstance>
    let bounds: SceneBounds
    var instanceCount: Int { mainCount }
    var stepCount: Int { stepCount(part: 1) }
    var preferredView: CameraView { CameraView(yaw: 0, pitch: 1.0, distanceScale: 0.5) }
    let mainRect = ViewRect(x: 0, y: 0.13, width: 0.6, height: 0.87)
    let sideViews: [SideView]
    var cameraGlideSeconds: Double { 0.15 }

    private let trees: GPUBuffer<SIMD2<Int32>>
    private let width: Int
    private let height: Int
    private let pipeline: any MTLComputePipelineState
    /// Part 1 (grid-aligned) and part 2 (any rotation).
    private let sweeps: [Day03Sweep]
    private let buffers:
        [(squares: GPUBuffer<SIMD4<Int32>>, offsets: GPUBuffer<UInt32>, corners: GPUBuffer<UInt32>)]
    /// Squares the bead ranges have room for: the most that are on screen at once in either part.
    private let beadSquares: Int
    private let mainCount: Int
    private let mapRadius: Float

    nonisolated init(solution: Day03) throws {
        trees = solution.trees
        (width, height) = (solution.width, solution.height)
        let gpu = solution.gpu

        pipeline = try gpu.kernel("day03_instances")
        let sweeps = Self.makeSweeps(solution: solution)

        self.sweeps = sweeps
        buffers = sweeps.map { Self.packSweep($0, gpu: gpu) }

        beadSquares = max(
            sweeps.flatMap { sweep in (0..<sweep.groupCount).map(sweep.pairCount) }.max() ?? 0,
            1
        )

        let treeCount = solution.trees.count
        let beads = beadSquares * 4 * Int(DAY03_BEADS)

        mainCount = 1 + 2 * treeCount + beads
        let miniCount = 1 + treeCount + beads + 4

        instances = gpu.buffer(
            count: mainCount + miniCount + Int(DAY03_BOARD_COUNT),
            of: AoCInstance.self,
            label: "forest"
        )

        let size = SIMD2(Float(max(width, 1)), Float(max(height, 1)))

        mapRadius = simd_length(size) * 0.5
        bounds = SceneBounds(min: SIMD3(-0.5, 0, -0.5), max: SIMD3(size.x - 0.5, 2, size.y - 0.5))
        sideViews = Self.makeSideViews(size: size, mainCount: mainCount, miniCount: miniCount)
    }

    nonisolated private static func makeSweeps(solution: Day03) -> [Day03Sweep] {
        let treePoints = solution.trees.array

        let all = Day03Sweep.allSquares(
            trees: treePoints,
            grid: solution.grid.array,
            width: solution.width,
            height: solution.height
        )

        return [
            Day03Sweep(
                squares: all.filter { $0.w == 0 },
                rotated: false,
                trees: treePoints,
                width: solution.width,
                height: solution.height
            ),
            Day03Sweep(
                squares: all,
                rotated: true,
                trees: treePoints,
                width: solution.width,
                height: solution.height
            ),
        ]
    }

    nonisolated private static func packSweep(
        _ sweep: Day03Sweep,
        gpu: GPU
    ) -> (squares: GPUBuffer<SIMD4<Int32>>, offsets: GPUBuffer<UInt32>, corners: GPUBuffer<UInt32>)
    {
        // Metal buffers can't be empty; the kernel never reads past the counts it is given.
        (
            gpu.buffer(sweep.squares.isEmpty ? [.zero] : sweep.squares, label: "squares"),
            gpu.buffer(sweep.offsets, label: "corner offsets"),
            gpu.buffer(sweep.corners.isEmpty ? [0] : sweep.corners, label: "corners")
        )
    }

    nonisolated private static func makeSideViews(
        size: SIMD2<Float>,
        mainCount: Int,
        miniCount: Int
    ) -> [SideView] {
        [
            SideView(
                rect: ViewRect(x: 0.6, y: 0.13, width: 0.4, height: 0.87),
                bounds: SceneBounds(
                    min: SIMD3(-1.5, 0, -1.5),
                    max: SIMD3(size.x + 0.5, 1, size.y + 0.5)
                ),
                view: CameraView(yaw: 0, pitch: 1.5, distanceScale: 1.02),
                range: mainCount..<(mainCount + miniCount)
            ),
            SideView(
                rect: ViewRect(x: 0, y: 0, width: 1, height: 0.13),
                bounds: SceneBounds(min: SIMD3(-57, -6.5, -1), max: SIMD3(57, 6.5, 1)),
                view: CameraView(yaw: 0, pitch: 0),
                range: (mainCount + miniCount)..<(mainCount + miniCount + Int(DAY03_BOARD_COUNT))
            ),
        ]
    }

    // MARK: Timeline

    /// One size per step: about a minute for part 1's few sizes, faster for part 2's many.
    func preferredStepsPerSecond(part: Int) -> Double {
        part == 1 ? 1.2 : max(1.2, Double(sweep(part).groupCount) / 120)
    }

    /// Steps of the finale after the last size: zooming out over the whole map for ~4 s.
    private func finaleSteps(part: Int) -> Int {
        max(1, Int((preferredStepsPerSecond(part: part) * 4).rounded()))
    }

    func stepCount(part: Int) -> Int {
        sweep(part).groupCount + finaleSteps(part: part)
    }

    func chapters(part: Int) -> [Chapter] {
        let groups = sweep(part).groupCount
        let speed = preferredStepsPerSecond(part: part)
        let intro = min(3, groups)

        return [Chapter(.intro, start: 0, stepsPerSecond: 0.6)]
            + (intro < groups ? [Chapter(.main, start: intro, stepsPerSecond: speed)] : [])
            + [Chapter(.ending, start: groups, stepsPerSecond: speed)]
    }

    private func sweep(_ part: Int) -> Day03Sweep { sweeps[part == 2 ? 1 : 0] }

    // MARK: Camera

    /// Smoothstep-eased fraction of the way `x` is through [from, to].
    private static func smooth(_ x: Float, from: Float, to: Float) -> Float {
        let t = min(max((x - from) / (to - from), 0), 1)

        return t * t * (3 - 2 * t)
    }

    /// Where the close-up looks for group `group`: its focus square with some forest around it; the
    /// whole map past the last group.
    private func shot(of group: Int, part: Int) -> (center: SIMD2<Float>, radius: Float) {
        let sweep = sweep(part)

        guard (0..<sweep.groupCount).contains(group) else {
            return (SIMD2(Float(width), Float(height)) * 0.5 - 0.5, mapRadius)
        }

        let s = sweep.squares[sweep.focus[group]]

        return (Day03Sweep.center(s), max(simd_length(SIMD2(Float(s.z), Float(s.w))) * 1.1, 7))
    }

    /// The close-up stays on one square of the size being drawn, then flies on to the next size's
    /// once they count, pulling back a little on long flights; in the finale, out to the whole map.
    private func framing(
        step: Int,
        progress: Float,
        part: Int
    ) -> (center: SIMD2<Float>, radius: Float) {
        let groups = sweep(part).groupCount
        let (from, to, blend): (Int, Int, Float)

        if step < groups {
            (from, to, blend) = (
                step, min(step + 1, groups - 1), Self.smooth(progress, from: Self.countAt, to: 1)
            )
        } else {
            let finale = (Float(step - groups) + progress) / Float(finaleSteps(part: part))

            (from, to, blend) = (groups - 1, groups, Self.smooth(finale, from: 0, to: 0.6))
        }

        let a = shot(of: from, part: part)
        let b = shot(of: to, part: part)
        let flight =
            step < groups
            ? min(simd_distance(a.center, b.center) * 0.3, mapRadius * 0.4) * sin(blend * .pi) : 0

        return (
            a.center + (b.center - a.center) * blend,
            a.radius + (b.radius - a.radius) * blend + flight
        )
    }

    func cameraFocus(step: Int, progress: Float, part: Int) -> SIMD3<Float>? {
        let center = framing(step: step, progress: progress, part: part).center

        return SIMD3(center.x, 1, center.y)
    }

    func cameraRadius(step: Int, progress: Float, part: Int) -> Float? {
        framing(step: step, progress: progress, part: part).radius
    }

    // MARK: Frame

    /// Age of the score's last increment in pop durations (>= 1: settled).
    nonisolated static func scoreAge(
        step: Int,
        progress: Float,
        groups: Int,
        score: Int,
        speed: Double
    ) -> Float {
        guard score > 0 else {
            return 2
        }

        let counted = step < groups && progress >= Self.countAt
        let lastCount = counted ? Double(step) : Double(min(step - 1, groups - 1))
        let sinceCount = Double(step) + Double(progress) - (lastCount + Double(Self.countAt))

        return Float(sinceCount / (Self.popSeconds * speed))
    }

    func update(_ frame: FrameContext) throws {
        let part = frame.part == 2 ? 2 : 1
        let params = makeParams(frame: frame, part: part, sweep: sweep(part))
        let buffers = buffers[part - 1]

        try frame.gpu.encode(into: frame.commandBuffer) { encoder in
            encoder.dispatch(
                pipeline,
                count: instances.count,
                .buffer(trees),
                .buffer(buffers.squares),
                .buffer(buffers.offsets),
                .buffer(buffers.corners),
                .buffer(instances),
                .value(params)
            )
        }
    }

    private func makeParams(frame: FrameContext, part: Int, sweep: Day03Sweep) -> Day03VizParams {
        let groups = sweep.groupCount
        let (step, progress) = (frame.step, frame.progress)
        let drawing = step < groups
        let group = min(step, groups)
        let counted = drawing && progress >= Self.countAt
        let score = drawing ? sweep.groupStarts[group + (counted ? 1 : 0)] : sweep.squares.count

        // The pop lasts a fixed time whatever the speed, and softens when sizes come faster than that.
        let speed = max(frame.stepsPerSecond, 0.01)

        let scoreAge = Self.scoreAge(
            step: step,
            progress: progress,
            groups: groups,
            score: score,
            speed: speed
        )

        let scorePop = Float(min(1, 3 / max(0.75, Self.popSeconds * speed)))
        let framing = framing(step: step, progress: progress, part: part)
        let finale =
            drawing ? 0 : min((Float(step - groups) + progress) / Float(finaleSteps(part: part)), 1)

        return Day03VizParams(
            view: Day03VizView(
                center: framing.center,
                halfSize: SIMD2(framing.radius * 1.2, framing.radius * 1.05)
            ),
            map: Day03VizMap(
                treeCount: UInt32(trees.count),
                width: Int32(width),
                height: Int32(height),
                beadSquares: UInt32(beadSquares)
            ),
            sweep: Day03VizSweep(
                previousStart: UInt32(sweep.groupStarts[max(group - 1, 0)]),
                groupStart: UInt32(sweep.groupStarts[group]),
                groupEnd: UInt32(drawing ? sweep.groupStarts[group + 1] : sweep.squares.count),
                flags: drawing ? DAY03_SWEEP_DRAWING : 0,
                progress: progress,
                sizeAge: Float(Double(progress) / (1.2 * speed)),
                size: UInt32(drawing ? sweep.groupSizes[group] : 0),
                finale: finale
            ),
            hud: Day03VizHud(
                score: UInt32(score),
                scoreAge: scoreAge,
                scorePop: scorePop,
                time: frame.time,
                part: UInt32(part),
                pad: 0
            )
        )
    }

    func caption(step: Int, part: Int) -> String {
        let sweep = sweep(part)

        guard step < sweep.groupCount else {
            return part == 1
                ? "\(sweep.squares.count) grid-aligned squares"
                : "\(sweep.squares.count) squares at any angle"
        }

        let range = sweep.groupStarts[step]..<sweep.groupStarts[step + 1]
        let count = range.count
        let size = part == 1 ? "side \(sweep.groupSizes[step])" : "area \(sweep.groupSizes[step])"
        let edgeDetail: String

        if part == 2 {
            var edges: [SIMD2<Int32>] = []

            for s in sweep.squares[range] {
                let edge = SIMD2(s.z, s.w)

                if !edges.contains(edge) {
                    edges.append(edge)
                }
            }

            edgeDetail =
                edges.count == 1
                ? " (edge \(edges[0].x), \(edges[0].y))"
                : " (edges \(edges.map { "(\($0.x), \($0.y))" }.joined(separator: ", ")))"
        } else {
            edgeDetail = ""
        }

        return "\(size)\(edgeDetail): \(count) square\(count == 1 ? "" : "s")"
            + " · \(sweep.groupStarts[step + 1]) of \(sweep.squares.count) · size \(step + 1) of \(sweep.groupCount)"
    }
}
