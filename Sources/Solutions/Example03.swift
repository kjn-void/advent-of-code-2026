import AoCKit
import AoCShared
import Metal

/// Example 3 — AoC 2022 day 17, "Pyroclastic Flow".
///
/// Five Tetris-like rock shapes fall in repeating order down a 7-wide chamber while hot gas jets
/// (`<` / `>`) push them sideways before every 1-unit drop. Part 1 asks for the tower height after
/// 2,022 rocks; Part 2 asks for the height after 1,000,000,000,000 rocks.
///
/// Each chamber row fits in 7 bits (`UInt8`) and all four rows of a rock pack into one `UInt32`, so
/// wall checks, horizontal pushes, and rock-vs-tower collision tests are single bitwise operations.
/// Both parts run in one GPU kernel, `example03_height`: one thread simulates the rocks and detects
/// an exact cycle using `(rockType, jetIndex, contour)`, where the contour is the top of the tower
/// down to where open air flood-filled from above is sealed off (see
/// `PyroclasticSim.CycleDetector`, the visualization's CPU twin, for why that stays exact when the
/// tower never seals).
public final class Example03: Solution, Sendable {
    public static let id = PuzzleID.example(3, year: 2022, day: 17)
    public static let title = "Pyroclastic Flow"
    public static let exampleInput: String? = ">>><<><>><<<>><>>><<<>>><<<><<<>><>><<>>\n"

    public static func algorithm(part: PuzzlePart) -> String? {
        let rocks = part == .one ? "2,022" : "1,000,000,000,000"

        return """
            **Drop \(rocks) rocks, pushed sideways by the jets, and report the tower height.**

            • **Bitboards:** a chamber row is 7 bits, and a rock's four rows pack into one \
            `UInt32`. Checking the walls, pushing sideways and testing a collision with the \
            tower are each a single shift or AND.
            • **One GPU thread:** every rock lands on the tower the one before it left, so the \
            simulation is strictly sequential. A single GPU thread runs it, cycle detection \
            included, and writes the final height.
            """
                + (part == .one
                    ? """

                    Part 1 runs the same kernel with a target of 2,022 rocks; it may still stop \
                    early on a cycle and extrapolate.
                    """
                    : """

                    • **Cycle detection:** after each rock settles, record the state \
                    (rock type, jet index, top of the tower) in a hash table in GPU memory, \
                    with the contour stored beside it so a match is exact, not just a hash \
                    collision. The top of the tower is the shape \
                    down to where air poured in from above can no longer reach, which keeps the \
                    state exact even when the tower never seals off.
                    • When a state repeats, the stretch in between repeats forever: \
                    height = height before the cycle + number of full cycles × height per cycle \
                    + the height of the leftover rocks.

                    Cost: a few thousand simulated rocks, then arithmetic.
                    """)
    }

    static let part1Rocks: UInt64 = 2022
    static let part2Rocks: UInt64 = 1_000_000_000_000

    let gpu: GPU
    /// Gas jet directions: `-1` for `<`, `+1` for `>`.
    let jets: [Int8]
    private let jetBuffer: GPUBuffer<Int8>
    /// Simulation scratch for the longest run (`maxRocksWithoutCycle` rocks), shared by every
    /// target: allocated once here, only the hash table needs clearing per call.
    private let scratch: HeightScratch
    private let answer: GPUBuffer<Example03Answer>
    private let simulate: any MTLComputePipelineState

    public init(input: Input, gpu: GPU) throws {
        self.gpu = gpu
        var jets: [Int8] = []

        jets.reserveCapacity(input.text.utf8.count)

        for byte in input.text.utf8 {
            switch byte {
            case UInt8(ascii: "<"): jets.append(-1)
            case UInt8(ascii: ">"): jets.append(1)

            case UInt8(ascii: " "), UInt8(ascii: "\t"), UInt8(ascii: "\n"), UInt8(ascii: "\r"):
                break

            default:
                throw SolutionError.malformedInput(
                    "unexpected '\(Character(Unicode.Scalar(byte)))' in jet pattern"
                )
            }
        }

        guard !jets.isEmpty else {
            throw SolutionError.malformedInput("empty jet pattern")
        }

        self.jets = jets
        jetBuffer = gpu.buffer(jets, label: "jets")
        let capacity = PyroclasticSim.maxRocksWithoutCycle

        scratch = HeightScratch(
            capacity: capacity,
            slots: Self.tableSlots(rocks: capacity),
            gpu: gpu
        )

        answer = gpu.buffer(count: 1, of: Example03Answer.self, label: "answer")
        simulate = try gpu.kernel("example03_height")
    }

    public func part1() throws -> String { "\(try height(after: Self.part1Rocks))" }

    public func part2() throws -> String { "\(try height(after: Self.part2Rocks))" }

    private struct HeightScratch {
        let chamber: GPUBuffer<UInt8>
        let heights: GPUBuffer<UInt32>
        let lowest: GPUBuffer<Int32>
        let keys: GPUBuffer<Example03Key>
        let contours: GPUBuffer<UInt8>
        let table: GPUBuffer<UInt32>

        init(capacity: Int, slots: Int, gpu: GPU) {
            let rows = Int(EXAMPLE03_CONTOUR_ROWS)

            chamber = gpu.buffer(
                uninitializedCount: 4 * capacity + 8,
                of: UInt8.self,
                label: "chamber"
            )

            heights = gpu.buffer(
                uninitializedCount: capacity + 1,
                of: UInt32.self,
                label: "heights"
            )

            lowest = gpu.buffer(uninitializedCount: capacity, of: Int32.self, label: "lowest")

            keys = gpu.buffer(
                uninitializedCount: capacity + 1,
                of: Example03Key.self,
                label: "keys"
            )

            contours = gpu.buffer(
                uninitializedCount: (capacity + 1) * rows,
                of: UInt8.self,
                label: "contours"
            )

            table = gpu.buffer(count: slots, of: UInt32.self, label: "table")
        }
    }

    /// Hash table size for `rocks` keys: a power of two at least twice as large, minimum 16.
    private static func tableSlots(rocks: Int) -> Int {
        max(1 << (Int.bitWidth - (2 * rocks).leadingZeroBitCount), 16)
    }

    /// Exact tower height after `target` rocks, computed entirely by `example03_height`.
    func height(after target: UInt64) throws -> UInt64 {
        let limit = PyroclasticSim.maxRocksWithoutCycle
        // The kernel stops at `target` or `limit` rocks, whichever comes first.
        // Size the table for this target's run so short runs only clear (and probe) a small one.
        let slots = Self.tableSlots(rocks: Int(min(target, UInt64(limit))))

        scratch.table.clear(first: slots)

        let params = Example03Params(
            jetCount: UInt32(jets.count),
            maxRocks: UInt32(limit),
            tableMask: UInt32(slots - 1),
            padding: 0,
            target: target
        )

        try gpu.run("Example03") { encoder in
            encoder.dispatch(
                simulate,
                count: 1,
                .buffer(jetBuffer),
                .buffer(scratch.chamber),
                .buffer(scratch.heights),
                .buffer(scratch.lowest),
                .buffer(scratch.keys),
                .buffer(scratch.contours),
                .buffer(scratch.table),
                .buffer(answer),
                .value(params)
            )
        }

        guard answer[0].status == 0 else {
            throw SolutionError.malformedInput("no repeating tower state within \(limit) rocks")
        }

        return answer[0].height
    }
}

// MARK: - Recording for the visualization

/// CPU twin of `example03_height` that records every rock and fall step for the scene. The
/// answers come from the GPU kernel; this only produces drawing data.

/// Bitboard rock shapes packed bottom-to-top in 4 bytes of a `UInt32` (bit `c` = column `c`,
/// 0 = left wall, 6 = right wall) at their initial spawn column `x = 2`.
enum PyroclasticSim {
    struct Shape {
        let mask: UInt32
        let height: Int
        let cells: [(dx: Int, dy: Int)]
    }

    // Order: -, +, J, |, o.
    static let shapes: [Shape] = [
        Shape(mask: 0x00_00_00_3C, height: 1, cells: [(0, 0), (1, 0), (2, 0), (3, 0)]),
        Shape(mask: 0x00_08_1C_08, height: 3, cells: [(1, 0), (0, 1), (1, 1), (2, 1), (1, 2)]),
        Shape(mask: 0x00_10_10_1C, height: 3, cells: [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)]),
        Shape(mask: 0x04_04_04_04, height: 4, cells: [(0, 0), (0, 1), (0, 2), (0, 3)]),
        Shape(mask: 0x00_00_0C_0C, height: 2, cells: [(0, 0), (1, 0), (0, 1), (1, 1)]),
    ]

    struct CycleKey: Hashable {
        let rockType: UInt8
        let jetIndex: UInt32
        let contour: [UInt8]
    }

    /// Most chamber rows a cycle key holds. Real inputs seal the tower far above this; patterns that
    /// never seal it (every jet blowing one way leaves a column open down to the floor) are cut here.
    static let contourRows = Int(EXAMPLE03_CONTOUR_ROWS)
    /// Rocks to simulate before giving up on finding a cycle. The key space is finite, so a cycle
    /// always exists, but a pathological jet pattern could take unreasonably long to reach it.
    static let maxRocksWithoutCycle = 200_000

    /// Finds the first exact repeat of the chamber state.
    ///
    /// The key is (next rock, jet index, top rows down to where the open air is sealed off, at most
    /// `contourRows` of them). A repeat only counts if no rock in between inspected a row below the
    /// key's rows. Then the next period's rocks meet exactly the same rows and repeat it move for move,
    /// and by induction so does every period after it. That keeps truncated keys exact, not just
    /// likely.
    struct CycleDetector {
        /// Tower height after each rock; `heights[0] == 0`.
        private(set) var heights = [0]
        /// Lowest chamber row each rock inspected (-1: it reached the floor).
        private var lowest: [Int] = []
        private var seen: [CycleKey: Int] = [:]

        /// Call after every rock settles. Returns `(start, length)`: the state after rock `start`
        /// repeats after rock `start + length`, forever.
        mutating func observe(
            rocks: Int,
            jetIndex: Int,
            chamber: [UInt8],
            lowestRow: Int
        ) throws -> (start: Int, length: Int)? {
            heights.append(chamber.count)
            lowest.append(lowestRow)

            let key = CycleKey(
                rockType: UInt8(rocks % shapes.count),
                jetIndex: UInt32(jetIndex),
                contour: reachableContour(chamber)
            )

            if let previous = seen[key] {
                let keyBottom = heights[previous] - key.contour.count

                if (lowest[previous..<rocks].min() ?? 0) >= keyBottom {
                    return (previous, rocks - previous)
                }
            }

            seen[key] = rocks

            guard rocks < maxRocksWithoutCycle else {
                throw SolutionError.malformedInput(
                    "no repeating tower state within \(maxRocksWithoutCycle) rocks"
                )
            }

            return nil
        }
    }

    struct CycleInfo {
        let cycleStart: Int
        let cycleLength: Int
        let cycleHeight: UInt64
    }

    struct Recording {
        let rows: Int
        let cells: [Example03Cell]
        let rocks: [Example03RockInfo]
        let fallSteps: [Example03FallStep]
        let cycle: CycleInfo
        let part2Height: UInt64
    }

    /// Simulates enough rocks to record both Part 1 (`2022` rocks) and Part 2's visualization
    /// (prefix + Cycle 1 + Cycle 2 + remainder rocks).
    static func record(jets: [Int8], part1Rocks: Int, part2Target: UInt64) throws -> Recording {
        var state = RecordState()
        var detector = CycleDetector()
        var detectedCycle: CycleInfo?
        var targetToRecord = part1Rocks
        var jetIndex = 0

        while state.rocks.count < targetToRecord || detectedCycle == nil {
            let shapeIndex = state.rocks.count % shapes.count

            let drop = dropRecordedRock(
                shape: shapes[shapeIndex],
                jets: jets,
                jetIndex: &jetIndex,
                chamber: state.chamber,
                fallSteps: &state.fallSteps
            )

            state.settle(drop, shapeIndex: shapeIndex)

            if detectedCycle == nil,
                let found = try detector.observe(
                    rocks: state.rocks.count,
                    jetIndex: jetIndex,
                    chamber: state.chamber,
                    lowestRow: drop.y - 1
                )
            {
                let cycleHeight = UInt64(state.chamber.count - detector.heights[found.start])

                detectedCycle = CycleInfo(
                    cycleStart: found.start,
                    cycleLength: found.length,
                    cycleHeight: cycleHeight
                )

                let remainder = Int((part2Target - UInt64(found.start)) % UInt64(found.length))

                targetToRecord = max(part1Rocks, found.start + 2 * found.length + remainder)
            }
        }

        guard let cycle = detectedCycle else {
            throw SolutionError.malformedInput("no repeating tower state")
        }

        return Recording(
            rows: state.chamber.count,
            cells: state.cells,
            rocks: state.rocks,
            fallSteps: state.fallSteps,
            cycle: cycle,
            part2Height: projectedHeight(rocks: state.rocks, cycle: cycle, target: part2Target)
        )
    }

    private struct RecordState {
        var chamber: [UInt8] = []
        var cells: [Example03Cell] = []
        var rocks: [Example03RockInfo] = []
        var fallSteps: [Example03FallStep] = []

        mutating func settle(_ drop: DroppedRock, shapeIndex: Int) {
            let rockIndex = rocks.count
            let shape = PyroclasticSim.shapes[shapeIndex]

            PyroclasticSim.settle(
                mask: drop.mask,
                shapeHeight: shape.height,
                at: drop.y,
                into: &chamber
            )

            while cells.count < chamber.count * Int(EXAMPLE03_WIDTH) {
                cells.append(Example03Cell(rockIndex: EXAMPLE03_NONE, shape: 0))
            }

            for offset in shape.cells {
                let idx = (drop.y + offset.dy) * Int(EXAMPLE03_WIDTH) + (drop.x + offset.dx)

                cells[idx] = Example03Cell(rockIndex: UInt32(rockIndex), shape: UInt32(shapeIndex))
            }

            rocks.append(
                Example03RockInfo(
                    shape: UInt32(shapeIndex),
                    finalX: UInt32(drop.x),
                    finalY: UInt32(drop.y),
                    towerHeight: UInt32(chamber.count),
                    fallOffset: UInt32(drop.fallOffset),
                    fallCount: UInt32(fallSteps.count - drop.fallOffset)
                )
            )
        }
    }

    private static func projectedHeight(
        rocks: [Example03RockInfo],
        cycle: CycleInfo,
        target: UInt64
    ) -> UInt64 {
        // Tower height after each recorded rock (the detector stops tracking once it found the cycle).
        let heights = [0] + rocks.map { Int($0.towerHeight) }
        let remaining = target - UInt64(cycle.cycleStart)
        let fullCycles = remaining / UInt64(cycle.cycleLength)
        let remainder = Int(remaining % UInt64(cycle.cycleLength))

        return UInt64(heights[cycle.cycleStart + remainder]) + fullCycles * cycle.cycleHeight
    }

    private struct DroppedRock {
        let x: Int
        let y: Int
        let mask: UInt32
        let fallOffset: Int
    }

    private static func dropRecordedRock(
        shape: Shape,
        jets: [Int8],
        jetIndex: inout Int,
        chamber: [UInt8],
        fallSteps: inout [Example03FallStep]
    ) -> DroppedRock {
        let jetCount = jets.count
        var mask = shape.mask
        var x = 2
        var y = chamber.count + 3
        let fallOffset = fallSteps.count

        while true {
            let dir = jets[jetIndex]

            jetIndex += 1

            if jetIndex == jetCount {
                jetIndex = 0
            }

            let window = windowMask(chamber, at: y)
            var blocked: UInt32 = 1

            if dir < 0 {
                if (mask & 0x0101_0101) == 0, ((mask >> 1) & window) == 0 {
                    mask >>= 1
                    x -= 1
                    blocked = 0
                }
            } else if (mask & 0x4040_4040) == 0, ((mask << 1) & window) == 0 {
                mask <<= 1
                x += 1
                blocked = 0
            }

            fallSteps.append(
                Example03FallStep(
                    xAfterJet: Int32(x),
                    yBeforeDrop: Int32(y),
                    jetDir: Int32(dir),
                    blocked: blocked
                )
            )

            if y == 0 || (mask & windowMask(chamber, at: y - 1)) != 0 {
                return DroppedRock(x: x, y: y, mask: mask, fallOffset: fallOffset)
            }

            y -= 1
        }
    }

    @inline(__always)
    private static func windowMask(_ chamber: [UInt8], at y: Int) -> UInt32 {
        let count = chamber.count

        guard y < count else {
            return 0
        }

        var mask = UInt32(chamber[y])

        if y + 1 < count {
            mask |= UInt32(chamber[y + 1]) << 8
        }

        if y + 2 < count {
            mask |= UInt32(chamber[y + 2]) << 16
        }

        if y + 3 < count {
            mask |= UInt32(chamber[y + 3]) << 24
        }

        return mask
    }

    @inline(__always)
    private static func settle(
        mask: UInt32,
        shapeHeight: Int,
        at y: Int,
        into chamber: inout [UInt8]
    ) {
        let top = y + shapeHeight

        if chamber.count < top {
            chamber.append(contentsOf: repeatElement(0, count: top - chamber.count))
        }

        for row in 0..<shapeHeight {
            chamber[y + row] |= UInt8((mask >> (row * 8)) & 0x7F)
        }
    }

    /// Top rows of the tower, down to the row where open air flood-filled from above (down and
    /// sideways, the only ways a rock moves) is sealed off, or `contourRows` rows if it never is.
    /// `CycleDetector` checks that no rock looked below them, which keeps the cycle exact.
    private static func reachableContour(_ chamber: [UInt8]) -> [UInt8] {
        var contour: [UInt8] = []
        var air: UInt8 = 0x7F

        for y in stride(from: chamber.count - 1, through: 0, by: -1) {
            let row = chamber[y]

            contour.append(row)
            let open = ~row & 0x7F

            air &= open

            while true {
                let expanded = (air | ((air << 1) & 0x7F) | (air >> 1)) & open

                if expanded == air {
                    break
                }

                air = expanded
            }

            if air == 0 || contour.count == contourRows {
                break
            }
        }

        return contour
    }
}
