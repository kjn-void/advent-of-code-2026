import AoCKit
import AoCShared

/// Day 10's input, laid out in the flat arrays the kernels read.
struct Day10Layout {
    /// One region as parsed: `DAY10_CRYSTAL`, `DAY10_PATH` or `DAY10_SHELTER` per cell, row-major,
    /// plus where the robots and shelters are.
    struct Block {
        var width = 0
        var height = 0
        var cells: [UInt8] = []
        var robots: [Int] = []
        var shelters: [Int] = []
    }

    var cells: [UInt8] = []
    /// Per cell and move (4 entries per cell, `aoc::kDirs4` order), the destination cell in its
    /// region (or itself when blocked by a wall or edge).
    var stepTo: [UInt16] = []
    var regions: [Day10Region] = []
    var robots: [Day10Robot] = []
    var shelters: [UInt32] = []
    var pairs: [Day10Pair] = []
    /// Entries of all pair tables together.
    var tableSize = 0
    var largestPairStates = 0
    var distanceCount = 0
    var subsetCount = 0
    var mostRobots = 0

    init(_ text: String) throws {
        let blocks = try Self.parse(text)
        guard !blocks.isEmpty else {
            throw SolutionError.malformedInput("no regions")
        }
        for (index, block) in blocks.enumerated() {
            try add(block, index: index)
        }
    }

    private mutating func add(_ block: Block, index: Int) throws {
        let cellCount = block.width * block.height
        guard block.shelters.count <= Int(DAY10_MAX_SHELTERS) else {
            throw SolutionError.malformedInput(
                "region \(index + 1) has more than \(DAY10_MAX_SHELTERS) shelters"
            )
        }
        guard block.robots.count <= block.shelters.count else {
            throw SolutionError.malformedInput("region \(index + 1) has too few shelters")
        }
        guard block.robots.count <= Int(DAY10_MAX_ROBOTS), cellCount <= Int(UInt16.max) else {
            throw SolutionError.malformedInput("region \(index + 1) is too large")
        }

        let openCount = block.cells.count { $0 != UInt8(DAY10_CRYSTAL) }
        let pairOffset = tableSize
        try addPairs(block, index: index, openCount: openCount)
        appendSteps(block)

        regions.append(
            Day10Region(
                cellOffset: UInt32(cells.count),
                width: UInt32(block.width),
                height: UInt32(block.height),
                robotOffset: UInt32(robots.count),
                robotCount: UInt32(block.robots.count),
                shelterOffset: UInt32(shelters.count),
                shelterCount: UInt32(block.shelters.count),
                subsetOffset: UInt32(subsetCount),
                openCount: UInt32(openCount),
                pairOffset: UInt32(pairOffset)
            )
        )
        for cell in block.robots {
            robots.append(
                Day10Robot(
                    region: UInt32(index),
                    cell: UInt32(cell),
                    distanceOffset: UInt32(distanceCount),
                    pad: 0
                )
            )
            distanceCount += cellCount
        }
        shelters += block.shelters.map(UInt32.init)
        cells += block.cells
        subsetCount += 1 << block.shelters.count
        mostRobots = max(mostRobots, block.robots.count)
    }

    /// Precomputes the 4-way movement table (`right, down, left, up`, matching `aoc::kDirs4`) for
    /// one region so kernels avoid integer division and modulo in inner loops.
    private mutating func appendSteps(_ block: Block) {
        let (width, height) = (block.width, block.height)
        stepTo.reserveCapacity(stepTo.count + width * height * 4)
        for row in 0..<height {
            for col in 0..<width {
                let cell = row * width + col
                let dests = [
                    col + 1 < width ? cell + 1 : cell,
                    row + 1 < height ? cell + width : cell,
                    col > 0 ? cell - 1 : cell,
                    row > 0 ? cell - width : cell,
                ]
                for next in dests {
                    let blocked = block.cells[next] == UInt8(DAY10_CRYSTAL)
                    stepTo.append(UInt16(blocked ? cell : next))
                }
            }
        }
    }

    /// One pair table per two robots of the region, in the order `day10_broadcast` reads them.
    private mutating func addPairs(_ block: Block, index: Int, openCount: Int) throws {
        let pairStates = openCount * openCount
        for first in block.robots.indices {
            for second in block.robots.indices where second > first {
                pairs.append(
                    Day10Pair(
                        region: UInt32(index),
                        first: UInt32(robots.count + first),
                        second: UInt32(robots.count + second),
                        tableOffset: UInt32(tableSize)
                    )
                )
                tableSize += pairStates
                largestPairStates = max(largestPairStates, pairStates)
            }
        }
        guard tableSize < Int(UInt32.max) else {
            throw SolutionError.malformedInput("the pair tables do not fit in 32-bit indices")
        }
    }

    static func parse(_ text: String) throws -> [Block] {
        var blocks: [Block] = []
        var block = Block()
        for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
            let row = line.utf8.last == UInt8(ascii: "\r") ? line.utf8.dropLast() : line.utf8[...]
            guard !row.isEmpty else {
                if block.height > 0 {
                    blocks.append(block)
                }
                block = Block()
                continue
            }
            if block.height == 0 {
                block.width = row.count
            } else if row.count != block.width {
                throw SolutionError.malformedInput("ragged region row '\(line)'")
            }
            for byte in row {
                try block.append(byte)
            }
            block.height += 1
        }
        if block.height > 0 {
            blocks.append(block)
        }
        return blocks
    }
}

extension Day10Layout.Block {
    mutating func append(_ byte: UInt8) throws {
        let cell = cells.count
        switch byte {
        case UInt8(ascii: "#"):
            cells.append(UInt8(DAY10_CRYSTAL))

        case UInt8(ascii: "."):
            cells.append(UInt8(DAY10_PATH))

        case UInt8(ascii: "@"):
            cells.append(UInt8(DAY10_PATH))
            robots.append(cell)

        case UInt8(ascii: "S"):
            cells.append(UInt8(DAY10_SHELTER))
            shelters.append(cell)

        default:
            throw SolutionError.malformedInput("unexpected '\(Character(Unicode.Scalar(byte)))'")
        }
    }
}
