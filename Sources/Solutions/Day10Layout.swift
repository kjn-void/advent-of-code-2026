import AoCKit
import AoCShared

/// Day 10's input, laid out in the flat arrays the kernels read.
struct Day10Layout {
    /// One region as parsed: `DAY10_CRYSTAL`, `DAY10_PATH` or `DAY10_SHELTER` per cell, row-major,
    /// plus where the robots and shelters are.
    struct ParsedRegion {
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
    var pairTableSize = 0
    var largestPairStates = 0
    var distanceCount = 0
    var subsetCount = 0
    var mostRobots = 0

    init(_ text: String) throws {
        let parsedRegions = try Self.parse(text)

        guard !parsedRegions.isEmpty else {
            throw SolutionError.malformedInput("no regions")
        }

        for (index, region) in parsedRegions.enumerated() {
            try add(region, index: index)
        }
    }

    private mutating func add(_ region: ParsedRegion, index: Int) throws {
        let cellCount = region.width * region.height

        guard region.shelters.count <= Int(DAY10_MAX_SHELTERS) else {
            throw SolutionError.malformedInput(
                "region \(index + 1) has more than \(DAY10_MAX_SHELTERS) shelters"
            )
        }

        guard region.robots.count <= region.shelters.count else {
            throw SolutionError.malformedInput("region \(index + 1) has too few shelters")
        }

        guard region.robots.count <= Int(DAY10_MAX_ROBOTS), cellCount <= Int(UInt16.max) else {
            throw SolutionError.malformedInput("region \(index + 1) is too large")
        }

        let openCount = region.cells.count { $0 != UInt8(DAY10_CRYSTAL) }
        let pairOffset = pairTableSize

        try addPairs(region, index: index, openCount: openCount)
        appendSteps(region)

        regions.append(
            Day10Region(
                cellOffset: UInt32(cells.count),
                width: UInt32(region.width),
                height: UInt32(region.height),
                robotOffset: UInt32(robots.count),
                robotCount: UInt32(region.robots.count),
                shelterOffset: UInt32(shelters.count),
                shelterCount: UInt32(region.shelters.count),
                subsetOffset: UInt32(subsetCount),
                openCount: UInt32(openCount),
                pairOffset: UInt32(pairOffset)
            )
        )

        for cell in region.robots {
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

        shelters += region.shelters.map(UInt32.init)
        cells += region.cells
        subsetCount += 1 << region.shelters.count
        mostRobots = max(mostRobots, region.robots.count)
    }

    /// Precomputes the 4-way movement table (`right, down, left, up`, matching `aoc::kDirs4`) for
    /// one region so kernels avoid integer division and modulo in inner loops.
    private mutating func appendSteps(_ region: ParsedRegion) {
        let (width, height) = (region.width, region.height)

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
                    let blocked = region.cells[next] == UInt8(DAY10_CRYSTAL)

                    stepTo.append(UInt16(blocked ? cell : next))
                }
            }
        }
    }

    /// One pair table per two robots of the region, in the order `day10_broadcast` reads them.
    private mutating func addPairs(_ region: ParsedRegion, index: Int, openCount: Int) throws {
        let pairStates = openCount * openCount

        for first in region.robots.indices {
            for second in region.robots.indices where second > first {
                pairs.append(
                    Day10Pair(
                        region: UInt32(index),
                        first: UInt32(robots.count + first),
                        second: UInt32(robots.count + second),
                        tableOffset: UInt32(pairTableSize)
                    )
                )

                pairTableSize += pairStates
                largestPairStates = max(largestPairStates, pairStates)
            }
        }

        guard pairTableSize < Int(UInt32.max) else {
            throw SolutionError.malformedInput("the pair tables do not fit in 32-bit indices")
        }
    }

    static func parse(_ text: String) throws -> [ParsedRegion] {
        var parsedRegions: [ParsedRegion] = []
        var region = ParsedRegion()

        for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
            let row = line.utf8.last == UInt8(ascii: "\r") ? line.utf8.dropLast() : line.utf8[...]

            guard !row.isEmpty else {
                if region.height > 0 {
                    parsedRegions.append(region)
                }

                region = ParsedRegion()
                continue
            }

            if region.height == 0 {
                region.width = row.count
            } else if row.count != region.width {
                throw SolutionError.malformedInput("ragged region row '\(line)'")
            }

            for byte in row {
                try region.append(byte)
            }

            region.height += 1
        }

        if region.height > 0 {
            parsedRegions.append(region)
        }

        return parsedRegions
    }
}

extension Day10Layout.ParsedRegion {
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
