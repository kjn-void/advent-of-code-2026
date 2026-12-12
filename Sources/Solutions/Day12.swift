import AoCKit
import AoCShared
import Metal

/// Day 12 — Unfathomable Workshop (https://adventofcode.com/2026/day/12)
///
/// The workshop is room T deployed recursively, expanded eight more times, then every room
/// deployed in mundane mode: about 6 * 10^12 cells on a side. The answer is the fewest steps from
/// its leftmost column to its rightmost.
///
/// Every mundane room has its doors in the middle of its walls, and in the input (and the
/// example) the doors off the middle of a block's side lead nowhere. So a block of any size is
/// four doors and a 4 x 4 table of steps between them, and one level's tables follow from the
/// level below. `day12_expand` builds them level by level and checks the side doors as it goes.
///
/// There is only one part. The second star is awarded for all the others.
public final class Day12: Solution, Sendable {
    public static let id = PuzzleID.day(12)
    public static let title = "Unfathomable Workshop"
    public static let exampleInput: String? = """
        Room "T":

        92tt9
        2929t
        TTt2T
        ttt29
        99t9t

        ##.##
        ##..#
        ..#..
        #...#
        ##.##

        Room "t":

        t9tt9
        9t2tt
        t9t9t
        tt22t
        9tt29

        ##.##
        ##..#
        ..#..
        #..##
        ##.##

        Room "9":

        92229
        ttt9t
        t2ttt
        t9t29
        9tt9t

        ##.##
        ###.#
        ..#..
        #.###
        ##.##

        Room "2":

        92299
        222t2
        222t2
        9t222
        29229

        ##.##
        #..##
        ..#..
        ##..#
        ##.##
        """

    public static func algorithm(part _: Int) -> String? {
        """
        **Shrink every block to its four doors, one level at a time.**

        • **Rooms** (`day12_rooms`): one GPU thread per room type and door runs a BFS through the \
        mundane diagram, giving a 4 x 4 table of steps between the doors.
        • **Blocks** (`day12_expand`): a block one level up is the recursive diagram's grid of \
        blocks. Its graph has a node per door; a block joins its own doors by its table, and facing \
        doors are one step apart. One threadgroup per room type runs Bellman-Ford from the four \
        middle doors in threadgroup memory, and nine dispatches build the levels in turn.
        • **Only the middle doors count.** Each level also labels the graph's components and fails \
        if a door off the middle of a block's side connects to any other door on the outside.
        • **The answer** (`day12_answer`) is the workshop's table entry from west to east.

        Cost: levels × room types × (19 × 19 × 4 doors) × Bellman-Ford rounds, whatever the size of \
        the workshop.
        """
    }

    /// Recursive expansions after the workshop's own recursive deployment.
    static let expansions = 8

    let gpu: GPU
    private let params: Day12Params
    private let levels: Int
    private let floors: GPUBuffer<UInt8>
    private let layouts: GPUBuffer<UInt8>
    private let walk: GPUBuffer<UInt32>
    private let evenLevels: GPUBuffer<UInt64>
    private let oddLevels: GPUBuffer<UInt64>
    private let status: GPUBuffer<UInt32>
    private let result: GPUBuffer<Day12Result>
    private let rooms: any MTLComputePipelineState
    private let expand: any MTLComputePipelineState
    private let answer: any MTLComputePipelineState

    public convenience init(input: Input, gpu: GPU) throws {
        try self.init(input: input, gpu: gpu, expansions: Self.expansions)
    }

    /// `expansions` recursive expansions after the first recursive deployment (the puzzle's 8).
    init(input: Input, gpu: GPU, expansions: Int) throws {
        guard expansions >= 0 else {
            throw SolutionError.malformedInput("negative number of expansions")
        }

        self.gpu = gpu
        let schematic = try Day12Schematic(input.text)
        let tables = schematic.typeCount * Int(DAY12_DOORS * DAY12_DOORS)
        let roomCells = schematic.roomSide * schematic.roomSide

        params = schematic.params
        levels = expansions + 1
        floors = gpu.buffer(schematic.floors, label: "floors")
        layouts = gpu.buffer(schematic.layouts, label: "layouts")

        walk = gpu.buffer(
            uninitializedCount: schematic.typeCount * Int(DAY12_DOORS) * roomCells * 2,
            of: UInt32.self,
            label: "walk"
        )

        evenLevels = gpu.buffer(uninitializedCount: tables, of: UInt64.self, label: "even levels")
        oddLevels = gpu.buffer(uninitializedCount: tables, of: UInt64.self, label: "odd levels")
        status = gpu.buffer(count: 1, of: UInt32.self, label: "status")
        result = gpu.buffer(count: 1, of: Day12Result.self, label: "result")
        rooms = try gpu.kernel("day12_rooms")
        expand = try gpu.kernel("day12_expand")
        answer = try gpu.kernel("day12_answer")
    }

    public func part1() throws -> String {
        status.clear()
        let typeCount = Int(params.typeCount)
        let workshopLevel = levels.isMultiple(of: 2) ? evenLevels : oddLevels

        try gpu.run("Day12 part 1") { encoder in
            encoder.dispatch(
                rooms,
                count: typeCount * Int(DAY12_DOORS),
                .buffer(floors),
                .buffer(walk),
                .buffer(evenLevels),
                .value(params)
            )

            for level in 1...levels {
                let (inner, outer) =
                    level % 2 == 1 ? (evenLevels, oddLevels) : (oddLevels, evenLevels)

                encoder.dispatch(
                    expand,
                    count: typeCount * expand.maxTotalThreadsPerThreadgroup,
                    .buffer(layouts),
                    .buffer(inner),
                    .buffer(outer),
                    .buffer(status),
                    .value(params)
                )
            }

            encoder.dispatch(
                answer,
                count: 1,
                .buffer(workshopLevel),
                .buffer(status),
                .buffer(result),
                .value(params)
            )
        }

        let fewest = result[0]

        if fewest.status & DAY12_SIDE_DOOR != 0 {
            throw SolutionError.malformedInput(
                "a door off the middle of a block's side leads somewhere"
            )
        }

        if fewest.status & DAY12_NO_PATH != 0 {
            throw SolutionError.malformedInput("the receiving department cannot be reached")
        }

        return "\(fewest.steps)"
    }

    /// Day 12 has no part 2: its star is awarded for solving every other puzzle.
    public func part2() throws -> String {
        throw SolutionError.notImplemented
    }
}

/// The schematic, checked and flattened into what the kernels read.
struct Day12Schematic {
    /// Side of every recursive diagram.
    let templateSide: Int
    /// Side of every mundane diagram.
    let roomSide: Int
    /// Index of the room the workshop is one recursive deployment of ("T").
    let workshop: Int
    /// Room type index of every cell of every recursive diagram, type after type.
    let layouts: [UInt8]
    /// 1 for empty space, 0 for wall, of every mundane diagram, type after type.
    let floors: [UInt8]
    let typeCount: Int
    /// What the schematic calls each room type.
    let names: [Character]

    private struct Room {
        let name: Character
        let layout: [Substring]
        let floor: [Substring]
    }

    init(_ text: String) throws {
        let rooms = try Self.rooms(in: text)
        let names = Dictionary(rooms.enumerated().map { ($1.name, $0) }) { first, _ in first }

        guard names.count == rooms.count else {
            throw SolutionError.malformedInput("two rooms share a name")
        }

        guard let workshop = names["T"] else {
            throw SolutionError.malformedInput("no room T to build the workshop from")
        }

        guard rooms.count <= Int(DAY12_MAX_TYPES) else {
            throw SolutionError.malformedInput("more than \(DAY12_MAX_TYPES) room types")
        }

        templateSide = try Self.side(
            of: rooms.map(\.layout),
            limit: Int(DAY12_MAX_TEMPLATE_SIDE),
            what: "recursive"
        )

        roomSide = try Self.side(
            of: rooms.map(\.floor),
            limit: Int(DAY12_MAX_ROOM_SIDE),
            what: "mundane"
        )

        self.workshop = workshop
        typeCount = rooms.count
        self.names = rooms.map(\.name)
        layouts = try rooms.flatMap { try Self.layout($0.layout, names: names) }
        floors = try rooms.flatMap { try Self.floor($0.floor, name: $0.name) }
    }

    /// Splits the text into rooms: a `Room "X":` line, then two diagrams after blank lines.
    private static func rooms(in text: String) throws -> [Room] {
        let lines = text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)

        var rooms: [Room] = []
        var index = 0

        while let header = nextBlock(lines, from: &index).first {
            guard header.count == 9, header.hasPrefix("Room \""), header.hasSuffix("\":") else {
                throw SolutionError.malformedInput("expected 'Room \"X\":', got '\(header)'")
            }

            let name = header[header.index(header.startIndex, offsetBy: 6)]
            let layout = nextBlock(lines, from: &index)
            let floor = nextBlock(lines, from: &index)

            guard !layout.isEmpty, !floor.isEmpty else {
                throw SolutionError.malformedInput("room \(name) needs two diagrams")
            }

            rooms.append(Room(name: name, layout: layout, floor: floor))
        }

        guard !rooms.isEmpty else {
            throw SolutionError.malformedInput("no rooms")
        }

        return rooms
    }

    /// The next run of non-blank lines from `index`. The header line is a block of its own,
    /// because a blank line follows it.
    private static func nextBlock(_ lines: [Substring], from index: inout Int) -> [Substring] {
        while index < lines.count, lines[index].isEmpty {
            index += 1
        }

        var block: [Substring] = []

        while index < lines.count, !lines[index].isEmpty {
            block.append(lines[index])
            index += 1
        }

        return block
    }

    /// The common side of square diagrams: odd, so that each side has a middle.
    private static func side(of diagrams: [[Substring]], limit: Int, what: String) throws -> Int {
        let side = diagrams[0].count
        let square = diagrams.allSatisfy { $0.count == side && $0.allSatisfy { $0.count == side } }

        guard square, side % 2 == 1, side <= limit else {
            throw SolutionError.malformedInput(
                "\(what) diagrams must be odd squares of one size up to \(limit)"
            )
        }

        return side
    }

    private static func layout(_ rows: [Substring], names: [Character: Int]) throws -> [UInt8] {
        try rows.joined()
            .map {
                guard let type = names[$0] else {
                    throw SolutionError.malformedInput("no room named '\($0)'")
                }

                return UInt8(type)
            }
    }

    /// Empty space as 1, after checking the doors: one opening in the middle of each wall.
    private static func floor(_ rows: [Substring], name: Character) throws -> [UInt8] {
        let side = rows.count

        let cells = try rows.joined()
            .map {
                guard $0 == "." || $0 == "#" else {
                    throw SolutionError.malformedInput("room \(name): unexpected '\($0)'")
                }

                return UInt8($0 == "." ? 1 : 0)
            }

        let middle = side / 2
        let last = side - 1
        let doors: Set = [middle, middle * side + last, last * side + middle, middle * side]

        let openings = (0..<cells.count)
            .filter {
                let (row, column) = $0.quotientAndRemainder(dividingBy: side)
                let outside = row == 0 || column == 0 || row == last || column == last

                return outside && cells[$0] == 1
            }

        guard side >= 3, Set(openings) == doors else {
            throw SolutionError.malformedInput(
                "room \(name) needs exactly one door, in the middle, in each wall"
            )
        }

        return cells
    }
}
