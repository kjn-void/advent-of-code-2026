import AoCKit
import AoCShared
import Metal

/// Day 12 — Unfathomable Workshop (https://adventofcode.com/2026/day/12)
///
/// Find the shortest path from any open cell on the left edge to any open cell on the right.
/// After deploying room T recursively and expanding it eight more times, the workshop is
/// trillions of cells across. Repeated blocks of the same type and depth have identical paths.
///
/// The puzzle specifies one opening per room wall. This solver checks two extra properties
/// of the input. Each room's openings are centered, and no off-center entrance to a larger
/// block reaches another exit. A path through a block can therefore use only its middle doors.
///
/// Store the distances between those four doors in a 4 × 4 table for each block type and depth.
/// `day12_rooms` computes the first tables. `day12_expand` combines them one level at a time
/// and checks the entrances. The final west-to-east distance is the answer.
///
/// There is only one part. The second star is awarded for all the others.
public final class Day12: Solution, Sendable {
    public static let id = PuzzleID.day(12)
    public static let title = "Unfathomable Workshop"
    /// The second star is awarded for solving every other puzzle.
    public static let supportedParts: [PuzzlePart] = [.one]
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

    public static func algorithm(part _: PuzzlePart) -> String? {
        """
        **Find the shortest crossing by reusing distances between doors.**

        Any opening on the left or right edge can be an endpoint. In this input, only the \
        middle doors can lead to another side. The solver checks this shortcut as it goes.

        • **Rooms.** The parser checks that each wall's opening is centered. One GPU thread \
        per door runs a breadth-first search through the room (`day12_rooms`). Together they \
        fill a 4 × 4 table of distances for each room type.
        • **Blocks.** Use each smaller block's table for paths inside it. Crossing to the \
        facing door of a neighboring block costs one step. One threadgroup per block type \
        finds the shortest paths between the four middle doors with Bellman-Ford (`day12_expand`).
        • **Check each level.** Reject the shortcut if any off-center entrance shares a connected \
        component with another exterior door. Otherwise that entrance is a dead end.
        • **Answer.** After nine levels, read the west-to-east distance for T (`day12_answer`).

        For an n × n recursive diagram, each search works on 4n² doors at every level, \
        regardless of how many cells the blocks contain.
        """
    }

    /// Recursive expansions after the workshop's own recursive deployment.
    static let expansions = 8

    let gpu: GPU
    private let levels: Int
    private let evenLevels: GPUBuffer<UInt64>
    private let oddLevels: GPUBuffer<UInt64>
    private let result: GPUBuffer<Day12Result>
    private let doorDistances: Day12DoorDistances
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

        levels = expansions + 1
        doorDistances = try Day12DoorDistances(schematic, gpu: gpu)
        evenLevels = gpu.buffer(uninitializedCount: tables, of: UInt64.self, label: "even levels")
        oddLevels = gpu.buffer(uninitializedCount: tables, of: UInt64.self, label: "odd levels")
        result = gpu.buffer(count: 1, of: Day12Result.self, label: "result")
        answer = try gpu.kernel("day12_answer")
    }

    public func part1() throws -> String {
        doorDistances.status.clear()
        let workshopLevel = levels.isMultiple(of: 2) ? evenLevels : oddLevels

        try gpu.run("Day12 part 1") { encoder in
            doorDistances.encodeRoomDistances(encoder, into: evenLevels)

            for level in 1...levels {
                let (inner, outer) =
                    level % 2 == 1 ? (evenLevels, oddLevels) : (oddLevels, evenLevels)

                doorDistances.encodeNextLevel(
                    encoder,
                    from: .buffer(inner),
                    into: .buffer(outer)
                )
            }

            encoder.dispatch(
                answer,
                count: 1,
                .buffer(workshopLevel),
                .buffer(doorDistances.status),
                .buffer(result),
                .value(doorDistances.params)
            )
        }

        let fewest = result[0]

        if fewest.status & DAY12_SIDE_DOOR != 0 {
            throw SolutionError.malformedInput(
                "the four-door model cannot represent an off-center entrance that reaches another exit"
            )
        }

        if fewest.status & DAY12_NO_PATH != 0 {
            throw SolutionError.malformedInput("the receiving department cannot be reached")
        }

        return "\(fewest.steps)"
    }
}

/// Builds the four-door distance tables shared by the solver and replay.
struct Day12DoorDistances {
    let params: Day12Params
    let status: GPUBuffer<UInt32>
    private let floors: GPUBuffer<UInt8>
    private let layouts: GPUBuffer<UInt8>
    private let searchScratch: GPUBuffer<UInt32>
    private let rooms: any MTLComputePipelineState
    private let expand: any MTLComputePipelineState

    init(_ schematic: Day12Schematic, gpu: GPU) throws {
        let roomCells = schematic.roomSide * schematic.roomSide
        let doorCount = schematic.typeCount * Int(DAY12_DOORS)

        params = schematic.params
        floors = gpu.buffer(schematic.floors, label: "floors")
        layouts = gpu.buffer(schematic.layouts, label: "layouts")
        status = gpu.buffer(count: 1, of: UInt32.self, label: "status")

        searchScratch = gpu.buffer(
            uninitializedCount: doorCount * roomCells * 2,
            of: UInt32.self,
            label: "room search scratch"
        )

        rooms = try gpu.kernel("day12_rooms")
        expand = try gpu.kernel("day12_expand")
    }

    func encodeRoomDistances(_ encoder: ComputeEncoder, into tables: GPUBuffer<UInt64>) {
        encoder.dispatch(
            rooms,
            count: Int(params.typeCount) * Int(DAY12_DOORS),
            .buffer(floors),
            .buffer(searchScratch),
            .buffer(tables),
            .value(params)
        )
    }

    /// Each table starts at the offset of its first room type in the supplied buffer.
    func encodeNextLevel(
        _ encoder: ComputeEncoder,
        from inner: KernelArgument,
        into outer: KernelArgument
    ) {
        encoder.dispatch(
            expand,
            count: Int(params.typeCount) * expand.maxTotalThreadsPerThreadgroup,
            .buffer(layouts),
            inner,
            outer,
            .buffer(status),
            .value(params)
        )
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
                "the four-door model requires one centered opening per wall in room \(name)"
            )
        }

        return cells
    }
}
