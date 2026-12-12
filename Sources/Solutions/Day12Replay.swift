import AoCKit
import AoCShared
import Metal

/// The way through the workshop, for the visualization: the solver's kernels run again with every
/// level's tables kept, and the shortest path is traced through them.
///
/// Depth 0 is the whole workshop, depth 1 the blocks it is made of, and so on down to the mundane
/// rooms at depth `levels`.
struct Day12Replay: Sendable {
    /// In by one door and out by another.
    struct Walk: Hashable {
        var entry: Int
        var exit: Int
    }

    /// The path's way through one cell of a block: a smaller block, or a cell of a room's floor.
    struct Passage {
        let cell: Int
        let walk: Walk
        /// Steps taken since the block's entry on arrival in the cell, and on leaving it.
        let steps: ClosedRange<UInt64>
    }

    /// A kind of block the path goes through. All blocks with the same key look the same inside.
    struct Block: Hashable {
        let depth: Int
        let type: Int
        let walk: Walk
    }

    /// One of the nested blocks the camera falls through.
    struct Link {
        let type: Int
        /// The walk the camera follows, then any other through the same block.
        let walks: [Walk]
        /// The followed walk's way through the block.
        let route: [Passage]
        /// Where on `route` the next link is.
        let next: Int

        var steps: UInt64 { route.last?.steps.upperBound ?? 0 }
    }

    let schematic: Day12Schematic
    let levels: Int
    /// Every route the path takes through any kind of block.
    let routes: [Block: [Passage]]
    /// The blocks the camera falls through, from the workshop down to a room.
    let links: [Link]
    /// Steps from the last link's entry to each of its cells, or nil where there is no way.
    let roomSteps: [Int?]

    init(schematic: Day12Schematic, gpu: GPU, expansions: Int = Day12.expansions) throws {
        self.schematic = schematic
        levels = expansions + 1

        var tracer = Day12Tracer(
            schematic: schematic,
            tables: try Self.tables(schematic, gpu: gpu, levels: levels)
        )

        routes = try tracer.routes(levels: levels)
        links = Day12Descent(schematic: schematic, routes: routes, levels: levels).links()
        let room = links[levels]

        roomSteps = tracer.roomSteps(type: room.type, from: room.walks[0].entry)
    }

    /// Cells (or blocks) along the side of a block at `depth`.
    func side(depth: Int) -> Int { depth < levels ? schematic.templateSide : schematic.roomSide }

    /// Cells along the side of a block at `depth`, all the way down.
    func width(depth: Int) -> Int {
        (depth..<levels).reduce(schematic.roomSide) { width, _ in width * schematic.templateSide }
    }

    /// The solver's 4 x 4 tables of every room type, for each level from the rooms up.
    private static func tables(
        _ schematic: Day12Schematic,
        gpu: GPU,
        levels: Int
    ) throws
        -> [UInt64]
    {
        let doors = schematic.typeCount * Int(DAY12_DOORS)
        let levelBytes = doors * Int(DAY12_DOORS) * MemoryLayout<UInt64>.stride
        let params = schematic.params
        let layouts = gpu.buffer(schematic.layouts)
        let floors = gpu.buffer(schematic.floors)
        let status = gpu.buffer(count: 1, of: UInt32.self)

        let walk = gpu.buffer(
            uninitializedCount: doors * schematic.roomSide * schematic.roomSide * 2,
            of: UInt32.self
        )

        let tables = gpu.buffer(
            uninitializedCount: doors * Int(DAY12_DOORS) * (levels + 1),
            of: UInt64.self
        )

        let rooms = try gpu.kernel("day12_rooms")
        let expand = try gpu.kernel("day12_expand")

        try gpu.run("Day12 replay") { encoder in
            encoder.dispatch(
                rooms,
                count: doors,
                .buffer(floors),
                .buffer(walk),
                .buffer(tables),
                .value(params)
            )

            for level in 1...levels {
                encoder.dispatch(
                    expand,
                    count: schematic.typeCount * expand.maxTotalThreadsPerThreadgroup,
                    .buffer(layouts),
                    .buffer(tables.raw, offset: (level - 1) * levelBytes),
                    .buffer(tables.raw, offset: level * levelBytes),
                    .buffer(status),
                    .value(params)
                )
            }
        }

        return tables.array
    }
}

/// Picks the blocks the camera falls through.
private struct Day12Descent {
    typealias Block = Day12Replay.Block
    typealias Link = Day12Replay.Link

    let schematic: Day12Schematic
    let routes: [Block: [Day12Replay.Passage]]
    let levels: Int

    func links() -> [Link] {
        var links: [Link] = []
        var type = schematic.workshop
        var walks = [Day12Replay.Walk.across]

        for depth in 0...levels {
            let found = walks.compactMap { routes[Block(depth: depth, type: type, walk: $0)] }
            let route = found[0]

            guard depth < levels else {
                links.append(Link(type: type, walks: walks, route: route, next: 0))
                break
            }

            let seen = links.map(\.type) + [type]

            let costs = route.map {
                cost(of: $0, in: type, depth: depth)
                    + (seen.contains(schematic.child(of: type, at: $0.cell)) ? 0.3 : 0)
            }

            let next = costs.indices.min { costs[$0] < costs[$1] } ?? 0
            let passage = route[next]
            let others = found.joined().filter { $0.cell == passage.cell }.map(\.walk)

            links.append(Link(type: type, walks: walks, route: route, next: next))
            type = schematic.child(of: type, at: passage.cell)
            walks = [passage.walk] + others.filter { $0 != passage.walk }
        }

        return links
    }

    /// How poor a place to zoom in on `passage` is: best near the middle, so that there is
    /// something to see on every side. The room at the bottom should have a long way through.
    private func cost(of passage: Day12Replay.Passage, in type: Int, depth: Int) -> Double {
        let side = schematic.templateSide
        let (row, column) = passage.cell.quotientAndRemainder(dividingBy: side)
        let middle = side / 2
        let offCenter = Double(max(abs(row - middle), abs(column - middle))) / Double(side)

        guard depth == levels - 1 else {
            return offCenter
        }

        let child = schematic.child(of: type, at: passage.cell)
        let room = routes[Block(depth: levels, type: child, walk: passage.walk)] ?? []
        let cells = Double(schematic.roomSide * schematic.roomSide)

        return offCenter - 12 * Double(room.count) / cells
    }
}

extension Day12Replay.Walk {
    /// From the front door to the receiving department.
    static let across = Self(entry: Int(DAY12_WEST), exit: Int(DAY12_EAST))
}

extension Day12Schematic {
    var params: Day12Params {
        Day12Params(
            typeCount: UInt32(typeCount),
            roomSide: UInt32(roomSide),
            templateSide: UInt32(templateSide),
            workshop: UInt32(workshop)
        )
    }

    /// Room type of the block at `cell` of `type`'s recursive diagram.
    func child(of type: Int, at cell: Int) -> Int {
        Int(layouts[type * templateSide * templateSide + cell])
    }
}

/// Finds shortest routes through blocks, from the solver's tables of the blocks inside them.
struct Day12Tracer {
    typealias Walk = Day12Replay.Walk
    typealias Passage = Day12Replay.Passage
    typealias Block = Day12Replay.Block

    private static let doors = Int(DAY12_DOORS)
    private static let unreached = UInt64.max

    /// The steps from one door of a block to every door inside it, and the door before each.
    private struct Search {
        var steps: [UInt64]
        var previous: [Int]
    }

    let schematic: Day12Schematic
    /// `typeCount` 4 x 4 tables for each level, from the rooms up.
    let tables: [UInt64]

    /// Every route taken by the path across the workshop, at every depth.
    mutating func routes(levels: Int) throws -> [Block: [Passage]] {
        var routes: [Block: [Passage]] = [:]
        var blocks: Set = [Block(depth: 0, type: schematic.workshop, walk: .across)]

        for depth in 0...levels {
            var inside: Set<Block> = []

            // Blocks entered by the same door share a search.
            for same in Dictionary(grouping: blocks, by: { [$0.type, $0.walk.entry] }).values {
                for (block, route) in zip(same, try trace(same, level: levels - depth)) {
                    routes[block] = route

                    guard depth < levels else {
                        continue
                    }

                    for passage in route {
                        inside.insert(
                            Block(
                                depth: depth + 1,
                                type: schematic.child(of: block.type, at: passage.cell),
                                walk: passage.walk
                            )
                        )
                    }
                }
            }

            blocks = inside
        }

        return routes
    }

    /// The routes through `blocks`, all of one type, entered by the same door.
    private func trace(_ blocks: [Block], level: Int) throws -> [[Passage]] {
        let type = blocks[0].type
        let entry = blocks[0].walk.entry

        guard level > 0 else {
            let (steps, previous) = walkRoom(type: type, from: entry)

            return try blocks.map {
                try roomRoute($0.walk, steps: steps, previous: previous)
            }
        }

        let search = search(type: type, level: level, from: entry)

        return try blocks.map { try blockRoute($0.walk, search) }
    }

    // MARK: Blocks of blocks

    /// Follows every improvement until there are none left.
    private func search(type: Int, level: Int, from entry: Int) -> Search {
        let side = schematic.templateSide
        let nodes = side * side * Self.doors
        let start = middle(of: entry, side: side) * Self.doors + entry
        let firstTable = (level - 1) * schematic.typeCount * Self.doors * Self.doors

        var search = Search(
            steps: [UInt64](repeating: Self.unreached, count: nodes),
            previous: [Int](repeating: -1, count: nodes)
        )

        var waiting = [start]
        var isWaiting = [Bool](repeating: false, count: nodes)
        var head = 0

        search.steps[start] = 0

        func improve(_ node: Int, _ steps: UInt64, from previous: Int) {
            guard steps < search.steps[node] else {
                return
            }

            search.steps[node] = steps
            search.previous[node] = previous

            if !isWaiting[node] {
                isWaiting[node] = true
                waiting.append(node)
            }
        }

        while head < waiting.count {
            let node = waiting[head]
            let (cell, door) = node.quotientAndRemainder(dividingBy: Self.doors)
            let steps = search.steps[node]
            let child = schematic.child(of: type, at: cell)
            let row = firstTable + (child * Self.doors + door) * Self.doors

            head += 1
            isWaiting[node] = false

            for other in 0..<Self.doors where other != door && tables[row + other] != .max {
                improve(cell * Self.doors + other, steps + tables[row + other], from: node)
            }

            if let facing = neighbor(of: cell, through: door, side: side) {
                improve(facing * Self.doors + opposite(door), steps + 1, from: node)
            }
        }

        return search
    }

    private func blockRoute(_ walk: Walk, _ search: Search) throws -> [Passage] {
        var node = middle(of: walk.exit, side: schematic.templateSide) * Self.doors + walk.exit
        var route: [Passage] = []

        while node >= 0 {
            let entry = search.previous[node]

            guard entry >= 0, entry / Self.doors == node / Self.doors else {
                throw SolutionError.malformedInput("the path does not go through a block")
            }

            route.append(
                Passage(
                    cell: node / Self.doors,
                    walk: Walk(entry: entry % Self.doors, exit: node % Self.doors),
                    steps: search.steps[entry]...search.steps[node]
                )
            )

            node = search.previous[entry]
        }

        return route.reversed()
    }

    // MARK: Rooms

    /// Steps from the door `entry` to each cell of a room, or nil where there is no way.
    func roomSteps(type: Int, from entry: Int) -> [Int?] {
        walkRoom(type: type, from: entry).steps.map { $0 < 0 ? nil : $0 }
    }

    /// Breadth-first search of a room's floor: steps to each cell (or -1), and the cell before it.
    private func walkRoom(type: Int, from entry: Int) -> (steps: [Int], previous: [Int]) {
        let side = schematic.roomSide
        let floor = schematic.floors[(type * side * side)...].prefix(side * side)
        let start = middle(of: entry, side: side)
        var steps = [Int](repeating: -1, count: side * side)
        var previous = steps
        var queue = [start]
        var head = 0

        steps[start] = 0

        while head < queue.count {
            let cell = queue[head]

            head += 1

            for door in 0..<Self.doors {
                guard let next = neighbor(of: cell, through: door, side: side),
                    floor[floor.startIndex + next] == 1, steps[next] < 0
                else {
                    continue
                }

                steps[next] = steps[cell] + 1
                previous[next] = cell
                queue.append(next)
            }
        }

        return (steps, previous)
    }

    private func roomRoute(_ walk: Walk, steps: [Int], previous: [Int]) throws -> [Passage] {
        let side = schematic.roomSide
        var cell = middle(of: walk.exit, side: side)
        var exit = walk.exit
        var route: [Passage] = []

        guard steps[cell] >= 0 else {
            throw SolutionError.malformedInput("the path does not go through a room")
        }

        while cell >= 0 {
            let before = previous[cell]

            let entry =
                (0..<Self.doors).first { neighbor(of: cell, through: $0, side: side) == before }
                ?? walk.entry

            let reached = UInt64(steps[cell])

            route.append(
                Passage(
                    cell: cell,
                    walk: Walk(entry: entry, exit: exit),
                    steps: reached...reached
                )
            )

            exit = opposite(entry)
            cell = before
        }

        return route.reversed()
    }

    // MARK: Doors

    private func opposite(_ door: Int) -> Int { (door + 2) % Self.doors }

    /// The cell in the middle of a square's side.
    private func middle(of door: Int, side: Int) -> Int {
        let offsets = [
            side / 2, side / 2 * side + side - 1, (side - 1) * side + side / 2, side / 2 * side,
        ]

        return offsets[door]
    }

    /// The cell next to `cell` through `door`, or nil off the square.
    private func neighbor(of cell: Int, through door: Int, side: Int) -> Int? {
        let (row, column) = cell.quotientAndRemainder(dividingBy: side)

        switch UInt32(door) {
        case DAY12_NORTH:
            return row > 0 ? cell - side : nil

        case DAY12_EAST:
            return column < side - 1 ? cell + 1 : nil

        case DAY12_SOUTH:
            return row < side - 1 ? cell + side : nil

        default:
            return column > 0 ? cell - 1 : nil
        }
    }
}
