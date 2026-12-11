import AoCKit
import AoCShared

/// Reconstructed Part 1 (individual) and Part 2 (broadcast) trajectories for Day 10's scene,
/// built from the GPU's distance and pair tables so even Region 5's 97×49 twin maze replays in ms.
struct Day10Replay: Sendable {
    struct RegionData: Sendable {
        let width: Int
        let height: Int
        let cellOffset: Int
        let robotOffset: Int
        let robotCount: Int
        let shelterOffset: Int
        let shelterCount: Int
        let maxDistance: Int
        let part1Answer: Int
        let part1Paths: [[UInt16]]
        let part2Answer: Int?
        let part2Moves: [UInt8]
        let part2Paths: [[UInt16]]
    }

    let map: [UInt8]
    let stepTo: [UInt16]
    let shelters: [UInt32]
    let bfsDist: [UInt16]
    let part1FirstVisit: [UInt16]
    let part2FirstVisit: [UInt16]
    let regions: [RegionData]
    let part1Answer: String
    let part2Answer: String?

    init(solution: Day10) throws {
        let p1 = try solution.part1()
        let part1FewestByRegion = solution.fewestInstructions.array
        let distances = solution.distance.array
        let rawMap = solution.map.array
        let rawSteps = solution.stepTo.array
        let rawRegions = solution.regions.array
        let rawRobots = solution.robots.array
        let rawShelters = solution.shelters.array

        let p2 = try? solution.part2()
        let part2FewestByRegion = p2 != nil ? solution.fewestInstructions.array : []
        let compartmentIndex = p2 != nil ? solution.compartmentIndex.array : []
        let compartmentSize = p2 != nil ? solution.compartmentSize.array : []
        let pairTable = p2 != nil ? solution.pairTable.array : []

        map = rawMap
        stepTo = rawSteps
        shelters = rawShelters
        part1Answer = p1
        part2Answer = p2

        var tables = Tables(count: rawMap.count)
        var built: [RegionData] = []

        built.reserveCapacity(rawRegions.count)

        let context = Context(
            map: rawMap,
            stepTo: rawSteps,
            robots: rawRobots,
            shelters: rawShelters,
            distances: distances,
            compartmentIndex: compartmentIndex,
            compartmentSize: compartmentSize,
            pairTable: pairTable
        )

        for (idx, region) in rawRegions.enumerated() {
            let data = Self.buildRegion(
                region: region,
                part1Fewest: Int(part1FewestByRegion[idx]),
                part2Fewest: p2 != nil ? Int(part2FewestByRegion[idx]) : nil,
                context: context,
                tables: &tables
            )

            built.append(data)
        }

        bfsDist = tables.bfs
        part1FirstVisit = tables.part1Visits
        part2FirstVisit = tables.part2Visits
        regions = built
    }
}

extension Day10Replay {
    fileprivate struct Context {
        let map: [UInt8]
        let stepTo: [UInt16]
        let robots: [Day10Robot]
        let shelters: [UInt32]
        let distances: [UInt32]
        let compartmentIndex: [UInt32]
        let compartmentSize: [UInt32]
        let pairTable: [UInt32]
    }

    fileprivate struct Tables {
        var bfs: [UInt16]
        var part1Visits: [UInt16]
        var part2Visits: [UInt16]

        init(count: Int) {
            bfs = [UInt16](repeating: UInt16.max, count: count)
            part1Visits = [UInt16](repeating: UInt16.max, count: count)
            part2Visits = [UInt16](repeating: UInt16.max, count: count)
        }
    }

    private static func buildRegion(
        region: Day10Region,
        part1Fewest: Int,
        part2Fewest: Int?,
        context: Context,
        tables: inout Tables
    ) -> RegionData {
        let maxDistance = fillBfs(region: region, context: context, into: &tables.bfs)
        let part1Paths = solvePart1Paths(region: region, context: context)

        recordVisits(
            paths: part1Paths,
            cellOffset: Int(region.cellOffset),
            into: &tables.part1Visits
        )

        let part2Moves: [UInt8]
        let part2Paths: [[UInt16]]

        if let target = part2Fewest {
            part2Moves = solvePart2Moves(region: region, target: target, context: context)
            part2Paths = traceBroadcast(region: region, moves: part2Moves, context: context)

            recordVisits(
                paths: part2Paths,
                cellOffset: Int(region.cellOffset),
                into: &tables.part2Visits
            )
        } else {
            part2Moves = []
            part2Paths = []
        }

        return RegionData(
            width: Int(region.width),
            height: Int(region.height),
            cellOffset: Int(region.cellOffset),
            robotOffset: Int(region.robotOffset),
            robotCount: Int(region.robotCount),
            shelterOffset: Int(region.shelterOffset),
            shelterCount: Int(region.shelterCount),
            maxDistance: maxDistance,
            part1Answer: part1Fewest,
            part1Paths: part1Paths,
            part2Answer: part2Fewest,
            part2Moves: part2Moves,
            part2Paths: part2Paths
        )
    }

    private static func fillBfs(
        region: Day10Region,
        context: Context,
        into bfs: inout [UInt16]
    ) -> Int {
        let cellOffset = Int(region.cellOffset)
        let cellCount = Int(region.width * region.height)
        let firstRobot = Int(region.robotOffset)
        let robotCount = Int(region.robotCount)
        var furthest = 0

        for cell in 0..<cellCount {
            var best = UInt32.max

            for k in 0..<robotCount {
                let d = context.distances[Int(context.robots[firstRobot + k].distanceOffset) + cell]

                if d < best {
                    best = d
                }
            }

            if best < DAY10_UNREACHED {
                let clamped = min(Int(best), Int(UInt16.max) - 1)

                bfs[cellOffset + cell] = UInt16(clamped)
                furthest = max(furthest, clamped)
            }
        }

        return max(furthest, 1)
    }

    private static func recordVisits(
        paths: [[UInt16]],
        cellOffset: Int,
        into visit: inout [UInt16]
    ) {
        for path in paths {
            for (step, cell) in path.enumerated() {
                let idx = cellOffset + Int(cell)
                let s = UInt16(min(step, Int(UInt16.max) - 1))

                if s < visit[idx] {
                    visit[idx] = s
                }
            }
        }
    }

    /// Optimal robot-to-shelter assignment and shortest paths for Part 1.
    private static func solvePart1Paths(region: Day10Region, context: Context) -> [[UInt16]] {
        let robotCount = Int(region.robotCount)

        guard robotCount > 0 else {
            return []
        }

        let assigned = assignShelters(region: region, context: context)

        return (0..<robotCount)
            .map { k in
                let robot = context.robots[Int(region.robotOffset) + k]
                let shelterCell = Int(context.shelters[Int(region.shelterOffset) + assigned[k]])

                return backtrackPath(
                    region: region,
                    robot: robot,
                    goal: shelterCell,
                    context: context
                )
            }
    }

    private static func assignShelters(region: Day10Region, context: Context) -> [Int] {
        let robotCount = Int(region.robotCount)
        let shelterCount = Int(region.shelterCount)
        let firstRobot = Int(region.robotOffset)
        let firstShelter = Int(region.shelterOffset)
        let subsets = 1 << shelterCount
        var cheapest = [Int](repeating: Int.max, count: subsets)
        var pick = [Int](repeating: -1, count: subsets)

        cheapest[0] = 0

        for assigned in 1...robotCount {
            let distanceOffset = Int(context.robots[firstRobot + assigned - 1].distanceOffset)

            for mask in 1..<subsets where mask.nonzeroBitCount == assigned {
                var best = Int.max
                var bestShelter = -1
                var remaining = mask

                while remaining != 0 {
                    let s = remaining.trailingZeroBitCount

                    remaining &= remaining - 1
                    let prev = cheapest[mask & ~(1 << s)]

                    let walk = context.distances[
                        distanceOffset + Int(context.shelters[firstShelter + s])
                    ]

                    if prev < Int.max, walk < DAY10_UNREACHED, prev + Int(walk) < best {
                        best = prev + Int(walk)
                        bestShelter = s
                    }
                }

                cheapest[mask] = best
                pick[mask] = bestShelter
            }
        }

        var bestMask = 0
        var bestTotal = Int.max

        for mask in 0..<subsets

        where mask.nonzeroBitCount == robotCount && cheapest[mask] < bestTotal {
            bestTotal = cheapest[mask]
            bestMask = mask
        }

        var result = [Int](repeating: 0, count: robotCount)
        var mask = bestMask

        for k in stride(from: robotCount - 1, through: 0, by: -1) {
            let s = pick[mask]

            result[k] = max(s, 0)

            if s >= 0 {
                mask &= ~(1 << s)
            }
        }

        return result
    }

    private static func backtrackPath(
        region: Day10Region,
        robot: Day10Robot,
        goal: Int,
        context: Context
    ) -> [UInt16] {
        let distanceOffset = Int(robot.distanceOffset)
        let cellOffset = Int(region.cellOffset)
        let start = Int(robot.cell)
        let goalDistance = context.distances[distanceOffset + goal]

        guard goalDistance < DAY10_UNREACHED else {
            return [UInt16(start)]
        }

        var reversedPath: [UInt16] = [UInt16(goal)]
        var current = goal
        var distance = Int(goalDistance)

        while distance > 0 {
            let base = (cellOffset + current) * 4

            for move in 0..<4 {
                let neighbor = Int(context.stepTo[base + move])

                if neighbor != current,
                    Int(context.distances[distanceOffset + neighbor]) == distance - 1
                {
                    current = neighbor
                    reversedPath.append(UInt16(current))
                    break
                }
            }

            distance -= 1
        }

        return reversedPath.reversed()
    }

    /// Reconstructs an optimal Part 2 broadcast move list using the GPU's `pairTable`.
    private static func solvePart2Moves(
        region: Day10Region,
        target: Int,
        context: Context
    ) -> [UInt8] {
        let robotCount = Int(region.robotCount)

        if robotCount == 0 || target == 0 {
            return []
        }

        if robotCount == 1 {
            return singleRobotMoves(region: region, context: context)
        }

        if robotCount == 2 {
            return pairGreedyMoves(region: region, target: target, context: context)
        }

        return aStarBroadcastMoves(region: region, target: target, context: context)
    }

    private static func singleRobotMoves(region: Day10Region, context: Context) -> [UInt8] {
        let robot = context.robots[Int(region.robotOffset)]
        let distanceOffset = Int(robot.distanceOffset)
        let firstShelter = Int(region.shelterOffset)
        let shelterCount = Int(region.shelterCount)
        var bestShelter = Int(context.shelters[firstShelter])
        var bestDist = UInt32.max

        for s in 0..<shelterCount {
            let cell = Int(context.shelters[firstShelter + s])
            let d = context.distances[distanceOffset + cell]

            if d < bestDist {
                bestDist = d
                bestShelter = cell
            }
        }

        let path = backtrackPath(region: region, robot: robot, goal: bestShelter, context: context)
        let cellOffset = Int(region.cellOffset)
        var moves: [UInt8] = []

        for i in 0..<max(path.count - 1, 0) {
            let base = (cellOffset + Int(path[i])) * 4

            for move in 0..<4 where context.stepTo[base + move] == path[i + 1] {
                moves.append(UInt8(move))
                break
            }
        }

        return moves
    }

    /// For a 2-robot region, walking greedily down the GPU's exact `pairTable` gives an optimal
    /// broadcast sequence in O(answer) time.
    private static func pairGreedyMoves(
        region: Day10Region,
        target: Int,
        context: Context
    ) -> [UInt8] {
        let firstRobot = Int(region.robotOffset)
        let robotA = context.robots[firstRobot]
        let robotB = context.robots[firstRobot + 1]
        let sizeB = Int(context.compartmentSize[firstRobot + 1])
        let pairOffset = Int(region.pairOffset)
        let cellOffset = Int(region.cellOffset)
        var a = Int(robotA.cell)
        var b = Int(robotB.cell)
        var moves: [UInt8] = []

        moves.reserveCapacity(target)

        for remaining in stride(from: target, through: 1, by: -1) {
            for move in 0..<4 {
                let nextA = Int(context.stepTo[(cellOffset + a) * 4 + move])
                let nextB = Int(context.stepTo[(cellOffset + b) * 4 + move])
                let indexA = Int(context.compartmentIndex[Int(robotA.distanceOffset) + nextA])
                let indexB = Int(context.compartmentIndex[Int(robotB.distanceOffset) + nextB])

                if context.pairTable[pairOffset + indexA * sizeB + indexB] == UInt32(remaining - 1)
                {
                    moves.append(UInt8(move))
                    a = nextA
                    b = nextB
                    break
                }
            }
        }

        return moves
    }

    private struct SearchNode {
        let state: [UInt16]
        let parent: Int
        let move: UInt8
    }

    /// Bounded A* on CPU guided by the GPU's `pairTable` to recover the exact move sequence
    /// for regions with >= 3 robots (only runs once at scene load).
    private static func aStarBroadcastMoves(
        region: Day10Region,
        target: Int,
        context: Context
    ) -> [UInt8] {
        let firstRobot = Int(region.robotOffset)
        let robotCount = Int(region.robotCount)
        let start = (0..<robotCount).map { UInt16(context.robots[firstRobot + $0].cell) }
        var nodes = [SearchNode(state: start, parent: -1, move: 0)]
        var layer = [0]
        var goalNode = -1

        for depth in 0..<target {
            let step = LayerStep(layer: layer, depth: depth, target: target)

            let (nextLayer, found) = expandBroadcastLayer(
                step: step,
                region: region,
                context: context,
                nodes: &nodes
            )

            if found >= 0 {
                goalNode = found
                break
            }

            layer = nextLayer
        }

        guard goalNode >= 0 else {
            return []
        }

        var reversedMoves: [UInt8] = []
        var current = goalNode

        while nodes[current].parent >= 0 {
            reversedMoves.append(nodes[current].move)
            current = nodes[current].parent
        }

        return reversedMoves.reversed()
    }

    private struct LayerStep {
        let layer: [Int]
        let depth: Int
        let target: Int
    }

    private static func expandBroadcastLayer(
        step: LayerStep,
        region: Day10Region,
        context: Context,
        nodes: inout [SearchNode]
    ) -> (next: [Int], goalNode: Int) {
        let cellOffset = Int(region.cellOffset)
        var nextLayer: [Int] = []
        var seen = Set<[UInt16]>()

        for idx in step.layer {
            let state = nodes[idx].state

            for move in 0..<4 {
                let (child, allSheltered) = stepBroadcast(
                    state: state,
                    move: move,
                    cellOffset: cellOffset,
                    context: context
                )

                let h = worstPairDistance(child, region: region, context: context)

                guard h < Int(DAY10_UNREACHED), step.depth + 1 + h <= step.target,
                    seen.insert(child).inserted
                else {
                    continue
                }

                let newNode = nodes.count

                nodes.append(SearchNode(state: child, parent: idx, move: UInt8(move)))

                if allSheltered {
                    return (nextLayer, newNode)
                }

                nextLayer.append(newNode)
            }
        }

        return (nextLayer, -1)
    }

    private static func stepBroadcast(
        state: [UInt16],
        move: Int,
        cellOffset: Int,
        context: Context
    ) -> ([UInt16], Bool) {
        var child = [UInt16](repeating: 0, count: state.count)
        var allSheltered = true

        for k in state.indices {
            let next = context.stepTo[(cellOffset + Int(state[k])) * 4 + move]

            child[k] = next

            if context.map[cellOffset + Int(next)] != UInt8(DAY10_SHELTER) {
                allSheltered = false
            }
        }

        return (child, allSheltered)
    }

    private static func worstPairDistance(
        _ cells: [UInt16],
        region: Day10Region,
        context: Context
    ) -> Int {
        let firstRobot = Int(region.robotOffset)
        let robotCount = Int(region.robotCount)
        let stride = Int(region.openCount) * Int(region.openCount)
        let pairOffset = Int(region.pairOffset)
        var worst = 0
        var pairIndex = 0

        for a in 0..<robotCount {
            let indexA = Int(
                context.compartmentIndex[
                    Int(context.robots[firstRobot + a].distanceOffset) + Int(cells[a])
                ]
            )

            for b in (a + 1)..<robotCount {
                let robotB = firstRobot + b

                let indexB = Int(
                    context.compartmentIndex[
                        Int(context.robots[robotB].distanceOffset) + Int(cells[b])
                    ]
                )

                let sizeB = Int(context.compartmentSize[robotB])
                let d = context.pairTable[pairOffset + pairIndex * stride + indexA * sizeB + indexB]

                if d == DAY10_UNREACHED {
                    return Int(DAY10_UNREACHED)
                }

                worst = max(worst, Int(d))
                pairIndex += 1
            }
        }

        return worst
    }

    private static func traceBroadcast(
        region: Day10Region,
        moves: [UInt8],
        context: Context
    ) -> [[UInt16]] {
        let firstRobot = Int(region.robotOffset)
        let robotCount = Int(region.robotCount)
        let cellOffset = Int(region.cellOffset)
        var paths = (0..<robotCount).map { [UInt16(context.robots[firstRobot + $0].cell)] }

        for move in moves {
            for k in 0..<robotCount {
                let current = Int(paths[k][paths[k].count - 1])

                paths[k].append(context.stepTo[(cellOffset + current) * 4 + Int(move)])
            }
        }

        return paths
    }
}
