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
        let maxBfs: Int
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
        let p1RegionBest = solution.regionBest.array
        let dists = solution.distance.array
        let rawMap = solution.map.array
        let rawSteps = solution.stepTo.array
        let rawRegions = solution.regions.array
        let rawRobots = solution.robots.array
        let rawShelters = solution.shelters.array

        let p2 = try? solution.part2()
        let p2RegionBest = p2 != nil ? solution.regionBest.array : []
        let compIndex = p2 != nil ? solution.compIndex.array : []
        let compSize = p2 != nil ? solution.compSize.array : []
        let pairTable = p2 != nil ? solution.pairTable.array : []

        map = rawMap
        stepTo = rawSteps
        shelters = rawShelters
        part1Answer = p1
        part2Answer = p2

        var tables = Tables(count: rawMap.count)
        var built: [RegionData] = []
        built.reserveCapacity(rawRegions.count)

        let ctx = Context(
            map: rawMap,
            stepTo: rawSteps,
            robots: rawRobots,
            shelters: rawShelters,
            dists: dists,
            compIndex: compIndex,
            compSize: compSize,
            pairTable: pairTable
        )
        for (idx, region) in rawRegions.enumerated() {
            let data = Self.buildRegion(
                region: region,
                p1Best: Int(p1RegionBest[idx]),
                p2Best: p2 != nil ? Int(p2RegionBest[idx]) : nil,
                ctx: ctx,
                tables: &tables
            )
            built.append(data)
        }
        bfsDist = tables.bfs
        part1FirstVisit = tables.p1Visit
        part2FirstVisit = tables.p2Visit
        regions = built
    }
}

extension Day10Replay {
    fileprivate struct Context {
        let map: [UInt8]
        let stepTo: [UInt16]
        let robots: [Day10Robot]
        let shelters: [UInt32]
        let dists: [UInt32]
        let compIndex: [UInt32]
        let compSize: [UInt32]
        let pairTable: [UInt32]
    }

    fileprivate struct Tables {
        var bfs: [UInt16]
        var p1Visit: [UInt16]
        var p2Visit: [UInt16]

        init(count: Int) {
            bfs = [UInt16](repeating: UInt16.max, count: count)
            p1Visit = [UInt16](repeating: UInt16.max, count: count)
            p2Visit = [UInt16](repeating: UInt16.max, count: count)
        }
    }

    private static func buildRegion(
        region: Day10Region,
        p1Best: Int,
        p2Best: Int?,
        ctx: Context,
        tables: inout Tables
    ) -> RegionData {
        let maxBfs = fillBfs(region: region, ctx: ctx, into: &tables.bfs)
        let p1Paths = solvePart1Paths(region: region, ctx: ctx)
        recordVisits(paths: p1Paths, cellOffset: Int(region.cellOffset), into: &tables.p1Visit)

        let p2Moves: [UInt8]
        let p2Paths: [[UInt16]]
        if let target = p2Best {
            p2Moves = solvePart2Moves(region: region, target: target, ctx: ctx)
            p2Paths = traceBroadcast(region: region, moves: p2Moves, ctx: ctx)
            recordVisits(paths: p2Paths, cellOffset: Int(region.cellOffset), into: &tables.p2Visit)
        } else {
            p2Moves = []
            p2Paths = []
        }

        return RegionData(
            width: Int(region.width),
            height: Int(region.height),
            cellOffset: Int(region.cellOffset),
            robotOffset: Int(region.robotOffset),
            robotCount: Int(region.robotCount),
            shelterOffset: Int(region.shelterOffset),
            shelterCount: Int(region.shelterCount),
            maxBfs: maxBfs,
            part1Answer: p1Best,
            part1Paths: p1Paths,
            part2Answer: p2Best,
            part2Moves: p2Moves,
            part2Paths: p2Paths
        )
    }

    private static func fillBfs(
        region: Day10Region,
        ctx: Context,
        into bfs: inout [UInt16]
    ) -> Int {
        let cellOffset = Int(region.cellOffset)
        let cellCount = Int(region.width * region.height)
        let rStart = Int(region.robotOffset)
        let rCount = Int(region.robotCount)
        var maxDist = 0
        for cell in 0..<cellCount {
            var best = UInt32.max
            for k in 0..<rCount {
                let d = ctx.dists[Int(ctx.robots[rStart + k].distanceOffset) + cell]
                if d < best { best = d }
            }
            if best < DAY10_UNREACHED {
                let clamped = min(Int(best), Int(UInt16.max) - 1)
                bfs[cellOffset + cell] = UInt16(clamped)
                maxDist = max(maxDist, clamped)
            }
        }
        return max(maxDist, 1)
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
    private static func solvePart1Paths(region: Day10Region, ctx: Context) -> [[UInt16]] {
        let rCount = Int(region.robotCount)
        guard rCount > 0 else {
            return []
        }
        let assigned = assignShelters(region: region, ctx: ctx)
        return (0..<rCount)
            .map { k in
                let robot = ctx.robots[Int(region.robotOffset) + k]
                let shelterCell = Int(ctx.shelters[Int(region.shelterOffset) + assigned[k]])
                return backtrackPath(
                    region: region,
                    robot: robot,
                    goal: shelterCell,
                    ctx: ctx
                )
            }
    }

    private static func assignShelters(region: Day10Region, ctx: Context) -> [Int] {
        let rCount = Int(region.robotCount)
        let sCount = Int(region.shelterCount)
        let rOff = Int(region.robotOffset)
        let sOff = Int(region.shelterOffset)
        let subsets = 1 << sCount
        var dp = [Int](repeating: Int.max, count: subsets)
        var pick = [Int](repeating: -1, count: subsets)
        dp[0] = 0

        for assigned in 1...rCount {
            let distOff = Int(ctx.robots[rOff + assigned - 1].distanceOffset)
            for mask in 1..<subsets where mask.nonzeroBitCount == assigned {
                var best = Int.max
                var bestShelter = -1
                var rem = mask
                while rem != 0 {
                    let s = rem.trailingZeroBitCount
                    rem &= rem - 1
                    let prev = dp[mask & ~(1 << s)]
                    let walk = ctx.dists[distOff + Int(ctx.shelters[sOff + s])]
                    if prev < Int.max, walk < DAY10_UNREACHED, prev + Int(walk) < best {
                        best = prev + Int(walk)
                        bestShelter = s
                    }
                }
                dp[mask] = best
                pick[mask] = bestShelter
            }
        }
        var bestMask = 0
        var bestTotal = Int.max
        for mask in 0..<subsets where mask.nonzeroBitCount == rCount && dp[mask] < bestTotal {
            bestTotal = dp[mask]
            bestMask = mask
        }
        var result = [Int](repeating: 0, count: rCount)
        var mask = bestMask
        for k in stride(from: rCount - 1, through: 0, by: -1) {
            let s = pick[mask]
            result[k] = max(s, 0)
            if s >= 0 { mask &= ~(1 << s) }
        }
        return result
    }

    private static func backtrackPath(
        region: Day10Region,
        robot: Day10Robot,
        goal: Int,
        ctx: Context
    ) -> [UInt16] {
        let distOff = Int(robot.distanceOffset)
        let cellOff = Int(region.cellOffset)
        let start = Int(robot.cell)
        let dGoal = ctx.dists[distOff + goal]
        guard dGoal < DAY10_UNREACHED else {
            return [UInt16(start)]
        }
        var rev: [UInt16] = [UInt16(goal)]
        var cur = goal
        var d = Int(dGoal)
        while d > 0 {
            let base = (cellOff + cur) * 4
            for dir in 0..<4 {
                let nb = Int(ctx.stepTo[base + dir])
                if nb != cur, Int(ctx.dists[distOff + nb]) == d - 1 {
                    cur = nb
                    rev.append(UInt16(cur))
                    break
                }
            }
            d -= 1
        }
        return rev.reversed()
    }

    /// Reconstructs an optimal Part 2 broadcast move list using the GPU's `pairTable`.
    private static func solvePart2Moves(
        region: Day10Region,
        target: Int,
        ctx: Context
    ) -> [UInt8] {
        let rCount = Int(region.robotCount)
        if rCount == 0 || target == 0 {
            return []
        }
        if rCount == 1 {
            return singleRobotMoves(region: region, ctx: ctx)
        }
        if rCount == 2 {
            return pairGreedyMoves(region: region, target: target, ctx: ctx)
        }
        return aStarBroadcastMoves(region: region, target: target, ctx: ctx)
    }

    private static func singleRobotMoves(region: Day10Region, ctx: Context) -> [UInt8] {
        let robot = ctx.robots[Int(region.robotOffset)]
        let distOff = Int(robot.distanceOffset)
        let sOff = Int(region.shelterOffset)
        let sCount = Int(region.shelterCount)
        var bestShelter = Int(ctx.shelters[sOff])
        var bestDist = UInt32.max
        for s in 0..<sCount {
            let cell = Int(ctx.shelters[sOff + s])
            let d = ctx.dists[distOff + cell]
            if d < bestDist {
                bestDist = d
                bestShelter = cell
            }
        }
        let path = backtrackPath(region: region, robot: robot, goal: bestShelter, ctx: ctx)
        let cellOff = Int(region.cellOffset)
        var moves: [UInt8] = []
        for i in 0..<max(path.count - 1, 0) {
            let base = (cellOff + Int(path[i])) * 4
            for dir in 0..<4 where ctx.stepTo[base + dir] == path[i + 1] {
                moves.append(UInt8(dir))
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
        ctx: Context
    ) -> [UInt8] {
        let rOff = Int(region.robotOffset)
        let rA = ctx.robots[rOff]
        let rB = ctx.robots[rOff + 1]
        let sizeB = Int(ctx.compSize[rOff + 1])
        let pOff = Int(region.pairOffset)
        let cellOff = Int(region.cellOffset)
        var a = Int(rA.cell)
        var b = Int(rB.cell)
        var moves: [UInt8] = []
        moves.reserveCapacity(target)

        for rem in stride(from: target, through: 1, by: -1) {
            for dir in 0..<4 {
                let na = Int(ctx.stepTo[(cellOff + a) * 4 + dir])
                let nb = Int(ctx.stepTo[(cellOff + b) * 4 + dir])
                let ia = Int(ctx.compIndex[Int(rA.distanceOffset) + na])
                let ib = Int(ctx.compIndex[Int(rB.distanceOffset) + nb])
                if ctx.pairTable[pOff + ia * sizeB + ib] == UInt32(rem - 1) {
                    moves.append(UInt8(dir))
                    a = na
                    b = nb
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
        ctx: Context
    ) -> [UInt8] {
        let rOff = Int(region.robotOffset)
        let rCount = Int(region.robotCount)
        let start = (0..<rCount).map { UInt16(ctx.robots[rOff + $0].cell) }
        var nodes = [SearchNode(state: start, parent: -1, move: 0)]
        var layer = [0]
        var goalIdx = -1

        for depth in 0..<target {
            let step = LayerStep(layer: layer, depth: depth, target: target)
            let (nextLayer, found) = expandBroadcastLayer(
                step: step,
                region: region,
                ctx: ctx,
                nodes: &nodes
            )
            if found >= 0 {
                goalIdx = found
                break
            }
            layer = nextLayer
        }
        guard goalIdx >= 0 else {
            return []
        }
        var rev: [UInt8] = []
        var cur = goalIdx
        while nodes[cur].parent >= 0 {
            rev.append(nodes[cur].move)
            cur = nodes[cur].parent
        }
        return rev.reversed()
    }

    private struct LayerStep {
        let layer: [Int]
        let depth: Int
        let target: Int
    }

    private static func expandBroadcastLayer(
        step: LayerStep,
        region: Day10Region,
        ctx: Context,
        nodes: inout [SearchNode]
    ) -> (next: [Int], goalIdx: Int) {
        let cellOff = Int(region.cellOffset)
        var nextLayer: [Int] = []
        var seen = Set<[UInt16]>()

        for idx in step.layer {
            let state = nodes[idx].state
            for dir in 0..<4 {
                let (child, allHome) = stepBroadcast(
                    state: state,
                    dir: dir,
                    cellOff: cellOff,
                    ctx: ctx
                )
                let h = worstPair(child, region: region, ctx: ctx)
                guard h < Int(DAY10_UNREACHED), step.depth + 1 + h <= step.target,
                    seen.insert(child).inserted
                else {
                    continue
                }
                let newIdx = nodes.count
                nodes.append(SearchNode(state: child, parent: idx, move: UInt8(dir)))
                if allHome {
                    return (nextLayer, newIdx)
                }
                nextLayer.append(newIdx)
            }
        }
        return (nextLayer, -1)
    }

    private static func stepBroadcast(
        state: [UInt16],
        dir: Int,
        cellOff: Int,
        ctx: Context
    ) -> ([UInt16], Bool) {
        var child = [UInt16](repeating: 0, count: state.count)
        var allHome = true
        for k in state.indices {
            let next = ctx.stepTo[(cellOff + Int(state[k])) * 4 + dir]
            child[k] = next
            if ctx.map[cellOff + Int(next)] != UInt8(DAY10_SHELTER) {
                allHome = false
            }
        }
        return (child, allHome)
    }

    private static func worstPair(
        _ cells: [UInt16],
        region: Day10Region,
        ctx: Context
    ) -> Int {
        let rOff = Int(region.robotOffset)
        let rCount = Int(region.robotCount)
        let stride = Int(region.openCount) * Int(region.openCount)
        let pOff = Int(region.pairOffset)
        var worst = 0
        var pairIdx = 0
        for a in 0..<rCount {
            let idxA = Int(ctx.compIndex[Int(ctx.robots[rOff + a].distanceOffset) + Int(cells[a])])
            for b in (a + 1)..<rCount {
                let robotB = rOff + b
                let idxB = Int(
                    ctx.compIndex[Int(ctx.robots[robotB].distanceOffset) + Int(cells[b])]
                )
                let sizeB = Int(ctx.compSize[robotB])
                let d = ctx.pairTable[pOff + pairIdx * stride + idxA * sizeB + idxB]
                if d == DAY10_UNREACHED {
                    return Int(DAY10_UNREACHED)
                }
                worst = max(worst, Int(d))
                pairIdx += 1
            }
        }
        return worst
    }

    private static func traceBroadcast(
        region: Day10Region,
        moves: [UInt8],
        ctx: Context
    ) -> [[UInt16]] {
        let rOff = Int(region.robotOffset)
        let rCount = Int(region.robotCount)
        let cellOff = Int(region.cellOffset)
        var paths = (0..<rCount).map { [UInt16(ctx.robots[rOff + $0].cell)] }
        for move in moves {
            let dir = Int(move)
            for k in 0..<rCount {
                let cur = Int(paths[k][paths[k].count - 1])
                paths[k].append(ctx.stepTo[(cellOff + cur) * 4 + dir])
            }
        }
        return paths
    }
}
