import AoCKit
import AoCRender
import AoCShared
import Metal

// Day 7's visualization (Day07Viz.metal). Part 1 is lava: the locations with coordinates are vents,
// and every round the lava runs on to the locations it can now place, until it reaches the shovel.
// Part 2 starts the same way on X's side of the map, but the lava stalls; the locations it cannot
// reach hang in the air with their rules as springs, and pull each other into the one layout that
// fits. X comes down last.

extension Day07: Visualizable {
    public static func makeScene(input: Input, gpu: GPU) throws -> any VisualizationScene {
        var parser = Day07InstructionParser(text: input.text)
        let parsed = try parser.parse()
        let solution = try Day07(parsed: parsed, parser: parser, gpu: gpu)

        return try Day07Scene(solution: solution, names: parser.names)
    }
}

@MainActor
final class Day07Scene: VisualizationScene {
    let instances: GPUBuffer<AoCInstance>
    var instanceCount: Int { instances.count }
    let bounds = SceneBounds(min: SIMD3(-60, 0, -42), max: SIMD3(60, 4, 42))
    var preferredView: CameraView { CameraView(yaw: 0, pitch: 0.95, distanceScale: 0.62) }
    var preferredStepsPerSecond: Double { 1 }
    var stepCount: Int { stepCount(part: .one) }

    func stepCount(part: PuzzlePart) -> Int {
        Int(maps[part == .one ? 0 : 1].timeline.end.rounded(.up))
    }

    /// One per part.
    let maps: [Day07Map]
    private let params: [Day07VizParams]
    private let names: [String]
    private let rules: [Day07Rule]
    private let shovel: String
    /// Nil when the input has no X, or does not pin it down.
    private let barrel: String?

    private let nodes: GPUBuffer<Day07Node>
    private let arms: GPUBuffer<Day07Arm>
    private let beads: GPUBuffer<Day07Bead>
    private let frames: GPUBuffer<SIMD2<Float>>
    private let letters: GPUBuffer<Day07Letter>
    private let pipeline: any MTLComputePipelineState

    nonisolated init(solution: Day07, names: [String]) throws {
        let gpu = solution.gpu

        self.names = names
        shovel = try solution.part1()
        rules = solution.rules.array
        let solved = Self.solve(solution, rules: rules)

        barrel = try? solution.part2()

        let maps = [
            Day07Map(around: Int(solution.shovel), solved: solved, floating: false),
            Day07Map(
                around: Int(solution.barrel ?? solution.shovel),
                solved: solved,
                floating: solution.barrel != nil
            ),
        ]

        self.maps = maps

        // Both parts' maps share the buffers, part 2's after part 1's.
        let firstNode = UInt32(maps[0].nodes.count)
        let firstArm = UInt32(maps[0].arms.count)

        nodes = gpu.buffer(maps[0].nodes + maps[1].nodes, label: "nodes")

        arms = gpu.buffer(
            maps[0].arms + maps[1].arms.map { Self.moved($0, by: firstNode) },
            label: "arms"
        )

        beads = gpu.buffer(
            maps[0].beads
                + maps[1].beads.map { Day07Bead(arm: $0.arm + firstArm, along: $0.along) },
            label: "beads"
        )

        frames = gpu.buffer(maps[1].frames, label: "keyframes")

        let tags = [
            Self.letters(maps[0], names: names, firstNode: 0),
            Self.letters(maps[1], names: names, firstNode: firstNode),
        ]

        letters = gpu.buffer(tags[0] + tags[1], label: "letters")

        var params = [
            Self.params(maps[0], part: .one, after: nil, label: shovel),
            Self.params(maps[1], part: .two, after: maps[0], label: barrel),
        ]

        params[0].ranges.letterCount = UInt32(tags[0].count)
        params[1].ranges.letterFirst = UInt32(tags[0].count)
        params[1].ranges.letterCount = UInt32(tags[1].count)
        self.params = params

        instances = gpu.buffer(
            count: Self.instanceCount(params),
            of: AoCInstance.self,
            label: "instances"
        )

        pipeline = try gpu.kernel("day07_instances")
    }

    /// Room for the part that draws the most.
    nonisolated static func instanceCount(_ params: [Day07VizParams]) -> Int {
        let fixed =
            Int(DAY07_GROUND_WIDTH * DAY07_GROUND_DEPTH + DAY07_PRIZE_BOXES)
            + Int(DAY07_CROSS_ARMS * DAY07_CROSS_BEADS + DAY07_FOUNTAIN)
            + 2 + Int(DAY07_LABEL_CHARS) * 35

        let varying =
            params.map {
                Int(
                    $0.ranges.nodeCount + $0.ranges.beadCount
                        + $0.ranges.letterCount * UInt32(DAY07_LETTER_BOXES)
                )
            }
            .max() ?? 0

        return fixed + varying
    }

    /// `arm` with its nodes' indices shifted by `offset`.
    nonisolated static func moved(_ arm: Day07Arm, by offset: UInt32) -> Day07Arm {
        var arm = arm

        arm.a += offset
        arm.b += offset
        arm.target += offset
        arm.source += offset
        return arm
    }

    /// Part 1's rounds and positions, plus the part 2 kernel's word on every location that part 1
    /// could not place (solved in one GPU dispatch). Call right after `part1()`.
    nonisolated static func solve(_ solution: Day07, rules: [Day07Rule]) -> Day07Map.Solved {
        let positions = solution.positions.array
        let rounds = solution.knownAt.array.map { $0 == .max ? nil : Int($0) }
        let solvedAll = solution.barrel != nil ? (try? Self.solveAll(solution)) : nil

        let exact = rounds.indices.map { location -> SIMD2<Double>? in
            if rounds[location] != nil {
                return SIMD2(
                    Double(positions[2 * location]),
                    Double(positions[2 * location + 1])
                )
            }

            return solvedAll?[location]
        }

        return Day07Map.Solved(rules: rules, rounds: rounds, exact: exact)
    }

    /// Solves every pinned location on the GPU in one dispatch.
    nonisolated private static func solveAll(_ solution: Day07) throws -> [SIMD2<Double>?] {
        let gpu = solution.gpu
        let kernel = try gpu.kernel("day07_solve_all")
        let locations = solution.locationCount
        let allPositions = gpu.buffer(uninitializedCount: 2 * locations, of: Int32.self)
        let allPinned = gpu.buffer(uninitializedCount: locations, of: UInt32.self)
        let pivotRows = gpu.buffer(uninitializedCount: solution.rules.count, of: UInt32.self)
        let pivotOfCol = gpu.buffer(uninitializedCount: locations, of: UInt32.self)
        var activePool = solution.pool

        while true {
            try gpu.run("Day07 solve all") { encoder in
                encoder.dispatch(
                    kernel,
                    count: kernel.threadExecutionWidth,
                    .buffer(solution.rules),
                    .buffer(solution.rows),
                    .buffer(activePool),
                    .buffer(solution.firstColumns),
                    .buffer(pivotRows),
                    .buffer(pivotOfCol),
                    .buffer(allPositions),
                    .buffer(allPinned),
                    .buffer(solution.result),
                    .value(solution.params(goal: 0, poolCapacity: activePool.count))
                )
            }

            if solution.result[0].overflow == 0 {
                break
            }

            activePool = gpu.buffer(uninitializedCount: activePool.count * 2, of: Day07Entry.self)
        }

        let (coords, pinned) = (allPositions.array, allPinned.array)

        return (0..<locations)
            .map { loc in
                pinned[loc] != 0
                    ? SIMD2(Double(coords[2 * loc]), Double(coords[2 * loc + 1])) : nil
            }
    }

    /// The name tags' letters.
    nonisolated static func letters(
        _ map: Day07Map,
        names: [String],
        firstNode: UInt32
    ) -> [Day07Letter] {
        map.members.enumerated()
            .flatMap { node, location in
                let name = Array(names[location].utf8)

                return name.enumerated()
                    .map { index, character in
                        Day07Letter(
                            node: firstNode + UInt32(node),
                            character: UInt32(character),
                            index: UInt32(index),
                            length: UInt32(name.count)
                        )
                    }
            }
    }

    nonisolated static func params(
        _ map: Day07Map,
        part: PuzzlePart,
        after first: Day07Map?,
        label: String?
    ) -> Day07VizParams {
        var params = Day07VizParams()

        params.goal.part = UInt32(part.rawValue)
        params.ranges.nodeFirst = UInt32(first?.nodes.count ?? 0)
        params.ranges.nodeCount = UInt32(map.nodes.count)
        params.ranges.beadFirst = UInt32(first?.beads.count ?? 0)
        params.ranges.beadCount = UInt32(map.beads.count)
        params.goal.goal = params.ranges.nodeFirst + UInt32(map.goal)
        params.goal.flags = label == nil ? 0 : DAY07_VIZ_HAS_GOAL
        params.goal.keyframes = map.frames.isEmpty ? 0 : UInt32(Day07Map.keyframes)
        params.timeline.springStart = map.timeline.springStart
        params.timeline.springEnd = map.timeline.springEnd
        params.timeline.found = map.timeline.found
        params.goal.label = SceneUtil.pack(label ?? "")
        return params
    }

    func update(_ frame: FrameContext) throws {
        var params = params[frame.part == .two ? 1 : 0]

        params.timeline.time = Float(frame.step) + frame.progress

        try frame.gpu.encode(into: frame.commandBuffer) { encoder in
            encoder.dispatch(
                pipeline,
                count: instances.count,
                .buffer(nodes),
                .buffer(arms),
                .buffer(beads),
                .buffer(frames),
                .buffer(instances),
                .value(params),
                .buffer(letters)
            )
        }
    }

    // MARK: Captions

    func caption(step: Int, part: PuzzlePart) -> String {
        let map = maps[part == .two ? 1 : 0]
        let time = Float(step) + 0.5
        let vents = map.placedByRound.first?.count ?? 0

        if part == .two, barrel == nil {
            return "this input does not say where X is"
        }

        switch time {
        case ..<Day07Timeline.leadIn:
            return "\(map.nodes.count) locations, and only \(vents) come with coordinates"

        case ..<map.timeline.lavaStops:
            return lavaCaption(map, round: map.timeline.round(at: time))

        case ..<map.timeline.found where map.timeline.hasSprings:
            return springCaption(map, time: time)

        default:
            return part == .one
                ? "the lava reaches the SHOVEL at \(shovel)"
                : "X marks the spot: \(barrel ?? "")"
        }
    }

    private func lavaCaption(_ map: Day07Map, round: Int) -> String {
        guard round > 1 else {
            return "round 1: the locations with coordinates erupt"
        }

        let new = map.placedByRound[round - 1]
        let known = map.placedByRound.prefix(round).reduce(0) { $0 + $1.count }
        let progress = "\(known) of \(map.nodes.count) known"

        if new.count == 1, let sentence = sentence(placing: new[0]) {
            return "round \(round): \(sentence)   (\(progress))"
        }

        return "round \(round): the lava reaches \(new.count) more locations   (\(progress))"
    }

    private func springCaption(_ map: Day07Map, time: Float) -> String {
        let timeline = map.timeline
        let known = map.nodes.count - map.floatingCount

        if time < timeline.springStart {
            return
                "the lava stalls at \(known) of \(map.nodes.count): no rule can place any of the rest"
        }

        let progress = (time - timeline.springStart) / Day07Timeline.springs
        let frame = Self.keyframe(at: progress)

        return "\(map.springCount) rules pull like springs: \(map.settled[frame]) of "
            + "\(map.pinnedCount) in place, \(map.looseCount) will never be pinned down"
    }

    /// The keyframe showing at `progress` through the springs (as in Day07Viz.metal).
    static func keyframe(at progress: Float) -> Int {
        let eased = pow(min(max(progress, 0), 1), DAY07_KEYFRAME_EASE)

        return min(Int(eased * Float(Day07Map.keyframes)), Day07Map.keyframes)
    }

    private func sentence(placing location: Int) -> String? {
        guard let rule = rules.first(where: { Int($0.target) == location }) else {
            return nil
        }

        let (name, a, b) = (names[location], names[Int(rule.a)], names[Int(rule.b)])

        func signed(_ value: Int32) -> String { value < 0 ? "\(value)" : "+\(value)" }
        return rule.a == rule.b
            ? "\(name) is \(signed(rule.offset.x)),\(signed(rule.offset.y)) from \(a)"
            : "\(name) is between \(a) and \(b)"
    }
}
