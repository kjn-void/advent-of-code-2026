import AoCRender
import AoCShared

// Day 7's map for one part of the visualization: where everything goes and when. The rounds are the
// part 1 kernel's, the final positions the part 2 kernel's.

/// When things happen, in timeline steps (1 step = 1 s at the default speed).
struct Day07Timeline {
    static let leadIn: Float = 1
    static let ventRound: Float = 2
    static let round: Float = DAY07_ROUND
    static let stall: Float = 2.5
    static let springs: Float = 15
    static let fall: Float = 0.45
    static let ending: Float = 5

    let rounds: Int
    let hasSprings: Bool

    /// When round `round` (1-based) starts; `rounds + 1` is when the lava stops.
    func start(ofRound round: Int) -> Float {
        round <= 1
            ? Self.leadIn : Self.leadIn + Self.ventRound + Float(round - 2) * Self.round
    }

    var lavaStops: Float { start(ofRound: rounds + 1) }
    var springStart: Float { lavaStops + (hasSprings ? Self.stall : 0) }
    var springEnd: Float { springStart + (hasSprings ? Self.springs : 0) }
    var found: Float { hasSprings ? springEnd + Self.fall : lavaStops }
    var end: Float { found + Self.ending }

    func round(at time: Float) -> Int {
        (1...max(rounds, 1)).last { start(ofRound: $0) <= time } ?? 1
    }
}

struct Day07Map {
    /// World size the bulk of the map is fitted into, centered on the origin.
    static let size = SIMD2<Double>(100, 66)
    static let keyframes = 80

    private(set) var nodes: [Day07Node] = []
    private(set) var arms: [Day07Arm] = []
    private(set) var beads: [Day07Bead] = []
    /// `keyframes + 1` rows of `nodes.count` positions; empty without springs.
    private(set) var frames: [SIMD2<Float>] = []
    let timeline: Day07Timeline
    /// Index of the location to find among `nodes`.
    let goal: Int
    /// Locations (dense index in the puzzle) by node.
    let members: [Int]
    /// New locations per round, the first entry being round 1.
    let placedByRound: [[Int]]
    /// Springs, and how many of the pinned-down floating locations are in place at each keyframe.
    private(set) var springCount = 0
    private(set) var settled: [Int] = []
    private(set) var floatingCount = 0
    private(set) var looseCount = 0
    var pinnedCount: Int { floatingCount - looseCount }

    /// What the two solvers know about the map.
    struct Solved {
        let rules: [Day07Rule]
        /// The round that placed each location, or nil.
        let rounds: [Int?]
        /// Every location the rules pin down.
        let exact: [SIMD2<Double>?]
    }

    /// The part of the map connected to `goal`. Without `floating`, only what the lava reaches.
    init(around goal: Int, solved: Solved, floating: Bool) {
        let group = Self.connected(to: goal, rules: solved.rules, count: solved.rounds.count)
        let members = group.filter { floating || solved.rounds[$0] != nil }
        let rounds = members.compactMap { solved.rounds[$0] }.max() ?? 0

        self.members = members
        self.goal = members.firstIndex(of: goal) ?? 0

        timeline = Day07Timeline(
            rounds: rounds,
            hasSprings: members.contains { solved.rounds[$0] == nil }
        )

        placedByRound = (0..<rounds)
            .map { round in members.filter { solved.rounds[$0] == round + 1 } }

        var nodeOf = [Int](repeating: -1, count: solved.rounds.count)

        for (node, location) in members.enumerated() {
            nodeOf[location] = node
        }

        let inside = solved.rules.filter { nodeOf[Int($0.target)] >= 0 }
        let fit = Fit(members.compactMap { solved.exact[$0] }, size: Self.size)

        placeNodes(solved, fit: fit)

        if timeline.hasSprings {
            relax(inside, solved: solved, nodeOf: nodeOf, fit: fit)
        }

        connect(inside, solved: solved, nodeOf: nodeOf, fit: fit)
    }

    /// Maps puzzle coordinates to world ones. The few outermost locations may fall outside the size,
    /// or they would shrink everything else.
    struct Fit {
        let center: SIMD2<Double>
        let scale: Double

        init(_ points: [SIMD2<Double>], size: SIMD2<Double>) {
            let trimmed = points.count / 40

            func range(_ values: [Double]) -> (low: Double, high: Double) {
                let sorted = values.sorted().dropFirst(trimmed).dropLast(trimmed)

                return (sorted.first ?? 0, sorted.last ?? 0)
            }

            let (x, y) = (range(points.map(\.x)), range(points.map(\.y)))
            let (low, high) = (SIMD2(x.low, y.low), SIMD2(x.high, y.high))

            center = (low + high) / 2
            scale = (size / pointwiseMax(high - low, SIMD2(repeating: 1))).min()
        }

        func world(_ point: SIMD2<Double>) -> SIMD2<Float> {
            SIMD2<Float>((point - center) * scale)
        }

        func puzzle(_ world: SIMD2<Double>) -> SIMD2<Double> { world / scale + center }
    }

    /// Every location tied to `goal` through rules, in either direction.
    private static func connected(to goal: Int, rules: [Day07Rule], count: Int) -> [Int] {
        var parent = Array(0..<count)

        func root(_ start: Int) -> Int {
            var location = start

            while parent[location] != location {
                parent[location] = parent[parent[location]]
                location = parent[location]
            }

            return location
        }

        for rule in rules {
            for source in [rule.a, rule.b] where source != DAY07_ORIGIN {
                parent[root(Int(source))] = root(Int(rule.target))
            }
        }

        let group = root(goal)

        return (1..<count).filter { root($0) == group }
    }

    private mutating func placeNodes(_ solved: Solved, fit: Fit) {
        let vents = Set(solved.rules.filter { $0.a == DAY07_ORIGIN }.map { Int($0.target) })

        for location in members {
            var node = Day07Node()

            if let round = solved.rounds[location] {
                let spread = random(location, 0)

                node.placed =
                    round == 1
                    ? timeline.start(ofRound: 1) + spread * (Day07Timeline.ventRound - 0.6)
                    : timeline.start(ofRound: round) + Day07Timeline.round * 0.85
                node.flags = vents.contains(location) ? DAY07_VENT : 0
            } else {
                node.placed = timeline.lavaStops + 0.4 + 1.4 * random(location, 0)
                node.hang = 9 + 9 * random(location, 1)
                let isLoose = solved.exact[location] == nil

                node.flags = DAY07_FLOATING | (isLoose ? DAY07_LOOSE : 0)
                floatingCount += 1

                if isLoose {
                    looseCount += 1
                }
            }

            if let exact = solved.exact[location] {
                node.home = fit.world(exact)
            }

            nodes.append(node)
        }

        nodes[goal].hang = max(nodes[goal].hang, nodes[goal].flags & DAY07_FLOATING != 0 ? 22 : 0)
    }

    /// Lets the rules pull the floating locations from random places to where they fit.
    private mutating func relax(_ rules: [Day07Rule], solved: Solved, nodeOf: [Int], fit: Fit) {
        let network = Self.buildSpringNetwork(rules, solved: solved, nodeOf: nodeOf)

        springCount = network.springs.count
        var positions = initialPositions(solved: solved, fit: fit)
        let exact = members.map { solved.exact[$0] }

        let pinned = members.indices.filter {
            Self.isFloating(UInt32(members[$0]), solved: solved) && exact[$0] != nil
        }

        for frame in 0...Self.keyframes {
            if frame > 0 {
                network.relax(&positions, frame: frame)
            }

            if frame == Self.keyframes {
                for node in pinned {
                    positions[node] = exact[node] ?? positions[node]
                }
            }

            frames += positions.map(fit.world)

            settled.append(
                pinned.filter { (positions[$0] - (exact[$0] ?? .zero)).magnitude.max() < 25 }.count
            )
        }

        for node in nodes.indices where nodes[node].flags & DAY07_LOOSE != 0 {
            nodes[node].home = fit.world(positions[node])
        }
    }

    private static func isFloating(_ location: UInt32, solved: Solved) -> Bool {
        location != DAY07_ORIGIN && solved.rounds[Int(location)] == nil
    }

    private static func buildSpringNetwork(
        _ rules: [Day07Rule],
        solved: Solved,
        nodeOf: [Int]
    ) -> SpringNetwork {
        let springs = rules.filter {
            isFloating($0.target, solved: solved) || isFloating($0.a, solved: solved)
                || isFloating($0.b, solved: solved)
        }

        return SpringNetwork(
            springs.map { rule in
                var spring = SpringNetwork.Spring()

                spring.rest = SIMD2(Double(rule.offset.x), Double(rule.offset.y))

                for (slot, (location, weight)) in [
                    (rule.target, 1.0), (rule.a, -0.5), (rule.b, -0.5),
                ]
                .enumerated() {
                    if isFloating(location, solved: solved) {
                        spring.nodes[slot] = nodeOf[Int(location)]
                        spring.weights[slot] = weight
                    } else if location != DAY07_ORIGIN, let at = solved.exact[Int(location)] {
                        spring.rest -= weight * at
                    }
                }

                return spring
            }
        )
    }

    private func initialPositions(solved: Solved, fit: Fit) -> [SIMD2<Double>] {
        members.map { location -> SIMD2<Double> in
            if solved.rounds[location] != nil, let exact = solved.exact[location] {
                return exact
            }

            let unit = SIMD2(Double(random(location, 2)), Double(random(location, 3)))

            return fit.puzzle((unit - 0.5) * Self.size)
        }
    }

    /// Streams along the rules that placed a location, springs along those that involve a
    /// floating one.
    private mutating func connect(_ rules: [Day07Rule], solved: Solved, nodeOf: [Int], fit: Fit) {
        for rule in rules where rule.a != DAY07_ORIGIN {
            let (a, b, target) = (
                nodeOf[Int(rule.a)], nodeOf[Int(rule.b)], nodeOf[Int(rule.target)]
            )

            guard a >= 0, b >= 0 else {
                continue
            }

            let round = solved.rounds[Int(rule.target)]
            let isSpring = [a, b, target].contains { nodes[$0].flags & DAY07_FLOATING != 0 }

            if !isSpring {
                let sourceRounds = [rule.a, rule.b].compactMap { solved.rounds[Int($0)] }

                guard let round, sourceRounds.max() == round - 1 else {
                    continue  // another rule got there first
                }
            }

            for source in a == b ? [a] : [a, b] {
                var arm = Day07Arm()

                arm.offset = SIMD2<Float>(
                    SIMD2(Double(rule.offset.x), Double(rule.offset.y)) * fit.scale
                )

                (arm.a, arm.b, arm.target) = (UInt32(a), UInt32(b), UInt32(target))
                arm.source = UInt32(source)
                arm.isSpring = isSpring ? 1 : 0
                arm.start =
                    isSpring
                    ? max(nodes[a].placed, nodes[b].placed, nodes[target].placed)
                    : timeline.start(ofRound: round ?? 1)
                arm.arrive = nodes[target].placed
                addBeads(arm)
            }
        }
    }

    private mutating func addBeads(_ arm: Day07Arm) {
        let path = nodes[Int(arm.target)].home - nodes[Int(arm.source)].home
        let length = (path * path).sum().squareRoot()
        let count = arm.isSpring != 0 ? 18 : max(Int((length / 0.37).rounded(.up)), 2)
        let index = UInt32(arms.count)

        arms.append(arm)
        beads += (0..<count).map { Day07Bead(arm: index, along: (Float($0) + 0.5) / Float(count)) }
    }

    /// A stable pseudo-random number in [0, 1) for `location`'s `channel`.
    private func random(_ location: Int, _ channel: UInt32) -> Float {
        SceneUtil.random(location, channel)
    }
}

/// Locations tied together by rules, each rule a spring that wants
/// `target - a / 2 - b / 2 = rest`.
struct SpringNetwork {
    struct Spring {
        /// Floating locations in the rule; unused slots have weight 0.
        var nodes = SIMD3<Int>.zero
        var weights = SIMD3<Double>.zero
        var rest = SIMD2<Double>.zero
    }

    let springs: [Spring]

    init(_ springs: [Spring]) { self.springs = springs }

    /// One keyframe of the overdamped motion `dx/dt = -pull(x)`, by an implicit Euler step: solve
    /// `(I + h AᵀA) x' = x + h Aᵀ rest` with conjugate gradients. Stiff and slack modes differ by a
    /// factor of 10⁵, so the time step grows with every frame; that way something always moves.
    func relax(_ positions: inout [SIMD2<Double>], frame: Int) {
        var step = 0.15

        for _ in 1..<max(frame, 1) {
            step *= 1.18
        }

        var target = positions

        for spring in springs {
            for slot in 0..<3 {
                target[spring.nodes[slot]] += step * spring.weights[slot] * spring.rest
            }
        }

        var residual = zip(target, apply(positions, step: step)).map { $0 - $1 }
        var direction = residual
        var error = Self.dot(residual, residual)
        let goodEnough = 1e-6 * Double(positions.count) * (1 + 1e-4 * step * step)

        for _ in 0..<4000 where error.max() > goodEnough {
            let applied = apply(direction, step: step)
            let alpha = Self.ratio(error, Self.dot(direction, applied))

            for i in positions.indices {
                positions[i] += alpha * direction[i]
                residual[i] -= alpha * applied[i]
            }

            let next = Self.dot(residual, residual)
            let beta = Self.ratio(next, error)

            for i in direction.indices {
                direction[i] = residual[i] + beta * direction[i]
            }

            error = next
        }
    }

    /// `(I + step * AᵀA) x`.
    private func apply(_ x: [SIMD2<Double>], step: Double) -> [SIMD2<Double>] {
        var result = x

        for spring in springs {
            let (nodes, weights) = (spring.nodes, spring.weights)
            let stretch =
                weights[0] * x[nodes[0]] + weights[1] * x[nodes[1]] + weights[2] * x[nodes[2]]

            for slot in 0..<3 {
                result[nodes[slot]] += step * weights[slot] * stretch
            }
        }

        return result
    }

    /// x and y are independent systems solved side by side.
    private static func dot(_ a: [SIMD2<Double>], _ b: [SIMD2<Double>]) -> SIMD2<Double> {
        var sum = SIMD2<Double>.zero

        for i in a.indices {
            sum += a[i] * b[i]
        }

        return sum
    }

    private static func ratio(_ a: SIMD2<Double>, _ b: SIMD2<Double>) -> SIMD2<Double> {
        SIMD2(b.x > 0 ? a.x / b.x : 0, b.y > 0 ? a.y / b.y : 0)
    }
}

private extension SIMD2<Double> {
    var magnitude: Self { pointwiseMax(self, -self) }
}
