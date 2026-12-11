import AoCShared
import simd

/// Part 2: the string is far too long to draw, so only the letters the password was copied from are
/// shown: one strip per hop, each further down, with the seed at the bottom.
struct Day08Dive {
    static let cell: Float = 1.2
    static let tileWidth: Float = 1.15
    static let leadIn: Float = 2.6
    static let hopTime: Float = 2.5
    static let flightTime: Float = 2.0
    static let labelWidth: Float = 1.2
    /// How far apart the strips are.
    static let drop = SIMD3<Float>(0, -6.5, 5)
    /// Neighbors shown on either side of the letters that matter.
    static let margin = 2
    static let clusterGap: Float = 2.2

    /// The letters drawn on one level: runs of neighboring positions.
    struct Strip {
        var runs: [ClosedRange<Int>]
        /// First position in each run that a password letter comes from (its caption).
        var firsts: [Int]
        var width: Float

        init(_ positions: [Int], seedLength: Int?) {
            if let seedLength {
                runs = [1...seedLength]
                firsts = [1]
            } else {
                (runs, firsts) = ([], [])

                for position in Set(positions).sorted() {
                    let low = max(position - margin, 1)

                    if let last = runs.last, low <= last.upperBound + 1 {
                        runs[runs.count - 1] = last.lowerBound...(position + margin)
                    } else {
                        runs.append(low...(position + margin))
                        firsts.append(position)
                    }
                }
            }

            let tiles = runs.reduce(0) { $0 + $1.count }

            width = Float(tiles) * cell + Float(runs.count - 1) * clusterGap
        }

        /// Where along the strip the letter at `position` is, centered on 0.
        func x(_ position: Int) -> Float {
            var left = -width / 2

            for run in runs {
                if run.contains(position) {
                    return left + (Float(position - run.lowerBound) + 0.5) * cell
                }

                left += Float(run.count) * cell + clusterGap
            }

            return 0
        }
    }

    let chains: Day08Chains
    let strips: [Strip]
    let answer: Day08Answer
    private(set) var stage = Day08Stage()

    var end: Float { answer.end(letters: chains.positions.count) }
    private var wordWidth: Float { min(2.8, 44 / Float(chains.positions.count)) }
    private var wordCenter: SIMD3<Float> { SIMD3(0, 2, -5.5) }

    init(chains: Day08Chains) {
        self.chains = chains
        let hops = chains.hops

        answer = Day08Answer(traceStart: Self.leadIn, hopTime: Self.hopTime, hops: hops)

        strips = (0...hops)
            .map { level in
                Strip(
                    // Letters already in the seed wait a level up, and all land together.
                    chains.positions.filter { level < $0.count - 1 }.map { $0[level] },
                    seedLength: level == hops ? chains.seed.count : nil
                )
            }

        for level in strips.indices {
            addStrip(level)
        }

        for letter in chains.positions.indices {
            addChain(letter)
        }

        stage.tiles += answer.word(
            chains,
            from: chains.positions.map { SIMD4(place($0[0], level: 0), Self.tileWidth) },
            center: wordCenter,
            width: wordWidth
        )
    }

    func place(_ position: Int, level: Int) -> SIMD3<Float> {
        Float(level) * Self.drop + SIMD3(strips[level].x(position), 0, 0)
    }

    /// The level and time a letter leaves `level` for, with the last hop always into the seed strip.
    private func hop(_ chain: [Int], from level: Int) -> (level: Int, start: Float) {
        let isLast = level + 2 == chain.count
        let next = isLast ? answer.hops : level + 1

        return (next, answer.hopStart(next - 1))
    }

    /// The neighbors (or the seed) and the captions, which are there when the password lands.
    private mutating func addStrip(_ level: Int) {
        let isSeed = level == answer.hops
        let start = level == 0 ? 0.2 : answer.hopStart(level - 1) + 0.3
        let used = Set(chains.positions.filter { level < $0.count - 1 }.map { $0[level] })
        let lands = answer.hopStart(level - 1) + Self.flightTime

        for (run, first) in zip(strips[level].runs, strips[level].firsts) {
            for position in run where isSeed || !used.contains(position) {
                var tile = Day08Tile(
                    home: SIMD4(place(position, level: level), Self.tileWidth),
                    start: start + 0.03 * Float(position - run.lowerBound),
                    duration: 0.6,
                    character: isSeed ? chains.seed[position - 1] : 0,
                    color: isSeed ? position - 1 : nil,
                    flags: DAY08_PLATE | DAY08_POPS | (isSeed ? DAY08_KNOWN : 0)
                )

                if isSeed {
                    tile.meta.litAt = lands
                    tile.meta.revealAt = answer.reveal(level)
                }

                stage.tiles.append(tile)
            }

            let origin = place(first, level: level) + SIMD3(-0.2, 0, -1.4)

            stage.tiles += Day08Tile.caption(
                isSeed ? "SEED" : Day08Scene.grouped(first),
                at: origin,
                width: Self.labelWidth,
                start: start + 0.3
            )
        }
    }

    /// One password letter's blank tiles, each flying out of the one before it, and the arcs they
    /// leave behind.
    private mutating func addChain(_ letter: Int) {
        let chain = chains.positions[letter]
        let color = chains.color(letter)
        let raised = SIMD3<Float>(0, 0.3, 0)

        var top = Day08Tile(
            home: SIMD4(place(chain[0], level: 0), Self.tileWidth),
            start: 0.6 + 0.06 * Float(letter),
            duration: 0.6,
            character: chains.seed[color],
            color: color,
            flags: DAY08_PLATE | DAY08_POPS
        )

        top.meta.litAt = top.flight.start
        top.meta.revealAt = answer.reveal(0)
        stage.tiles.append(top)

        for level in chain.indices.dropLast() {
            let next = hop(chain, from: level)
            let from = place(chain[level], level: level) + raised
            let to = place(chain[level + 1], level: next.level)
            let swing = swing(letter, from: level, to: next.level)

            var tile = Day08Tile(
                home: SIMD4(to, Self.tileWidth),
                start: next.start,
                duration: Self.flightTime,
                character: chains.seed[color],
                color: color,
                flags: DAY08_PLATE | (next.level == answer.hops ? DAY08_ABSORBED : 0)
            )

            tile.flight.from = SIMD4(from, Self.tileWidth)
            tile.flight.lift = swing.lift
            tile.flight.sway = swing.sway
            tile.meta.litAt = next.start
            tile.meta.revealAt = answer.reveal(next.level)
            stage.tiles.append(tile)

            stage.arcs.append(
                Day08Arc(
                    from: from,
                    to: to + raised,
                    start: next.start,
                    duration: Self.flightTime,
                    revealStart: answer.reveal(next.level),
                    revealEnd: answer.reveal(level),
                    lift: swing.lift,
                    sway: swing.sway,
                    color: UInt32(color),
                    pad: 0
                )
            )
        }
    }

    /// The letters that land side by side turn as one piece: one end swings out, the other hardly.
    private func swing(_ letter: Int, from level: Int, to next: Int) -> (lift: Float, sway: Float) {
        guard next < answer.hops,
            let run = strips[next].runs
                .first(where: {
                    $0.contains(chains.positions[letter][level + 1])
                })
        else {
            return (1.5, 0)
        }

        let group = chains.positions.indices.filter { other in
            let chain = chains.positions[other]

            return chain.count > level + 2 && run.contains(chain[level + 1])
        }

        let rank = Float(group.firstIndex(of: letter) ?? 0)
        let turned = level.isMultiple(of: 2) ? rank : Float(group.count - 1) - rank

        return (1.5 + 0.16 * turned, 0.46 * turned)
    }

    // MARK: Camera

    /// The level being looked at, gliding along with the hops.
    private func level(at time: Float) -> Float {
        let position = (time - answer.traceStart) / Self.hopTime

        guard position > 0 else {
            return 0
        }

        let hop = min(position.rounded(.down), Float(answer.hops))
        let glide = simd_smoothstep(0.1, 0.85, position - hop)

        return min(hop + glide, Float(answer.hops))
    }

    /// 0 while diving, 1 once the whole way down is in view.
    private func overview(at time: Float) -> Float {
        simd_smoothstep(answer.returnStart - 0.4, answer.returnStart + 2.4, time)
    }

    func focus(at time: Float) -> SIMD3<Float> {
        let bottom = Float(answer.hops) * Self.drop

        return simd_mix(
            level(at: time) * Self.drop + SIMD3(0, 0, -0.5),
            simd_mix(wordCenter, bottom, SIMD3(repeating: 0.42)),
            SIMD3(repeating: overview(at: time))
        )
    }

    func radius(at time: Float) -> Float {
        let level = level(at: time)
        let below = min(Int(level), strips.count - 1)
        let next = min(below + 1, strips.count - 1)
        let width = simd_mix(strips[below].width, strips[next].width, level - Float(below))
        let close = max(width / 2 / 1.5, 9)
        let whole = simd_distance(Float(answer.hops) * Self.drop, wordCenter) * 0.5 + 1.5

        return simd_mix(close, whole, overview(at: time))
    }
}
