import AoCShared
import simd

/// What one part of Day 8's visualization draws, and when (times in timeline steps).
struct Day08Stage {
    var tiles: [Day08Tile] = []
    var arcs: [Day08Arc] = []
    /// When everything off the traces goes dark.
    var dimAt: Float = .infinity
}

/// How each password letter gets back to the seed.
struct Day08Chains {
    let seed: [UInt8]
    /// Each password letter's positions (1-based), from the password to the seed.
    let positions: [[Int]]

    /// The most copies any password letter is away from the seed.
    var hops: Int { (positions.map(\.count).max() ?? 1) - 1 }

    init(seed: [UInt8], start: Int, length: Int) {
        self.seed = seed

        positions = (start..<(start + length))
            .map { first in
                var chain = [first]

                while let position = chain.last, position > seed.count {
                    chain.append(Self.source(of: position, seedLength: seed.count).position)
                }

                return chain
            }
    }

    /// The step that wrote the letter at `position` (past the seed), and where it copied it from.
    static func source(of position: Int, seedLength: Int) -> (step: Int, position: Int) {
        let offset = position - seedLength
        var step = max(Int((2 * Double(offset)).squareRoot()), 1)

        while step * (step + 1) / 2 < offset {
            step += 1
        }

        while step * (step - 1) / 2 >= offset {
            step -= 1
        }

        return (step, 2 * step - (offset - step * (step - 1) / 2))
    }

    /// Index of the seed letter that password letter `letter` is a copy of.
    func color(_ letter: Int) -> Int { (positions[letter].last ?? 1) - 1 }
}

extension Day08Tile {
    /// A tile resting at `home` (w: its width) that appears there at `start`.
    init(
        home: SIMD4<Float>,
        start: Float,
        duration: Float,
        character: UInt8,
        color: Int?,
        flags: UInt32
    ) {
        self.init()
        flight.home = home
        flight.from = home
        flight.start = start
        flight.duration = duration
        meta.litAt = .infinity
        meta.revealAt = .infinity
        meta.character = UInt32(character)
        meta.color = color.map(UInt32.init) ?? DAY08_NO_COLOR
        meta.flags = flags
    }

    /// `text` without plates, its first letter at `origin`.
    static func caption(
        _ text: String,
        at origin: SIMD3<Float>,
        width: Float,
        start: Float
    ) -> [Self] {
        let advance = width * 6 / 9

        return text.utf8.enumerated()
            .filter { $0.element != UInt8(ascii: " ") }
            .map { index, character in
                Self(
                    home: SIMD4(origin + SIMD3(Float(index) * advance, 0, 0), width),
                    start: start + 0.02 * Float(index),
                    duration: 0.4,
                    character: character,
                    color: nil,
                    flags: DAY08_POPS
                )
            }
    }
}

/// The times at which the traces run to the seed and the answer comes back: the same in both parts.
struct Day08Answer {
    let traceStart: Float
    let hopTime: Float
    let hops: Int
    static let returnHop: Float = 0.8
    static let stagger: Float = 0.07
    static let growth: Float = 1.3
    static let rest: Float = 3.5

    func hopStart(_ hop: Int) -> Float { traceStart + Float(hop) * hopTime }
    var returnStart: Float { hopStart(hops) + 0.6 }

    /// When the answer, on its way back from the seed, gets to the letters `level` hops from the
    /// password.
    func reveal(_ level: Int) -> Float { returnStart + Float(hops - level) * Self.returnHop }
    var wordStart: Float { reveal(0) + 0.3 }

    func end(letters: Int) -> Float {
        wordStart + Float(letters) * Self.stagger + Self.growth + Self.rest
    }

    /// The password, growing out of its tiles into a line of big ones centered on `center`.
    func word(
        _ chains: Day08Chains,
        from origins: [SIMD4<Float>],
        center: SIMD3<Float>,
        width: Float
    ) -> [Day08Tile] {
        origins.enumerated()
            .map { letter, origin in
                let column = Float(letter) - Float(origins.count - 1) / 2
                let color = chains.color(letter)

                var tile = Day08Tile(
                    home: SIMD4(center + SIMD3(column * width, 0, 0), width),
                    start: wordStart + Float(letter) * Self.stagger,
                    duration: Self.growth,
                    character: chains.seed[color],
                    color: color,
                    flags: DAY08_PLATE | DAY08_KNOWN | DAY08_FINAL
                )

                tile.flight.from = origin
                tile.flight.lift = 4
                return tile
            }
    }
}

/// Part 1: the string as a triangle. Step N appends N letters, which makes it row N, centered under
/// the seed.
struct Day08Triangle {
    static let cell: Float = 1.2
    static let tileWidth: Float = 1.15
    static let leadIn: Float = 1.8
    /// Scenes draw one tile per letter, so the triangle has to stay reasonably small.
    static let maxRows = 150

    let chains: Day08Chains
    let rows: Int
    /// Start and flight time of each step's copy.
    let steps: [SIMD2<Float>]
    let answer: Day08Answer
    private(set) var stage = Day08Stage()

    var end: Float { answer.end(letters: chains.positions.count) }
    private var buildEnd: Float { steps.last.map { $0.x + $0.y } ?? Self.leadIn }

    private var wordWidth: Float {
        min(3.4, max(Float(rows), 24) * Self.cell / Float(chains.positions.count))
    }

    private var wordZ: Float { Self.z(row: rows) + 1.2 + wordWidth }

    /// Nil if the password is too far in to draw everything before it.
    init?(chains: Day08Chains) {
        let last = chains.positions.last?.first ?? 1
        let seedLength = chains.seed.count

        rows =
            last > seedLength
            ? Day08Chains.source(of: last, seedLength: seedLength).step : 0

        guard rows <= Self.maxRows else {
            return nil
        }

        self.chains = chains
        steps = Self.schedule(rows: rows)
        let built = steps.last.map { $0.x + $0.y } ?? Self.leadIn

        answer = Day08Answer(traceStart: built + 1.4, hopTime: 1.3, hops: chains.hops)
        stage.dimAt = built + 0.3
        addString()
        addTraces()

        stage.tiles += answer.word(
            chains,
            from: chains.positions.map { SIMD4(place($0[0]), Self.tileWidth) },
            center: SIMD3(0, 0.6, wordZ),
            width: wordWidth
        )
    }

    /// The first steps take their time; the later ones overlap.
    private static func schedule(rows: Int) -> [SIMD2<Float>] {
        var start = leadIn
        var duration: Float = 2.4

        return (0..<rows)
            .map { _ in
                defer {
                    start += duration
                    duration = max(duration * 0.82, 0.16)
                }

                return SIMD2(start, max(0.85 * duration, 0.9))
            }
    }

    private static func z(row: Int) -> Float { row == 0 ? 0 : Float(row) * cell + 0.6 }

    /// Row (0 is the seed) and column of the letter at `position`.
    private func slot(_ position: Int) -> (row: Int, column: Int) {
        let seedLength = chains.seed.count

        guard position > seedLength else {
            return (0, position - 1)
        }

        let row = Day08Chains.source(of: position, seedLength: seedLength).step

        return (row, position - seedLength - row * (row - 1) / 2 - 1)
    }

    func place(_ position: Int) -> SIMD3<Float> {
        let (row, column) = slot(position)
        let count = row == 0 ? chains.seed.count : row

        return SIMD3((Float(column) - Float(count - 1) / 2) * Self.cell, 0, Self.z(row: row))
    }

    private mutating func addString() {
        var colors = Array(chains.seed.indices)

        for (index, letter) in chains.seed.enumerated() {
            var tile = Day08Tile(
                home: SIMD4(place(index + 1), Self.tileWidth),
                start: 0.3 + 0.1 * Float(index) * 8 / Float(chains.seed.count),
                duration: 0.6,
                character: letter,
                color: index,
                flags: DAY08_PLATE | DAY08_KNOWN | DAY08_POPS
            )

            tile.meta.position = UInt32(index + 1)
            stage.tiles.append(tile)
        }

        for row in stride(from: 1, through: rows, by: 1) {
            let (start, flight) = (steps[row - 1].x, steps[row - 1].y)

            for column in 0..<row {
                let source = 2 * row - 1 - column
                let color = colors[source - 1]

                var tile = Day08Tile(
                    home: SIMD4(place(colors.count + 1), Self.tileWidth),
                    start: start,
                    duration: flight,
                    character: chains.seed[color],
                    color: color,
                    flags: DAY08_PLATE | DAY08_KNOWN
                )

                tile.flight.from = SIMD4(place(source) + SIMD3(0, 0.3, 0), Self.tileWidth)
                // The ribbon turns in the air: one end swings out towards the viewer, over the other.
                let along = row > 1 ? Float(column) / Float(row - 1) : 0

                tile.flight.lift = 1.5 + min(Float(row) * 0.4, 4) * along
                tile.flight.sway = min(Float(row - 1) * 0.7, 9) * (along - 0.5)
                colors.append(color)
                tile.meta.position = UInt32(colors.count)
                stage.tiles.append(tile)
            }

            addNumber(row: row, start: start)
        }
    }

    /// The step's number, left of its row.
    private mutating func addNumber(row: Int, start: Float) {
        let text = "\(row)"
        let width: Float = 0.9
        let left = -Float(row) / 2 * Self.cell - 0.7 - Float(text.count) * width * 6 / 9

        stage.tiles += Day08Tile.caption(
            text,
            at: SIMD3(left, 0, Self.z(row: row)),
            width: width,
            start: start
        )
    }

    private mutating func addTraces() {
        // Captions sit between the rows, so look tiles up by the position they carry.
        var tileAt: [Int: Int] = [:]

        for (index, tile) in stage.tiles.enumerated() where tile.meta.position > 0 {
            tileAt[Int(tile.meta.position)] = index
        }

        func light(_ position: Int, level: Int) {
            guard let index = tileAt[position] else {
                return
            }

            let lit = level == 0 ? stage.dimAt : answer.hopStart(level)

            stage.tiles[index].meta.litAt = min(stage.tiles[index].meta.litAt, lit)

            stage.tiles[index].meta.revealAt = min(
                stage.tiles[index].meta.revealAt,
                answer.reveal(level)
            )
        }

        let raised = SIMD3<Float>(0, 0.3, 0)

        for (letter, chain) in chains.positions.enumerated() {
            for (level, position) in chain.enumerated() {
                light(position, level: level)

                guard level + 1 < chain.count else {
                    continue
                }

                let (from, to) = (place(position) + raised, place(chain[level + 1]) + raised)

                stage.arcs.append(
                    Day08Arc(
                        from: from,
                        to: to,
                        start: answer.hopStart(level),
                        duration: answer.hopTime,
                        revealStart: answer.reveal(level + 1),
                        revealEnd: answer.reveal(level),
                        lift: 1 + 0.18 * simd_distance(from, to) + 0.12 * Float(letter),
                        sway: 0,
                        color: UInt32(chains.color(letter)),
                        pad: 0
                    )
                )
            }
        }
    }

    // MARK: Camera

    /// How many rows there are at `time`, gliding from one to the next.
    private func rowsShown(at time: Float) -> Float {
        guard let index = steps.lastIndex(where: { $0.x <= time }) else {
            return 1
        }

        let next = index + 1 < steps.count ? steps[index + 1].x : steps[index].x + steps[index].y
        let progress = min((time - steps[index].x) / max(next - steps[index].x, 0.01), 1)

        return min(Float(index + 1) + progress, Float(max(rows, 1)))
    }

    private func wordShown(at time: Float) -> Float {
        simd_smoothstep(answer.wordStart - 1, answer.wordStart + 0.8, time)
    }

    private func depth(at time: Float) -> Float {
        let rows = rowsShown(at: time + 0.5)

        return simd_mix(
            Self.z(row: 1) + (rows - 1) * Self.cell,
            wordZ + wordWidth / 2,
            wordShown(at: time)
        )
    }

    func focus(at time: Float) -> SIMD3<Float> { SIMD3(0, 0, depth(at: time) * 0.55) }

    func radius(at time: Float) -> Float {
        let width = max(rowsShown(at: time + 0.5), Float(chains.seed.count)) * Self.cell + 4

        return max(depth(at: time) * 0.49 + 1.8, width / 2 / 1.5, 5)
    }
}
