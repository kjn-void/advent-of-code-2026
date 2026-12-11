import AoCRender
import AoCShared
import Foundation
import simd

/// The stretch of the warehouse on screen. World x 0 is in the middle.
struct Day11View {
    /// Accumulator value in the middle.
    var center: Double
    /// World units per accumulator value.
    var scale: Double

    func x(_ acc: Double) -> Float { Float((acc - center) * scale) }

    /// Between two views, zooming evenly and straight at the goal.
    static func between(_ from: Self, _ to: Self, _ amount: Float) -> Self {
        let amount = Double(amount)
        let scale = from.scale * pow(to.scale / from.scale, amount)
        let spans = (from: 1 / from.scale, to: 1 / to.scale)
        let isZooming = abs(spans.from - spans.to) > 1e-6 * spans.from
        let traveled = isZooming ? (spans.from - 1 / scale) / (spans.from - spans.to) : amount

        return Self(center: from.center + (to.center - from.center) * traveled, scale: scale)
    }
}

/// Where the timeline is: 2 steps of lead-in, one step per line, and the ending.
struct Day11Moment {
    static let leadIn = 2
    static let ending = 5

    /// The line being run (the first during the lead-in, the last during the ending).
    let line: Int
    /// How far into that line.
    let progress: Float
    /// Steps since the start.
    let time: Float
    /// Steps since the ending started, or 0.
    let ended: Float

    init(time: Float, lines: Int) {
        self.time = time
        let position = time - Float(Self.leadIn)

        line = min(max(Int(position.rounded(.down)), 0), lines - 1)
        progress = min(max(position - Float(line), 0), 1)
        ended = max(position - Float(lines), 0)
    }

    /// How far the line's movement has come.
    var moved: Float { simd_smoothstep(0.16, 0.70, progress) }
    var hasLanded: Bool { progress >= 0.70 }
    /// How far the view has gone to the next line's.
    var panned: Float { simd_smoothstep(0.72, 1, progress) }

    /// How strongly the line's condition is shown.
    var highlight: Float {
        simd_smoothstep(0.02, 0.14, progress) - simd_smoothstep(0.70, 0.80, progress)
    }

    /// The flash on landing.
    var flash: Float { hasLanded ? exp(-14 * (progress - 0.70)) : 0 }
}

/// One frame's boxes and text.
struct Day11Stage {
    /// World x the aisle extends to on either side, off screen.
    static let reach: Float = 20
    static let ink = SIMD4<Float>(0.95, 0.96, 1, 1)
    static let quiet = SIMD4<Float>(0.42, 0.55, 0.72, 1)
    static let runs = SIMD4<Float>(0.35, 0.95, 0.50, 1)
    static let skips = SIMD4<Float>(1.0, 0.30, 0.25, 1)
    static let folds = SIMD4<Float>(0.45, 0.80, 1.0, 1)

    private(set) var boxes: [AoCInstance] = []
    private(set) var labels: [Day11Label] = []

    mutating func box(_ center: SIMD3<Float>, _ size: SIMD3<Float>, _ color: SIMD4<Float>) {
        guard abs(center.x) - size.x / 2 < Self.reach + 4 else {
            return
        }

        var instance = AoCInstance()

        instance.position = center
        instance.scale = size
        instance.color = color
        boxes.append(instance)
    }

    mutating func text(
        _ text: String,
        at center: SIMD3<Float>,
        pixel: Float,
        color: SIMD4<Float> = ink
    ) {
        var label = Day11Label()

        label.center = center
        label.color = color
        label.head = SceneUtil.pack(text)
        label.tail = SceneUtil.pack(text.dropFirst(16))
        label.length = UInt32(min(text.utf8.count, Int(DAY11_LABEL_CHARS)))
        label.pixel = pixel
        labels.append(label)
    }

    // MARK: The aisle

    /// The floor, and a ruler along its front edge.
    mutating func aisle(_ view: Day11View) {
        box(SIMD3(0, -0.65, 0.2), SIMD3(2 * Self.reach, 1.3, 6.4), SIMD4(0.045, 0.055, 0.085, 1))

        for (tick, isMajor) in Self.ticks(view) {
            let x = view.x(Double(tick))

            box(
                SIMD3(x, 0.02, isMajor ? 2.75 : 3.1),
                SIMD3(isMajor ? 0.07 : 0.035, 0.06, isMajor ? 1.2 : 0.5),
                isMajor ? Self.quiet : 0.5 * Self.quiet + SIMD4(0, 0, 0, 0.5)
            )

            if isMajor, abs(x) < 14 {
                text(
                    Day11Replay.short(tick),
                    at: SIMD3(x, -0.65, 3.45),
                    pixel: 0.062,
                    color: Self.quiet
                )
            }
        }
    }

    /// The values marked on the ruler; the major ones have their number on it.
    private static func ticks(_ view: Day11View) -> [(acc: Int64, isMajor: Bool)] {
        let spacing = tickSpacing(for: 3.8 / view.scale)
        let minor = max(spacing / (spacing.description.first == "2" ? 4 : 5), 1)
        let edge = Double(reach) / view.scale
        let first = Int64(((view.center - edge) / Double(minor)).rounded(.up))
        let last = max(Int64(((view.center + edge) / Double(minor)).rounded(.down)), first)

        return (first...last).map { ($0 * minor, ($0 * minor).isMultiple(of: spacing)) }
    }

    /// The smallest 1, 2 or 5 followed by zeros that is at least `least`.
    static func tickSpacing(for least: Double) -> Int64 {
        var power: Int64 = 1

        while Double(power) * 10 < least {
            power *= 10
        }

        return [1, 2, 5, 10].map { $0 * power }.first { Double($0) >= least } ?? power * 10
    }

    /// The racks along the back, with some parcels on them.
    mutating func shelves(_ view: Day11View) {
        let levels: [Float] = [1.3, 2.6, 3.9]
        let steel = SIMD4<Float>(0.10, 0.13, 0.20, 1)

        for level in levels {
            box(SIMD3(0, level, -2.3), SIMD3(2 * Self.reach, 0.1, 1.2), steel)
        }

        for (acc, isMajor) in Self.ticks(view) {
            let x = view.x(Double(acc))

            if isMajor {
                box(SIMD3(x, 2.1, -2.3), SIMD3(0.16, 4.2, 1.3), steel)
            }

            for (index, level) in levels.dropLast().enumerated() {
                parcel(Int(truncatingIfNeeded: acc) &+ index, at: SIMD3(x + 0.45, level, -2.3))
            }
        }
    }

    /// One of the other parcels, or an empty place.
    private mutating func parcel(_ number: Int, at place: SIMD3<Float>) {
        let size = 0.25 + 0.45 * SceneUtil.random(number, 0)

        guard SceneUtil.random(number, 1) < 0.6 else {
            return
        }

        let shade = 0.10 + 0.10 * SceneUtil.random(number, 2)

        box(
            place + SIMD3(0, 0.05 + size / 2, 0),
            SIMD3(0.45, size, 0.6),
            SIMD4(1.2 * shade, 0.95 * shade, 0.75 * shade, 1)
        )
    }

    /// Lights up the half of the aisle that meets a condition.
    mutating func condition(
        _ instruction: Day11Instruction,
        view: Day11View,
        color: SIMD4<Float>,
        strength: Float
    ) {
        guard let cut = instruction.cut, strength > 0.01 else {
            return
        }

        let x = min(max(view.x(Double(cut) - 0.5), -Self.reach), Self.reach)
        let isLower = instruction.condition == DAY11_IF_LESS
        let range = isLower ? (-Self.reach, x) : (x, Self.reach)
        var tint = color

        tint.w = 0.20 * strength

        box(
            SIMD3((range.0 + range.1) / 2, 0.06, 0.2),
            SIMD3(max(range.1 - range.0, 0.01), 0.08, 6.2),
            tint
        )

        tint.w = 0.35 * strength
        box(SIMD3(x, 1.6, 0), SIMD3(0.06, 3.2, 3.6), tint)
    }

    // MARK: Signs

    /// The line of the program being run.
    mutating func sign(_ instruction: Day11Instruction, color: SIMD4<Float>) {
        let y: Float = instruction.isConditional ? 9.3 : 8.7

        text(instruction.body, at: SIMD3(0, y, -2), pixel: 0.14)
        text(instruction.guardText, at: SIMD3(0, 7.8, -2), pixel: 0.105, color: color)
    }

    /// One small box per line of the program along the bottom: what it did, and which one is up.
    mutating func progressBar(_ colors: [SIMD4<Float>], current: Int?) {
        let pitch = 21 / Float(max(colors.count, 1))

        for (line, color) in colors.enumerated() {
            let isCurrent = line == current

            box(
                SIMD3((Float(line) + 0.5) * pitch - 10.5, -3.35, 3),
                SIMD3(0.7 * pitch, isCurrent ? 0.6 : 0.26, 0.1),
                isCurrent ? Self.ink : color
            )
        }
    }

    // MARK: Part 1

    /// A wooden crate with the item number on it, standing on `base`.
    mutating func crate(at base: SIMD3<Float>, number: Int64) {
        let wood = SIMD4<Float>(0.62, 0.36, 0.14, 1)
        let plank = SIMD4<Float>(0.80, 0.52, 0.24, 1)
        let center = base + SIMD3(0, 0.85, 0)

        box(center, SIMD3(1.6, 1.6, 1.6), wood)

        for side: Float in [-1, 1] {
            box(center + SIMD3(0.72 * side, 0, 0), SIMD3(0.24, 1.74, 1.74), plank)
            box(center + SIMD3(0, 0.72 * side, 0), SIMD3(1.74, 0.24, 1.74), plank)
        }

        box(center + SIMD3(0, 0, 0.82), SIMD3(1.2, 0.62, 0.06), SIMD4(0.95, 0.92, 0.82, 1))

        text(
            "\(number)",
            at: center + SIMD3(0, 0, 0.88),
            pixel: 0.045,
            color: SIMD4(0.06, 0.05, 0.05, 1)
        )
    }

    /// The hinge the crate swings over, the arm that holds it, and the way it goes.
    mutating func crane(pivot: Float, reach: Float, angle: Float) {
        box(SIMD3(pivot, 0.4, 0), SIMD3(0.3, 0.8, 0.9), Self.folds)

        for dot in 1..<24 {
            let place = Self.swing(reach, .pi * Float(dot) / 24)
            let isBehind = .pi * Float(dot) / 24 < angle

            box(
                SIMD3(pivot + place.x, place.y + 0.85, 0),
                SIMD3(repeating: 0.10),
                isBehind ? Self.folds : 0.65 * Self.folds + SIMD4(0, 0, 0, 0.35)
            )
        }

        let hand = Self.swing(reach, angle)

        for link in 1..<14 {
            let along = Float(link) / 14

            box(
                SIMD3(pivot + along * hand.x, 0.8 + along * (hand.y + 0.05), 0),
                SIMD3(0.14, 0.14, 0.14),
                SIMD4(0.85, 0.75, 0.25, 1)
            )
        }
    }

    /// Where something `reach` from a hinge is after turning by `angle`. Long arms are squashed to
    /// stay on screen.
    static func swing(_ reach: Float, _ angle: Float) -> SIMD2<Float> {
        SIMD2(reach * cos(angle), 9 * abs(reach) / (abs(reach) + 9) * sin(angle))
    }
}
