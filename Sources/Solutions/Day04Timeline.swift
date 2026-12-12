// Day 4's visualization timeline (Day04Scene): part 2's race of every candidate period.

/// Part 2's story, from where every candidate period first clashes (`day04_first_clash`).
///
/// The replay kernel `day04_first_clash` assigns each candidate period to one thread. Each scans
/// the joined barcode and stops at its first clash. The timeline:
///   * demo: one small thread (`demo`) checks color after color against its tape until it clashes
///   * race: every thread at once; the close-up follows the near miss (`nearMiss`), then the answer
///   * best: the threads that reached the end (`fits`) meet `atomic_fetch_min`; the smallest stays
///   * finale (stepCount's last steps)
struct Day04Race: Sendable {
    enum Phase: Equatable {
        case demo, race, best, done
    }

    /// What one frame shows.
    struct State {
        var phase: Phase
        /// The thread in the close-up (0: none) and its first clash (`count` when it fits).
        var thread: Int
        var clashesAt: Int
        /// The close-up's read head (colors checked by `thread`) and the race's clock.
        var head: Double
        var clock: Double
        /// The atomic minimum's line as a period (nil: not shown).
        var bestLane: Double?
        var finale: Float
        /// One color at a time (the demo and the near miss's clash).
        var stepping = false
    }

    /// Colors in the joined barcode.
    let count: Int
    /// First clashing color per period `p = 1 ..< count` (at `p - 1`), or `count` when `p` fits.
    let clashes: [Int]
    let answer: Int
    /// Periods that fit, smallest first.
    let fits: [Int]
    /// A small period that survives a while, for the demo, and the period that gets furthest
    /// before the answer.
    let demo: Int?
    let nearMiss: Int?
    private let sortedClashes: [Int]

    // Timeline positions (steps).
    let raceStart: Double
    let bestStart: Double
    let end: Double
    private let demoKeys: [SIMD2<Double>]
    private let raceKeys: [SIMD2<Double>]
    /// The close-up switches from `nearMiss` to the answer here, after stepping through its clash from
    /// `nearStepping`.
    private let switchTime: Double
    private let nearStepping: Double

    /// `colors` (the joined barcode, `?` = 0) paces the colors shown one at a time.
    init(count: Int, clashes: [Int], colors: [UInt8] = []) {
        self.count = count
        self.clashes = clashes
        let fits = clashes.indices.filter { clashes[$0] >= count }.map { $0 + 1 }

        self.fits = fits
        let answer = fits.first ?? count

        self.answer = answer
        sortedClashes = clashes.sorted()
        func clash(_ p: Int) -> Int { clashes[p - 1] }
        let small = Array(2..<max(2, min(9, answer)))
        let demo = small.max { (clash($0), -$0) < (clash($1), -$1) } ?? (answer > 1 ? 1 : nil)

        self.demo = demo
        let nearMiss = (1..<max(answer, 1)).max { (clash($0), $0) < (clash($1), $1) }

        self.nearMiss = nearMiss

        // The demo: a beat, then every color up to the clash.
        var builder = KeyframeBuilder(count: count, colors: colors)

        if let demo {
            builder.addBeat(1.5, at: 0)
            builder.stepThrough(from: 0, to: clash(demo))
        }

        demoKeys = builder.keys
        raceStart = builder.time

        // The race: a beat, fast until the near miss starts checking (its second row), one color
        // at a time to its clash, then fast to the end.
        builder.keys = [SIMD2(builder.time, 0)]
        builder.advance(1.5, value: 0)
        var nearStepping = builder.time

        if let nearMiss, clash(nearMiss) < count {
            builder.advance(6, value: Double(nearMiss))
            nearStepping = builder.time
            builder.stepThrough(from: nearMiss, to: clash(nearMiss))
        }

        switchTime = builder.time
        builder.advance(12, value: Double(count))
        raceKeys = builder.keys
        self.nearStepping = nearStepping
        bestStart = builder.time
        end = builder.time + 4
    }

    private struct KeyframeBuilder {
        let count: Int
        let colors: [UInt8]
        var keys: [SIMD2<Double>] = []
        var time = 0.0

        mutating func addBeat(_ duration: Double, at value: Double) {
            keys.append(SIMD2(time, value))
            advance(duration, value: value)
        }

        mutating func advance(_ duration: Double, value: Double) {
            time += duration
            keys.append(SIMD2(time, value))
        }

        /// One color at a time from `first` to the clash at `last`: a readable color takes 1.2
        /// steps and a `?` 0.4; then a hold on the clash, just after it lands.
        mutating func stepThrough(from first: Int, to last: Int) {
            for i in first...max(first, min(last, count - 1)) {
                time += i < colors.count && colors[i] == 0 ? 0.4 : 1.2
                keys.append(SIMD2(time, Double(i + 1)))
            }

            keys[keys.count - 1] = SIMD2(time, Double(last) + 0.8)
            advance(2.5, value: Double(last) + 0.8)
        }
    }

    /// Piecewise-linear `keys` (time, value) at `time`.
    private static func value(_ keys: [SIMD2<Double>], at time: Double) -> Double {
        guard let first = keys.first, time > first.x else {
            return keys.first?.y ?? 0
        }

        for (a, b) in zip(keys, keys.dropFirst()) where time < b.x {
            return a.y + (b.y - a.y) * (time - a.x) / (b.x - a.x)
        }

        return keys.last!.y
    }

    func clash(_ p: Int) -> Int { p >= 1 && p <= clashes.count ? clashes[p - 1] : count }

    /// Threads still running after `clock` colors (those that fit run to the end).
    func alive(after clock: Double) -> Int {
        let checked = Int(clock)
        // First index whose clash is past `checked`.
        var low = 0
        var high = sortedClashes.count

        while low < high {
            let mid = (low + high) / 2

            if sortedClashes[mid] < checked {
                low = mid + 1
            } else {
                high = mid
            }
        }

        return sortedClashes.count - low
    }

    func state(at time: Double) -> State {
        if time < raceStart, let demo {
            let clash = clash(demo)

            return State(
                phase: .demo,
                thread: demo,
                clashesAt: clash,
                head: Self.value(demoKeys, at: time),
                clock: 0,
                bestLane: nil,
                finale: 0,
                stepping: true
            )
        }

        if time < bestStart {
            let clock = Self.value(raceKeys, at: time)
            let thread = time < switchTime ? nearMiss ?? answer : answer
            let clash = clash(thread)

            return State(
                phase: .race,
                thread: thread,
                clashesAt: clash,
                head: min(clock, Double(clash) + 0.8),
                clock: clock,
                bestLane: nil,
                finale: 0,
                stepping: time >= nearStepping && time < switchTime
            )
        }

        let rise = min(max((time - bestStart - 0.5) / 2, 0), 1)
        let eased = rise * rise * (3 - 2 * rise)
        let top = Double(fits.last ?? count) + 0.5

        return State(
            phase: time < end ? .best : .done,
            thread: answer,
            clashesAt: clash(answer),
            head: Double(count),
            clock: Double(count),
            bestLane: top + (Double(answer) - top) * eased,
            finale: Float(min(max((time - end) / 2, 0), 1))
        )
    }
}
