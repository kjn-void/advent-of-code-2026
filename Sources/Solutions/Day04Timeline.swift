// Day 4's visualization timelines (Day04Scene): part 1's pace through the barcodes and part 2's race.

/// Maps a part's timeline onto its items (barcodes in part 1, periods in part 2). Each segment of
/// items gets its own number of steps per item, so one playback speed shows a slow, readable intro,
/// a fast middle and, in part 2, a slow approach to the answer.
struct Day04Pace {
    struct Segment {
        let items: Int
        let stepsPerItem: Double
    }

    let segments: [Segment]

    init(_ segments: [Segment]) {
        self.segments = segments.filter { $0.items > 0 }
    }

    var itemCount: Int { segments.reduce(0) { $0 + $1.items } }
    /// Timeline steps until the last item ends.
    var itemSteps: Double { segments.reduce(0) { $0 + Double($1.items) * $1.stepsPerItem } }

    /// The item at timeline position `time` (in steps) and the progress through it, or nil past the
    /// last item.
    func item(at time: Double) -> (index: Int, progress: Float)? {
        var time = max(time, 0)
        var first = 0
        for segment in segments {
            let span = Double(segment.items) * segment.stepsPerItem
            if time < span {
                let position = time / segment.stepsPerItem
                let index = min(Int(position), segment.items - 1)
                return (first + index, Float(position - Double(index)))
            }
            time -= span
            first += segment.items
        }
        return nil
    }

    /// Timeline steps one item takes.
    func stepsPerItem(_ index: Int) -> Double {
        var first = 0
        for segment in segments {
            if index < first + segment.items { return segment.stepsPerItem }
            first += segment.items
        }
        return segments.last?.stepsPerItem ?? 1
    }

    /// Timeline position where item `index` starts.
    func start(of index: Int) -> Double {
        var time = 0.0
        var first = 0
        for segment in segments {
            if index < first + segment.items { return time + Double(index - first) * segment.stepsPerItem }
            time += Double(segment.items) * segment.stepsPerItem
            first += segment.items
        }
        return time
    }
}

/// Part 2's story, from where every candidate period first fails (`day04_first_clash`).
///
/// `day04_giant` runs one thread per candidate period, all at once; each scans the joined barcode
/// and stops at its first clash. The timeline:
///   * demo: one small thread (`demo`) checks color after color against its tape until it clashes
///   * race: every thread at once; the close-up follows the near miss (`near`), then the answer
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
        var threadFail: Int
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
    let fails: [Int]
    let answer: Int
    /// Periods that fit, smallest first.
    let fits: [Int]
    /// A small period that survives a while, for the demo, and the period that gets furthest
    /// before the answer.
    let demo: Int?
    let near: Int?
    private let sortedFails: [Int]

    // Timeline positions (steps).
    let raceStart: Double
    let bestStart: Double
    let end: Double
    private let demoKeys: [SIMD2<Double>]
    private let raceKeys: [SIMD2<Double>]
    /// The close-up switches from `near` to the answer here, after stepping through its clash from
    /// `nearStepping`.
    private let switchTime: Double
    private let nearStepping: Double

    /// `colors` (the joined barcode, `?` = 0) paces the colors shown one at a time.
    init(count: Int, fails: [Int], colors: [UInt8] = []) {
        self.count = count
        self.fails = fails
        let fits = fails.indices.filter { fails[$0] >= count }.map { $0 + 1 }
        self.fits = fits
        let answer = fits.first ?? count
        self.answer = answer
        sortedFails = fails.sorted()
        func fail(_ p: Int) -> Int { fails[p - 1] }
        let small = Array(2..<max(2, min(9, answer)))
        let demo = small.max { (fail($0), -$0) < (fail($1), -$1) } ?? (answer > 1 ? 1 : nil)
        self.demo = demo
        let near = (1..<max(answer, 1)).max { (fail($0), $0) < (fail($1), $1) }
        self.near = near

        // One color at a time from `first` to the clash at `last`: a readable color takes 1.2
        // steps and a `?` 0.4; then a hold on the clash, just after it lands.
        func stepThrough(_ keys: inout [SIMD2<Double>], _ time: inout Double, from first: Int, to last: Int) {
            for i in first...max(first, min(last, count - 1)) {
                time += i < colors.count && colors[i] == 0 ? 0.4 : 1.2
                keys.append(SIMD2(time, Double(i + 1)))
            }
            keys[keys.count - 1] = SIMD2(time, Double(last) + 0.8)
            time += 2.5
            keys.append(SIMD2(time, Double(last) + 0.8))
        }

        // The demo: a beat, then every color up to the clash.
        var demoKeys: [SIMD2<Double>] = []
        var time = 0.0
        if let demo {
            demoKeys = [SIMD2(0, 0), SIMD2(1.5, 0)]
            time = 1.5
            stepThrough(&demoKeys, &time, from: 0, to: fail(demo))
        }
        self.demoKeys = demoKeys
        raceStart = time
        // The race: a beat, fast until the near miss starts checking (its second row), one color
        // at a time to its clash, then fast to the end.
        var raceKeys = [SIMD2(time, 0), SIMD2(time + 1.5, 0)]
        time += 1.5
        var nearStepping = time
        if let near, fail(near) < count {
            time += 6
            raceKeys.append(SIMD2(time, Double(near)))
            nearStepping = time
            stepThrough(&raceKeys, &time, from: near, to: fail(near))
        }
        let switchTime = time
        time += 12
        raceKeys.append(SIMD2(time, Double(count)))
        self.raceKeys = raceKeys
        self.switchTime = switchTime
        self.nearStepping = nearStepping
        bestStart = time
        end = time + 4
    }

    /// Piecewise-linear `keys` (time, value) at `time`.
    private static func value(_ keys: [SIMD2<Double>], at time: Double) -> Double {
        guard let first = keys.first, time > first.x else { return keys.first?.y ?? 0 }
        for (a, b) in zip(keys, keys.dropFirst()) where time < b.x {
            return a.y + (b.y - a.y) * (time - a.x) / (b.x - a.x)
        }
        return keys.last!.y
    }

    func fail(_ p: Int) -> Int { p >= 1 && p <= fails.count ? fails[p - 1] : count }

    /// Threads still running after `clock` colors (those that fit run to the end).
    func alive(after clock: Double) -> Int {
        let checked = Int(clock)
        // First index whose fail is past `checked`.
        var low = 0
        var high = sortedFails.count
        while low < high {
            let mid = (low + high) / 2
            if sortedFails[mid] < checked { low = mid + 1 } else { high = mid }
        }
        return sortedFails.count - low
    }

    func state(at time: Double) -> State {
        if time < raceStart, let demo {
            let fail = fail(demo)
            return State(
                phase: .demo, thread: demo, threadFail: fail, head: Self.value(demoKeys, at: time), clock: 0,
                bestLane: nil, finale: 0, stepping: true)
        }
        if time < bestStart {
            let clock = Self.value(raceKeys, at: time)
            let thread = time < switchTime ? near ?? answer : answer
            let fail = fail(thread)
            return State(
                phase: .race, thread: thread, threadFail: fail, head: min(clock, Double(fail) + 0.8), clock: clock,
                bestLane: nil, finale: 0, stepping: time >= nearStepping && time < switchTime)
        }
        let rise = min(max((time - bestStart - 0.5) / 2, 0), 1)
        let eased = rise * rise * (3 - 2 * rise)
        let top = Double(fits.last ?? count) + 0.5
        return State(
            phase: time < end ? .best : .done, thread: answer, threadFail: fail(answer), head: Double(count),
            clock: Double(count), bestLane: top + (Double(answer) - top) * eased,
            finale: Float(min(max((time - end) / 2, 0), 1)))
    }
}
