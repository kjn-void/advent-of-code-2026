import AoCKit
import AoCRender
import AoCShared
import Foundation
import Metal

/// Day 2 — Fulminating Farmland (https://adventofcode.com/2026/day/2)
///
/// Waypoints repeat red, orange, yellow, green, blue, violet forever; each instruction sends the
/// robot to the very next waypoint of a colour. A step's distance only depends on the colour it
/// leaves from (the previous instruction's, red at the start) and the one it goes to:
/// `(to - from + 5) % 6 + 1`, so every step is independent. The program is parsed straight into
/// a shared GPU buffer of colour indices and one thread per instruction adds its distance to a
/// SIMD-group sum.
///
/// Part 2 rearranges the program greedily: always the colour that goes furthest. That is the
/// colour the robot stands on (6) while any is left, otherwise the one just behind it in the
/// cycle. So it drains red, then violet, blue, green, yellow and orange, each once, and the total
/// only depends on how many instructions there are of each colour: a GPU histogram of six counts.
public final class Day02: Solution, Sendable {
    public static let id = PuzzleID.day(2)
    public static let title = "Fulminating Farmland"
    /// The first example from the puzzle text (part 1: 16) and of part 2 (32).
    public static let exampleInput: String? = "rybryb"

    /// Waypoint colours in the order they repeat along the road.
    static let colors = Array("roygbv".utf8)
    static let colorNames = ["red", "orange", "yellow", "green", "blue", "violet"]

    public static func algorithm(part: Int) -> String? {
        part == 1
            ? """
            **Add up the length of every move.**

            A move only depends on the colour it leaves from and the colour it goes to: \
            `(to - from + 5) % 6 + 1`, which is 6 for the same colour. Where the robot stands \
            is always the colour of the previous instruction (red at the start), so no move \
            depends on the ones before it.

            • **Parse** the colours into a shared GPU buffer of indices 0...5.
            • **One GPU thread per instruction** (`day02_travel`) reads its own colour and its \
            neighbour's, and works out its distance.
            • **Reduce:** `simd_sum` adds up the distances in each SIMD-group, and one 64-bit \
            atomic add per group gives the total.

            Cost: O(n) work, all of it parallel. Nothing is simulated.
            """
            : """
            **Rearrange greedily (always the longest move) and add up the distances, without \
            simulating.**

            Standing on colour c, the longest move is to c again (6). The next best is the \
            colour just behind it in the cycle (5), then the one behind that, and so on. So \
            the robot uses up every red first, then moves on to violet and uses those up, \
            then blue, green, yellow and orange. It never comes back to a colour it has used \
            up.

            • **Count the colours on the GPU** (`day02_counts`): each thread adds its \
            instruction to six SIMD-group sums, one per colour.
            • **Closed form on the CPU:** for each colour present, in the order \
            r, v, b, g, y, o, add the move onto it plus 6 for each further instruction of that \
            colour.

            Cost: O(n) to count, then O(1). Playing the greedy out move by move would be \
            O(6n), one move after another.
            """
    }

    let gpu: GPU
    /// Colour index (0 = red ... 5 = violet) of each instruction.
    let program: GPUBuffer<UInt8>
    private let total: GPUBuffer<UInt32>
    private let travel: any MTLComputePipelineState
    /// Instructions of each colour (part 2).
    private let counts: GPUBuffer<UInt32>
    private let histogram: any MTLComputePipelineState

    public init(input: Input, gpu: GPU) throws {
        self.gpu = gpu
        // Parse directly into a .storageModeShared GPU buffer (no intermediate Swift array copy).
        program = try gpu.buffer(capacity: input.text.utf8.count, of: UInt8.self, label: "program") { dst in
            var count = 0
            for byte in input.text.utf8 {
                if let color = Self.colors.firstIndex(of: byte) {
                    dst[count] = UInt8(color)
                    count += 1
                } else if !(byte == UInt8(ascii: " ") || byte == UInt8(ascii: "\t")
                    || byte == UInt8(ascii: "\n") || byte == UInt8(ascii: "\r"))
                {
                    throw SolutionError.malformedInput("unexpected '\(Character(Unicode.Scalar(byte)))' in program")
                }
            }
            return count
        }
        total = gpu.buffer(count: 2, of: UInt32.self, label: "total")  // {lo, hi} for 64-bit sums
        travel = try gpu.kernel("day02_travel")
        counts = gpu.buffer(count: 6, of: UInt32.self, label: "counts")
        histogram = try gpu.kernel("day02_counts")
    }

    /// Distance from a waypoint of colour `from` to the next one of colour `to` (6 for the same colour).
    static func distance(from: Int, to: Int) -> Int {
        (to - from + 5) % 6 + 1
    }

    public func part1() throws -> String {
        guard !program.isEmpty else { return "0" }
        total.clear()
        let params = Day02Params(count: UInt32(program.count))
        try gpu.run("Day02 part 1") { encoder in
            encoder.dispatch(travel, count: program.count, .buffer(program), .buffer(total), .value(params))
        }
        return "\(total.uint64())"
    }

    public func part2() throws -> String {
        "\(Self.rearrangedDistance(try colorCounts()))"
    }

    /// Distance the rearranged program travels: each colour present, in the order of `rearranged`,
    /// costs the move onto it plus 6 for each further instruction of that colour.
    static func rearrangedDistance(_ counts: [Int]) -> Int {
        var at = 0
        var total = 0
        for color in [0, 5, 4, 3, 2, 1] where counts[color] > 0 {
            total += distance(from: at, to: color) + 6 * (counts[color] - 1)
            at = color
        }
        return total
    }

    /// Instructions of each colour, counted on the GPU.
    func colorCounts() throws -> [Int] {
        counts.clear()
        if !program.isEmpty {
            let params = Day02Params(count: UInt32(program.count))
            try gpu.run("Day02 colour counts") { encoder in
                encoder.dispatch(histogram, count: program.count, .buffer(program), .buffer(counts), .value(params))
            }
        }
        return counts.contents.map(Int.init)
    }

    /// The program rearranged so every move goes as far as possible: all reds (from the red
    /// start), then the colours backwards round the cycle, violet, blue, green, yellow, orange.
    static func rearranged(_ counts: [Int]) -> [Int] {
        [0, 5, 4, 3, 2, 1].flatMap { Array(repeating: $0, count: counts[$0]) }
    }
}

// MARK: - Visualization

extension Day02: Visualizable {
    public static func makeScene(input: Input, gpu: GPU) throws -> any VisualizationScene {
        try Day02Scene(solution: Day02(input: input, gpu: gpu))
    }
}

/// The robot's trip, in waypoints: instruction `i` takes it from `stops[i]` to `stops[i + 1]`.
/// The timeline runs one step per waypoint traveled, so the robot keeps an even pace overall and
/// eases out of each stop and into the next.
struct Day02Route: Sendable {
    let program: [Int]
    let stops: [Int]
    var total: Int { stops.last ?? 0 }

    init(program: [Int]) {
        self.program = program
        var stops = [0]
        var from = 0
        for color in program {
            stops.append(stops[stops.count - 1] + Day02.distance(from: from, to: color))
            from = color
        }
        self.stops = stops
    }

    /// Instruction under way at timeline position `time` (nil once the program has ended).
    func instruction(at time: Float) -> Int? {
        guard time < Float(total) else { return nil }
        return max(stops.partitioningIndex { Float($0) > time } - 1, 0)
    }

    /// Robot position (in waypoints) at `time`.
    func robot(at time: Float) -> Float {
        guard let i = instruction(at: time) else { return Float(total) }
        let from = Float(stops[i])
        let length = Float(stops[i + 1] - stops[i])
        let x = min(max((time - from) / length, 0), 1)
        return from + length * x * x * (3 - 2 * x)
    }

    /// Timeline position at which the robot passes waypoint `waypoint` (1...total).
    func time(reaching waypoint: Int) -> Float {
        let i = max(stops.partitioningIndex { $0 >= waypoint } - 1, 0)
        let from = Float(stops[i])
        let length = Float(stops[i + 1] - stops[i])
        // Inverse of smoothstep.
        let x = min(max((Float(waypoint) - from) / length, 0), 1)
        return from + length * (0.5 - sin(asin(1 - 2 * x) / 3))
    }
}

/// One part's drive: its route and how the timeline plays it, in chapters counted in flags (the
/// stops the program sends the robot to). Intro: the first 5 flags. Main: the rest. Ending: the
/// last 2 flags and the scoring finale. Suggested speeds (used with `--speed scene`): 4 waypoints/s
/// for the intro and ending, the main stretch in about 20 s.
struct Day02Drive: Sendable {
    let route: Day02Route
    /// Default speed of each chapter, in waypoints per second.
    let speeds: (intro: Double, main: Double, ending: Double)
    /// Where the fast main stretch starts and the slow ending (last stops plus finale) begins.
    let mainStart: Int
    let endingStart: Int
    let finaleSteps: Int
    var stepCount: Int { route.total + finaleSteps }
    /// Flags in the intro, and flags before the finale in the ending.
    static let introFlags = 5
    static let endingFlags = 2

    init(program: [Int]) {
        route = Day02Route(program: program)
        let stops = route.stops
        let total = route.total
        speeds = (4, max(4, Double(total) / 20), 4)
        let flags = program.count
        mainStart = stops[min(Self.introFlags, flags)]
        endingStart = max(stops[max(flags - Self.endingFlags, 0)], mainStart)
        finaleSteps = Int((speeds.ending * 5).rounded())
    }

    var chapters: [Chapter] {
        var chapters = [Chapter(.intro, start: 0, stepsPerSecond: speeds.intro)]
        if endingStart > mainStart {
            chapters.append(Chapter(.main, start: mainStart, stepsPerSecond: speeds.main))
        }
        if endingStart > 0 {
            chapters.append(Chapter(.ending, start: endingStart, stepsPerSecond: speeds.ending))
        }
        return chapters
    }

    /// Steps an effect lasting `seconds` takes when it starts at `time` (at that chapter's speed).
    func steps(_ seconds: Float, at time: Float) -> Float {
        let speed =
            time < Float(mainStart) ? speeds.intro : time < Float(endingStart) ? speeds.main : speeds.ending
        return max(0.75, seconds * Float(speed))
    }

    /// Age of an effect that started at `start`, in units of its duration (negative: not yet).
    func age(since start: Float, now time: Float, lasting seconds: Float) -> Float {
        (time - start) / steps(seconds, at: start)
    }
}

/// A winding farm road with a flag at every waypoint (white pole, cloth in the waypoint's
/// colour), about seven ahead in view. The robot drives along it one instruction at a time: the
/// flag it is heading for is lit up and circled; the rest are muted. On arrival the flag bursts,
/// a "+distance" rises from it and the distance counter above the road pops in the flag's colour
/// (bigger every 100). The road scrolls past a fixed camera (see Day 1: a following camera lags).
/// Part 1 drives the program as written; part 2 the rearranged one (all reds, then violet, blue,
/// green, yellow, orange), mostly 6-waypoint hops between flags of one colour.
///
/// Everything is a function of the timeline position, so scrubbing works both ways.
@MainActor
final class Day02Scene: VisualizationScene {
    /// Camera pitch; the counter is drawn facing it. Must match `kPitch` in Day02.metal.
    nonisolated static let pitch: Float = 0.28
    /// Seconds an arrival pop takes at the chapter's default speed; a milestone pop, a digit hop.
    nonisolated static let popSeconds: Float = 0.6
    nonisolated static let milestoneSeconds: Float = 1.4
    nonisolated static let hopSeconds: Float = 0.3

    let instances: GPUBuffer<AoCInstance>
    /// Frames a camera a little behind and above the robot, looking up the road: centre (0, 6, -20).
    let bounds = SceneBounds(min: SIMD3(-16, -2, -50), max: SIMD3(16, 14, 10))
    var instanceCount: Int { instances.count }
    var stepCount: Int { drives[0].stepCount }
    func stepCount(part: Int) -> Int { drive(part).stepCount }
    var preferredStepsPerSecond: Double { drives[0].speeds.main }
    func chapters(part: Int) -> [Chapter] { drive(part).chapters }
    var preferredView: CameraView { CameraView(yaw: 0, pitch: Self.pitch, distanceScale: 0.46) }

    /// Part 1's drive and part 2's.
    private let drives: [Day02Drive]
    private let pipeline: any MTLComputePipelineState

    nonisolated init(solution: Day02) throws {
        drives = [
            Day02Drive(program: solution.program.array.map(Int.init)),
            Day02Drive(program: Day02.rearranged(try solution.colorCounts())),
        ]
        pipeline = try solution.gpu.kernel("day02_instances")
        instances = solution.gpu.buffer(count: Int(DAY02_INSTANCE_COUNT), of: AoCInstance.self, label: "road")
    }

    private func drive(_ part: Int) -> Day02Drive {
        drives[min(max(part, 1), 2) - 1]
    }

    func update(_ frame: FrameContext) throws {
        let drive = drive(frame.part)
        let route = drive.route
        let time = Float(frame.step) + frame.progress
        let robot = route.robot(at: time)
        let current = route.instruction(at: time)
        // The last stop reached: the one this instruction left from, or the end of the program.
        let reached = current ?? route.program.count
        let arrived = reached > 0 ? route.stops[reached] : -1
        let score = Int(robot.rounded(.down))
        let milestone = score / 100 * 100
        let params = Day02VizParams(
            robot: robot, target: Int32(current.map { route.stops[$0 + 1] } ?? -1), arrived: Int32(arrived),
            arrivedDistance: UInt32(reached > 0 ? route.stops[reached] - route.stops[reached - 1] : 0),
            arrivedAge: arrived < 0 ? 99 : drive.age(since: Float(arrived), now: time, lasting: Self.popSeconds),
            score: UInt32(score),
            milestoneAge: milestone == 0
                ? 99 : drive.age(since: route.time(reaching: milestone), now: time, lasting: Self.milestoneSeconds),
            incrementAge: score == 0
                ? 99 : drive.age(since: route.time(reaching: score), now: time, lasting: Self.hopSeconds),
            finale: min(max((time - Float(route.total)) / Float(drive.finaleSteps), 0), 1), time: frame.time,
            part: UInt32(frame.part))
        try frame.gpu.encode(into: frame.commandBuffer) { encoder in
            encoder.dispatch(pipeline, count: instances.count, .buffer(instances), .value(params))
        }
    }

    func caption(step: Int, part: Int) -> String {
        let route = drive(part).route
        let time = Float(step)
        guard let i = route.instruction(at: time) else {
            return part == 1
                ? "program done: the robot traveled \(route.total)"
                : "rearranged program done: the robot traveled \(route.total)"
        }
        let distance = route.stops[i + 1] - route.stops[i]
        let what = part == 1 ? "instruction" : "rearranged instruction"
        return "\(what) \(i + 1)/\(route.program.count): next \(Day02.colorNames[route.program[i]]) waypoint, "
            + "distance \(distance) · traveled \(Int(route.robot(at: time)))"
    }
}
