import AoCKit
import AoCRender
import AoCShared
import Foundation
import Metal

/// Day 2 — Fulminating Farmland (https://adventofcode.com/2026/day/2)
///
/// Waypoints repeat red, orange, yellow, green, blue, violet forever; each instruction sends the
/// robot to the very next waypoint of a color. A step's distance only depends on the color it
/// leaves from (the previous instruction's, red at the start) and the one it goes to:
/// `(to - from + 5) % 6 + 1`, so every step is independent. The program is parsed straight into
/// a shared GPU buffer of color indices and one thread per instruction adds its distance to a
/// SIMD-group sum.
///
/// Part 2 rearranges the program greedily: always the color that goes furthest. That is the
/// color the robot stands on (6) while any is left, otherwise the one just behind it in the
/// cycle. So it drains red, then violet, blue, green, yellow and orange, each once, and the total
/// only depends on how many instructions there are of each color: a GPU histogram of six counts,
/// then one GPU thread turns them into the total.
public final class Day02: Solution {
    public static let id = PuzzleID.day(2)
    public static let title = "Fulminating Farmland"
    /// The part 2 worked example from the puzzle text (part 1: 16, part 2: 32).
    public static let exampleInput: String? = "rybryb"

    /// Waypoint color names in the order they repeat along the road (r, o, y, g, b, v).
    static let colorNames = ["red", "orange", "yellow", "green", "blue", "violet"]

    public static func algorithm(part: PuzzlePart) -> String? {
        part == .one
            ? """
            **Add up the length of every move.**

            A move only depends on the color it leaves from and the color it goes to: \
            `(to - from + 5) % 6 + 1`, which is 6 for the same color. Where the robot stands \
            is always the color of the previous instruction (red at the start), so no move \
            depends on the ones before it.

            • **Parse** the colors into a shared GPU buffer of indices 0...5.
            • **One GPU thread per instruction** (`day02_sum_distances`) reads its own color and its \
            neighbor's, and works out its distance.
            • **Reduce:** `simd_sum` adds up the distances in each SIMD-group, and one 64-bit \
            atomic add per group gives the total.

            Cost: O(n) work, all of it parallel. Nothing is simulated.
            """
            : """
            **Rearrange greedily (always the longest move) and add up the distances, without \
            simulating.**

            Standing on color c, the longest move is to c again (6). The next best is the \
            color just behind it in the cycle (5), then the one behind that, and so on. So \
            the robot uses up every red first, then moves on to violet and uses those up, \
            then blue, green, yellow and orange. It never comes back to a color it has used \
            up.

            • **Count the colors on the GPU** (`day02_count_colors`): each thread adds its \
            instruction to six SIMD-group sums, one per color.
            • **Closed form on the GPU** (`day02_rearranged_distance`, one thread, right after the \
            count in the same encoder): for each color present, in the order r, v, b, g, y, o, \
            add the move onto it plus 6 for each further instruction of that color.

            Cost: O(n) to count, then O(1). Playing the greedy out move by move would be \
            O(6n), one move after another.
            """
    }

    let gpu: GPU
    /// Color index (0 = red ... 5 = violet) of each instruction.
    let program: GPUBuffer<UInt8>
    private let total: GPUBuffer<UInt32>
    private let sumDistances: any MTLComputePipelineState
    /// Instructions of each color (part 2).
    private let counts: GPUBuffer<UInt32>
    private let countColors: any MTLComputePipelineState
    /// Turns the counts into part 2's total.
    private let rearrangedTotal: any MTLComputePipelineState

    public init(input: Input, gpu: GPU) throws {
        self.gpu = gpu

        // Parse directly into a .storageModeShared GPU buffer (no intermediate Swift array copy).
        program = try gpu.buffer(capacity: input.text.utf8.count, of: UInt8.self, label: "program")
        { dst in
            var count = 0

            for byte in input.text.utf8 {
                let color: UInt8

                switch byte {
                case UInt8(ascii: "r"): color = 0
                case UInt8(ascii: "o"): color = 1
                case UInt8(ascii: "y"): color = 2
                case UInt8(ascii: "g"): color = 3
                case UInt8(ascii: "b"): color = 4
                case UInt8(ascii: "v"): color = 5

                case UInt8(ascii: " "), UInt8(ascii: "\t"), UInt8(ascii: "\n"), UInt8(ascii: "\r"):
                    continue

                default:
                    throw SolutionError.malformedInput(
                        "unexpected '\(Character(Unicode.Scalar(byte)))' in program"
                    )
                }

                dst[count] = color
                count += 1
            }

            return count
        }

        total = gpu.buffer(count: 2, of: UInt32.self, label: "total")  // {lo, hi} for 64-bit sums
        sumDistances = try gpu.kernel("day02_sum_distances")
        counts = gpu.buffer(count: Int(DAY02_COLORS), of: UInt32.self, label: "counts")
        countColors = try gpu.kernel("day02_count_colors")
        rearrangedTotal = try gpu.kernel("day02_rearranged_distance")
    }

    /// Distance from a waypoint of color `from` to the next one of color `to` (6 for the same color).
    static func distance(from: Int, to: Int) -> Int {
        (to - from + 5) % 6 + 1
    }

    public func part1() throws -> String {
        guard !program.isEmpty else {
            return "0"
        }

        total.clear()
        let params = Day02Params(count: UInt32(program.count))

        try gpu.run("Day02 part 1") { encoder in
            encoder.dispatch(
                sumDistances,
                count: program.count,
                .buffer(program),
                .buffer(total),
                .value(params)
            )
        }

        return "\(total.uint64())"
    }

    /// Counts the colors and turns the counts into the rearranged total, both on the GPU
    /// (`day02_count_colors`, then `day02_rearranged_distance` in the same encoder).
    public func part2() throws -> String {
        guard !program.isEmpty else {
            return "0"
        }

        counts.clear()
        total.clear()
        let params = Day02Params(count: UInt32(program.count))

        try gpu.run("Day02 part 2") { encoder in
            encoder.dispatch(
                countColors,
                count: program.count,
                .buffer(program),
                .buffer(counts),
                .value(params)
            )

            encoder.dispatch(rearrangedTotal, count: 1, .buffer(counts), .buffer(total))
        }

        return "\(total.uint64())"
    }

    /// CPU reference for `day02_rearranged_distance` (tests, and the visualizer's route): the distance the
    /// rearranged program travels. Each color present, in the order of `rearrangedProgram`, costs the move
    /// onto it plus 6 for each further instruction of that color.
    static func rearrangedDistance(_ counts: [Int]) -> Int {
        var standingOn = 0
        var total = 0

        for color in [0, 5, 4, 3, 2, 1] where counts[color] > 0 {
            total += distance(from: standingOn, to: color) + 6 * (counts[color] - 1)
            standingOn = color
        }

        return total
    }

    /// Instructions of each color, counted on the GPU (for tests and the visualizer).
    func colorCounts() throws -> [Int] {
        counts.clear()

        if !program.isEmpty {
            let params = Day02Params(count: UInt32(program.count))

            try gpu.run("Day02 color counts") { encoder in
                encoder.dispatch(
                    countColors,
                    count: program.count,
                    .buffer(program),
                    .buffer(counts),
                    .value(params)
                )
            }
        }

        return counts.contents.map(Int.init)
    }

    /// The program rearranged so every move goes as far as possible: all reds (from the red
    /// start), then the colors backward around the cycle, violet, blue, green, yellow, orange.
    static func rearrangedProgram(_ counts: [Int]) -> [Int] {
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
/// The timeline runs one step per waypoint traveled and the robot drives at that steady pace, so
/// its position is the timeline position.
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
        guard time < Float(total) else {
            return nil
        }

        return max(stops.partitioningIndex { Float($0) > time } - 1, 0)
    }

    /// Robot position (in waypoints) at `time`.
    func robot(at time: Float) -> Float {
        min(max(time, 0), Float(total))
    }
}

/// One part's drive: its route and how the timeline plays it, in chapters counted in flags (the
/// stops the program sends the robot to). Intro: the first 5 flags. Main: the rest. Ending: the
/// last 2 flags and the scoring finale. The scene's speed drives the whole trip in about 20 s
/// (the suggested intro speed, used with `--speed scene`, is 4 waypoints/s), and the finale lasts
/// 5 s at that speed: like a video, it plays slower or faster with the playback speed.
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
        let main = max(4, Double(total) / 20)

        speeds = (4, main, main)
        let flags = program.count

        mainStart = stops[min(Self.introFlags, flags)]
        endingStart = max(stops[max(flags - Self.endingFlags, 0)], mainStart)
        finaleSteps = Int((main * 5).rounded())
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
}

/// A winding farm road with a flag at every waypoint (white pole, cloth in the waypoint's
/// color), about seven ahead in view. The robot drives along it one instruction at a time: the
/// flag it is heading for is lit up and circled; the rest are muted. On arrival the flag bursts,
/// a "+distance" rises from it and the distance counter above the road pops in the flag's color
/// (bigger every 100). The road scrolls past a fixed camera (see Day 1: a following camera lags).
/// Part 1 drives the program as written; part 2 the rearranged one (all reds, then violet, blue,
/// green, yellow, orange), mostly 6-waypoint hops between flags of one color.
///
/// Everything is a function of the timeline position, so scrubbing works both ways.
@MainActor
final class Day02Scene: VisualizationScene {
    /// Camera pitch; the counter is drawn facing it. Must match `kPitch` in Day02Viz.metal.
    nonisolated static let pitch: Float = 0.28
    /// Seconds an arrival pop takes at the playback speed; a milestone pop, a digit hop.
    nonisolated static let popSeconds: Float = 0.6
    nonisolated static let milestoneSeconds: Float = 1.4
    nonisolated static let hopSeconds: Float = 0.3

    let instances: GPUBuffer<AoCInstance>
    /// Frames a camera a little behind and above the robot, looking up the road: center (0, 6, -20).
    let bounds = SceneBounds(min: SIMD3(-16, -2, -50), max: SIMD3(16, 14, 10))
    var instanceCount: Int { instances.count }
    var stepCount: Int { drives[0].stepCount }

    func stepCount(part: PuzzlePart) -> Int { drive(part).stepCount }
    var preferredStepsPerSecond: Double { drives[0].speeds.main }

    func preferredStepsPerSecond(part: PuzzlePart) -> Double { drive(part).speeds.main }
    func chapters(part: PuzzlePart) -> [Chapter] { drive(part).chapters }
    var preferredView: CameraView { CameraView(yaw: 0, pitch: Self.pitch, distanceScale: 0.46) }

    /// Part 1's drive and part 2's.
    private let drives: [Day02Drive]
    private let pipeline: any MTLComputePipelineState

    nonisolated init(solution: Day02) throws {
        drives = [
            Day02Drive(program: solution.program.array.map(Int.init)),
            Day02Drive(program: Day02.rearrangedProgram(try solution.colorCounts())),
        ]

        pipeline = try solution.gpu.kernel("day02_instances")

        instances = solution.gpu.buffer(
            count: Int(DAY02_INSTANCE_COUNT),
            of: AoCInstance.self,
            label: "road"
        )
    }

    private func drive(_ part: PuzzlePart) -> Day02Drive {
        drives[part == .one ? 0 : 1]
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
        // Effects last a fixed time at the playback speed: their age in units of their length.
        let speed = Float(max(frame.stepsPerSecond, 1e-3))

        func age(since start: Int, lasting seconds: Float) -> Float {
            (time - Float(start)) / max(0.75, seconds * speed)
        }

        // The next flag arrives after this leg: a pop that would not fit in it is scaled down.
        let leg = current.map { Float(route.stops[$0 + 1] - route.stops[$0]) } ?? .infinity

        let params = Day02VizParams(
            robot: Day02VizRobot(
                position: robot,
                target: Int32(current.map { route.stops[$0 + 1] } ?? -1),
                arrived: Int32(arrived),
                arrivedDistance: UInt32(
                    reached > 0 ? route.stops[reached] - route.stops[reached - 1] : 0
                ),
                arrivedAge: arrived < 0 ? 99 : age(since: arrived, lasting: Self.popSeconds),
                robotPop: min(1, 3 * leg / max(0.75, Self.popSeconds * speed))
            ),
            hud: Day02VizHud(
                score: UInt32(score),
                milestoneAge: milestone == 0
                    ? 99 : age(since: milestone, lasting: Self.milestoneSeconds),
                incrementAge: score == 0 ? 99 : age(since: score, lasting: Self.hopSeconds),
                finale: min(max((time - Float(route.total)) / Float(drive.finaleSteps), 0), 1),
                time: frame.time,
                part: UInt32(frame.part.rawValue)
            )
        )

        try frame.gpu.encode(into: frame.commandBuffer) { encoder in
            encoder.dispatch(pipeline, count: instances.count, .buffer(instances), .value(params))
        }
    }

    func caption(step: Int, part: PuzzlePart) -> String {
        let route = drive(part).route
        let time = Float(step)

        guard let i = route.instruction(at: time) else {
            return part == .one
                ? "program done: the robot traveled \(route.total)"
                : "rearranged program done: the robot traveled \(route.total)"
        }

        let distance = route.stops[i + 1] - route.stops[i]
        let what = part == .one ? "instruction" : "rearranged instruction"

        return
            "\(what) \(i + 1)/\(route.program.count): next \(Day02.colorNames[route.program[i]]) waypoint, "
            + "distance \(distance) · traveled \(Int(route.robot(at: time)))"
    }
}
