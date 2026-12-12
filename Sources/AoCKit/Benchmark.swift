import Foundation

/// Benchmarks for a solution on its real input, in two modes:
///
/// * **Single run:** every iteration builds a fresh instance (parse, allocate every buffer),
///   solves, then drops it (buffers freed). The cost of one problem of this size handed to the
///   GPU from scratch. Phases: Parse alone, Part 1, Part 2, and Parse + both parts.
/// * **Stream:** one instance is built up front and every iteration only runs the part, reusing
///   the buffers allocated in `init`. The cost per problem when a stream of problems of this size
///   goes to the GPU and the setup is paid once. Phases: Part 1, Part 2, and both parts
///   back-to-back (parsing is part of the one-time setup, so it isn't in them).
///
/// Each phase gets one untimed warm-up run (pipeline compilation, page faults), then repeats
/// until `budget` is spent (bounded by `minIterations`...`maxIterations`). Every phase also
/// records the GPU execution time reported by Metal for the command buffers it submitted. In a
/// single run that includes any GPU work `init` does.
///
/// A puzzle without a part 2 has no samples for it, and its whole-puzzle phases run part 1 alone.
public enum Benchmark {
    public struct Stats: Sendable {
        public let iterations: Int
        public let min: Duration
        public let median: Duration
        public let mean: Duration
        /// Mean GPU execution time per iteration (zero if the phase never touched the GPU).
        public let gpuMean: Duration

        /// A phase that wasn't run.
        static let skipped = Self(samples: [], gpuTotal: .zero)

        init(samples: [Duration], gpuTotal: Duration) {
            let sorted = samples.sorted()

            iterations = sorted.count
            min = sorted.first ?? .zero
            median = sorted.isEmpty ? .zero : sorted[sorted.count / 2]
            mean = sorted.isEmpty ? .zero : sorted.reduce(.zero, +) / sorted.count
            gpuMean = sorted.isEmpty ? .zero : gpuTotal / sorted.count
        }
    }

    /// Fresh instance per iteration: `init`, the part(s), then deallocation.
    public struct SingleRun: Sendable {
        /// `init` alone (parse, allocate buffers, any GPU work it does).
        public let parse: Stats
        public let part1: Stats
        public let part2: Stats
        /// Parse and both parts on one fresh instance.
        public let both: Stats
    }

    /// One instance for the whole phase: only the part runs, on buffers allocated in `init`.
    public struct Stream: Sendable {
        public let part1: Stats
        public let part2: Stats
        /// Part 1 then part 2, one iteration of the whole puzzle on the reused instance.
        public let both: Stats
    }

    public struct Result: Sendable {
        public let id: PuzzleID
        public let title: String
        public let single: SingleRun
        public let stream: Stream
    }

    public struct Options: Sendable {
        public var budget: Duration = .milliseconds(500)
        public var minIterations = 5
        public var maxIterations = 10_000

        public init() {}
    }

    public static func run(
        _ type: any Solution.Type,
        input: Input,
        gpu: GPU,
        options: Options = Options()
    ) throws -> Result {
        let hasPart2 = try hasPart2(type.init(input: input, gpu: gpu))

        // The fresh instance is a local of the timed closure, so its buffers are freed inside
        // the measurement.
        let single = SingleRun(
            parse: try measure(gpu, options) { _ = try type.init(input: input, gpu: gpu) },
            part1: try measure(gpu, options) { _ = try type.init(input: input, gpu: gpu).part1() },
            part2: hasPart2
                ? try measure(gpu, options) { _ = try type.init(input: input, gpu: gpu).part2() }
                : .skipped,
            both: try measure(gpu, options) {
                let fresh = try type.init(input: input, gpu: gpu)

                _ = try fresh.part1()

                if hasPart2 {
                    _ = try fresh.part2()
                }
            }
        )

        let solution = try type.init(input: input, gpu: gpu)

        let stream = Stream(
            part1: try measure(gpu, options) { _ = try solution.part1() },
            part2: hasPart2 ? try measure(gpu, options) { _ = try solution.part2() } : .skipped,
            both: try measure(gpu, options) {
                _ = try solution.part1()

                if hasPart2 {
                    _ = try solution.part2()
                }
            }
        )

        return Result(id: type.id, title: type.title, single: single, stream: stream)
    }

    /// False for day 12: its second star is awarded for all the others.
    private static func hasPart2(_ solution: any Solution) throws -> Bool {
        do {
            _ = try solution.part2()
            return true
        } catch SolutionError.notImplemented {
            return false
        }
    }

    /// Warm-up run, then timed runs until `options.budget` is spent (within the iteration bounds).
    static func measure(_ gpu: GPU, _ options: Options, _ body: () throws -> Void) throws -> Stats {
        try body()  // warm-up
        gpu.resetGPUTime()

        let clock = ContinuousClock()
        var samples: [Duration] = []
        var spent = Duration.zero

        while samples.count < options.minIterations
            || (spent < options.budget && samples.count < options.maxIterations)
        {
            let elapsed = try clock.measure(body)

            samples.append(elapsed)
            spent += elapsed
        }

        return Stats(samples: samples, gpuTotal: gpu.gpuTime)
    }

    // MARK: Reporting

    /// Terminal tables, one per mode: median wall-clock times and mean GPU times.
    public static func table(_ results: [Result]) -> String {
        let single = asciiTable([singleHeader] + results.map(singleRow))
        let stream = asciiTable([streamHeader] + results.map(streamRow))

        return
            "Single run (fresh instance per iteration: parse, allocate, solve, free)\n\(single)\n\n"
            + "Stream (one instance, buffers reused; only the part runs)\n\(stream)"
    }

    static let singleHeader = [
        "Puzzle", "Parse", "Part 1", "Part 1 GPU", "Part 2", "Part 2 GPU", "Parse + both",
        "Iterations",
    ]

    static let streamHeader = [
        "Puzzle", "Part 1", "Part 1 GPU", "Part 2", "Part 2 GPU", "Both", "Iterations",
    ]

    private static func fewestIterations(_ phases: [Stats]) -> Int {
        phases.map(\.iterations).filter { $0 > 0 }.min() ?? 0
    }

    static func singleRow(_ result: Result) -> [String] {
        let run = result.single
        let fewest = fewestIterations([run.parse, run.part1, run.part2, run.both])

        return [
            result.id.description,
            format(run.parse.median),
            format(run.part1.median), format(run.part1.gpuMean),
            format(run.part2.median), format(run.part2.gpuMean),
            format(run.both.median), "\(fewest)",
        ]
    }

    static func streamRow(_ result: Result) -> [String] {
        let stream = result.stream
        let fewest = fewestIterations([stream.part1, stream.part2, stream.both])

        return [
            result.id.description,
            format(stream.part1.median), format(stream.part1.gpuMean),
            format(stream.part2.median), format(stream.part2.gpuMean),
            format(stream.both.median), "\(fewest)",
        ]
    }

    /// Bordered ASCII table (MySQL-client style). The first row is the header; the first column is
    /// left-aligned, the others right-aligned.
    ///
    ///     +-----------+----------+
    ///     | Puzzle    |    Parse |
    ///     +-----------+----------+
    ///     | Example 1 | 520.2 µs |
    ///     +-----------+----------+
    static func asciiTable(_ rows: [[String]]) -> String {
        let widths = rows[0].indices.map { col in rows.map { $0[col].count }.max() ?? 0 }
        let border =
            "+" + widths.map { String(repeating: "-", count: $0 + 2) }.joined(separator: "+") + "+"

        let lines = rows.map { row in
            let cells = row.enumerated()
                .map { col, cell in
                    let fill = String(repeating: " ", count: widths[col] - cell.count)

                    return col == 0 ? cell + fill : fill + cell
                }

            return "| " + cells.joined(separator: " | ") + " |"
        }

        return ([border, lines[0], border] + lines.dropFirst() + [border]).joined(separator: "\n")
    }

    /// Markdown summary: one table per mode, same columns as the terminal tables.
    public static func markdown(
        _ results: [Result],
        machine: String = Machine.description
    ) -> String {
        var out = "# Benchmark Summary — \(machine)\n\n"

        out += "Release build. Median wall-clock time per call, mean GPU execution time, and the "
        out += "smallest iteration count of the row's phases.\n\n"
        out += "## Single run\n\n"
        out += "A fresh instance per iteration: parse, allocate every buffer, solve, free.\n\n"
        out += markdownTable([singleHeader] + results.map(singleRow))
        out += "\n## Stream\n\n"
        out += "One instance per phase: only the part runs, reusing the buffers from `init`.\n\n"
        out += markdownTable([streamHeader] + results.map(streamRow))
        return out
    }

    /// Markdown table: the first row is the header; the first column is left-aligned, the others
    /// right-aligned.
    static func markdownTable(_ rows: [[String]]) -> String {
        let header = rows[0]
        let rule = header.indices.map { $0 == 0 ? "--------" : "------:" }

        return ([header, rule] + rows.dropFirst())
            .map { "| " + $0.joined(separator: " | ") + " |\n" }
            .joined()
    }

    static func format(_ d: Duration) -> String {
        let ns = Double(d.components.seconds) * 1e9 + Double(d.components.attoseconds) / 1e9

        switch ns {
        case 0: return "-"
        case ..<1e3: return String(format: "%.0f ns", ns)
        case ..<1e6: return String(format: "%.1f µs", ns / 1e3)
        case ..<1e9: return String(format: "%.2f ms", ns / 1e6)
        default: return String(format: "%.2f s", ns / 1e9)
        }
    }
}

/// Machine description for benchmark headers, e.g. "Apple M4 Max (macOS 27.2)".
public enum Machine {
    public static var description: String {
        var size = 0

        sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
        var buffer = [CChar](repeating: 0, count: max(size, 1))

        sysctlbyname("machdep.cpu.brand_string", &buffer, &size, nil, 0)

        let cpu =
            String(
                validating: buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) },
                as: UTF8.self
            ) ?? ""

        let os = ProcessInfo.processInfo.operatingSystemVersion

        return "\(cpu.isEmpty ? "Unknown CPU" : cpu) (macOS \(os.majorVersion).\(os.minorVersion))"
    }
}
