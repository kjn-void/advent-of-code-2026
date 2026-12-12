/// Solves a puzzle and records how long each phase took. Shared by CLI and visualizer.
public struct SolveReport: Sendable {
    public struct Part: Sendable {
        public let answer: Result<String, SolveFailure>
        public let elapsed: Duration
    }

    public let id: PuzzleID
    public let parse: Duration
    /// Results for the available parts that were requested.
    public let parts: [PuzzlePart: Part]
    /// Timed runs per phase behind the durations: 1 for the cold first run, more when a fast
    /// solve was re-timed (the durations are then the fastest warm run of each phase).
    public var runs = 1
}

/// Error wrapper that keeps the message (errors from Metal are not `Sendable`).
public struct SolveFailure: Error, Sendable, CustomStringConvertible {
    public let description: String

    public init(_ error: any Error) { description = String(describing: error) }
}

public enum Runner {
    /// Parses `input` and solves the requested parts. Parse errors throw; part errors are
    /// captured in the report so one unfinished part does not hide the other.
    ///
    /// A single run is noisy for fast solutions (pipeline compilation, page faults, clock ramp-up).
    /// If the whole first run took less than `stableBelow`, every phase is timed again, warm,
    /// for about `stableBelow` in total, and the report carries each phase's fastest run: in such a
    /// short window the GPU may still be ramping its clock, which drags medians around between
    /// launches while the minimum stays put. Answers always come from the first run.
    public static func solve(
        _ type: any Solution.Type,
        input: Input,
        gpu: GPU,
        parts: Set<PuzzlePart> = Set(PuzzlePart.allCases),
        stableBelow: Duration? = nil
    ) throws -> SolveReport {
        let first = try solveOnce(type, input: input, gpu: gpu, parts: parts)
        let elapsed = first.parts.values.reduce(first.parse) { $0 + $1.elapsed }

        guard let threshold = stableBelow, elapsed < threshold else {
            return first
        }

        return try retime(first, type, input: input, gpu: gpu, budget: threshold)
    }

    /// Re-times every phase of `first` with the benchmark loop (warm-up, then repeat until each
    /// phase used a third of `budget`) and swaps in the fastest runs. Failed parts keep their
    /// single run.
    private static func retime(
        _ first: SolveReport,
        _ type: any Solution.Type,
        input: Input,
        gpu: GPU,
        budget: Duration
    ) throws -> SolveReport {
        var options = Benchmark.Options()

        options.budget = budget / 3
        options.minIterations = 3
        options.maxIterations = 1000

        let parse = try Benchmark.measure(gpu, options) {
            _ = try type.init(input: input, gpu: gpu)
        }

        let solution = try type.init(input: input, gpu: gpu)
        var runs = parse.iterations
        var parts = first.parts

        for part in type.supportedParts {
            guard let result = first.parts[part], case .success = result.answer else {
                continue
            }

            let stats = try Benchmark.measure(gpu, options) { _ = try solution.solve(part: part) }

            runs = min(runs, stats.iterations)
            parts[part] = .init(answer: result.answer, elapsed: stats.min)
        }

        return SolveReport(id: first.id, parse: parse.min, parts: parts, runs: runs)
    }

    private static func solveOnce(
        _ type: any Solution.Type,
        input: Input,
        gpu: GPU,
        parts: Set<PuzzlePart>
    ) throws -> SolveReport {
        let clock = ContinuousClock()
        let parseStart = clock.now
        let solution = try type.init(input: input, gpu: gpu)
        let parse = parseStart.duration(to: clock.now)
        var results: [PuzzlePart: SolveReport.Part] = [:]

        for part in type.supportedParts where parts.contains(part) {
            let start = clock.now
            let answer = Result { try solution.solve(part: part) }.mapError(SolveFailure.init)

            results[part] = .init(answer: answer, elapsed: start.duration(to: clock.now))
        }

        return SolveReport(id: type.id, parse: parse, parts: results)
    }
}

public extension Duration {
    /// Compact human-readable form: "812 ns", "41.3 µs", "2.10 ms".
    var pretty: String { Benchmark.format(self) }
}
