import AoCKit
import AoCShared
import Metal

/// Day 11 — Sprawling Warehouse (https://adventofcode.com/2026/day/11)
///
/// Run the warehouse program starting at 2026. Then count how many integer starting values
/// would make the program finish at 2026.
///
/// Once two inputs reach the same accumulator value, they stay together. Track how many
/// inputs reach each value. Initially every integer has count one. Adding X shifts a range
/// of counts, and subtracting the accumulator from X reverses it. Where ranges overlap,
/// add their counts.
///
/// One GPU thread executes the program. Part 1 keeps a single value (`day11_run`). Part 2
/// stores only the points where the count changes (`day11_count_locations`). Each condition
/// introduces at most two such points.
public final class Day11: Solution, Sendable {
    public static let id = PuzzleID.day(11)
    public static let title = "Sprawling Warehouse"
    public static let exampleInput: String? = """
        acc = acc + 48 if acc < 460
        acc = 1538 - acc
        acc = 2109 - acc if acc > 1055
        acc = acc + 513
        acc = acc + -8 if acc > 1554
        acc = 3937 - acc
        acc = 4773 - acc if acc > 2385
        acc = acc + 1 if acc > 2380
        acc = 4765 - acc if acc < 2382
        acc = acc + -1 if acc < 2384
        acc = 4769 - acc if acc < 2385
        acc = acc + -359
        """

    public static func algorithm(part: PuzzlePart) -> String? {
        guard part == .two else {
            return """
                **Start at 2026 and run the program in order.** Each instruction checks the current \
                accumulator before changing it, so one GPU thread (`day11_run`) executes the \
                program using 64-bit integers.
                """
        }

        return """
            **Count the starting IDs that finish at 2026.**

            • **count(y)** is how many location IDs have the accumulator at y. Before the first \
            instruction it is 1 everywhere.
            • **It stays a step function.** A condition splits the number line in two. Shift \
            (`acc + X`) or mirror (`X - acc`) the half that meets the condition, then add counts \
            where the halves overlap. Only the two ends of the cut can add new steps.
            • **One GPU thread** (`day11_count_locations`) keeps only the steps, and reads off count(2026) \
            at the end.

            Cost: about (number of instructions)² operations, however many location IDs there are.
            """
    }

    let gpu: GPU
    let program: GPUBuffer<Day11Instruction>
    private let steps: GPUBuffer<Day11Step>
    private let answer: GPUBuffer<Int64>
    private let run: any MTLComputePipelineState
    private let countLocations: any MTLComputePipelineState

    /// The item number of the official North Pole hard copy of pi.
    static let item: Int64 = 2026

    public init(input: Input, gpu: GPU) throws {
        self.gpu = gpu
        let lines = input.text.split(whereSeparator: \.isNewline)

        guard !lines.isEmpty else {
            throw SolutionError.malformedInput("empty program")
        }

        program = gpu.buffer(try lines.map(Self.instruction), label: "program")

        steps = gpu.buffer(
            uninitializedCount: 2 * program.count,
            of: Day11Step.self,
            label: "steps"
        )

        answer = gpu.buffer(count: 1, of: Int64.self, label: "answer")
        run = try gpu.kernel("day11_run")
        countLocations = try gpu.kernel("day11_count_locations")
    }

    private static func instruction(_ line: Substring) throws -> Day11Instruction {
        let words = line.split(separator: " ")

        guard words.count == 5 || words.count == 9, words[0] == "acc", words[1] == "=" else {
            throw SolutionError.malformedInput("not an instruction: '\(line)'")
        }

        var instruction = Day11Instruction()

        switch (words[2], words[3], words[4]) {
        case ("acc", "+", let operand):
            instruction.sign = 1
            instruction.operand = Int64(try Parse.int(operand))

        case (let operand, "-", "acc"):
            instruction.sign = -1
            instruction.operand = Int64(try Parse.int(operand))

        default:
            throw SolutionError.malformedInput("not an instruction: '\(line)'")
        }

        if words.count == 9 {
            switch (words[5], words[6], words[7]) {
            case ("if", "acc", "<"): instruction.condition = DAY11_IF_LESS
            case ("if", "acc", ">"): instruction.condition = DAY11_IF_MORE
            default: throw SolutionError.malformedInput("not a condition: '\(line)'")
            }

            instruction.limit = Int64(try Parse.int(words[8]))
        }

        return instruction
    }

    private var params: Day11Params {
        Day11Params(item: Self.item, instructionCount: UInt32(program.count), pad: 0)
    }

    public func part1() throws -> String {
        try gpu.run("Day11 part 1") { encoder in
            encoder.dispatch(
                run,
                count: 1,
                .buffer(program),
                .buffer(answer),
                .value(params)
            )
        }

        return "\(answer[0])"
    }

    public func part2() throws -> String {
        try gpu.run("Day11 part 2") { encoder in
            encoder.dispatch(
                countLocations,
                count: 1,
                .buffer(program),
                .buffer(steps),
                .buffer(answer),
                .value(params)
            )
        }

        return "\(answer[0])"
    }
}
