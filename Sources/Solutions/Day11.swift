import AoCKit
import AoCShared
import Metal

/// Day 11 — Sprawling Warehouse (https://adventofcode.com/2026/day/11)
///
/// A program of `acc = acc + X` and `acc = X - acc` lines, each optionally guarded by
/// `if acc < Y` or `if acc > Y`. Part 1 runs it on 2026; part 2 counts the location IDs from which
/// it ends at 2026.
///
/// Part 2 folds about 10^14 values onto a few thousand, so it neither tries location IDs nor runs
/// the program backwards. `day11_count_locations` carries the number of location IDs per accumulator value
/// through the program: a step function that gains at most two steps per instruction.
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
                **Run the program.** Every instruction needs the result of the one before, so one GPU \
                thread (`day11_run`) executes them in order, in 64-bit arithmetic.
                """
        }

        return """
            **Count location IDs by where the program has taken them, all at once.**

            • **count(y)** is how many location IDs have the accumulator at y. Before the first \
            instruction it is 1 everywhere.
            • **It stays a step function.** A condition cuts it in two; the half that meets the \
            condition is shifted (`acc + X`) or mirrored (`X - acc`), and the halves are added up. \
            That makes at most two new steps per instruction.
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
