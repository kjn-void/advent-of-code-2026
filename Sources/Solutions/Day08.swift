import AoCKit
import AoCShared
import Foundation
import Metal

/// Day 8 — Word Pass (https://adventofcode.com/2026/day/8)
///
/// A seed grows step by step: step N appends a reversed copy of the N letters starting at letter N.
/// The answer is a short password somewhere in the resulting string; part 2 looks for it
/// 100000000000000 letters further along.
///
/// The string is never built: each password letter is a copy of a copy of … a seed letter, so one
/// GPU thread per letter follows the copies back to the seed (`day08_trace`).
public final class Day08: Solution, Sendable {
    public static let id = PuzzleID.day(8)
    public static let title = "Word Pass"
    public static let exampleInput: String? = """
        Seed: abcde
        Password start: 60
        Password length: 8
        """

    public static func algorithm(part: PuzzlePart) -> String? {
        let shift =
            part == .one
            ? "" : " Part 2 only adds 100000000000000 to the start; the kernel is the same."

        return """
            **Never build the string; follow each password letter back to the seed.**\(shift)

            • **Step N** appends N letters, so it starts after seed + N(N−1)/2 letters. Its j-th \
            letter is a copy of letter 2N − j.
            • **One GPU thread per password letter** (`day08_trace`) finds the step that wrote its \
            position with a binary search, hops to the letter it was copied from, and repeats \
            until it lands in the seed.

            Cost: each hop takes position p down to the order of √p, so a handful of hops per letter, \
            even 10¹⁴ letters in.
            """
    }

    let gpu: GPU
    let seed: GPUBuffer<UInt8>
    let params: Day08Params
    private let password: GPUBuffer<UInt8>
    private let trace: any MTLComputePipelineState

    /// Positions stay below this, so the kernel's 64-bit arithmetic cannot overflow.
    private static let positionLimit = 1 << 62
    private static let lengthLimit = 1 << 20

    public init(input: Input, gpu: GPU) throws {
        self.gpu = gpu
        let lines = input.text.split(whereSeparator: \.isNewline)

        guard lines.count == 3 else {
            throw SolutionError.malformedInput("expected a seed, a start and a length")
        }

        let letters = Array(try Self.field("Seed:", in: lines[0]).utf8)
        let start = try Parse.int(Self.field("Password start:", in: lines[1]))
        let length = try Parse.int(Self.field("Password length:", in: lines[2]))

        // Step 2 copies letters 2 and 3, which a one-letter seed does not have yet.
        guard letters.count >= 2, letters.allSatisfy({ $0 < 0x80 }) else {
            throw SolutionError.malformedInput("the seed needs at least two ASCII letters")
        }

        guard (1..<Self.positionLimit).contains(start), (1...Self.lengthLimit).contains(length)
        else {
            throw SolutionError.malformedInput("password start or length out of range")
        }

        seed = gpu.buffer(letters, label: "seed")

        params = Day08Params(
            start: UInt64(start),
            length: UInt32(length),
            seedLength: UInt32(letters.count)
        )

        password = gpu.buffer(uninitializedCount: length, of: UInt8.self, label: "password")
        trace = try gpu.kernel("day08_trace")
    }

    private static func field(_ name: String, in line: Substring) throws -> Substring {
        guard line.hasPrefix(name) else {
            throw SolutionError.malformedInput("expected '\(name)' in '\(line)'")
        }

        return line.dropFirst(name.count).trimmingWhitespace()
    }

    /// What part 2 adds to the password start.
    static let part2Shift: UInt64 = 100_000_000_000_000

    public func part1() throws -> String {
        try password(shift: 0)
    }

    public func part2() throws -> String {
        try password(shift: Self.part2Shift)
    }

    /// The password that starts `shift` letters after the input's password start.
    private func password(shift: UInt64) throws -> String {
        var params = params

        params.start += shift

        try gpu.run("Day08 password") { encoder in
            encoder.dispatch(
                trace,
                count: password.count,
                .buffer(seed),
                .buffer(password),
                .value(params)
            )
        }

        guard let text = String(bytes: password.contents, encoding: .utf8) else {
            throw SolutionError.malformedInput("the seed is not plain ASCII")
        }

        return text
    }
}
