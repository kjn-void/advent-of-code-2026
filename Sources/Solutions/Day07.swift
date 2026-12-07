import AoCKit
import AoCShared
import Metal

/// Day 7 — Lava Flows (https://adventofcode.com/2026/day/7)
///
/// Each instruction places one named location: at fixed coordinates, at an offset from another
/// location, or halfway between two others. Part 1 wants the location named SHOVEL, part 2 the one
/// named X.
///
/// All three sentences are the same rule, `target = midpoint(a, b) + offset`, once "is at" counts
/// from a virtual origin. SHOVEL follows from applying rules: one GPU threadgroup
/// (`day07_resolve`) applies them all, round after round, until no new location becomes known. No
/// rule places X; it only follows from all of them together, so `day07_eliminate` solves them as
/// linear equations.
public final class Day07: Solution, Sendable {
    public static let id = PuzzleID.day(7)
    public static let title = "Lava Flows"
    /// The example from the puzzle text (part 1: 10185,13797).
    public static let exampleInput: String? = """
        A is at 10606,13707
        B is +17,-161 from A
        C is -91,+60 from D
        E is at 10379,13888
        G is +0,-0 from H
        SHOVEL is between F and C
        F is at 9960,13817
        D is between E and B
        """

    public static func algorithm(part: Int) -> String? {
        part == 1
            ? """
            **Apply every instruction at once, again and again, until nothing new is known.**

            • **Parse** each sentence into one kind of rule: `target = midpoint(a, b) + offset`. \
            "Is at" measures from a virtual origin at 0,0, and "from A" uses A as both ends.
            • **One threadgroup relaxes the rules** (`day07_resolve`). In each round, every rule \
            whose sources were known before the round places its target; threadgroup barriers \
            separate the rounds. It stops after a round that places nothing.
            • **Check:** every rule whose locations are known must agree with the result.

            Cost: O(rules) per round, and as many rounds as the longest chain of instructions.
            """
            : """
            **No instruction says where X is, but together they leave only one place for it: solve \
            them as linear equations.**

            • **One equation per rule:** `2 × target − a − b = 2 × offset`, the same for x and y. \
            Some locations are described twice, which ties their sources together.
            • **Gaussian elimination in one threadgroup** (`day07_eliminate`). For every location \
            but X, the threads list the equations that mention it, keep one as the pivot and \
            cancel the location from the rest, sharing out the columns.
            • **What is left mentions only X.** One division gives its coordinates, and every \
            leftover equation must agree.
            • **Exact arithmetic:** everything is modulo the prime 2³¹ − 1, so there is no rounding.

            Cost: one pass per location; few equations share a location, so each pass is short.
            """
    }

    let gpu: GPU
    let rules: GPUBuffer<Day07Rule>
    /// Named locations plus the origin.
    let locations: Int
    let shovel: UInt32
    /// Nil when no instruction mentions X, as in the puzzle's example.
    let barrel: UInt32?
    /// Filled by part 1: x and y of every location it reached, and the round that reached it
    /// (`UInt32.max` if none did).
    let positions: GPUBuffer<Int32>
    let knownAt: GPUBuffer<UInt32>
    /// One equation per rule: a column per location, then the x and y right-hand sides.
    private let matrix: GPUBuffer<UInt32>
    private let used: GPUBuffer<UInt32>
    private let candidates: GPUBuffer<Day07Candidate>
    private let result: GPUBuffer<Day07Result>
    private let resolve: any MTLComputePipelineState
    private let eliminate: any MTLComputePipelineState

    public init(input: Input, gpu: GPU) throws {
        self.gpu = gpu
        var parser = InstructionParser(text: input.text)
        let parsed = try parser.parse()
        guard let shovel = parser.index(ofExisting: "SHOVEL") else {
            throw SolutionError.malformedInput("no instruction mentions SHOVEL")
        }
        rules = gpu.buffer(parsed, label: "rules")
        locations = parser.locationCount
        self.shovel = shovel
        barrel = parser.index(ofExisting: "X")
        positions = gpu.buffer(
            uninitializedCount: 2 * parser.locationCount,
            of: Int32.self,
            label: "positions"
        )
        knownAt = gpu.buffer(
            uninitializedCount: parser.locationCount,
            of: UInt32.self,
            label: "knownAt"
        )
        matrix = gpu.buffer(
            uninitializedCount: parsed.count * (parser.locationCount + 2),
            of: UInt32.self,
            label: "matrix"
        )
        used = gpu.buffer(uninitializedCount: parsed.count, of: UInt32.self, label: "used")
        candidates = gpu.buffer(
            uninitializedCount: parsed.count,
            of: Day07Candidate.self,
            label: "candidates"
        )
        result = gpu.buffer(count: 1, of: Day07Result.self, label: "result")
        resolve = try gpu.kernel("day07_resolve")
        eliminate = try gpu.kernel("day07_eliminate")
    }

    public func part1() throws -> String {
        try gpu.run("Day07 part 1") { encoder in
            // At most one threadgroup's worth of threads: the kernel synchronizes with barriers.
            encoder.dispatch(
                resolve,
                count: min(resolve.maxTotalThreadsPerThreadgroup, rules.count),
                .buffer(rules),
                .buffer(positions),
                .buffer(knownAt),
                .buffer(result),
                .value(params(target: shovel))
            )
        }
        guard let position = try position() else {
            throw SolutionError.malformedInput("the instructions do not pin down SHOVEL")
        }
        return "\(position.x),\(position.y)"
    }

    public func part2() throws -> String {
        guard let barrel else {
            throw SolutionError.malformedInput("no instruction mentions X")
        }
        guard let position = try locate(barrel) else {
            throw SolutionError.malformedInput("the instructions do not pin down X")
        }
        return "\(position.x),\(position.y)"
    }

    /// Where all the rules together put `target`, or nil if they leave it open.
    func locate(_ target: UInt32) throws -> SIMD2<Int32>? {
        try gpu.run("Day07 part 2") { encoder in
            // At most one threadgroup's worth of threads: the kernel synchronizes with barriers.
            encoder.dispatch(
                eliminate,
                count: min(eliminate.maxTotalThreadsPerThreadgroup, locations + 2),
                .buffer(rules),
                .buffer(matrix),
                .buffer(used),
                .buffer(candidates),
                .buffer(result),
                .value(params(target: target))
            )
        }
        return try position()
    }

    private func params(target: UInt32) -> Day07Params {
        Day07Params(locations: UInt32(locations), rules: UInt32(rules.count), target: target)
    }

    private func position() throws -> SIMD2<Int32>? {
        let answer = result[0]
        guard answer.conflicts == 0, answer.inexact == 0 else {
            throw SolutionError.malformedInput("the instructions contradict each other")
        }
        return answer.found == 1 ? SIMD2(answer.x, answer.y) : nil
    }
}

// MARK: - Parsing

/// Turns the instructions into rules over dense location indices; index 0 is the origin.
struct InstructionParser {
    /// Names are packed 5 bits per letter, so up to 12 letters fit in a `UInt64`.
    private static let maxNameLength = 12
    /// Larger numbers are rejected, which keeps the 32-bit sums on the GPU far from overflowing.
    private static let maxCoordinate: Int32 = 1_000_000

    private let text: String
    private var indexOf: [UInt64: UInt32] = [:]

    /// Named locations plus the origin.
    var locationCount: Int { indexOf.count + 1 }

    init(text: String) {
        self.text = text
        indexOf.reserveCapacity(text.utf8.count / 24)
    }

    func index(ofExisting name: String) -> UInt32? {
        Self.pack(name.utf8[...]).flatMap { indexOf[$0] }
    }

    /// Every location's name by index, for the visualization; the origin's is empty.
    var names: [String] {
        var names = [String](repeating: "", count: locationCount)
        for (key, index) in indexOf {
            var letters: [UInt8] = []
            var rest = key
            while rest != 0 {
                letters.append(UInt8(ascii: "A") + UInt8(rest & 31) - 1)
                rest >>= 5
            }
            names[Int(index)] = String(letters.reversed().map { Character(Unicode.Scalar($0)) })
        }
        return names
    }

    mutating func parse() throws -> [Day07Rule] {
        var rules: [Day07Rule] = []
        rules.reserveCapacity(text.utf8.count / 24)
        for line in text.utf8.split(whereSeparator: { $0 == 10 || $0 == 13 }) {
            let words = line.split(separator: UInt8(ascii: " "))
            if !words.isEmpty {
                rules.append(try rule(words, line: line))
            }
        }
        return rules
    }

    private mutating func rule(
        _ words: [Substring.UTF8View],
        line: Substring.UTF8View
    ) throws -> Day07Rule {
        let malformed = SolutionError.malformedInput("cannot read '\(Substring(line))'")
        guard words.count >= 4, words[1].elementsEqual("is".utf8),
            let target = index(of: words[0])
        else {
            throw malformed
        }

        var a = DAY07_ORIGIN
        var b = DAY07_ORIGIN
        var offset = SIMD2<Int32>.zero
        if words.count == 4, words[2].elementsEqual("at".utf8), let at = Self.pair(words[3]) {
            offset = at
        } else if words.count == 5, words[3].elementsEqual("from".utf8),
            let by = Self.pair(words[2]), let source = index(of: words[4])
        {
            (a, b, offset) = (source, source, by)
        } else if words.count == 6, words[2].elementsEqual("between".utf8),
            words[4].elementsEqual("and".utf8),
            let first = index(of: words[3]), let second = index(of: words[5])
        {
            (a, b) = (first, second)
        } else {
            throw malformed
        }
        return Day07Rule(offset: offset, target: target, a: a, b: b, padding: 0)
    }

    private mutating func index(of name: Substring.UTF8View) -> UInt32? {
        guard let key = Self.pack(name) else {
            return nil
        }
        if let known = indexOf[key] {
            return known
        }
        let created = UInt32(locationCount)
        indexOf[key] = created
        return created
    }

    private static func pack(_ name: Substring.UTF8View) -> UInt64? {
        guard (1...maxNameLength).contains(name.count) else {
            return nil
        }
        var key: UInt64 = 0
        for byte in name {
            guard (UInt8(ascii: "A")...UInt8(ascii: "Z")).contains(byte) else {
                return nil
            }
            key = key << 5 | UInt64(byte - UInt8(ascii: "A") + 1)
        }
        return key
    }

    /// "123,456" or "-2,+8".
    private static func pair(_ text: Substring.UTF8View) -> SIMD2<Int32>? {
        let parts = text.split(separator: UInt8(ascii: ","), omittingEmptySubsequences: false)
        guard parts.count == 2, let x = Int32(Substring(parts[0])),
            let y = Int32(Substring(parts[1])),
            (-maxCoordinate...maxCoordinate).contains(x),
            (-maxCoordinate...maxCoordinate).contains(y)
        else {
            return nil
        }
        return SIMD2(x, y)
    }
}
