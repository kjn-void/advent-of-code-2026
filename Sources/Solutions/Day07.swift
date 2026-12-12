import AoCKit
import AoCShared
import Metal

/// Day 7 — Lava Flows (https://adventofcode.com/2026/day/7)
///
/// Find the shovel at SHOVEL in part 1 and the barrel at X in part 2. Each instruction gives
/// fixed coordinates, an offset from another location or the midpoint of two locations.
///
/// Write every instruction as `target = midpoint(a, b) + offset`. For a fixed position, both
/// sources are the origin. For an offset, both sources are the same location.
///
/// To find SHOVEL, apply rules whose sources are known until no new location can be placed.
/// X only appears as a source, so solve the rules together as simultaneous equations.
///
/// One GPU threadgroup applies the rules in rounds (`day07_resolve`) or eliminates unknowns
/// from the sparse equations (`day07_eliminate`).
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

    public static func algorithm(part: PuzzlePart) -> String? {
        part == .one
            ? """
            **Apply every instruction at once, again and again, until nothing new is known.**

            • **Parse** each sentence into one kind of rule: `target = midpoint(a, b) + offset`. \
            "Is at" measures from a virtual origin at 0,0, and "from A" uses A as both ends.
            • **One threadgroup relaxes the rules in on-chip SRAM** (`day07_resolve`). In each \
            round, every rule whose sources were known before the round places its target; one \
            barrier separates the rounds. It stops after a round that places nothing.
            • **Check:** every rule whose locations are known must agree with the result.

            Cost: O(rules) per round, and as many rounds as the longest chain of instructions.
            """
            : """
            **No instruction says where X is, but together they leave only one place for it: solve \
            them as sparse linear equations.**

            • **One sparse equation per rule:** `2 × target − a − b = 2 × offset`, sorted by \
            column with X mapped last. Some locations are described twice, tying their sources \
            together.
            • **Parallel sparse Gaussian elimination** (`day07_eliminate`). Each round, every \
            active row votes for its columns, elects a mutually independent set of sparsest \
            pivots, normalizes all chosen pivots in parallel, and substitutes them into the \
            remaining rows simultaneously (~8 rounds total).
            • **What is left mentions only X.** One division gives its coordinates, and every \
            leftover equation must agree.
            • **Exact arithmetic:** everything is modulo the prime 2³¹ − 1, so there is no rounding.

            Cost: one sparse pass per active column; rows stay tiny, so only a few thousand \
            entries are ever touched.
            """
    }

    let gpu: GPU
    let rules: GPUBuffer<Day07Rule>
    /// Named locations plus the origin.
    let locationCount: Int
    let shovel: UInt32
    /// Nil when no instruction mentions X, as in the puzzle's example.
    let barrel: UInt32?
    /// Filled by part 1: x and y of every location it reached, and the round that reached it
    /// (`UInt32.max` if none did).
    let positions: GPUBuffer<Int32>
    let knownAt: GPUBuffer<UInt32>
    /// Sparse row headers, entry pool, and fallback first-column table for `day07_eliminate`.
    let rows: GPUBuffer<Day07Row>
    let pool: GPUBuffer<Day07Entry>
    let firstColumns: GPUBuffer<UInt32>
    let result: GPUBuffer<Day07Result>
    private let resolve: any MTLComputePipelineState
    private let eliminate: any MTLComputePipelineState
    private let eliminateLarge: any MTLComputePipelineState

    public convenience init(input: Input, gpu: GPU) throws {
        var parser = Day07InstructionParser(text: input.text)
        let parsed = try parser.parse()

        try self.init(parsed: parsed, parser: parser, gpu: gpu)
    }

    init(parsed: [Day07Rule], parser: Day07InstructionParser, gpu: GPU) throws {
        self.gpu = gpu

        guard let shovel = parser.index(ofExisting: "SHOVEL") else {
            throw SolutionError.malformedInput("no instruction mentions SHOVEL")
        }

        rules = gpu.buffer(parsed, label: "rules")
        locationCount = parser.locationCount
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

        rows = gpu.buffer(uninitializedCount: parsed.count, of: Day07Row.self, label: "rows")
        let initialPool = max(parsed.count * 64, 8192)

        pool = gpu.buffer(uninitializedCount: initialPool, of: Day07Entry.self, label: "pool")

        firstColumns = gpu.buffer(
            uninitializedCount: parsed.count,
            of: UInt32.self,
            label: "firstColumns"
        )

        result = gpu.buffer(count: 1, of: Day07Result.self, label: "result")
        resolve = try gpu.kernel("day07_resolve")
        eliminate = try gpu.kernel("day07_eliminate")
        eliminateLarge = try gpu.kernel("day07_eliminate_large")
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
                .value(params(goal: shovel, poolCapacity: 0))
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

    /// Where all the rules together put `goal`, or nil if they leave it open.
    func locate(_ goal: UInt32) throws -> SIMD2<Int32>? {
        try gpu.run("Day07 part 2") { encoder in
            // Start with one thread per rule and a fixed amount of space per equation.
            encoder.dispatch(
                eliminate,
                count: min(eliminate.maxTotalThreadsPerThreadgroup, rules.count),
                .buffer(rules),
                .buffer(rows),
                .buffer(pool),
                .buffer(result),
                .value(params(goal: goal, poolCapacity: pool.count))
            )
        }

        // More rules, columns or entries than fit above. Reuse the pool with variable-length rows.
        if result[0].overflow != 0 {
            try gpu.run("Day07 part 2 (large)") { encoder in
                encoder.dispatch(
                    eliminateLarge,
                    count: eliminateLarge.threadExecutionWidth,
                    .buffer(rules),
                    .buffer(rows),
                    .buffer(pool),
                    .buffer(firstColumns),
                    .buffer(result),
                    .value(params(goal: goal, poolCapacity: pool.count))
                )
            }
        }

        return try position()
    }

    func params(goal: UInt32, poolCapacity: Int) -> Day07Params {
        Day07Params(
            locationCount: UInt32(locationCount),
            ruleCount: UInt32(rules.count),
            goal: goal,
            poolCapacity: UInt32(poolCapacity)
        )
    }

    private func position() throws -> SIMD2<Int32>? {
        let answer = result[0]

        guard answer.overflow == 0 else {
            throw SolutionError.malformedInput("sparse elimination exceeded pool capacity")
        }

        guard answer.conflicts == 0, answer.inexact == 0 else {
            throw SolutionError.malformedInput("the instructions contradict each other")
        }

        return answer.found == 1 ? SIMD2(answer.x, answer.y) : nil
    }
}

// MARK: - Parsing

/// Turns the instructions into rules over dense location indices; index 0 is the origin.
struct Day07InstructionParser {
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
        var copy = name

        return copy.withUTF8 { bytes in
            Self.pack(bytes, 0..<bytes.count).flatMap { indexOf[$0] }
        }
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

            names[Int(index)] = String(bytes: letters.reversed(), encoding: .utf8) ?? ""
        }

        return names
    }

    mutating func parse() throws -> [Day07Rule] {
        var rules: [Day07Rule] = []

        rules.reserveCapacity(text.utf8.count / 24)
        var copy = text

        try copy.withUTF8 { bytes in
            var pos = 0
            let count = bytes.count

            while pos < count {
                while pos < count, bytes[pos] == 10 || bytes[pos] == 13 {
                    pos &+= 1
                }

                let lineStart = pos

                while pos < count, bytes[pos] != 10, bytes[pos] != 13 {
                    pos &+= 1
                }

                if lineStart < pos, let parsed = try parseLine(bytes, lineStart..<pos) {
                    rules.append(parsed)
                }
            }
        }

        return rules
    }

    private mutating func parseLine(
        _ bytes: UnsafeBufferPointer<UInt8>,
        _ line: Range<Int>
    ) throws -> Day07Rule? {
        var cursor = line.lowerBound

        guard let name = Self.nextWord(bytes, &cursor, end: line.upperBound) else {
            return nil
        }

        func malformed() -> SolutionError {
            let text = String(bytes: bytes[line], encoding: .utf8) ?? ""

            return .malformedInput("cannot read '\(text)'")
        }

        guard let verb = Self.nextWord(bytes, &cursor, end: line.upperBound),
            Self.matches(bytes, verb, "is"),
            let target = index(of: bytes, name),
            let keyword = Self.nextWord(bytes, &cursor, end: line.upperBound)
        else {
            throw malformed()
        }

        if let parsed = parseTail(bytes, keyword: keyword, target: target, &cursor, line.upperBound)
        {
            return parsed
        }

        throw malformed()
    }

    private mutating func parseTail(
        _ bytes: UnsafeBufferPointer<UInt8>,
        keyword: Range<Int>,
        target: UInt32,
        _ cursor: inout Int,
        _ end: Int
    ) -> Day07Rule? {
        if Self.matches(bytes, keyword, "at") {
            guard let coordinates = Self.nextWord(bytes, &cursor, end: end),
                Self.nextWord(bytes, &cursor, end: end) == nil,
                let at = Self.pair(bytes, coordinates)
            else {
                return nil
            }

            return Day07Rule(
                offset: at,
                target: target,
                a: DAY07_ORIGIN,
                b: DAY07_ORIGIN,
                padding: 0
            )
        }

        if Self.matches(bytes, keyword, "between") {
            guard let firstName = Self.nextWord(bytes, &cursor, end: end),
                let conjunction = Self.nextWord(bytes, &cursor, end: end),
                Self.matches(bytes, conjunction, "and"),
                let secondName = Self.nextWord(bytes, &cursor, end: end),
                Self.nextWord(bytes, &cursor, end: end) == nil,
                let first = index(of: bytes, firstName), let second = index(of: bytes, secondName)
            else {
                return nil
            }

            return Day07Rule(offset: .zero, target: target, a: first, b: second, padding: 0)
        }

        guard let by = Self.pair(bytes, keyword),
            let preposition = Self.nextWord(bytes, &cursor, end: end),
            Self.matches(bytes, preposition, "from"),
            let sourceName = Self.nextWord(bytes, &cursor, end: end),
            Self.nextWord(bytes, &cursor, end: end) == nil,
            let source = index(of: bytes, sourceName)
        else {
            return nil
        }

        return Day07Rule(offset: by, target: target, a: source, b: source, padding: 0)
    }

    private mutating func index(
        of bytes: UnsafeBufferPointer<UInt8>,
        _ range: Range<Int>
    ) -> UInt32? {
        guard let key = Self.pack(bytes, range) else {
            return nil
        }

        if let known = indexOf[key] {
            return known
        }

        let created = UInt32(locationCount)

        indexOf[key] = created
        return created
    }

    private static func nextWord(
        _ bytes: UnsafeBufferPointer<UInt8>,
        _ cursor: inout Int,
        end: Int
    ) -> Range<Int>? {
        while cursor < end, bytes[cursor] == 32 {
            cursor &+= 1
        }

        guard cursor < end else {
            return nil
        }

        let start = cursor

        while cursor < end, bytes[cursor] != 32 {
            cursor &+= 1
        }

        return start..<cursor
    }

    private static func matches(
        _ bytes: UnsafeBufferPointer<UInt8>,
        _ range: Range<Int>,
        _ literal: StaticString
    ) -> Bool {
        guard range.count == literal.utf8CodeUnitCount else {
            return false
        }

        return literal.withUTF8Buffer { lit in
            for i in 0..<lit.count where bytes[range.lowerBound &+ i] != lit[i] {
                return false
            }

            return true
        }
    }

    private static func pack(
        _ bytes: UnsafeBufferPointer<UInt8>,
        _ range: Range<Int>
    ) -> UInt64? {
        guard (1...maxNameLength).contains(range.count) else {
            return nil
        }

        var key: UInt64 = 0

        for i in range {
            let byte = bytes[i]

            guard byte >= UInt8(ascii: "A"), byte <= UInt8(ascii: "Z") else {
                return nil
            }

            key = key << 5 | UInt64(byte &- UInt8(ascii: "A") &+ 1)
        }

        return key
    }

    /// "123,456" or "-2,+8".
    private static func pair(
        _ bytes: UnsafeBufferPointer<UInt8>,
        _ range: Range<Int>
    ) -> SIMD2<Int32>? {
        var cursor = range.lowerBound

        guard let x = parseCoord(bytes, &cursor, end: range.upperBound),
            cursor < range.upperBound, bytes[cursor] == UInt8(ascii: ",")
        else {
            return nil
        }

        cursor &+= 1

        guard let y = parseCoord(bytes, &cursor, end: range.upperBound),
            cursor == range.upperBound
        else {
            return nil
        }

        return SIMD2(x, y)
    }

    private static func parseCoord(
        _ bytes: UnsafeBufferPointer<UInt8>,
        _ cursor: inout Int,
        end: Int
    ) -> Int32? {
        guard cursor < end else {
            return nil
        }

        var negative = false
        let first = bytes[cursor]

        if first == UInt8(ascii: "-") {
            negative = true
            cursor &+= 1
        } else if first == UInt8(ascii: "+") {
            cursor &+= 1
        }

        let digitsStart = cursor
        var value: Int64 = 0

        while cursor < end {
            let byte = bytes[cursor]

            guard byte >= UInt8(ascii: "0"), byte <= UInt8(ascii: "9") else {
                break
            }

            value = value * 10 + Int64(byte &- UInt8(ascii: "0"))

            if value > Int64(maxCoordinate) {
                return nil
            }

            cursor &+= 1
        }

        guard cursor > digitsStart else {
            return nil
        }

        return negative ? Int32(-value) : Int32(value)
    }
}
