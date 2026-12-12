import AoCKit
import Solutions
import Testing

/// Each example requires an answer for at least one part. The puzzle may give a separate
/// example for part 2.
struct Example: Sendable, CustomTestStringConvertible {
    let name: String
    let input: String
    let part1: String?
    let part2: String?

    init(_ name: String, part1: String, part2: String? = nil, _ input: String) {
        self.name = name
        self.input = input
        self.part1 = part1
        self.part2 = part2
    }

    init(_ name: String, part2: String, _ input: String) {
        self.name = name
        self.input = input
        self.part1 = nil
        self.part2 = part2
    }

    func answer(for part: PuzzlePart) -> String? {
        part == .one ? part1 : part2
    }

    var testDescription: String { name }
}

extension Tag {
    /// Compare the GPU result with a CPU calculation or a known answer planted in generated input.
    @Tag static var cpuReference: Self
}

extension Trait where Self == ConditionTrait {
    /// Put on every suite that dispatches Metal work: on a machine without a Metal device (some CI
    /// VMs) the suite is skipped with a reason instead of crashing in `GPU.shared`.
    static var requiresGPU: Self {
        .enabled(if: GPU.isAvailable, "no Metal device on this machine")
    }
}

/// Run both orders on the same buffers to catch stale results between calls, as in stream mode.
func check<S: Solution>(_ type: S.Type, _ example: Example, gpu: GPU = .shared) throws {
    let solution = try type.init(input: Input(example.input), gpu: gpu)
    let parts = PuzzlePart.allCases

    for part in parts + parts.reversed() {
        guard let expected = example.answer(for: part) else {
            continue
        }

        #expect(
            try solution.solve(part: part) == expected,
            "part \(part.rawValue) of \(example.name)"
        )
    }
}

/// Cached real input for `id`, or nil (tests depending on it are skipped when absent, e.g. CI).
func realInput(_ id: PuzzleID) -> Input? {
    InputStore().cached(id)
}

func hasRealInput(_ id: PuzzleID) -> Bool {
    InputStore().hasCachedInput(for: id)
}
