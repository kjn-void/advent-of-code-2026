#!/usr/bin/env python3
"""GPU-purity lint: the CPU parses, the GPU solves the whole puzzle.

For every solution file Sources/Solutions/{Day,Example}NN.swift it checks:

  1. Shaders/<Name>.metal defines a [[kernel]] function.
  2. Each part reaches a ComputeEncoder dispatch, directly or via helpers in <Name>*.swift.
     A solution declaring `supportedParts: [PuzzlePart] = [.one]` may omit part2().
  3. No CPU loops or collection algorithms on the solve path, including inside `gpu.run`.
     The closure runs on the CPU. Loops may drive dispatches directly or through helpers.
  4. No GPU buffer allocation on the solve path (`gpu.buffer(`, `makeBuffer(`): allocate output
     and scratch buffers once in `init` and reset them per call, so repeated parts measure the
     solve, not the allocator (the "stream" benchmark).

This is a source check, not a Swift type checker. It follows calls by name and argument
count within each day, pooling overloads with the same signature.

Escape hatch for a deliberate exception, on the offending line or the line above it:

    // gpu-lint: allow <why this must run on the CPU>

Usage: scripts/gpu-lint.py [--self-test] [files...]   (default: every solution file)
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOLUTIONS = ROOT / "Sources" / "Solutions"
SOLUTION_FILE = re.compile(r"^(Day|Example)\d\d\.swift$")
ALLOW = re.compile(r"//\s*gpu-lint:\s*allow\b\s*\S")

LOOP = re.compile(r"\b(for|while)\b(?!\s*:)|\brepeat\s*\{")
# Method calls only (`.max(` or `.map {`), so static members such as `UInt32.max` don't match;
# `.array` is GPUBuffer's whole-buffer read-back.
COLLECTION_OPS = re.compile(
    r"\.(map|flatMap|compactMap|reduce|filter|sorted|sort|forEach|min|max|contains|allSatisfy|"
    r"first|last|firstIndex|lastIndex|count|enumerated|reversed)(?=\s*[({])|\.(array)\b"
)
ALLOCATION = re.compile(r"\bgpu\.buffer\s*\(|\.makeBuffer\s*\(")
KERNEL = re.compile(r"\[\[\s*kernel\s*\]\]\s*void\s+\w+\s*\([^;{}]*\)\s*\{")
GPU_RUN = re.compile(r"\bgpu\.run\b\s*(?:\(|(?=\{))")
ENCODER_BINDING = re.compile(r"\s*\(?\s*(\w+)(?:\s*:\s*ComputeEncoder)?\s*\)?\s+in\b")
ENCODER_PARAMETER = re.compile(r"\b(\w+)\s*:\s*ComputeEncoder\b")
DISPATCH = re.compile(r"(\$0|\b\w+)\s*\.\s*dispatch\s*\(")
CALL = re.compile(r"\b(\w+)\s*\(")
FUNC = re.compile(r"\bfunc\s+(\w+)\s*(<[^>]*>)?\s*\(")
ONLY_PART_ONE = re.compile(r"\bstatic\s+let\s+supportedParts\s*:\s*\[PuzzlePart\]\s*=\s*\[\s*\.one\s*,?\s*\]")


@dataclass
class Finding:
    path: Path
    line: int
    message: str

    def __str__(self) -> str:
        rel = self.path.relative_to(ROOT) if self.path.is_relative_to(ROOT) else self.path
        return f"{rel}:{self.line}: {self.message}"


def blank_comments_and_strings(text: str) -> str:
    """Replaces comments and string literal contents with spaces, keeping offsets and newlines."""
    out = list(text)
    i, n = 0, len(text)

    def blank(start: int, end: int) -> None:
        for k in range(start, end):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        if text.startswith("//", i):
            end = text.find("\n", i)
            end = n if end < 0 else end
            blank(i, end)
            i = end
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            end = n if end < 0 else end + 2
            blank(i, end)
            i = end
        elif text.startswith('"""', i):
            end = text.find('"""', i + 3)
            end = n if end < 0 else end + 3
            blank(i + 3, end - 3)
            i = end
        elif text[i] == '"':
            # Blank the literal text but keep `\( ... )` interpolations: they are code.
            k = i + 1
            depth = 0  # open parentheses inside an interpolation
            while k < n and text[k] != "\n":
                if depth:
                    if text[k] == "(":
                        depth += 1
                    elif text[k] == ")":
                        depth -= 1
                    k += 1
                elif text.startswith("\\(", k):
                    blank(k, k + 1)
                    depth = 1
                    k += 2
                elif text[k] == "\\":
                    blank(k, min(k + 2, n))
                    k += 2
                elif text[k] == '"':
                    break
                else:
                    blank(k, k + 1)
                    k += 1
            i = k + 1
        else:
            i += 1
    return "".join(out)


def matching_delimiter(code: str, open_at: int, opening: str, closing: str) -> int:
    depth = 0
    for k in range(open_at, len(code)):
        if code[k] == opening:
            depth += 1
        elif code[k] == closing:
            depth -= 1
            if depth == 0:
                return k
    return len(code) - 1


def block_after(code: str, start: int) -> tuple[int, int] | None:
    """The `{ ... }` block that starts at the first brace at or after `start`."""
    open_at = code.find("{", start)
    if open_at < 0:
        return None
    return open_at, matching_delimiter(code, open_at, "{", "}")


@dataclass(eq=False)
class Function:
    path: Path
    lines: list[str]
    line: int
    body: str
    calls: dict[int, list[Function]] = field(default_factory=dict)
    dispatches: set[int] = field(default_factory=set)


FunctionIndex = dict[tuple[str, int], list[Function]]


def argument_count(arguments: str) -> int:
    """Count top-level arguments, ignoring commas inside tuples, arrays and calls."""
    arguments = arguments.strip().removesuffix(",")
    if not arguments:
        return 0
    count = 1
    depth = 0
    for char in arguments:
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and not depth:
            count += 1
    return count


def encoder_dispatches(body: str, parameters: str) -> set[int]:
    """Accept dispatches on a ComputeEncoder parameter or the encoder bound by gpu.run."""
    encoders = set(ENCODER_PARAMETER.findall(parameters))
    closures = []
    for run in GPU_RUN.finditer(body):
        block = block_after(body, run.end())
        if block:
            start, end = block
            binding = ENCODER_BINDING.match(body, start + 1, end)
            closures.append((start, end, binding.group(1) if binding else "$0"))

    sites = set()
    for dispatch in DISPATCH.finditer(body):
        name = dispatch.group(1)
        offset = dispatch.start()
        if name in encoders or any(start < offset < end and name == arg for start, end, arg in closures):
            sites.add(offset)
    return sites


def read_functions(path: Path, code: str, lines: list[str]) -> FunctionIndex:
    """Index Swift functions in one sibling file, keeping each finding's original location."""
    found: FunctionIndex = {}
    # Read inner functions first, then hide their declarations from the enclosing body.
    # An uncalled local function must not count as a dispatch on the solve path.
    for match in reversed(list(FUNC.finditer(code))):
        end = matching_delimiter(code, match.end() - 1, "(", ")")
        block = block_after(code, end)
        # Protocol requirements stop before the next declaration.
        if not block or re.search(r"\b(func|var|let|init|case)\b|\}", code[end + 1 : block[0]]):
            continue
        parameters = code[match.end() : end]
        start, close = block
        body = code[start + 1 : close]
        fn = Function(path, lines, code.count("\n", 0, start) + 1, body)
        fn.dispatches = encoder_dispatches(body, parameters)
        total = argument_count(parameters)
        required = max(0, total - parameters.count("="))
        for count in range(required, total + 1):
            found.setdefault((match.group(1), count), []).append(fn)
        hidden = re.sub(r"[^\n]", " ", code[match.start() : close + 1])
        code = code[: match.start()] + hidden + code[close + 1 :]
    return found


def link_calls(functions: FunctionIndex) -> None:
    """Mark each call site that drives a dispatch, including through chains of helpers."""
    bodies = {fn for group in functions.values() for fn in group}
    names = {name for name, _ in functions}
    for fn in bodies:
        for call in CALL.finditer(fn.body):
            name = call.group(1)
            if name in names:
                end = matching_delimiter(fn.body, call.end() - 1, "(", ")")
                key = (name, argument_count(fn.body[call.end() : end]))
                if key in functions:
                    fn.calls[call.start()] = functions[key]

    # A cycle with no dispatch must never count as GPU work.
    changed = True
    while changed:
        changed = False
        for fn in bodies:
            for offset, callees in fn.calls.items():
                if offset not in fn.dispatches and any(callee.dispatches for callee in callees):
                    fn.dispatches.add(offset)
                    changed = True


def allowed(lines: list[str], line: int) -> bool:
    return any(ALLOW.search(lines[k - 1]) for k in (line, line - 1) if 1 <= k <= len(lines))


def cpu_findings(fn: Function) -> list[Finding]:
    findings = []

    def report(offset: int, message: str) -> None:
        line = fn.line + fn.body.count("\n", 0, offset)
        if not allowed(fn.lines, line):
            findings.append(Finding(fn.path, line, message))

    # Skip only the trailing `while` of a repeat loop. Nested loops need their own dispatch.
    repeat_tails = set()
    for match in LOOP.finditer(fn.body):
        if match.start() in repeat_tails:
            continue
        block = block_after(fn.body, match.start())
        if not block:
            continue
        start, end = block
        if match.group(0).startswith("repeat"):
            tail = re.match(r"\s*(while)\b", fn.body[end + 1 :])
            if tail:
                repeat_tails.add(end + 1 + tail.start(1))
        if not any(start < site < end for site in fn.dispatches):
            keyword = match.group(0).split()[0].rstrip("{")
            report(match.start(), f"CPU `{keyword}` loop on the solve path: move it into a kernel")

    for match in COLLECTION_OPS.finditer(fn.body):
        operation = match.group(1) or match.group(2)
        report(match.start(), f"CPU `.{operation}` on the solve path: compute it in a kernel")
    for match in ALLOCATION.finditer(fn.body):
        report(match.start(), "GPU buffer allocated on the solve path: allocate it in init and reset it per call")
    return findings


def lint_file(path: Path) -> list[Finding]:
    findings = []
    shader = path.parent / "Shaders" / f"{path.stem}.metal"
    if not shader.exists() or not KERNEL.search(blank_comments_and_strings(shader.read_text())):
        findings.append(Finding(path, 1, f"no compute kernel: expected a [[kernel]] definition in Shaders/{shader.name}"))

    functions: FunctionIndex = {}
    only_part_one = False
    for sibling in sorted(path.parent.glob(f"{path.stem}*.swift")):
        text = sibling.read_text()
        code = blank_comments_and_strings(text)
        if sibling == path:
            only_part_one = bool(ONLY_PART_ONE.search(code))
        for key, group in read_functions(sibling, code, text.splitlines()).items():
            functions.setdefault(key, []).extend(group)
    link_calls(functions)

    pending = []
    for part in ("part1", "part2"):
        roots = functions.get((part, 0), [])
        if not roots and (part == "part1" or not only_part_one):
            findings.append(Finding(path, 1, f"no {part}() found"))
        for fn in roots:
            if not fn.dispatches:
                findings.append(Finding(fn.path, fn.line, f"{part}() never reaches a ComputeEncoder dispatch"))
            pending.append(fn)

    checked = set()
    while pending:
        fn = pending.pop()
        if fn in checked:
            continue
        checked.add(fn)
        findings.extend(cpu_findings(fn))
        for callees in fn.calls.values():
            pending.extend(callees)
    return findings


SELF_TEST_BAD = '''
public final class Day99: Solution {
    public init(input: Input, gpu: GPU) throws {
        values = input.lines.map { Int($0)! }        // parsing: fine
    }
    public func part1() throws -> String {
        try gpu.run("p1") { encoder in for i in 0..<3 { encoder.dispatch(k, count: i) } }
        return "\\(total.array.reduce(0, +))"         // CPU reduction after the GPU
    }
    public func part2() throws -> String { "\\(helper())" }
    func helper() -> Int {
        let scratch = gpu.buffer(count: 4, of: UInt32.self)  // allocated per call
        var sum = 0
        for value in values { sum += value }         // CPU solve, never on the GPU
        return sum
    }
}
'''

SELF_TEST_GOOD = '''
public final class Day98: Solution {
    public static let supportedParts: [PuzzlePart] = [.one]
    public func part1() throws -> String { "\\(try solve(1))" }
    func solve(_ part: Int) throws -> UInt64 {
        repeat {
            try gpu.run("step") { encoder in encoder.dispatch(k, count: 1) }
        } while changed[0] != 0
        let best = "a.map { b }"  // strings are ignored
        // gpu-lint: allow tiny fixed-size decode of the GPU answer
        return answer.array.reduce(0, +)
    }
}
'''


def self_test() -> int:
    import tempfile

    def check(path: Path, *expected: str) -> list[Finding]:
        findings = lint_file(path)
        messages = [finding.message for finding in findings]
        if len(messages) != len(expected) or any(not any(part in m for m in messages) for part in expected):
            raise AssertionError(f"{path.name}: expected {expected}, got {messages}")
        return findings

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        shaders = folder / "Shaders"
        shaders.mkdir()

        def solution(name: str, source: str) -> Path:
            (shaders / f"{name}.metal").write_text("[[kernel]] void k() {}\n")
            path = folder / f"{name}.swift"
            path.write_text(source)
            return path

        bad = solution("Day99", SELF_TEST_BAD)
        check(bad, "`.array`", "`.reduce`", "part2() never reaches", "`for` loop", "buffer allocated")
        good = solution("Day98", SELF_TEST_GOOD)
        check(good)
        (shaders / "Day98.metal").write_text(
            "// [[kernel]] void fake() {}\n/* [[kernel]] void fake() {} */\n[[kernel]] void prototype();"
        )
        check(good, "no compute kernel")

        # An empty gpu.run, an unrelated dispatch and an unused local function prove nothing.
        empty = solution("Day97", '''
            func part1() {
                try gpu.run("step") { _ in engine.dispatch(queue) }
                func unused() { try gpu.run { $0.dispatch(k, count: 1) } }
            }
            func part2() { cycle() }
            func cycle() { cycle() }
        ''')
        check(empty, "part1() never reaches", "part2() never reaches")

        # The CPU still executes Swift inside gpu.run, even inside a legitimate dispatch loop.
        cpu = solution("Day96", '''
            func part1() {
                try gpu.run("step") { encoder in
                    repeat {
                        for value in values { sum += value }
                        encoder.dispatch(k, count: 1)
                    } while changed[0] != 0
                    sum = values.reduce(0, +)
                    let result = gpu.buffer(count: 1, of: UInt32.self)
                }
            }
            func part2() { try gpu.run { $0.dispatch(k, count: 1) } }
        ''')
        check(cpu, "`for` loop", "`.reduce`", "buffer allocated")

        # A day can split its solver across files. Other overloads and days stay out of scope.
        split = solution("Day95", '''
            static let supportedParts: [PuzzlePart] = [.one]
            func part1() {
                try gpu.run { encoder in
                    for i in 0..<3 { stages.step(encoder, pair: (i, i + 1)) }
                }
            }
        ''')
        helper = folder / "Day95Stages.swift"
        helper.write_text('''func step(_ enc: ComputeEncoder, pair: (Int, Int)) { submit(enc) }
            func submit(_ enc: ComputeEncoder, count: Int = 1) { enc.dispatch(k, count: count) }
            func part1(values: [Int]) { values.sorted() }
        ''')
        (folder / "Day94.swift").write_text("func submit(_ enc: ComputeEncoder) { values.sorted() }")
        check(split)
        helper.write_text(helper.read_text().replace("submit(enc)", "submit(enc)\nvalues.sorted()"))
        finding, = check(split, "`.sorted`")
        assert finding.path == helper and finding.line == 2, finding

    print("gpu-lint self-test passed")
    return 0


def solution_for(path: Path) -> Path:
    """Checking an individual helper needs the same entry points as checking its whole day."""
    prefix = re.match(r"(?:Day|Example)\d\d", path.stem)
    if prefix and path.is_file() and path.suffix == ".swift":
        root = path.with_name(prefix.group() + ".swift")
        if root.is_file():
            return root
    return path


def main(argv: list[str]) -> int:
    if "--self-test" in argv:
        return self_test()
    if argv:
        paths = sorted({solution_for(Path(arg).resolve()) for arg in argv})
    else:
        paths = sorted(p for p in SOLUTIONS.iterdir() if SOLUTION_FILE.match(p.name))
    findings = [f for p in paths for f in lint_file(p)]
    for finding in findings:
        print(finding)
    if findings:
        print(
            f"\n{len(findings)} GPU-purity finding(s). The CPU parses; kernels solve the whole puzzle.\n"
            "Exceptions require user approval and an entry in scripts/check-policy.py.",
            file=sys.stderr,
        )
        return 1
    print(f"gpu-lint: {len(paths)} solution file(s) clean")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
