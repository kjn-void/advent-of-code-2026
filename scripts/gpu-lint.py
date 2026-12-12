#!/usr/bin/env python3
"""GPU-purity lint: the CPU parses, the GPU solves the whole puzzle.

For every solution file Sources/Solutions/{Day,Example}NN.swift it checks:

  1. A compute shader exists: Shaders/<Name>.metal with at least one [[kernel]].
  2. part1() and part2() each reach `gpu.run` (directly or through functions they call in the
     same file). A solution declaring `supportedParts: [PuzzlePart] = [.one]` may omit part2().
  3. No CPU computation on the solve path: in part1/part2 and every function they reach (not
     `init`, which is where parsing belongs), code outside `gpu.run { ... }` closures may not
     loop (`for`, `while`, `repeat`) or run collection algorithms (`.map`, `.reduce`, `.sorted`,
     `.array`, ...). Loops whose body dispatches GPU work (`gpu.run` / `.dispatch`) are allowed:
     they drive the GPU instead of computing.
  4. No GPU buffer allocation on the solve path (`gpu.buffer(`, `makeBuffer(`): allocate output
     and scratch buffers once in `init` and reset them per call, so repeated parts measure the
     solve, not the allocator (the "stream" benchmark).

Escape hatch for a deliberate exception, on the offending line or the line above it:

    // gpu-lint: allow <why this must run on the CPU>

Usage: scripts/gpu-lint.py [--self-test] [files...]   (default: every solution file)
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOLUTIONS = ROOT / "Sources" / "Solutions"
SOLUTION_FILE = re.compile(r"^(Day|Example)\d\d\.swift$")
ALLOW = re.compile(r"//\s*gpu-lint:\s*allow\b\s*\S")

LOOP = re.compile(r"\b(for|while)\b|\brepeat\s*\{")
# Method calls only (`.max(` or `.map {`), so static members such as `UInt32.max` don't match;
# `.array` is GPUBuffer's whole-buffer read-back.
COLLECTION_OPS = re.compile(
    r"\.(map|flatMap|compactMap|reduce|filter|sorted|sort|forEach|min|max|contains|allSatisfy|"
    r"first|last|firstIndex|lastIndex|count|enumerated|reversed)(?=\s*[({])|\.(array)\b"
)
ALLOCATION = re.compile(r"\bgpu\.buffer\s*\(|\.makeBuffer\s*\(")
GPU_WORK = re.compile(r"\bgpu\.run\s*\(|\.dispatch\s*\(")
FUNC = re.compile(r"\bfunc\s+(\w+)\s*(<[^>]*>)?\s*\(")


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
                    blank(k, k + 2)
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


def matching_brace(code: str, open_at: int) -> int:
    depth = 0
    for k in range(open_at, len(code)):
        if code[k] == "{":
            depth += 1
        elif code[k] == "}":
            depth -= 1
            if depth == 0:
                return k
    return len(code) - 1


def block_after(code: str, start: int) -> tuple[int, int] | None:
    """The `{ ... }` block that starts at the first brace at or after `start`."""
    open_at = code.find("{", start)
    if open_at < 0:
        return None
    return open_at, matching_brace(code, open_at)


def functions(code: str) -> dict[str, list[tuple[int, int]]]:
    """Function name -> body ranges (overloads share a name)."""
    found: dict[str, list[tuple[int, int]]] = {}
    for match in FUNC.finditer(code):
        # The body brace follows the signature; skip balanced parentheses first.
        k, depth = match.end() - 1, 0
        while k < len(code):
            if code[k] == "(":
                depth += 1
            elif code[k] == ")":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        body = block_after(code, k)
        # A protocol requirement has no body: the next brace then follows another declaration.
        if body and not re.search(r"\b(func|var|let|init|case)\b|\}", code[k + 1 : body[0]]):
            found.setdefault(match.group(1), []).append(body)
    return found


def line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def allowed(lines: list[str], line: int) -> bool:
    return any(ALLOW.search(lines[k - 1]) for k in (line, line - 1) if 1 <= k <= len(lines))


def lint_file(path: Path) -> list[Finding]:
    text = path.read_text()
    code = blank_comments_and_strings(text)
    lines = text.splitlines()
    findings: list[Finding] = []
    name = path.stem

    shader = path.parent / "Shaders" / f"{name}.metal"
    if not shader.exists() or "[[kernel]]" not in shader.read_text():
        findings.append(Finding(path, 1, f"no compute kernel: expected [[kernel]] functions in Shaders/{name}.metal"))

    funcs = functions(code)

    def reachable(root: str) -> set[str]:
        seen, todo = set(), [root]
        while todo:
            current = todo.pop()
            if current in seen or current not in funcs or current == "init":
                continue
            seen.add(current)
            for start, end in funcs[current]:
                body = code[start:end]
                todo.extend(callee for callee in funcs if re.search(rf"\b{callee}\s*\(", body))
        return seen

    gpu_ranges: list[tuple[int, int]] = []
    for match in re.finditer(r"\bgpu\.run\s*\(", code):
        block = block_after(code, match.end())
        if block:
            gpu_ranges.append(block)

    def on_gpu(offset: int) -> bool:
        return any(start <= offset <= end for start, end in gpu_ranges)

    checked: set[tuple[int, int]] = set()
    only_part_one = re.search(r"\bstatic\s+let\s+supportedParts\s*:\s*\[PuzzlePart\]\s*=\s*\[\s*\.one\s*,?\s*\]", code)
    for part in ("part1", "part2"):
        if part not in funcs:
            if part == "part1" or not only_part_one:
                findings.append(Finding(path, 1, f"no {part}() found"))
            continue
        bodies = funcs[part]
        names = reachable(part)
        ranges = [r for n in names for r in funcs[n]]
        if not any(GPU_WORK.search(code[s:e]) for s, e in ranges):
            findings.append(
                Finding(path, line_of(code, bodies[0][0]), f"{part}() never reaches gpu.run: solve it in a kernel")
            )
        for start, end in ranges:
            if (start, end) in checked:
                continue
            checked.add((start, end))
            body = code[start:end]
            skip_until = -1
            for match in LOOP.finditer(body):
                at = start + match.start()
                if at <= skip_until or on_gpu(at):
                    continue
                block = block_after(code, at)
                if block is None:
                    continue
                if match.group(0).startswith("repeat"):  # its trailing `while` is the same loop
                    tail = re.match(r"\s*while\b", code[block[1] + 1 :])
                    skip_until = block[1] + 1 + (tail.end() if tail else 0)
                if GPU_WORK.search(code[block[0] : block[1]]):
                    continue  # drives the GPU
                line = line_of(code, at)
                if not allowed(lines, line):
                    keyword = match.group(0).split()[0].rstrip("{")
                    findings.append(Finding(path, line, f"CPU `{keyword}` loop on the solve path: move it into a kernel"))
            for match in COLLECTION_OPS.finditer(body):
                at = start + match.start()
                if on_gpu(at):
                    continue
                line = line_of(code, at)
                if not allowed(lines, line):
                    findings.append(
                        Finding(path, line, f"CPU `.{match.group(1) or match.group(2)}` on the solve path: compute it in a kernel")
                    )
            for match in ALLOCATION.finditer(body):
                line = line_of(code, start + match.start())
                if not allowed(lines, line):
                    findings.append(
                        Finding(path, line, "GPU buffer allocated on the solve path: allocate it in init and reset it per call")
                    )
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

    with tempfile.TemporaryDirectory() as tmp:
        shaders = Path(tmp) / "Shaders"
        shaders.mkdir()
        results = {}
        for name, source in (("Day99", SELF_TEST_BAD), ("Day98", SELF_TEST_GOOD)):
            (shaders / f"{name}.metal").write_text("[[kernel]] void k() {}\n")
            path = Path(tmp) / f"{name}.swift"
            path.write_text(source)
            results[name] = lint_file(path)
    bad = [f.message for f in results["Day99"]]
    expected = ["`.array`", "`.reduce`", "never reaches gpu.run", "`for` loop", "buffer allocated"]
    missing = [e for e in expected if not any(e in m for m in bad)]
    ok = not missing and len(bad) == 5 and not results["Day98"]
    if not ok:
        print("gpu-lint self-test failed", file=sys.stderr)
        print("  bad file findings:", *bad, sep="\n    ", file=sys.stderr)
        print("  missing:", missing, file=sys.stderr)
        print("  good file findings:", *map(str, results["Day98"]), sep="\n    ", file=sys.stderr)
        return 1
    print("gpu-lint self-test passed")
    return 0


def main(argv: list[str]) -> int:
    if "--self-test" in argv:
        return self_test()
    paths = [Path(a).resolve() for a in argv] or sorted(p for p in SOLUTIONS.iterdir() if SOLUTION_FILE.match(p.name))
    findings = [f for p in paths for f in lint_file(p)]
    for finding in findings:
        print(finding)
    if findings:
        print(
            f"\n{len(findings)} GPU-purity finding(s). The CPU parses; kernels solve the whole puzzle.\n"
            "Mark a deliberate exception with `// gpu-lint: allow <reason>`.",
            file=sys.stderr,
        )
        return 1
    print(f"gpu-lint: {len(paths)} solution file(s) clean")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
