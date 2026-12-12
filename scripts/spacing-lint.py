#!/usr/bin/env python3
"""Layout gate: every block of Swift and Metal code must stand out.

Two statements that follow each other in the same scope need an empty line between them when:

  1. either of them is a block: control flow (`if`, `guard`, `for`, `while`, `switch`, `do`, ...)
     or anything spread over several lines whose `}`, `)` or `]` closes on a line of its own;
  2. the first declares something (`let`, `var`, `const uint x = ...`) and the second does not.

In Swift, the body of control flow also goes on lines of its own, below the `{`: not
`while x { y }` (clang-format already sees to that in Metal).

The first statement of a scope needs no empty line before it, the last one none after it, and
comments belong to the statement below them. `case` labels are left to SwiftLint.

The formatters run first, so statements are told apart by their indentation.

Usage: scripts/spacing-lint.py [--fix] [--self-test] [files...]
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLOSER = {"{": "}", "(": ")", "[": "]"}

SWIFT_DECL = re.compile(
    r"(?:(?:@\w+(?:\([^)]*\))?|public|internal|private|fileprivate|open|static|final|override|lazy"
    r"|weak|unowned|nonisolated)(?:\((?:set|unsafe)\))?\s+)*(?:let|var|import)\b"
)
C_DECL = re.compile(
    r"(?:(?:const|constexpr|constant|device|thread|threadgroup|static|volatile)\s+)*"
    r"(?!(?:return|else|using|typedef|struct|enum|union|class|case|goto|break|continue|template)\b)"
    r"[A-Za-z_][\w:]*(?:<[^;=]*?>)?(?:\s+const)?(?:\s*[*&]+\s*|\s+)[A-Za-z_]\w*\s*"
    r"(?:=(?!=)|[;\[{(,])"
)
SWIFT_CONTROL = re.compile(r"(?:\w+:\s*)?(if|guard|for|while|switch|do|repeat|defer)\b")
C_CONTROL = re.compile(r"(if|for|while|switch|do)\b")
# Where a body may follow on the same line: control flow at the start of a line (but not the
# `while` that ends a `repeat`).
SWIFT_BODY = re.compile(
    r"^[ \t]*(?:\}[ \t]*(?!while\b))?(?:\w+:[ \t]*)?"
    r"(if|guard|for|while|switch|do|repeat|defer|else|catch)\b",
    re.MULTILINE,
)
SWIFT_PREPROC = re.compile(r"#(?:if|else|elseif|endif|warning|error|sourceLocation)\b")
CONTINUATION = re.compile(r"[)}\].{]|(?:else|catch)\b")
CASE_LABEL = re.compile(r"(?:@unknown\s+)?(?:case|default)\b")
RAW_STRING = re.compile(r'(#+)"')


def mask(text: str, swift: bool) -> tuple[str, set[int]]:
    """Blanks comments and fills string literals with `x`, keeping every offset.

    Also returns the lines (0-based) that start inside a multi-line string or block comment.
    """
    out = list(text)
    inside: set[int] = set()
    n = len(text)

    def fill(start: int, end: int, char: str) -> None:
        for k in range(start, min(end, n)):
            if out[k] != "\n":
                out[k] = char

    def mark(start: int, end: int) -> None:
        first = text.count("\n", 0, start)
        inside.update(range(first + 1, first + 1 + text.count("\n", start, end)))

    def string_end(start: int) -> int:
        """The offset after the one-line string literal at `start` (interpolations may nest)."""
        quote, k, depth = text[start], start + 1, 0
        while k < n and text[k] != "\n":
            if depth and text[k] == '"':
                k = string_end(k)
                continue
            if depth and text[k] in "()":
                depth += 1 if text[k] == "(" else -1
            elif not depth and swift and text.startswith("\\(", k):
                depth, k = 1, k + 1
            elif not depth and text[k] == "\\":
                k += 1
            elif not depth and text[k] == quote:
                return k + 1
            k += 1
        return k

    i = 0
    while i < n:
        raw = RAW_STRING.match(text, i) if swift else None
        if text.startswith("//", i):
            end = text.find("\n", i)
            end = n if end < 0 else end
            fill(i, end, " ")
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            end = n if end < 0 else end + 2
            mark(i, end)
            fill(i, end, " ")
        elif swift and text.startswith('"""', i):
            end = text.find('"""', i + 3)
            end = n if end < 0 else end + 3
            mark(i, end)
            fill(i, end, "x")
        elif raw:
            end = text.find('"' + raw.group(1), raw.end())
            end = n if end < 0 else end + 1 + len(raw.group(1))
            fill(i, end, "x")
        elif text[i] == '"' or (text[i] == "'" and not swift):
            end = string_end(i)
            fill(i, end, "x")
        else:
            end = i + 1
        i = end
    return "".join(out), inside


@dataclass
class Statement:
    start: int  # first line (0-based)
    end: int  # last line
    text: str  # its masked code


class Source:
    """One file, split into scopes and statements."""

    def __init__(self, text: str, swift: bool) -> None:
        self.swift = swift
        self.lines = text.split("\n")
        self.masked, self.inside = mask(text, swift)
        self.code = self.masked.split("\n")
        self.preproc = self._preproc_lines()
        self.pairs = self._bracket_pairs()

    def _preproc_lines(self) -> set[int]:
        found: set[int] = set()
        continued = False
        for k, line in enumerate(self.code):
            stripped = line.lstrip()
            starts = SWIFT_PREPROC.match(stripped) if self.swift else stripped.startswith("#")
            if continued or starts:
                found.add(k)
                continued = not self.swift and line.rstrip().endswith("\\")
        return found

    def _bracket_pairs(self) -> list[tuple[str, int, int, bool, str]]:
        """(opener, open line, close line, closer starts its line, code before the opener)."""
        pairs, stack = [], []
        for k, line in enumerate(self.code):
            if k in self.preproc:
                continue
            for col, char in enumerate(line):
                if char in CLOSER:
                    stack.append((char, k, line[:col].rstrip()))
                elif char in ")]}" and stack and CLOSER[stack[-1][0]] == char:
                    opener, at, before = stack.pop()
                    pairs.append((opener, at, k, not line[:col].strip(" )]}"), before))
        return pairs

    def is_code(self, k: int) -> bool:
        return k in self.inside or (k not in self.preproc and bool(self.code[k].strip()))

    def is_blank(self, k: int) -> bool:
        return k not in self.inside and not self.lines[k].strip()

    def indent(self, k: int) -> int:
        line = self.lines[k]
        return len(line) - len(line.lstrip())

    def scopes(self) -> list[tuple[int, int]]:
        """Line ranges (end excluded) that hold statements: the file and every multi-line `{ }`."""
        found = [(0, len(self.lines))]
        for opener, first, last, own_line, before in self.pairs:
            is_data = not self.swift and re.search(r"(?:[=,({\[]|\breturn)$", before)
            if opener == "{" and own_line and last > first + 1 and not is_data:
                found.append((first + 1, last))
        return found

    def statements(self, scope: tuple[int, int]) -> list[Statement]:
        starts: list[int] = []
        base = None
        # A Swift `case` is indented like its `switch`, so indentation alone can't tell them apart.
        nested = {
            k
            for _, first, last, _, _ in self.pairs
            if scope[0] <= first and last < scope[1]
            for k in range(first + 1, last)
        }

        for k in range(*scope):
            if not self.is_code(k) or k in self.inside or k in nested:
                continue

            if base is None:
                base = self.indent(k)
            if self.indent(k) == base and not CONTINUATION.match(self.code[k].strip()):
                starts.append(k)

        result: list[Statement] = []
        for start, limit in zip(starts, starts[1:] + [scope[1]]):
            end = max(k for k in range(start, limit) if self.is_code(k))
            statement = Statement(start, end, self._text(start, end))
            if result and self._is_prefix(result[-1].text):
                statement.start = result.pop().start
                statement.text = self._text(statement.start, end)
            result.append(statement)
        return result

    def _text(self, start: int, end: int) -> str:
        return "\n".join(self.code[start : end + 1]).strip()

    def _is_prefix(self, text: str) -> bool:
        """Whether `text` only introduces the statement below it: an attribute, a template line or
        the parameters of a closure."""
        if not self.swift:
            return bool(re.fullmatch(r"\[\[[^\]]*\]\]|template\s*<[^;{]*>", text))

        if re.fullmatch(r"[\w\s,:()\[\]]+\sin", text):
            return True

        while match := re.match(r"@[\w.]+\s*", text):
            text = text[match.end() :]
            if text.startswith("("):
                depth = 0
                for k, char in enumerate(text):
                    depth += (char == "(") - (char == ")")
                    if depth == 0:
                        text = text[k + 1 :].lstrip()
                        break
            if not text:
                return True
        return False

    def is_block(self, statement: Statement) -> bool:
        control = SWIFT_CONTROL if self.swift else C_CONTROL

        return bool(control.match(statement.text)) or any(
            own_line and statement.start <= first < last <= statement.end
            for _, first, last, own_line, _ in self.pairs
        )

    def is_declaration(self, statement: Statement) -> bool:
        return bool((SWIFT_DECL if self.swift else C_DECL).match(statement.text))

    def needs_blank(self, above: Statement, below: Statement) -> bool:
        if self.is_block(above) or self.is_block(below):
            return True

        return self.is_declaration(above) and not self.is_declaration(below)

    def case_body(self, statement: Statement) -> tuple[int, int] | None:
        """The lines below the label of a `case ...:`, or None if this is not one."""
        if not CASE_LABEL.match(statement.text):
            return None
        depth = 0
        text = statement.text.replace("::", "xx")
        for k, char in enumerate(text):
            depth += (char in "([{") - (char in ")]}")
            if char == ":" and depth == 0:
                first = statement.start + text.count("\n", 0, k) + 1
                return (first, statement.end + 1)
        return None

    def missing(self) -> list[int]:
        """The lines (0-based) that need an empty line before them."""
        found: set[int] = set()
        pending = self.scopes()
        while pending:
            statements = self.statements(pending.pop())
            bodies = [body for s in statements if (body := self.case_body(s))]
            if bodies:
                pending += bodies
                continue
            for above, below in zip(statements, statements[1:]):
                gap = range(above.end + 1, below.start)
                if any(self.is_blank(k) or k in self.preproc for k in gap):
                    continue
                if self.needs_blank(above, below):
                    found.add(self._insertion(above, below))
        return sorted(found)

    def _insertion(self, above: Statement, below: Statement) -> int:
        """Above the comments of `below`, but under the rest of an end-of-line comment of `above`."""
        k = above.end + 1
        while k < below.start and self.indent(k) > self.indent(below.start):
            k += 1
        return k


def body_start(code: str, keyword: str, start: int) -> int | None:
    """The offset of the `{` that opens the body of the control flow whose keyword ends at `start`."""
    depth = 0

    for k in range(start, len(code)):
        # Only a `guard` has braces before its body: closures in its conditions.
        if depth == 0 and code[k] == "{":
            if keyword != "guard" or re.search(r"\belse\s*$", code[start:k]):
                return k
        if depth == 0 and code[k] == "}":
            return None
        depth += (code[k] in "([{") - (code[k] in ")]}")
    return None


def inline_body(code: str) -> tuple[int, int] | None:
    """The offsets of the `{` and `}` of the first Swift body that follows control flow on its line."""
    opens = [
        at for m in SWIFT_BODY.finditer(code) if (at := body_start(code, m.group(1), m.end())) is not None
    ]
    # `didSet { if x { ... } }`: control flow inside other one-line braces.
    opens += [m.start() for m in re.finditer(r"\{[ \t]*(?=(?:if|guard|for|while|do|defer)\b)", code)]

    for start in sorted(opens):
        line_end = code.find("\n", start)
        line_end = len(code) if line_end < 0 else line_end
        depth = 0
        for k in range(start, line_end):
            depth += (code[k] == "{") - (code[k] == "}")
            if depth == 0:
                if code[start + 1 : k].strip():
                    return (start, k)
                break
    return None


def expanded(text: str) -> tuple[str, int]:
    """Swift code with every control-flow body on lines of its own, and how many were moved."""
    count = 0

    while body := inline_body(mask(text, True)[0]):
        start, end = body
        line = text[text.rfind("\n", 0, start) + 1 : start]
        indent = line[: len(line) - len(line.lstrip())]
        inner = text[start + 1 : end].strip()
        text = f"{text[:start]}{{\n{indent}    {inner}\n{indent}{text[end:]}"
        count += 1
    return text, count


def is_swift(path: Path) -> bool:
    return ".swift" in path.suffixes


def fixed(text: str, swift: bool) -> str:
    if swift:
        text, _ = expanded(text)

    source = Source(text, swift)
    for k in reversed(source.missing()):
        source.lines.insert(k, "")
    return "\n".join(source.lines)


def findings(text: str, swift: bool) -> list[tuple[int, str]]:
    """The line numbers of everything `fixed` would change, with what is wrong there."""
    found = [(k + 1, "needs an empty line before it") for k in Source(text, swift).missing()]
    code = mask(text, swift)[0] if swift else ""

    while body := inline_body(code):
        found.append((code.count("\n", 0, body[0]) + 1, "the body belongs on lines of its own"))
        # An empty body is fine, so this one is done.
        code = code[: body[0] + 1] + " " * (body[1] - body[0] - 1) + code[body[1] :]
    return sorted(found)


def collect_files(explicit: list[str]) -> list[Path]:
    if explicit:
        return [Path(p).resolve() for p in explicit]
    files = [ROOT / "Package.swift"]
    for folder in ("Sources", "Tests", "Plugins", "scripts", "templates"):
        for pattern in ("*.swift", "*.metal", "*.h", "*.template"):
            files.extend(sorted((ROOT / folder).rglob(pattern)))
    return files


def self_test() -> None:
    swift_dense = """import Foundation
struct S {
    let a: Int
    /// Doc.
    func f(_ text: String) throws -> Int {
        guard !text.isEmpty else { return 0 }
        guard let b = a.map { $0 } else { return 1 }
        var total = 0
        let message = \"""
        for x in y {
        \"""
        for byte in text.utf8 {
            let digit = Int(byte)
            // Comment.
            total += digit  // more
            switch digit {
            case 1:
                total += 1
                if total > 3 { break } else { print("{") }
            default: break
            }
            total += text.map {
                $0.isLetter ? 1 : 0
            }
            .reduce(0, +)
        }
        if total > 3,
            a > 2
        {
            return 4
        } else {
            return 5
        }
    }
    @Test
    func g() {
        slide(to: 1) {
            editing in
            if editing { stop() }
        }
    }
}
"""
    swift_spaced = """import Foundation

struct S {
    let a: Int

    /// Doc.
    func f(_ text: String) throws -> Int {
        guard !text.isEmpty else {
            return 0
        }

        guard let b = a.map { $0 } else {
            return 1
        }

        var total = 0
        let message = \"""
        for x in y {
        \"""

        for byte in text.utf8 {
            let digit = Int(byte)

            // Comment.
            total += digit  // more

            switch digit {
            case 1:
                total += 1

                if total > 3 {
                    break
                } else {
                    print("{")
                }
            default: break
            }

            total += text.map {
                $0.isLetter ? 1 : 0
            }
            .reduce(0, +)
        }

        if total > 3,
            a > 2
        {
            return 4
        } else {
            return 5
        }
    }

    @Test
    func g() {
        slide(to: 1) {
            editing in
            if editing {
                stop()
            }
        }
    }
}
"""
    metal_dense = """#include <metal_stdlib>
constant float kTable[2] = {
    1.0f,
    2.0f,
};
namespace {
[[kernel]]
void k(device uint* out [[buffer(0)]],
       uint tid [[thread_position_in_grid]]) {
    const uint x = out[tid];  // a comment
                              // that goes on
    uint2 pair = uint2(x,
                       x);
    out[tid] = x;
    if (x > 2) {
        out[0] = 1;
    } else if (x > 1) {
        out[0] = 2;
    }
#if FOO
    for (uint i = 0; i < x; ++i) {
        out[i] *= x;
    }
#endif
    out[1] = 2;
    return;
}
}
"""
    metal_spaced = """#include <metal_stdlib>
constant float kTable[2] = {
    1.0f,
    2.0f,
};

namespace {
[[kernel]]
void k(device uint* out [[buffer(0)]],
       uint tid [[thread_position_in_grid]]) {
    const uint x = out[tid];  // a comment
                              // that goes on
    uint2 pair = uint2(x,
                       x);

    out[tid] = x;

    if (x > 2) {
        out[0] = 1;
    } else if (x > 1) {
        out[0] = 2;
    }
#if FOO
    for (uint i = 0; i < x; ++i) {
        out[i] *= x;
    }
#endif
    out[1] = 2;
    return;
}
}
"""
    for dense, spaced, swift in (
        (swift_dense, swift_spaced, True),
        (metal_dense, metal_spaced, False),
    ):
        got = fixed(dense, swift)
        assert got == spaced, f"self-test mismatch:\n{got}"
        assert findings(dense, swift), "self-test: dense code must be reported"
        assert not findings(spaced, swift), "self-test: fixed code must be clean"
    print("spacing-lint: self-test passed")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Require blocks of code to stand out.")
    parser.add_argument("--fix", action="store_true", help="Insert the missing lines.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in tests and exit.")
    parser.add_argument("files", nargs="*", help="Files to check (defaults to all sources).")
    args = parser.parse_args(argv)

    if args.self_test:
        self_test()
        return 0

    files = collect_files(args.files)
    count = 0

    for path in files:
        text = path.read_text(encoding="utf-8")
        name = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path

        if args.fix:
            spaced = fixed(text, is_swift(path))
            count += spaced.count("\n") - text.count("\n")

            if spaced != text:
                path.write_text(spaced, encoding="utf-8")
            continue

        for line, problem in findings(text, is_swift(path)):
            count += 1
            print(f"{name}:{line}: {problem}")

    if args.fix:
        print(f"spacing-lint: added {count} line(s)")
        return 0

    if count:
        print(
            f"\nspacing-lint: {count} problem(s) (run scripts/format.sh)",
            file=sys.stderr,
        )
        return 1

    print(f"spacing-lint: {len(files)} file(s) clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
