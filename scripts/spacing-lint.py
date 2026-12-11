#!/usr/bin/env python3
"""Blank-line gate: every block of Swift and Metal code must stand out.

Two statements that follow each other in the same scope need an empty line between them when:

  1. either of them is a block: control flow (`if`, `guard`, `for`, `while`, `switch`, `do`, ...)
     or anything spread over several lines whose `}`, `)` or `]` closes on a line of its own.
     One-line control flow of the same kind may stay together (`guard a ...` / `guard b ...`);
  2. the first declares something (`let`, `var`, `const uint x = ...`) and the second does not.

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

    def control(self, statement: Statement) -> str | None:
        match = (SWIFT_CONTROL if self.swift else C_CONTROL).match(statement.text)
        return match.group(1) if match else None

    def is_block(self, statement: Statement) -> bool:
        return self.control(statement) is not None or any(
            own_line and statement.start <= first < last <= statement.end
            for _, first, last, own_line, _ in self.pairs
        )

    def is_declaration(self, statement: Statement) -> bool:
        return bool((SWIFT_DECL if self.swift else C_DECL).match(statement.text))

    def needs_blank(self, above: Statement, below: Statement) -> bool:
        if self.is_block(above) or self.is_block(below):
            one_line = above.start == above.end and below.start == below.end
            kind = self.control(above)
            return not (one_line and kind is not None and kind == self.control(below))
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


def is_swift(path: Path) -> bool:
    return ".swift" in path.suffixes


def fixed(text: str, swift: bool) -> str:
    source = Source(text, swift)
    for k in reversed(source.missing()):
        source.lines.insert(k, "")
    return "\n".join(source.lines)


def collect_files(explicit: list[str]) -> list[Path]:
    if explicit:
        return [Path(p).resolve() for p in explicit]
    files = [ROOT / "Package.swift"]
    for folder in ("Sources", "Tests", "Plugins", "templates"):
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
        guard a > 0 else { return 1 }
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
                if total > 3 { break }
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
        guard !text.isEmpty else { return 0 }
        guard a > 0 else { return 1 }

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

                if total > 3 { break }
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
        assert not Source(spaced, swift).missing(), "self-test: fixed code must be clean"
    print("spacing-lint: self-test passed")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Require empty lines around blocks of code.")
    parser.add_argument("--fix", action="store_true", help="Insert the missing empty lines.")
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
        missing = Source(text, is_swift(path)).missing()
        count += len(missing)

        if missing and args.fix:
            path.write_text(fixed(text, is_swift(path)), encoding="utf-8")
        elif missing:
            name = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
            for k in missing:
                print(f"{name}:{k + 1}: needs an empty line before it")

    if args.fix:
        print(f"spacing-lint: added {count} empty line(s)")
        return 0

    if count:
        print(
            f"\nspacing-lint: {count} empty line(s) missing (run scripts/format.sh)",
            file=sys.stderr,
        )
        return 1

    print(f"spacing-lint: {len(files)} file(s) clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
