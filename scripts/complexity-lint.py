#!/usr/bin/env python3
"""Cyclomatic complexity gate: no Swift or Metal/C function may exceed complexity 10.

Computes McCabe cyclomatic complexity for functions, methods, initializers and Swift accessors in:
  - Sources/**/*.swift, Tests/**/*.swift, Plugins/**/*.swift, scripts/**/*.swift, Package.swift
  - Sources/**/*.metal, Sources/**/*.h

Definition (per function, with nested Swift functions scored independently):
  - Base complexity: 1
  - Metal / C (+1 each): `if`, `for`, `while`, `case`, `catch`, `&&`, `||`, `?`
  - Swift     (+1 each): `if`, `guard`, `for`, `while`, `case`, `catch`, `&&`, `||`, ternary `?`
    (Swift optional `?`, `?.`, `??`, `try?`, `as?`, `init?` are not ternary operators; swift-format
    enforces spaces around ternary `?`.)

Comments, string literals, and preprocessor directives (`#if`, `#elif`, ...) are ignored.

Usage: scripts/complexity-lint.py [--self-test] [--max N] [files...]
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MAX = 10

METAL_BRANCH = re.compile(r"\b(?:if|for|while|case|catch)\b|&&|\|\||\?")
SWIFT_BRANCH = re.compile(
    r"(?<!\.)\b(?:if|guard|for|while|case|catch)\b(?!\s*:)|&&|\|\||(?<=\s)\?(?=\s)"
)
METAL_FUNC_SKIP = frozenset({"if", "for", "while", "switch", "catch", "sizeof", "alignof"})
METAL_CONTAINER = re.compile(r"\b(?:struct|enum|union|class)\b")
SWIFT_DECL = re.compile(
    r"\b(func\s+(?:`[^`]+`|[A-Za-z_]\w*|(?:[+\-*/=!<>&|^~%.?]+))|init[?!]?|deinit|subscript)\b"
)
# A computed property has an explicit type and no initializer. Do not let a stored
# property with no initializer claim the body of the next declaration.
SWIFT_PROPERTY = re.compile(r"\bvar\s+(`[^`\n]+`|\w+)\s*:\s*[^;={}\n]+\s*\{")
SWIFT_ACCESSOR = re.compile(
    r"\s*(?:(?:nonmutating|mutating)\s+)?(get|set)\b\s*(?:\(\w+\)\s*)?(?:async\s+)?(?:throws\s*)?\{"
)
PREPROC_LINE = re.compile(r"^[ \t]*#[^\n]*", re.MULTILINE)


@dataclass
class Finding:
    path: Path
    line: int
    name: str
    complexity: int

    def format(self, limit: int) -> str:
        rel = self.path.relative_to(ROOT) if self.path.is_relative_to(ROOT) else self.path
        return f"{rel}:{self.line}: '{self.name}' has cyclomatic complexity {self.complexity} (max {limit})"


def blank_c_like(text: str) -> str:
    """Replaces C/Metal comments, string/char literals, and preprocessor lines with spaces."""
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
        elif text[i] in ('"', "'"):
            quote = text[i]
            k = i + 1
            while k < n and text[k] != "\n":
                if text[k] == "\\":
                    k += 2
                elif text[k] == quote:
                    k += 1
                    break
                else:
                    k += 1
            blank(i + 1, max(i + 1, k - 1))
            i = k
        else:
            i += 1

    cleaned = "".join(out)
    # Blank preprocessor directives (handling backslash line continuations).
    lines = cleaned.splitlines(keepends=True)
    in_preproc = False
    for idx, line in enumerate(lines):
        stripped = line.lstrip(" \t")
        if in_preproc or stripped.startswith("#"):
            in_preproc = line.rstrip("\r\n").endswith("\\")
            nl = "\n" if line.endswith("\n") else ""
            lines[idx] = " " * (len(line) - len(nl)) + nl
    return "".join(lines)


def blank_swift(text: str) -> str:
    """Replaces Swift comments, string literal contents, and compiler directives with spaces."""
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
            depth = 1
            k = i + 2
            while k < n and depth > 0:
                if text.startswith("/*", k):
                    depth += 1
                    k += 2
                elif text.startswith("*/", k):
                    depth -= 1
                    k += 2
                else:
                    k += 1
            blank(i, k)
            i = k
        elif text.startswith('"""', i):
            end = text.find('"""', i + 3)
            end = n if end < 0 else end + 3
            blank(i + 3, max(i + 3, end - 3))
            i = end
        elif text[i] == '"':
            k = i + 1
            interp_depth = 0
            while k < n and text[k] != "\n":
                if interp_depth:
                    if text[k] == "(":
                        interp_depth += 1
                    elif text[k] == ")":
                        interp_depth -= 1
                    k += 1
                elif text.startswith("\\(", k):
                    blank(k, k + 1)
                    interp_depth = 1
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

    cleaned = "".join(out)
    return PREPROC_LINE.sub(lambda m: " " * len(m.group(0)), cleaned)


def matching_delim(code: str, open_at: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for k in range(open_at, len(code)):
        if code[k] == open_ch:
            depth += 1
        elif code[k] == close_ch:
            depth -= 1
            if depth == 0:
                return k
    return -1


def extract_metal_func_name(header: str) -> str | None:
    stripped = re.sub(r"\[\[.*?\]\]", "", header, flags=re.DOTALL)
    end = stripped.rfind(")")
    if end < 0:
        return None
    depth = 0
    start = -1
    for idx in range(end, -1, -1):
        if stripped[idx] == ")":
            depth += 1
        elif stripped[idx] == "(":
            depth -= 1
            if depth == 0:
                start = idx
                break
    if start < 0:
        return None
    before = stripped[:start].strip()
    if "=" in before:
        return None
    match = re.search(r"([A-Za-z_]\w*)\s*$", before)
    if not match:
        return None
    name = match.group(1)
    return None if name in METAL_FUNC_SKIP else name


def scan_metal_region(
    code: str, start: int, end: int, path: Path, out: list[Finding]
) -> None:
    i = start
    while i < end:
        if code[i] == "{":
            j = i - 1
            while j >= start and code[j] not in ";{}":
                j -= 1
            header = code[j + 1 : i].strip()
            close = matching_delim(code, i, "{", "}")
            if close < 0 or close > end:
                break
            if re.match(r"^namespace\b", header):
                scan_metal_region(code, i + 1, close, path, out)
            elif (
                "(" in header
                and not METAL_CONTAINER.search(header.split("(", 1)[0])
            ):
                name = extract_metal_func_name(header)
                if name:
                    body = code[i + 1 : close]
                    complexity = 1 + len(METAL_BRANCH.findall(body))
                    line = code.count("\n", 0, j + 1) + 1
                    # Advance line to actual start of header
                    first_non_ws = j + 1
                    while first_non_ws < i and code[first_non_ws].isspace():
                        first_non_ws += 1
                    line = code.count("\n", 0, first_non_ws) + 1
                    out.append(Finding(path=path, line=line, name=name, complexity=complexity))
            i = close + 1
            continue
        i += 1


def scan_metal_file(path: Path, text: str) -> list[Finding]:
    code = blank_c_like(text)
    findings: list[Finding] = []
    scan_metal_region(code, 0, len(code), path, findings)
    return findings


def find_swift_body(code: str, decl_end: int, is_deinit: bool) -> tuple[int, int] | None:
    """Given the end offset of a Swift `func`/`init`/`deinit`/`subscript` token, finds its `{...}`."""
    i = decl_end
    n = len(code)
    if not is_deinit:
        # Optional generic parameter list `<...>`
        while i < n and code[i].isspace():
            i += 1
        if i < n and code[i] == "<":
            angle = matching_delim(code, i, "<", ">")
            if angle < 0:
                return None
            i = angle + 1
        while i < n and code[i].isspace():
            i += 1
        if i >= n or code[i] != "(":
            return None
        paren = matching_delim(code, i, "(", ")")
        if paren < 0:
            return None
        i = paren + 1

    # Scan signature tail (`async`, `throws`, `-> ReturnType`, `where ...`) until `{`, stopping
    # at declaration/statement boundaries that indicate a protocol requirement without a body.
    paren_depth = 0
    bracket_depth = 0
    angle_depth = 0
    while i < n:
        ch = code[i]
        if ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
        elif ch == "<":
            angle_depth += 1
        elif ch == ">" and angle_depth > 0:
            angle_depth -= 1
        elif paren_depth == 0 and bracket_depth == 0 and angle_depth == 0:
            if ch == "{":
                close = matching_delim(code, i, "{", "}")
                return (i, close) if close > i else None
            if ch in (";", "}"):
                return None
            # Protocol requirement followed by another declaration on a new line.
            if ch == "\n":
                rest = code[i + 1 :].lstrip(" \t")
                if re.match(
                    r"^(?:@\w+|public|internal|private|fileprivate|open|static|class|mutating|"
                    r"nonmutating|nonisolated|override|final|required|convenience|func|init|"
                    r"var|let|typealias|associatedtype|subscript|deinit|struct|enum|protocol|"
                    r"extension|\})",
                    rest,
                ):
                    return None
        i += 1
    return None


def swift_properties(code: str) -> list[tuple[int, int, int, str]]:
    """Score shorthand getters directly and explicit get/set bodies independently."""
    declarations = []
    for match in SWIFT_PROPERTY.finditer(code):
        opening = match.end() - 1
        closing = matching_delim(code, opening, "{", "}")
        if closing < 0:
            continue
        name = f"var {match.group(1)}"
        accessor = SWIFT_ACCESSOR.match(code, opening + 1)
        if not accessor:
            # A protocol's `{ get set }` has no implementation to score.
            if not re.fullmatch(r"\s*get(?:\s+set)?\s*", code[opening + 1 : closing]):
                declarations.append((match.start(), opening, closing, name))
            continue
        while accessor:
            start = accessor.end() - 1
            end = matching_delim(code, start, "{", "}")
            if end < 0 or end > closing:
                break
            declarations.append((accessor.start(1), start, end, f"{name}.{accessor.group(1)}"))
            accessor = SWIFT_ACCESSOR.match(code, end + 1)
    return declarations


def scan_swift_file(path: Path, text: str) -> list[Finding]:
    code = blank_swift(text)
    decls = swift_properties(code)  # (decl_start, body_open, body_close, name)

    for match in SWIFT_DECL.finditer(code):
        # Skip member calls like `.init(` or `Self.init(` or `foo.subscript`.
        prev_idx = match.start() - 1
        while prev_idx >= 0 and code[prev_idx] in " \t":
            prev_idx -= 1
        if prev_idx >= 0 and code[prev_idx] == ".":
            continue

        raw_name = match.group(1)
        is_deinit = raw_name == "deinit"
        body_span = find_swift_body(code, match.end(), is_deinit)
        if body_span is None:
            continue
        body_open, body_close = body_span
        display_name = re.sub(r"\s+", " ", raw_name)
        decls.append((match.start(), body_open, body_close, display_name))

    findings: list[Finding] = []
    for idx, (decl_start, body_open, body_close, name) in enumerate(decls):
        # Exclude nested function/initializer bodies so each function is scored independently.
        nested_spans = [
            (other_decl, other_close + 1)
            for j, (other_decl, _, other_close, _) in enumerate(decls)
            if j != idx and body_open < other_decl < body_close
        ]
        nested_spans.sort()
        parts: list[str] = []
        cursor = body_open + 1
        for ns, ne in nested_spans:
            if ns >= cursor:
                parts.append(code[cursor:ns])
                cursor = max(cursor, ne)
        if cursor < body_close:
            parts.append(code[cursor:body_close])

        own_body = "".join(parts)
        complexity = 1 + len(SWIFT_BRANCH.findall(own_body))
        line = code.count("\n", 0, decl_start) + 1
        findings.append(Finding(path=path, line=line, name=name, complexity=complexity))

    return findings


def collect_files(explicit: list[str]) -> list[Path]:
    if explicit:
        return [Path(p).resolve() for p in explicit]
    files: list[Path] = []
    for folder in ("Sources", "Tests", "Plugins", "scripts"):
        root = ROOT / folder
        if root.exists():
            files.extend(sorted(root.rglob("*.swift")))
            files.extend(sorted(root.rglob("*.metal")))
            files.extend(sorted(root.rglob("*.h")))
    pkg = ROOT / "Package.swift"
    if pkg.exists():
        files.append(pkg)
    return files


def scan_file(path: Path) -> list[Finding]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".swift":
        return scan_swift_file(path, text)
    if path.suffix in (".metal", ".h"):
        return scan_metal_file(path, text)
    return []


def self_test() -> None:
    metal_sample = """
    namespace {
    // if (comment) && || ?
    inline uint helper(uint x) {
        if (x > 0 && x < 5) {
            return x == 2 ? 1 : 2;
        }
        return 0;
    }
    }
    kernel void k(device uint* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
        uint acc = 0;
        for (uint i = 0; i < 4; ++i) {
            switch (i) {
                case 0: acc += 1; break;
                case 1: acc += 2; break;
                default: break;
            }
        }
        if (gid == 0 || gid == 1) {
            out[gid] = acc;
        }
    }
    """
    m_res = {f.name: f.complexity for f in scan_metal_file(Path("test.metal"), metal_sample)}
    assert m_res == {"helper": 4, "k": 6}, f"metal self-test mismatch: {m_res}"

    swift_sample = """
    protocol P {
        func req(x: Int) -> Int
        init?(raw: String)
        var required: Int { get set }
    }
    struct S {
        var stored: Int
        var initialized: Int = { if flag { return 1 }; return 0 }()
        var body: some View {
            func label() -> String { flag ? "a" : "b" }
            if flag { Text(label()) }
        }
        var value: Int {
            mutating get { stored > 0 ? stored : 0 }
            set(next) { if next > 0 && next != stored { stored = next } }
        }
        func helper(for key: Int) -> Int { key }
        func outer(_ x: Int?) -> Int {
            func inner(_ y: Int) -> Int {
                return y > 0 ? y : -y
            }
            guard let v = x, v > 0 && v < 10 else { return 0 }
            let fallback = helper(for: x ?? 0)
            let opt = String(v).first?.asciiValue
            if opt != nil || fallback > 0 {
                return inner(v)
            }
            return 0
        }
    }
    """
    s_res = {f.name: f.complexity for f in scan_swift_file(Path("test.swift"), swift_sample)}
    assert s_res == {
        "var body": 2,
        "func label": 2,
        "var value.get": 2,
        "var value.set": 3,
        "func helper": 1,
        "func outer": 5,
        "func inner": 2,
    }, f"swift self-test mismatch: {s_res}"

    # Boundary check: 9 ifs -> CC 10 (ok), 10 ifs -> CC 11 (violation)
    nine = "void ok(int x) {\n" + "".join(f"if (x == {i}) return;\n" for i in range(9)) + "}\n"
    ten = "void bad(int x) {\n" + "".join(f"if (x == {i}) return;\n" for i in range(10)) + "}\n"
    assert scan_metal_file(Path("b.metal"), nine)[0].complexity == 10
    assert scan_metal_file(Path("b.metal"), ten)[0].complexity == 11
    for count in (9, 10):
        getter = "var score: Int {\n" + "if flag { return 1 }\n" * count + "return 0\n}"
        assert scan_swift_file(Path("b.swift"), getter)[0].complexity == count + 1
    print("complexity-lint: self-test passed")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Enforce max cyclomatic complexity across Swift and Metal.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in parser tests and exit.")
    parser.add_argument("--max", type=int, default=DEFAULT_MAX, help=f"Maximum allowed complexity (default {DEFAULT_MAX}).")
    parser.add_argument("files", nargs="*", help="Files to scan (defaults to all Swift/Metal/H sources).")
    args = parser.parse_args(argv)

    if args.self_test:
        self_test()
        return 0

    files = collect_files(args.files)
    violations: list[Finding] = []
    total_funcs = 0
    for path in files:
        for finding in scan_file(path):
            total_funcs += 1
            if finding.complexity > args.max:
                violations.append(finding)

    if violations:
        violations.sort(key=lambda f: (-f.complexity, str(f.path), f.line))
        for v in violations:
            print(v.format(args.max))
        print(
            f"\ncomplexity-lint: {len(violations)} function(s) exceed max complexity {args.max} "
            f"(scanned {total_funcs} functions in {len(files)} files)",
            file=sys.stderr,
        )
        return 1

    print(f"complexity-lint: {total_funcs} function(s) in {len(files)} file(s) clean (max {args.max})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
