#!/usr/bin/env python3
"""Check shared agent instructions and make changes to lint exceptions visible in review."""

from collections import Counter
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
SKILLS = {"code-spacing", "git-commit", "solve-puzzle", "visualizer-debug", "benchmark"}


def skills(folder):
    return {p.parent.name: p.read_bytes() for p in (ROOT / folder).glob("skills/*/SKILL.md")}


def check_skills():
    canonical = skills(".agents")
    mirror = skills(".claude")
    for name in sorted(SKILLS | canonical.keys() | mirror.keys()):
        if not canonical.get(name) or canonical[name] != mirror.get(name):
            yield f"{name}: missing or inconsistent skill. Edit .agents and run make sync-skills."
    if not (ROOT / "AGENTS.md").read_text().strip() or (ROOT / "CLAUDE.md").read_text().strip() != "@AGENTS.md":
        yield "CLAUDE.md must load the shared AGENTS.md instructions."


def check_references():
    """Every puzzle suite declares a reference test. Reviewers assess its independence."""
    for source in (ROOT / "Sources/Solutions").glob("*.swift"):
        if not re.fullmatch(r"(Day|Example)\d\d", source.stem):
            continue
        suite = ROOT / "Tests/SolutionsTests" / f"{source.stem}Tests.swift"
        if not suite.exists() or not re.search(r"@Test\(\s*\.tags\(\.cpuReference\)", suite.read_text()):
            yield f"{source.stem}: add an independent @Test(.tags(.cpuReference)) to {suite.name}"


# Require a visible policy edit alongside any newly approved suppression or dependency.
# GPUBuffer implements isEmpty itself, so this one count comparison cannot use isEmpty.
APPROVED = Counter({("Sources/AoCKit/GPU.swift", "// swiftlint:disable:next empty_count"): 1})
SUPPRESSION = re.compile(r"swiftlint:\s*disable|swift-format-ignore|clang-format off|gpu-lint:\s*allow")


def check_exceptions():
    found = Counter()
    for folder in ("Sources", "Tests", "Plugins", "scripts", "templates"):
        for path in (ROOT / folder).rglob("*"):
            if path.suffix not in {".swift", ".metal", ".h", ".template"}:
                continue
            for line in path.read_text().splitlines():
                if SUPPRESSION.search(line):
                    found[(str(path.relative_to(ROOT)), line.strip())] += 1
    for path, _ in found - APPROVED:
        yield f"{path}: unreviewed lint suppression"
    for path, _ in APPROVED - found:
        yield f"{path}: remove obsolete suppression from the policy"
    if re.search(r"\.package\s*\(", (ROOT / "Package.swift").read_text()):
        yield "External Swift packages require approval and a policy update."


if __name__ == "__main__":
    errors = [*check_skills(), *check_references(), *check_exceptions()]
    if errors:
        sys.exit("\n".join(errors))
