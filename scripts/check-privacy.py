#!/usr/bin/env python3
"""Check the index or every outgoing commit without printing matching text."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import PurePosixPath

# Keep the expression compatible with both Git's extended regexes and Python.
SECRET = (
    r"53616c7465645f5f[0-9a-f]{16,}"
    r"|(^|[^a-z0-9])(aoc_)?session['\"]?[ \t]*[:=][ \t]*['\"]?[a-z0-9_+/=-]{20,}"
    r"|-----BEGIN ([A-Z0-9]+ )?PRIVATE KEY-----"
    r"|gh[pousr]_[a-z0-9]{36,}"
).replace(r"\t", "\t")


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


def forbidden_path(name: str) -> bool:
    path = PurePosixPath(name.lower())
    return (
        "input" in path.parts
        or ".build" in path.parts
        or path.name in {".aoc-session", ".env", ".env.local"}
        or path.match("snapshot*.png")
    )


def check_tree(commit: str | None = None) -> None:
    label = commit[:12] if commit else "index"
    names = git("ls-tree", "-rz", "--name-only", commit) if commit else git("ls-files", "-z")
    for raw in names.split(b"\0"):
        name = raw.decode(errors="replace")
        if re.search(SECRET, name, re.I):
            sys.exit(f"{label}: possible credential in a file name")
        if forbidden_path(name):
            sys.exit(f"{label}: private or generated file {name!r}")

    target = [commit] if commit else ["--cached"]
    # -l returns names only. -a also checks files containing NUL bytes.
    result = subprocess.run(
        ["git", "grep", "-alziE", "-e", SECRET, *target, "--"], stdout=subprocess.PIPE
    )
    if result.returncode == 0:
        name = result.stdout.split(b"\0")[0].decode(errors="replace")
        sys.exit(f"{label}: possible credential in {name!r}")
    if result.returncode != 1:
        sys.exit("Unable to scan Git objects for credentials")


def check_range(base: str, tip: str) -> None:
    if not base:
        check_tree(tip)
        return
    commits = git("rev-list", tip, "--not", base) if base.strip("0") else git("rev-list", tip)
    for commit in commits.decode().splitlines():
        if re.search(SECRET, git("show", "-s", "--format=%B", commit).decode(errors="replace"), re.I):
            sys.exit(f"{commit[:12]}: possible credential in commit message")
        check_tree(commit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--staged", action="store_true")
    mode.add_argument("--range", nargs=2, metavar=("BASE", "TIP"))
    args = parser.parse_args()
    if args.staged:
        check_tree()
    else:
        check_range(*args.range)
