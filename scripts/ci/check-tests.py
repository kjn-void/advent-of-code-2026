#!/usr/bin/env python3
"""CI permits only tests skipped because a personal puzzle input is missing."""

import re
import sys
from pathlib import Path

MISSING_INPUT = re.compile(r'skipped: "input/\d{4}/day\d{2}\.txt not downloaded"$')


def check(log: str) -> str:
    lines = log.splitlines()
    summaries = [line for line in lines if line.startswith("✔ Test run with ")]
    if not summaries or not re.match(r"✔ Test run with [1-9]\d* tests?\b", summaries[-1]):
        raise ValueError("Missing successful Swift Testing summary")

    skipped = [line for line in lines if re.search(r"\bskipped[.:]", line)]
    unexpected = [line for line in skipped if not MISSING_INPUT.search(line)]
    if unexpected:
        raise ValueError("Unexpected test skips\n" + "\n".join(unexpected))

    return "\n".join([summaries[-1], f"Tests skipped for missing personal inputs: {len(skipped)}", *skipped])


if __name__ == "__main__":
    try:
        print(check(Path(sys.argv[1]).read_text()))
    except (OSError, ValueError) as error:
        sys.exit(str(error))
