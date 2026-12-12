#!/usr/bin/env bash
# Scaffolds a new day from templates/ and registers it.
#
#   scripts/new-day.sh <day> ["Puzzle Title"]
#
# Creates
#   Sources/Solutions/DayNN.swift              parse and solve
#   Sources/Solutions/DayNNScene.swift         visualizer conformance and scene
#   Sources/Solutions/Shaders/DayNN.metal      the day's compute kernels
#   Sources/Solutions/Shaders/DayNNViz.metal   the day's visualization kernels
#   Sources/AoCShared/include/DayNNTypes.h     structs shared by Swift and Metal
#   Tests/SolutionsTests/DayNNTests.swift      examples from the puzzle text as unit tests
# and adds DayNN.self to Sources/Solutions/Registry.swift.
set -euo pipefail
cd "$(dirname "$0")/.."

day="${1:-}"
if ! [[ "$day" =~ ^[0-9]+$ ]] || (( day < 1 || day > 12 )); then
    echo "usage: scripts/new-day.sh <1-12> [\"Puzzle Title\"]" >&2
    exit 1
fi
nn=$(printf '%02d' "$day")
year=2026
title="${2:-}"

if [[ -z "$title" ]]; then
    # The puzzle page is public once unlocked; scrape "--- Day 3: Title ---".
    title=$(curl -fsS -A "github.com/kjn-void/advent-of-code-2026 (new-day script)" \
        "https://adventofcode.com/$year/day/$day" 2>/dev/null \
        | sed -n 's/.*<h2>--- Day [0-9]*: \(.*\) ---<\/h2>.*/\1/p' | head -1 || true)
    title="${title:-Day $day}"
    title=$(printf '%s' "$title" | sed 's/&amp;/\&/g; s/&quot;/"/g; s/&#39;/'"'"'/g')
fi

targets=(
    "templates/Day.swift.template:Sources/Solutions/Day$nn.swift"
    "templates/DayScene.swift.template:Sources/Solutions/Day${nn}Scene.swift"
    "templates/Day.metal.template:Sources/Solutions/Shaders/Day$nn.metal"
    "templates/DayViz.metal.template:Sources/Solutions/Shaders/Day${nn}Viz.metal"
    "templates/DayTypes.h.template:Sources/AoCShared/include/Day${nn}Types.h"
    "templates/DayTests.swift.template:Tests/SolutionsTests/Day${nn}Tests.swift"
)
registry=Sources/Solutions/Registry.swift
examples=Tests/SolutionsTests/RegisteredSolutionTests.swift
for file in "$registry" "$examples"; do
    if [[ $(grep -c '// new-day: insert above' "$file") != 1 ]]; then
        echo "Expected one new-day insertion marker in $file" >&2
        exit 1
    fi
done

for pair in "${targets[@]}"; do
    if [[ -e "${pair#*:}" ]]; then
        echo "${pair#*:} already exists; not overwriting anything." >&2
        exit 1
    fi
done

escaped_title=$(printf '%s' "$title" | sed 's/[\\"]/\\&/g; s/[&|]/\\&/g')
for pair in "${targets[@]}"; do
    sed -e "s|__NN__|$nn|g" -e "s|__N__|$day|g" -e "s|__TITLE__|$escaped_title|g" "${pair%%:*}" > "${pair#*:}"
    echo "created ${pair#*:}"
done

# Placeholders are longer than what replaces them ("__NN__" → "03"), which shifts alignment, so
# format the generated files instead of hand-formatting the templates for one particular length.
xcrun swift-format format --in-place "Sources/Solutions/Day$nn.swift" "Sources/Solutions/Day${nn}Scene.swift" \
    "Tests/SolutionsTests/Day${nn}Tests.swift"
if command -v clang-format >/dev/null; then
    clang-format -i "Sources/Solutions/Shaders/Day$nn.metal" "Sources/Solutions/Shaders/Day${nn}Viz.metal" \
        "Sources/AoCShared/include/Day${nn}Types.h"
else
    echo "clang-format not found (brew install clang-format); run scripts/format.sh before linting." >&2
fi

# The AoCShared module map uses an umbrella directory; SwiftPM's explicit-module cache only
# notices the new DayNNTypes.h when the module map itself changes.
touch Sources/AoCShared/include/module.modulemap

if ! grep -q "Day$nn.self" "$registry"; then
    # swift-format strips the trailing comma from a one-element array (multiElement… only covers
    # two or more), so the entry above the marker may lack one: add it before inserting.
    perl -0pi -e 's/([^,\[\s])(\s*\n[ \t]*\/\/ new-day: insert above)/$1,$2/' "$registry"
    sed -i '' "s|^\([[:space:]]*\)// new-day: insert above|\1Day$nn.self,\\
\1// new-day: insert above|" "$registry"
    xcrun swift-format format --in-place "$registry"
    echo "registered Day$nn in $registry"
fi

if ! grep -q "Day$nn.id:" "$examples"; then
    sed -i '' "s|^\([[:space:]]*\)// new-day: insert above|\1Day${nn}.id: Day${nn}Tests.examples,\\
\1// new-day: insert above|" "$examples"
    xcrun swift-format format --in-place "$examples"
fi

cat <<EOF

Next:
  1. Replace the sample sum in Day${nn}.swift and Day${nn}Tests.swift with the puzzle's examples and expected answers.
  2. swift test --filter Day${nn}              # TDD against the examples
  3. swift run aoc2026 $day                    # downloads input/$year/day$nn.txt on first run
  4. swift run aoc2026-viz $day                # visualize
  5. swift run -c release aoc2026 --bench $day # benchmark
EOF
