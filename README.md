# Advent of Code 2026 — Swift + Metal Compute

[![CI](https://github.com/kjn-void/advent-of-code-2026/actions/workflows/ci.yml/badge.svg)](https://github.com/kjn-void/advent-of-code-2026/actions/workflows/ci.yml)

Each puzzle is parsed in Swift into flat, GPU-friendly buffers and solved with Metal compute
kernels. The same code runs three ways:

| Mode | Command | What it does |
|------|---------|--------------|
| CLI | `swift run -c release aoc2026 3` | prints the answers to stdout |
| Visualizer | `swift run aoc2026-viz 3` | SwiftUI + Metal app: pick a day, see a 2.5D/3D animation of the solution |
| Benchmarks | `swift run -c release aoc2026 --bench all` | Parse / Part 1 / Part 2 / Full-pipeline timings, incl. GPU time |

**Example 1** is AoC 2023 day 1 ("Trebuchet?!"), kept as the end-to-end reference that exercises
every piece: input download, GPU solve, unit tests from the puzzle examples, benchmarks and a
visualization. **Example 2** is AoC 2024 day 6 ("Guard Gallivant"): a grid walk, a massively
parallel GPU search, and a 2.5D game-style visualization with a camera that follows the guard.
**Example 3** is AoC 2022 day 17 ("Pyroclastic Flow"): bitboard rock simulation with exact
contour cycle detection for 10¹² rocks, and a 3D volcanic-chamber visualization with
translucent glass walls, animated gas jets, and a cycle-match hyper-jump.

Requirements: an Apple silicon Mac, full Xcode 26 or later (Swift 6.2 or later), and the
separately installed Metal Toolchain. The binaries target macOS 15 or later; check
[Apple's Xcode system requirements](https://developer.apple.com/xcode/system-requirements/)
for the macOS version needed to run your version of Xcode.

## Quick start

Install [Xcode](https://developer.apple.com/xcode/), then select it and install the
[Metal Toolchain](https://developer.apple.com/documentation/xcode/downloading-and-installing-additional-xcode-components):

```bash
sudo xcode-select --switch /Applications/Xcode.app/Contents/Developer
sudo xcodebuild -runFirstLaunch
xcodebuild -downloadComponent MetalToolchain
swift --version
xcrun -sdk macosx metal --version
```

Adjust the path if Xcode is installed elsewhere. If `xcode-select -p` shows
`/Library/Developer/CommandLineTools`, the standalone tools are selected. They can provide
Swift, but this project's shader build also needs `xcrun -sdk macosx metal --version` to succeed.

From the repo root, build both executables and run the tests:

```bash
swift build
swift test
make help                           # all shortcuts
```

These commands need no Advent of Code account or puzzle input. To run Example 1 with real input,
set your session cookie as described below if the input isn't already cached:

```bash
swift run aoc2026 e1                # print the answers for Example 1
swift run aoc2026-viz e1            # open the visualizer on Example 1
```

## Puzzle input

Inputs are cached in `input/<year>/dayNN.txt` (gitignored: AoC asks people not to redistribute
inputs). On a cache miss the CLI and the visualizer download the input from
`https://adventofcode.com/<year>/day/<n>/input` using your session cookie, the same way the
2025 project's `aocnet` package did. Inputs are fetched once; `--refresh` forces a re-download.
Requests before a puzzle unlocks (midnight US Eastern) are refused locally.

**Easiest: log in from the visualizer.** Press the toolbar's Puzzle button (compass): the puzzle
page opens inside the app. Log in there and the app picks up the session cookie and downloads every
missing input of the registered puzzles that has unlocked. The cookie is kept in memory for that
run of the app only (the page uses a private, non-persistent web data store), so nothing is written
to disk; inputs, once downloaded, never need it again.

**Getting the session cookie by hand** (for the CLI): log in at adventofcode.com, open the browser dev tools
(Safari ⌥⌘I → Storage, Chrome F12 → Application, Firefox F12 → Storage), and copy the value of
the `session` cookie for `https://adventofcode.com`.

The cookie is looked up in this order:

1. `AOC_SESSION` environment variable (recommended, since nothing touches disk)
2. `.aoc-session` in the repo root (gitignored)
3. `~/.config/aoc/session`

Treat it like a password: it is your login. Logging out of adventofcode.com invalidates it.

`AOC_USER_AGENT` overrides the User-Agent sent with downloads (AoC asks automated tools to
identify themselves). `AOC_ROOT` overrides where the repo (and so `input/`) is found.

## CLI

```text
aoc2026 [options] <puzzle>...

  1 ... 12 | e1 | all       puzzles (days of 2026, examples, or everything registered)
  -p, --part <1|2>          one part only
  -q, --quiet               bare answers, one per line (for scripts)
  -t, --time                timings to stderr (solves under 100 ms: fastest warm re-run)
  -i, --input <file>        explicit input file (e.g. an example you saved)
  -e, --example             the puzzle's worked example, built into the solution
  -r, --refresh             re-download input
  -b, --bench               benchmark instead of solving
      --budget <ms>         time budget per benchmark phase (default 500)
      --markdown <file>     also write the benchmark table as Markdown
  -l, --list                list registered puzzles
      --ui                  launch the visualizer
```

`aoc2026 -q all` runs each puzzle's available parts. The exit code is non-zero if a solve fails
or `--part` requests a part the puzzle lacks.

## Visualizer

`swift run aoc2026-viz [puzzle] [--example]` opens a window with a sidebar of puzzles, the answers and
timings, and a Metal viewport:

* **drag** orbits, **shift-drag** or **right-drag** pans, **scroll/pinch** zooms, **double-click**
  resets the camera
* the timeline at the bottom plays/scrubs through the solution step by step (space = play/pause; Tab focuses a slider; ← / → nudge the focused or last-touched slider, timeline by default: one step or ×1.26 speed, ⇧ for ten steps or ×10),
  with a Part 1 / Part 2 toggle and a speed control (±2.5 decades around each part's preferred speed, remembered per part)
* the toolbar's **Example / Puzzle input** switch shows the puzzle's worked example or your real
  input (for solutions that carry their example as `exampleInput`)
* scenes can make the camera follow something (Example 2 follows the guard); panning by hand
  stops that until you reset the view

Each scene is GPU-driven: per frame, the scene encodes a compute kernel that writes `AoCInstance`
boxes (position, scale, color) straight from the solution's buffers, and the renderer draws them
instanced with simple lighting, edge shading and fog. Nothing goes through the CPU.

Example 1's animation: the next line, extruded 5×7 voxel text, eases up from the queue into
place. Every digit token lights up (in part 2 spelled-out words too), with the first one green and
the last one orange. Characters outside them turn red and explode, then those in the middle do the
same. Spelled words convert into their digit, the two digits slide together into the line's value,
and the value flies into the running total.

Example 2's animation is a little arcade game. Part 1: the guard patrols the map leaving a glowing
trail of horizontal and vertical bars, so corners and crossings show as "+" like in the puzzle's
drawings. Fresh trail is hot yellow and cools to teal. The floating score counts distinct tiles.
Stepping onto a tile already visited scores nothing: the tile flashes, a shockwave ring ripples
out and the score shakes and grays out. Every 100 tiles the score pops. Part 2 goes through every
candidate obstruction in the order the guard reaches it: a crate drops in front of her, and a cyan
ghost guard runs the altered route. A route that loops turns magenta, the crate stays as a magenta
marker and the score (loops found) pops; otherwise the ghost walks off the map and the crate sinks.

**Headless snapshots** render one frame to PNG without opening a window, which is handy for
checking a visualization or for docs:

```bash
swift run aoc2026-viz --snapshot e1 --at 1.55 --part 2 --size 1600x900 --out snapshot.png
```

`--at` is the timeline position in steps (`1.55` = second step, 55 % through its animation).
Add `--example` to render the puzzle's worked example instead of the real input.

The app icon (a voxel Christmas tree with a gold star) is drawn in code in
`Sources/AoCViz/AppIcon.swift` and set as the Dock icon at launch, since a SwiftPM executable has
no bundle or asset catalog. Export it with `aoc2026-viz --icon icon.png [--size 512]`.

For GPU frame capture and shader debugging, open `Package.swift` in Xcode and run the `aoc2026-viz`
scheme. Shaders are compiled with `-gline-tables-only -frecord-sources`, so sources show up in the
Metal debugger.

### Debugging the visualizer (scripts and agent skills)

`scripts/viz/` wraps the build, launch and screenshot steps. AI agents use the same scripts
through the `visualizer-debug` skill: [`.claude/skills/`](.claude/skills/visualizer-debug/SKILL.md)
for Claude Code, [`.agents/skills/`](.agents/skills/visualizer-debug/SKILL.md) for Codex.

```bash
scripts/viz/frames.sh --part 2 e1 3.10 3.60 3.86 3.91   # offscreen frames + labeled contact sheet
scripts/viz/launch.sh e1                                # live window, detached; log in .build/viz.log
scripts/viz/tool.sh window capture "$(cat .build/viz.pid)" live.png   # this window only
scripts/viz/launch.sh --stop
```

`frames.sh` needs no window, so it also works inside agent sandboxes and over SSH; its output goes to
`.build/viz-frames/`. `launch.sh` needs the WindowServer and passes the environment through, e.g.
`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`. Window capture needs Screen Recording permission for
the terminal and only ever grabs the visualizer's own window.

## Working with agents

[AGENTS.md](AGENTS.md) holds the shared rules for scope, readability, testing and delivery.
Edit skills in [`.agents/skills/`](.agents/skills/) and run `make sync-skills` to update
Claude's copies. Lint checks that the two sets match and flags new external Swift packages
and unreviewed lint suppressions. Changes to these rules need the owner's explicit approval.

Run `make hooks` once per clone to enable the repository's [Git hooks](.githooks/) using
local Git config. If you already have hooks, integrate the scripts into them instead.
Direct pushes to `main` are the normal workflow.

* **Before committing**, the privacy check scans the index for private paths and likely
  credentials. Diagnostics omit matching content.
* **Before pushing**, it scans the outgoing history, including intermediate commits and
  commit messages. The hook runs fast lint and tests on the local checkout.
* **On GitHub**, CI checks the committed files, runs full lint, builds with warnings as errors
  and runs the tests with Metal. The test summary distinguishes missing inputs from failures.

The scanner recognizes paths and credential patterns. It cannot recognize every personal
input pasted into source. Inspect the diff. Filesystem and network permissions are controlled
by the agent host. Instructions and local hooks cannot enforce those permissions.

## Project layout

```text
Package.swift
Plugins/MetalCompiler/        build-tool plugin: Shaders/*.metal → <Target>.metallib (bundled resource)
Sources/
  AoCShared/include/          C headers shared bit-for-bit by Swift and Metal
    AoCShared.h               AoCInstance, AoCFrameUniforms, AoCGridSize
    AoCKernels.h              Metal-only helpers: grid indexing, 64-bit atomic add, SIMD reductions, colors
    Example01Types.h          per-puzzle shared structs (DayNNTypes.h)
  AoCKit/                     core (no UI)
    Solution.swift            Solution protocol + PuzzleID
    Input.swift Parse.swift Grid.swift    parsing helpers producing flat arrays
    GPU.swift                 device/queue, cached pipelines, typed shared buffers, dispatch helpers
    AoCClient.swift InputStore.swift      download + cache
    Runner.swift Benchmark.swift          solve with timings, benchmark runner + reports
  AoCRender/                  VisualizationScene protocol, Playback, orbit camera, instanced box renderer
  Solutions/
    DayNN.swift               puzzle input, GPU setup, and solve entry points
    DayNNScene.swift          visualizer conformance and scene
    DayNNReplay.swift         optional playback data and route reconstruction
    Shaders/DayNN.metal       that puzzle's compute kernels (solve)
    Shaders/DayNNViz.metal    that puzzle's visualization kernels (rendering)
    Registry.swift            list of all puzzles
  aoc2026/                    CLI
  AoCViz/                     SwiftUI visualizer
Tests/SolutionsTests/         DayNNTests.swift per puzzle (puzzle examples → tests)
templates/                    what scripts/new-day.sh copies
scripts/                      new-day.sh, format.sh, lint.sh, gpu-lint.py, spacing-lint.py
```

## Adding a day

```bash
scripts/new-day.sh 3            # or: make new-day D=3; fetches the title from the puzzle page
```

This creates `Sources/Solutions/Day03.swift`, `Day03Scene.swift`, `Shaders/Day03.metal` (compute),
`Shaders/Day03Viz.metal` (visualization), `AoCShared/include/Day03Types.h` and
`Tests/SolutionsTests/Day03Tests.swift` from `templates/`
and registers `Day03` in `Registry.swift` and `RegisteredSolutionTests.swift`. The skeleton sums integers on the GPU in part 1 and
shows them as bars. When you implement `part2()`, remove the `supportedParts` override to enable
both parts. Then:

1. Replace the sample sum with the puzzle's worked example, expected answers and algorithm. Add an independent CPU check in `Day03Tests.swift`.
2. `swift test --filter Day03` until green.
3. `swift run aoc2026 3` downloads the input and prints the answers.
4. `swift run aoc2026-viz 3` to build the visualization.
5. `swift run -c release aoc2026 --bench 3`.

### Writing a solution

Day 12 uses four-door distance tables to solve a recursively expanded map. Its reference test
checks the answer against a cell-by-cell BFS on smaller maps.
[Swift solver](Sources/Solutions/Day12.swift) · [Metal kernels](Sources/Solutions/Shaders/Day12.metal)
· [Reference test](Tests/SolutionsTests/Day12Tests.swift)

1. `init(input:gpu:)` parses the schematic, uploads the room diagrams, and allocates scratch and
   result buffers.
2. `part1()` encodes one command buffer. The room kernel builds the base tables, the expansion
   kernel builds one level at a time, and the answer kernel reads the workshop's west-to-east distance.
3. `Day12Replay` uses the same room and expansion dispatches with space for every level so the
   visualizer can reconstruct the path.

Guidelines:

* **The CPU parses, the GPU solves — all of it.** `init` turns the input into GPU-friendly
  buffers. `part1()` / `part2()` dispatch kernels that compute the *whole* answer and only read the
  final value back: no CPU pre-pass (building a lookup table, walking a path) and no CPU
  post-pass (sorting, ranking, summing a read-back buffer). Inherently sequential work runs in a
  single-thread kernel; multi-stage algorithms are several dispatches in one `gpu.run`. The
  visualization may prepare drawing data on the CPU. Swift inside `gpu.run` still executes
  on the CPU. `scripts/gpu-lint.py` checks dispatches and common CPU operations across each
  day's Swift files. It matches calls by name and argument count, so review overloads by hand.
* **Parse directly into `.storageModeShared` buffers** with `gpu.buffer(capacity:of:label:) { dst in … }`
  (plus `Parse.forEachInteger`) to skip intermediate Swift arrays and copies, or upload flat arrays
  (`Grid`, `[SIMD2<Int32>]`, structs from `DayNNTypes.h`). Shared structs must live in
  `AoCShared/include` so Swift and Metal agree on the layout.
* **Pre-allocate output and scratch buffers in `init`** and reset them with `.clear()`,
  `.clear(first:)` or `.fill(_:)` before dispatching in `part1()` / `part2()`. Parts never
  allocate (`scripts/gpu-lint.py` checks), so the stream benchmark measures the solve, not the
  allocator, and fast GPU solves stay close to the ~100 µs command-buffer floor.
* **Kernel arguments** bind to `[[buffer(0)]]`, `[[buffer(1)]]`, … in the order passed to
  `dispatch`. Use `.value(x)` for small constants (≤ 4 KB).
* **64-bit answers:** Apple GPUs only have 32-bit atomic add. `aoc::atomicAdd64` and
  `aoc::reduceAdd64` emulate it with a `{lo, hi}` pair; read it back with `buffer.uint64()`.
* **Iterate until stable** with a `changed` flag (`aoc::markChanged`) and loop `gpu.run` on the CPU
  (the loop only drives dispatches, so the linter allows it).
* **Batch dispatches in one command buffer:** dispatches inside one `gpu.run` execute in order on
  a single persistent queue (serial encoder), so later kernels see earlier writes without paying for
  extra `commit` / `waitUntilCompleted` round trips.
* **Mind the round trip.** A `gpu.run` costs about 100–200 µs no matter how little work it does
  (Example 1: ~15 µs of kernel time inside ~200 µs of wall time), so put every stage of a part in
  one `gpu.run` instead of several.

## Tests

`swift test` runs [Swift Testing](https://developer.apple.com/documentation/testing) suites:

* each example needs at least one expected answer. The registry checks coverage of every
  supported part, the built-in example and the algorithm explanations. The shared helper
  repeats the applicable parts in both orders on the same buffers.
* each suite marks an independent check with `@Test(.tags(.cpuReference))`. Use a simple CPU
  solution or generate inputs with known answers. Lint checks the tag and reviewers check
  that the reference is independent. Rendering tests check for
  scene errors, missing captions, empty frames and animations that never change.
* optional real-input checks, e.g. Example 1 cross-checks the GPU answers against a plain CPU
  implementation. They are skipped automatically when the input isn't downloaded (e.g. on CI).
* locally, suites with `.requiresGPU` skip on machines without Metal. CI requires a real
  dispatch with a known answer. Only missing personal inputs can cause skips there.

GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs `scripts/lint.sh` and
`swift test` on every push to `main` and every pull request, on `macos-26` with the newest Xcode on
the image.

## Benchmarks

Each puzzle is measured on its real input in two modes, because neither one is the whole story:

| Mode | Each iteration | Measures |
|------|----------------|----------|
| **Single run** | a fresh instance: `init` (parse, allocate every buffer), the part(s), then the instance is dropped and its buffers freed | the cost of one problem of this size handed to the GPU from scratch |
| **Stream** | only the part, on one instance built before the phase, reusing the buffers from `init` | the cost per problem when a stream of problems of this size goes to the GPU and the setup is paid once |

Both tables end with one iteration of the whole puzzle. Single run reports Parse (`init` alone),
Part 1, Part 2 and Parse + both (parse and both parts on one fresh instance). Stream reports
Part 1, Part 2 and Both (both parts back-to-back on the reused instance; parsing is one-time setup
there). The parts and their GPU columns show the mean
GPU execution time (from Metal's command-buffer timestamps); in a single run that includes any GPU
work `init` does.

Each phase gets an untimed warm-up and then repeats until its time budget (default 500 ms) is
spent, at least 5 times. Medians are reported; Iterations is the smallest sample count in the row.
Day 12 has no part 2, so its columns are empty and the whole puzzle is part 1 alone.

```bash
make bench P=all                 # tables on stdout
make bench-md P=all              # also writes BENCHMARKS.md
```

Always benchmark release builds (`-c release`); the CLI warns otherwise.

For an optimization, save `--markdown` reports before and after the change on the same quiet
Mac with the same inputs. Run `scripts/compare-benchmarks.py before.md after.md`. It checks
the machine label, modes, puzzles and parts, and fails if a median wall time rises by more
than 10% (adjust with `--limit`). Repeat slow runs and check the Day 6 control for noise.
This comparison runs locally because hosted runners vary and lack private inputs.

## Formatting & linting

| Language | Formatter | Linter / static rules |
|----------|-----------|-----------------------|
| Swift | `swift-format` (ships with Xcode), config `.swift-format` | `swift-format lint --strict`, **SwiftLint** (`.swiftlint.yml`, the Swift counterpart of clippy) and a `-warnings-as-errors` build in Swift 6 strict-concurrency mode |
| Metal (MSL = C++14 + extensions) and shared C headers | `clang-format`, config `.clang-format` | Metal compiler with `-Weverything -Werror` (minus C++98-compat noise), syntax only |
| Swift and Metal (blank lines) | `scripts/spacing-lint.py --fix` (run by `scripts/format.sh`) | `scripts/spacing-lint.py`: an empty line around every block (control flow, or a statement that closes on its own line) and after declarations, and no `while x { y }` on one line |
| Solutions (GPU execution) | — | `scripts/gpu-lint.py` checks for a kernel definition and reachable dispatches. Flags GPU buffer allocations, CPU collection operations and loops that do not drive dispatches. |
| Swift, Metal and headers | — | `scripts/complexity-lint.py` limits cyclomatic complexity to 10, including Swift accessors and utility scripts. |

```bash
make format        # scripts/format.sh: format everything in place
make lint          # scripts/lint.sh: format check + SwiftLint + Metal -Weverything + GPU purity + warnings-as-errors build
make lint-fast     # same without the extra build
```

The normal build also compiles shaders with `-Wall -Wextra`, so Metal warnings show up in
`swift build` and Xcode. clang-tidy isn't used: it can't parse MSL's address spaces and attributes.

Tools: `swift-format` comes with Xcode, and `metal` comes from the Metal Toolchain installed
above. Get `clang-format` and SwiftLint from Homebrew (`brew install clang-format swiftlint`).
`lint.sh` fails if SwiftLint is missing, rather than quietly skipping it. CI pins both tools (see
`.github/workflows/ci.yml`); when you upgrade them locally, bump the pinned versions there too.

## Notes

* `swift build` compiles shaders through `Plugins/MetalCompiler` (`xcrun metal -std=metal3.2`) into
  `<Target>.metallib`, loaded with `gpu.library(named:in: .module)`. `Shaders/` folders are excluded
  from the targets so SwiftPM/Xcode don't also try to compile them natively without the include
  paths.
* Swift 6.4.2 crashes in SILGen on key paths through existential metatypes (`\.id` on
  `any Solution.Type`). Use closures, or `Registry.entries` in SwiftUI.

## License

The code is released under the [MIT License](LICENSE). Advent of Code puzzle texts and inputs belong
to their creator and are not covered: `input/` is gitignored and must not be committed.

## Benchmark results

Release builds (`swift run -c release aoc2026 --bench all`), median wall-clock time per call and
mean GPU execution time on personal inputs.

### Apple M3 Max (macOS 27.2.1)

Both tables are current for every day.

Single run (fresh instance per iteration: parse, allocate, solve, free):

| Puzzle | Parse | Part 1 | Part 1 GPU | Part 2 | Part 2 GPU | Parse + both | Iterations |
| -------- | ------: | ------: | ------: | ------: | ------: | ------: | ------: |
| Example 1 | 521.0 µs | 757.2 µs | 15.2 µs | 772.5 µs | 25.1 µs | 925.8 µs | 533 |
| Example 2 | 381.7 µs | 2.26 ms | 1.63 ms | 2.50 ms | 1.87 ms | 4.37 ms | 114 |
| Example 3 | 186.5 µs | 10.81 ms | 9.76 ms | 12.86 ms | 11.80 ms | 23.43 ms | 21 |
| Day 01 | 221.5 µs | 364.3 µs | 14.3 µs | 348.7 µs | 13.5 µs | 531.0 µs | 933 |
| Day 02 | 21.5 µs | 184.9 µs | 4.6 µs | 216.5 µs | 6.9 µs | 343.7 µs | 1425 |
| Day 03 | 61.2 µs | 261.1 µs | 11.0 µs | 338.1 µs | 64.2 µs | 536.0 µs | 934 |
| Day 04 | 82.2 µs | 293.9 µs | 14.9 µs | 624.4 µs | 320.2 µs | 834.9 µs | 591 |
| Day 05 | 46.6 µs | 267.6 µs | 49.6 µs | 504.9 µs | 247.5 µs | 776.8 µs | 638 |
| Day 06 | 207.0 µs | 687.8 µs | 265.9 µs | 697.6 µs | 265.7 µs | 1.13 ms | 440 |
| Day 07 | 91.4 µs | 280.2 µs | 24.8 µs | 365.3 µs | 137.9 µs | 581.6 µs | 721 |
| Day 08 | 8.2 µs | 155.7 µs | 10.5 µs | 165.0 µs | 12.6 µs | 306.3 µs | 1570 |
| Day 09 | 46.5 µs | 499.8 µs | 261.8 µs | 2.43 ms | 2.15 ms | 2.89 ms | 174 |
| Day 10 | 233.0 µs | 1.57 ms | 1.11 ms | 19.74 ms | 16.79 ms | 20.99 ms | 24 |
| Day 11 | 276.0 µs | 547.0 µs | 73.2 µs | 2.97 ms | 2.44 ms | 3.18 ms | 157 |
| Day 12 | 1.04 ms | 12.33 ms | 11.02 ms | - | - | 12.32 ms | 41 |

Stream (one instance, buffers reused; only the part runs):

| Puzzle | Part 1 | Part 1 GPU | Part 2 | Part 2 GPU | Both | Iterations |
| -------- | ------: | ------: | ------: | ------: | ------: | ------: |
| Example 1 | 160.3 µs | 7.8 µs | 178.9 µs | 16.5 µs | 336.2 µs | 1464 |
| Example 2 | 1.87 ms | 1.61 ms | 2.12 ms | 1.87 ms | 3.95 ms | 127 |
| Example 3 | 9.97 ms | 9.62 ms | 11.85 ms | 11.50 ms | 21.69 ms | 23 |
| Day 01 | 160.7 µs | 7.9 µs | 162.1 µs | 8.0 µs | 318.8 µs | 1552 |
| Day 02 | 148.7 µs | 3.5 µs | 150.8 µs | 6.2 µs | 305.0 µs | 1627 |
| Day 03 | 154.5 µs | 8.8 µs | 224.1 µs | 62.9 µs | 380.6 µs | 1305 |
| Day 04 | 173.9 µs | 11.3 µs | 493.7 µs | 316.9 µs | 734.4 µs | 675 |
| Day 05 | 241.3 µs | 45.4 µs | 453.2 µs | 246.4 µs | 705.9 µs | 701 |
| Day 06 | 435.5 µs | 229.8 µs | 442.9 µs | 238.3 µs | 878.7 µs | 564 |
| Day 07 | 160.7 µs | 19.6 µs | 237.0 µs | 98.5 µs | 450.4 µs | 1055 |
| Day 08 | 139.6 µs | 9.8 µs | 148.0 µs | 12.4 µs | 287.0 µs | 1670 |
| Day 09 | 425.2 µs | 247.8 µs | 2.33 ms | 2.15 ms | 2.78 ms | 181 |
| Day 10 | 1.26 ms | 1.08 ms | 16.99 ms | 16.68 ms | 18.79 ms | 27 |
| Day 11 | 230.3 µs | 46.9 µs | 2.62 ms | 2.38 ms | 2.87 ms | 174 |
| Day 12 | 11.27 ms | 11.01 ms | - | - | 11.33 ms | 45 |

### Apple M6 (macOS 27.2.1)

Single run (fresh instance per iteration: parse, allocate, solve, free):

| Puzzle | Parse | Part 1 | Part 1 GPU | Part 2 | Part 2 GPU | Parse + both | Iterations |
| -------- | ------: | ------: | ------: | ------: | ------: | ------: | ------: |
| Example 1 | 376.0 µs | 523.9 µs | 7.2 µs | 534.5 µs | 13.8 µs | 647.9 µs | 772 |
| Example 2 | 259.7 µs | 1.47 ms | 1.06 ms | 1.62 ms | 1.15 ms | 2.80 ms | 179 |
| Example 3 | 123.9 µs | 6.90 ms | 6.18 ms | 8.08 ms | 7.35 ms | 14.19 ms | 36 |
| Day 01 | 127.3 µs | 235.2 µs | 5.9 µs | 225.0 µs | 5.8 µs | 336.5 µs | 1481 |
| Day 02 | 14.0 µs | 127.9 µs | 1.7 µs | 126.9 µs | 2.9 µs | 225.6 µs | 2186 |
| Day 03 | 38.1 µs | 163.0 µs | 4.9 µs | 218.1 µs | 52.4 µs | 320.4 µs | 1546 |
| Day 04 | 61.0 µs | 207.1 µs | 7.3 µs | 451.2 µs | 227.9 µs | 572.4 µs | 865 |
| Day 05 | 32.7 µs | 162.1 µs | 24.0 µs | 295.4 µs | 145.3 µs | 457.9 µs | 1085 |
| Day 06 | 125.6 µs | 443.0 µs | 169.6 µs | 448.9 µs | 166.3 µs | 751.4 µs | 664 |
| Day 07 | 50.2 µs | 182.0 µs | 15.4 µs | 236.4 µs | 55.6 µs | 351.6 µs | 1425 |
| Day 08 | 4.7 µs | 126.0 µs | 6.6 µs | 123.9 µs | 8.5 µs | 249.4 µs | 1992 |
| Day 09 | 30.5 µs | 355.4 µs | 167.9 µs | 1.71 ms | 1.49 ms | 2.00 ms | 250 |
| Day 10 | 155.3 µs | 977.2 µs | 618.9 µs | 12.78 ms | 10.98 ms | 13.63 ms | 37 |
| Day 11 | 177.2 µs | 340.5 µs | 30.1 µs | 1.86 ms | 1.50 ms | 2.02 ms | 248 |
| Day 12 | 766.3 µs | 12.26 ms | 11.31 ms | - | - | 12.28 ms | 41 |

Stream (one instance, buffers reused; only the part runs):

| Puzzle | Part 1 | Part 1 GPU | Part 2 | Part 2 GPU | Both | Iterations |
| -------- | ------: | ------: | ------: | ------: | ------: | ------: |
| Example 1 | 97.5 µs | 3.4 µs | 112.8 µs | 9.8 µs | 205.2 µs | 2367 |
| Example 2 | 1.17 ms | 998.9 µs | 1.33 ms | 1.15 ms | 2.50 ms | 202 |
| Example 3 | 6.10 ms | 5.92 ms | 7.18 ms | 6.99 ms | 13.28 ms | 38 |
| Day 01 | 99.6 µs | 4.1 µs | 96.8 µs | 4.1 µs | 198.2 µs | 2546 |
| Day 02 | 95.5 µs | 1.6 µs | 98.3 µs | 2.8 µs | 220.9 µs | 2230 |
| Day 03 | 102.2 µs | 4.6 µs | 158.3 µs | 52.4 µs | 266.2 µs | 1796 |
| Day 04 | 111.8 µs | 6.6 µs | 356.8 µs | 228.0 µs | 482.6 µs | 1026 |
| Day 05 | 139.5 µs | 23.4 µs | 252.6 µs | 145.2 µs | 414.6 µs | 1201 |
| Day 06 | 289.3 µs | 164.2 µs | 293.3 µs | 166.5 µs | 587.3 µs | 851 |
| Day 07 | 108.3 µs | 9.6 µs | 181.9 µs | 55.4 µs | 275.4 µs | 1772 |
| Day 08 | 119.6 µs | 6.2 µs | 117.5 µs | 8.5 µs | 210.2 µs | 2247 |
| Day 09 | 288.0 µs | 160.7 µs | 1.67 ms | 1.51 ms | 1.96 ms | 256 |
| Day 10 | 765.0 µs | 594.3 µs | 11.02 ms | 10.80 ms | 11.81 ms | 43 |
| Day 11 | 157.4 µs | 29.0 µs | 1.65 ms | 1.50 ms | 1.81 ms | 276 |
| Day 12 | 11.51 ms | 11.31 ms | - | - | 11.51 ms | 44 |
