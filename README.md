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

The exit code is non-zero if any part failed or is not implemented, so `aoc2026 -q all` works as a
smoke test.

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
  Solutions/                  ONE FILE PER PUZZLE: DayNN.swift = parse + solve + scene
    Shaders/DayNN.metal       that puzzle's compute kernels (solve)
    Shaders/DayNNViz.metal    that puzzle's visualization kernels (rendering)
    Registry.swift            list of all puzzles
  aoc2026/                    CLI
  AoCViz/                     SwiftUI visualizer
Tests/SolutionsTests/         DayNNTests.swift per puzzle (puzzle examples → tests)
templates/                    what scripts/new-day.sh copies
scripts/                      new-day.sh, format.sh, lint.sh, gpu-lint.py
```

## Adding a day

```bash
scripts/new-day.sh 3            # or: make new-day D=3; fetches the title from the puzzle page
```

This creates `Sources/Solutions/Day03.swift`, `Shaders/Day03.metal` (compute),
`Shaders/Day03Viz.metal` (visualization), `AoCShared/include/Day03Types.h` and
`Tests/SolutionsTests/Day03Tests.swift` from `templates/`
and registers `Day03` in `Registry.swift`. The skeleton builds and runs immediately: it sums all
integers on the GPU and shows them as bars, so you replace working code instead of filling in
blanks. Then:

1. Paste the puzzle's examples and expected answers into `Day03Tests.swift`.
2. `swift test --filter Day03` until green.
3. `swift run aoc2026 3` downloads the input and prints the answers.
4. `swift run aoc2026-viz 3` to build the visualization.
5. `swift run -c release aoc2026 --bench 3`.

### Writing a solution

```swift
public final class Day03: Solution {
    public static let id = PuzzleID.day(3)
    public static let title = "…"

    let gpu: GPU
    let grid: GPUBuffer<UInt8>
    let size: AoCGridSize
    private let countKernel: any MTLComputePipelineState

    public init(input: Input, gpu: GPU) throws {       // "Parse" in benchmarks
        let g = try input.grid()
        self.gpu = gpu
        grid = gpu.buffer(g.cells)
        size = g.size
        countKernel = try gpu.kernel("day03_count")    // from Shaders/Day03.metal, cached
    }

    public func part1() throws -> String {
        let total = gpu.buffer(count: 2, of: UInt32.self)   // {lo, hi} → 64-bit result
        try gpu.run("part 1") { encoder in
            encoder.dispatch(countKernel, width: Int(size.width), height: Int(size.height),
                             .buffer(grid), .buffer(total), .value(size))
        }
        return "\(total.uint64())"
    }
    …
}
```

```metal
#include "AoCKernels.h"
#include "Day03Types.h"
using namespace metal;

[[kernel]] void day03_count(const device uchar* grid [[buffer(0)]], device atomic_uint* total [[buffer(1)]],
                            constant AoCGridSize& size [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
    aoc::reduceAdd64(grid[aoc::index(p, size)] == '#' ? 1u : 0u, total);
}
```

Guidelines:

* **The CPU parses, the GPU solves — all of it.** `init` turns the input into GPU-friendly
  buffers. `part1()` / `part2()` dispatch kernels that compute the *whole* answer and only read the
  final value back: no CPU pre-pass (building a lookup table, walking a path) and no CPU
  post-pass (sorting, ranking, summing a read-back buffer). Inherently sequential work runs in a
  single-thread kernel; multi-stage algorithms are several dispatches in one `gpu.run`. The
  visualization may prepare drawing data on the CPU. `scripts/gpu-lint.py` (part of
  `scripts/lint.sh`) enforces this; mark a deliberate exception with
  `// gpu-lint: allow <reason>`.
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

* every example from a puzzle's text, as `Example("name", part1: "…", part2: "…", input)` entries
  in a parameterized `@Test`, so each example shows up as its own test case
* optional real-input checks, e.g. Example 1 cross-checks the GPU answers against a plain CPU
  implementation. They are skipped automatically when the input isn't downloaded (e.g. on CI).
* suites that dispatch Metal work carry the `.requiresGPU` trait, so they are skipped with a reason
  on a machine without a Metal device instead of crashing.

GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs `scripts/lint.sh` and
`swift test` on every push to `main` and every pull request, on `macos-26` with the newest Xcode on
the image.

## Benchmarks

Each puzzle is measured on its real input in two modes, because neither one is the whole story:

| Mode | Each iteration | Measures |
|------|----------------|----------|
| **Single run** | a fresh instance: `init` (parse, allocate every buffer), the part(s), then the instance is dropped and its buffers freed | the cost of one problem of this size handed to the GPU from scratch |
| **Stream** | only the part, on one instance built before the phase, reusing the buffers from `init` | the cost per problem when a stream of problems of this size goes to the GPU and the setup is paid once |

Single run reports Parse (`init` alone), Part 1, Part 2 and Both (parse + both parts on one
fresh instance). Stream reports Part 1 and Part 2. The parts and their GPU columns show the mean
GPU execution time (from Metal's command-buffer timestamps); in a single run that includes any GPU
work `init` does.

Each phase gets an untimed warm-up and then repeats until its time budget (default 500 ms) is
spent, at least 5 times. Medians are reported; Iterations is the smallest sample count in the row.

```bash
make bench P=all                 # tables on stdout
make bench-md P=all              # also writes BENCHMARKS.md
```

Always benchmark release builds (`-c release`); the CLI warns otherwise.

## Formatting & linting

| Language | Formatter | Linter / static rules |
|----------|-----------|-----------------------|
| Swift | `swift-format` (ships with Xcode), config `.swift-format` | `swift-format lint --strict`, **SwiftLint** (`.swiftlint.yml`, the Swift counterpart of clippy) and a `-warnings-as-errors` build in Swift 6 strict-concurrency mode |
| Metal (MSL = C++14 + extensions) and shared C headers | `clang-format`, config `.clang-format` | Metal compiler with `-Weverything -Werror` (minus C++98-compat noise), syntax only |
| Solutions (GPU purity) | — | `scripts/gpu-lint.py`: every solution has a compute kernel, `part1()` / `part2()` reach `gpu.run`, nothing on their path loops or runs collection algorithms on the CPU outside `gpu.run`, and they allocate no GPU buffers (escape hatch: `// gpu-lint: allow <reason>`) |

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

Single run (fresh instance per iteration: parse, allocate, solve, free):

| Puzzle | Parse | Part 1 | Part 1 GPU | Part 2 | Part 2 GPU | Both | Iterations |
| -------- | ------: | ------: | ------: | ------: | ------: | ------: | ------: |
| Example 1 | 529.8 µs | 782.9 µs | 47.2 µs | 796.1 µs | 32.8 µs | 936.0 µs | 532 |
| Example 2 | 382.7 µs | 2.26 ms | 1.66 ms | 2.51 ms | 1.86 ms | 4.38 ms | 114 |
| Example 3 | 176.2 µs | 10.83 ms | 9.81 ms | 12.91 ms | 11.86 ms | 22.51 ms | 23 |
| Day 01 | 236.6 µs | 429.0 µs | 12.3 µs | 426.0 µs | 12.2 µs | 609.2 µs | 813 |
| Day 02 | 21.4 µs | 231.3 µs | 3.9 µs | 235.0 µs | 5.8 µs | 394.5 µs | 1296 |
| Day 03 | 61.1 µs | 272.3 µs | 10.2 µs | 335.1 µs | 64.4 µs | 542.0 µs | 919 |
| Day 04 | 80.4 µs | 297.5 µs | 14.3 µs | 618.1 µs | 320.1 µs | 826.5 µs | 599 |
| Day 05 | 47.0 µs | 265.7 µs | 48.9 µs | 481.1 µs | 247.5 µs | 775.2 µs | 640 |
| Day 06 | 208.5 µs | 691.4 µs | 270.7 µs | 696.5 µs | 264.6 µs | 1.13 ms | 438 |

Stream (one instance, buffers reused; only the part runs):

| Puzzle | Part 1 | Part 1 GPU | Part 2 | Part 2 GPU | Iterations |
| -------- | ------: | ------: | ------: | ------: | ------: |
| Example 1 | 167.6 µs | 23.6 µs | 209.2 µs | 34.2 µs | 2371 |
| Example 2 | 1.87 ms | 1.61 ms | 2.12 ms | 1.86 ms | 236 |
| Example 3 | 9.80 ms | 9.54 ms | 11.59 ms | 11.33 ms | 44 |
| Day 01 | 170.8 µs | 12.9 µs | 163.7 µs | 7.7 µs | 2650 |
| Day 02 | 157.4 µs | 3.2 µs | 163.3 µs | 5.5 µs | 3059 |
| Day 03 | 161.6 µs | 8.2 µs | 226.3 µs | 62.9 µs | 2191 |
| Day 04 | 168.0 µs | 11.1 µs | 495.9 µs | 321.8 µs | 990 |
| Day 05 | 245.8 µs | 46.2 µs | 449.4 µs | 246.0 µs | 1101 |
| Day 06 | 435.1 µs | 229.2 µs | 446.7 µs | 238.0 µs | 1108 |

### Apple M6 (macOS 27.2.1)

Measured before the single-run / stream split, needs a re-run. Part 1 / Part 2 there are the
stream mode (except Example 1-3 and Day 01, which still allocated per call); Full is single-run
Both.

| Puzzle | Parse | Parse GPU | Part 1 | Part 1 GPU | Part 2 | Part 2 GPU | Full | Iterations |
|--------|------:|----------:|-------:|-----------:|-------:|-----------:|-----:|-----------:|
| Example 1 | 357.6 µs | - | 79.0 µs | 3.7 µs | 124.5 µs | 9.8 µs | 620.2 µs | 805 |
| Example 2 | 221.3 µs | - | 1.23 ms | 1.02 ms | 1.38 ms | 1.15 ms | 2.85 ms | 176 |
| Example 3 | 23.5 µs | - | 6.16 ms | 5.94 ms | 8.05 ms | 7.34 ms | 14.20 ms | 36 |
| Day 01 | 129.3 µs | 1.7 µs | 113.9 µs | 4.1 µs | 114.8 µs | 4.1 µs | 373.5 µs | 1348 |
| Day 02 | 13.2 µs | - | 104.2 µs | 1.7 µs | 102.1 µs | 2.9 µs | 245.1 µs | 2038 |
| Day 03 | 35.5 µs | - | 104.6 µs | 4.9 µs | 174.2 µs | 54.2 µs | 331.8 µs | 1518 |
| Day 04 | 54.6 µs | - | 104.8 µs | 7.0 µs | 358.0 µs | 227.7 µs | 573.7 µs | 870 |
| Day 05 | 28.3 µs | - | 149.3 µs | 24.5 µs | 254.5 µs | 145.2 µs | 495.2 µs | 1020 |
| Day 06 | 118.8 µs | - | 291.8 µs | 170.9 µs | 294.5 µs | 166.4 µs | 747.6 µs | 668 |
