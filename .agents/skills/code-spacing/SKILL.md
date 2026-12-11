---
name: code-spacing
description: How to lay out Swift and Metal code in this repository so that every block stands out, between empty lines and with its body on lines of its own. Use whenever you write or edit Swift, Metal or shared C header code here, or when scripts/spacing-lint.py (part of scripts/format.sh and scripts/lint.sh) reports a problem.
---

# Spacing out code

Dense code is hard to read. **An empty line separates every block from its neighbors**, so that
each one stands out, **and its body never hides at the end of a line**. `scripts/spacing-lint.py`
enforces it in Swift, Metal, the shared headers and the templates; `scripts/format.sh` fixes it and
`scripts/lint.sh` (CI) fails on it.

## The rules

1. **Blocks** get an empty line above and below. A block is control flow (`if`, `guard`, `for`,
   `while`, `switch`, `do`, `repeat`, `defer`) or any statement whose `}`, `)` or `]` closes on a
   line of its own: closures, wrapped calls, functions, types.
2. **Declarations** (`let`, `var`, `const uint x = ...`) get an empty line after the last one of a
   run, before the code that uses them.
3. **Bodies** of control flow go on lines of their own. The `{` stays at the end of the line above:
   not `while x { y }`, not `guard x else { return }`. Closures, one-line functions and computed
   properties may stay on one line.

Where no empty line is needed:

- before the first and after the last statement of a scope (`swift-format` removes those);
- between a comment, attribute or template line and the code it belongs to: the empty line goes
  above the comment.

## Example

```swift
// Dense
let rowStart = pos
while pos < count, bytes[pos] != 10 {
    guard let tile = Self.tileMask(bytes[pos]) else {
        throw SolutionError.malformedInput("unexpected byte")
    }
    dst[written] = tile
    written &+= 1
}
let rowWidth = pos - rowStart
if rowWidth == 0 { continue }
height &+= 1

// Spaced out
let rowStart = pos

while pos < count, bytes[pos] != 10 {
    guard let tile = Self.tileMask(bytes[pos]) else {
        throw SolutionError.malformedInput("unexpected byte")
    }

    dst[written] = tile
    written &+= 1
}

let rowWidth = pos - rowStart

if rowWidth == 0 {
    continue
}

height &+= 1
```

## What the linter can't see

Split a long run of plain statements by what they do (create buffers, then pipelines, then fill in
parameters), with an empty line between the groups. If a function is still a wall of code, it wants
to be several functions.

Empty lines count toward SwiftLint's 800 lines per file. A file that grows past it is too big: move
the visualization into `DayNNScene.swift`, as most days do, rather than removing empty lines.
