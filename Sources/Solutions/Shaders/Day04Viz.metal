// Day 4 — Barcode reprints (visualization kernels)
//
// One instance buffer, three views (see Day04Types.h for the layout):
//   * main view (left)    part 1: the dock, with one container (a barcode) and the instruction
//                         tape being tried on it; part 2: one GPU thread's tape of `p` instructions
//   * minimap (right)     part 1: the pier, where finished containers stack four high;
//                         part 2: the race, a lane per candidate period
//   * score board (top)   the running total (part 1) or colors checked / the answer (part 2), and a label
//
// Part 1, per barcode (`t`, Day04Scene's time map):
//   0     -> 0.10  the container slides onto the dock
//   0.10  -> 0.78  tapes p = 1 .. period drop in, one per slice (`trialProgress`):
//                    0    -> 0.30  the tape drops above the container
//                    0.15 -> 0.60  its repeats print left to right below it
//                    0.50 -> 0.75  a clash draws a red arc between the two colors that disagree
//                    0.85 -> 1     a clashing tape fades; the one that fits glows green
//   0.78  -> 0.90  the tape repaints the rusty `?` stripes (the total pops at 0.82)
//   0.90  -> 1     the container lifts off; it lands on the pier from 0.92
//
// Part 2 (Day04Race): `day04_giant_period` runs one thread per period `p`; thread `p` reads the joined
// barcode in order, and color `i` must match instruction `i mod p` (the first readable color that
// landed there). The close-up lays the barcode out under the tape, `p` colors per row, so each
// color sits under its instruction, and shows a window on the first DAY04_CLOSE_COLS columns.
// Stepping (the demo and the near miss's clash), within one color (the fraction of `head`):
//   0   -> 0.5  a copy of the color rises up its column to the instruction (a `?` just dims)
//   0.5 -> 1    it writes the instruction (first readable color), matches it (green), or clashes
//               (red; the thread stops and its tape dims)
// The answer's rows line up into one color per column; in the finale its `?` cells fill in.
// The race draws every thread's lane growing with `clock`; a lane stops at its first clash (a red
// cap), the periods that fit run to the end (green), and `bestLane` (the atomic minimum) rises
// over them to the smallest, which turns gold.
//
// `day04_first_clash` runs once when the scene is made, to find where each lane stops.
#include "AoCKernels.h"
#include "Day04Types.h"

using namespace metal;

constant float kScoreX = 12.0f;
constant float kCellWidth = 0.96f;
constant float kContainerY = 0.85f;  // container cells' center on the dock
constant float kTapeY = 3.7f;
constant float kGhostY = 2.5f;
constant float kArcZ = 1.35f;
constant float kPileGap = 2.4f;    // rows of piles on the pier
constant float kRasterGap = 1.8f;  // rows between the tape and the raster under it (Day04Scene.rasterGap)
constant float kTapeTilt = 0.32f;  // part 2's tape leans back to face the camera (Day04Scene.tapeTilt)

/// `?`, then r o y g b v.
constant float3 kPalette[7] = {
    float3(0.35f, 0.25f, 0.20f), float3(0.90f, 0.15f, 0.12f), float3(1.00f, 0.50f, 0.10f), float3(1.00f, 0.85f, 0.15f),
    float3(0.20f, 0.75f, 0.25f), float3(0.20f, 0.40f, 0.95f), float3(0.60f, 0.25f, 0.85f),
};

constant float3 kPrimer = float3(0.82f, 0.80f, 0.74f);  // a stripe no instruction ever reads
constant float3 kClash = float3(1.0f, 0.12f, 0.10f);
constant float3 kFits = float3(0.30f, 1.0f, 0.45f);

static AoCInstance box(float3 position, float3 scale, float3 color, float alpha = 1.0f) {
    AoCInstance inst;

    inst.position = position;
    inst.scale = scale;
    inst.color = float4(color, alpha);
    return inst;
}

static AoCInstance hidden() {
    return box(float3(0.0f), float3(0.0f), float3(0.0f), 0.0f);
}

static float ease(float x) {
    const float t = saturate(x);

    return t * t * (3.0f - 2.0f * t);
}

/// The first readable color among positions `c, c + period, …` of a barcode, or 0 (`?`).
static uchar classColor(const device uchar* codes, uint length, uint period, uint c) {
    for (uint j = c; j < length; j += period) {
        if (codes[j] != 0) {
            return codes[j];
        }
    }

    return 0;
}

/// Color of stripe `i` once its barcode is reprinted with `period` instructions.
static float3 reprinted(const device uchar* codes, uint length, uint period, uint i) {
    const uchar code = codes[i] != 0 ? codes[i] : classColor(codes, length, period, i % period);

    return code != 0 ? kPalette[code] : kPrimer;
}

// ---- Part 1: the dock ----

static float cellX(uint i, uint length) {
    return float(i) - (float(length) - 1.0f) * 0.5f;
}

/// Where the container is: sliding in from the left, then lifting off.
static float3 containerOffset(constant Day04VizParams& p) {
    const float slide = 1.0f - ease(p.pier.slideIn);
    const float lift = p.pier.lift * p.pier.lift;

    return float3(-slide * (float(p.layout.maxLength) + 10.0f) + lift * 3.0f, lift * 7.0f, 0.0f);
}

static AoCInstance containerCell(uint i, const device uchar* codes, uint length, constant Day04VizParams& p) {
    if (i >= length) {
        return hidden();
    }

    const float3 at = float3(cellX(i, length), kContainerY, 0.0f) + containerOffset(p);
    float3 color = kPalette[codes[i]];
    float3 scale = float3(kCellWidth, 1.4f, 2.2f);
    // Repainting sweeps left to right; a fresh coat bulges for a moment.
    const float coat = saturate(p.pier.repaint * (float(length) + 1.0f) - float(i));

    if (codes[i] == 0 && coat > 0.0f) {
        color = mix(color, reprinted(codes, length, p.trial.period, i), ease(coat * 2.0f));
        scale *= 1.0f + 0.12f * sin(saturate(coat) * M_PI_F);
    }

    // The clashing pair flashes while the arc between them shows.
    if ((i == p.trial.clashFrom || i == p.trial.clashTo) && p.trial.trial != 0) {
        const float flash =
            aoc::phase(p.trial.progress, 0.5f, 0.6f) * (1.0f - aoc::linear(p.trial.progress, 0.85f, 1.0f));

        color = mix(color, float3(1.0f), 0.35f * flash);
        scale.y *= 1.0f + 0.15f * flash;
    }

    return box(at, scale, color, 1.0f - p.pier.lift * p.pier.lift);
}

/// Instruction `c` of the tape being tried, above the container.
static AoCInstance tapeCell(uint c, const device uchar* codes, uint length, constant Day04VizParams& p) {
    if (p.trial.trial == 0 || c >= p.trial.trial || p.pier.lift > 0.0f) {
        return hidden();
    }

    const bool fits = p.trial.clashFrom == DAY04_NONE;
    const float drop = ease(aoc::linear(p.trial.progress, 0.0f, 0.3f));
    const float fade = fits ? aoc::linear(p.pier.repaint, 0.6f, 1.0f) : aoc::linear(p.trial.progress, 0.85f, 1.0f);

    if (drop <= 0.0f || fade >= 1.0f) {
        return hidden();
    }

    const uchar code = classColor(codes, length, p.trial.trial, c);
    float3 color = code != 0 ? kPalette[code] : kPrimer;
    const float glow = fits ? aoc::linear(p.trial.progress, 0.6f, 0.8f) : 0.0f;

    color = mix(color, kFits, 0.25f * glow * (0.6f + 0.4f * sin(p.board.time * 8.0f)));
    const float y = kTapeY + (1.0f - drop) * 2.5f;

    return box(float3(cellX(c, length), y, 0.0f), float3(kCellWidth, 0.7f, 1.0f) * (1.0f + 0.1f * glow), color,
               drop * (1.0f - fade));
}

static bool isClashGhost(uint i, uchar code, const device uchar* codes, constant Day04VizParams& p) {
    return i == p.trial.clashTo && codes[i] != 0 && code != codes[i];
}

/// The tape's repeat over stripe `i`, printed between the tape and the container.
static AoCInstance ghostCell(uint i, const device uchar* codes, uint length, constant Day04VizParams& p) {
    if (p.trial.trial == 0 || i >= length || p.pier.lift > 0.0f) {
        return hidden();
    }

    const bool fits = p.trial.clashFrom == DAY04_NONE;
    const float printed = aoc::linear(p.trial.progress, 0.15f, 0.6f) * float(length) - float(i);
    const float fade = fits ? aoc::linear(p.pier.repaint, 0.0f, 0.7f) : aoc::linear(p.trial.progress, 0.85f, 1.0f);

    if (printed <= 0.0f || fade >= 1.0f) {
        return hidden();
    }

    const uchar code = classColor(codes, length, p.trial.trial, i % p.trial.trial);
    float3 color = code != 0 ? kPalette[code] : kPrimer;
    const float y = fits ? mix(kGhostY, kContainerY + 0.75f, ease(p.pier.repaint * 1.4f)) : kGhostY;

    if (isClashGhost(i, code, codes, p)) {
        color = mix(color, kClash, 0.5f * aoc::phase(p.trial.progress, 0.5f, 0.6f));
    }

    const float grow = ease(saturate(printed));

    return box(float3(cellX(i, length), y, 0.0f), float3(kCellWidth * 0.9f, 0.45f, 0.8f) * grow, color,
               0.75f * (1.0f - fade));
}

/// Bead `b` of the red arc between the clashing pair, in front of the container.
static AoCInstance arcBead(uint b, uint length, constant Day04VizParams& p) {
    if (p.trial.trial == 0 || p.trial.clashFrom == DAY04_NONE || p.pier.lift > 0.0f) {
        return hidden();
    }

    const float along = (float(b) + 0.5f) / float(DAY04_ARC_BEADS);
    const float drawn = aoc::linear(p.trial.progress, 0.5f, 0.7f);
    const float fade = aoc::linear(p.trial.progress, 0.85f, 1.0f);

    if (along > drawn || fade >= 1.0f) {
        return hidden();
    }

    const float from = cellX(p.trial.clashFrom, length);
    const float to = cellX(p.trial.clashTo, length);
    const float x = mix(from, to, along);
    const float y = kContainerY + 0.9f + sin(along * M_PI_F) * (0.6f + 0.25f * (to - from));

    return box(float3(x, y, kArcZ), float3(0.2f), kClash, 1.0f - fade);
}

static AoCInstance dock(constant Day04VizParams& p) {
    return box(float3(0.0f, -0.15f, 0.0f), float3(float(p.layout.maxLength) + 3.0f, 0.3f, 4.0f),
               float3(0.30f, 0.24f, 0.17f));
}

// ---- Part 1: the pier ----

/// Stripe `i` of the container that visited the dock `b`-th, on the pier.
static AoCInstance pierCell(uint b, uint i, const device uchar* colors, const device uint2* barcodes,
                            const device uint* periods, const device uint* order, constant Day04VizParams& p) {
    if (b >= p.pier.placed || i >= barcodes[order[b]].y) {
        return hidden();
    }

    const uint2 barcode = barcodes[order[b]];
    const device uchar* codes = colors + barcode.x;
    const uint pile = b / DAY04_STACK;
    const uint level = b % DAY04_STACK;
    const float drop = b + 1u == p.pier.placed ? 1.0f - p.pier.placedDrop : 0.0f;
    const float x = float((pile % p.pier.bays) * (p.layout.maxLength + 1u) + i);
    const float z = float(pile / p.pier.bays) * kPileGap;
    const float y = float(level) * 1.05f + 0.5f + drop * drop * 6.0f;
    float3 color = reprinted(codes, barcode.y, periods[order[b]], i);

    color *= 1.0f + 0.3f * p.board.finale * (0.5f + 0.5f * sin(p.board.time * 4.0f + float(aoc::hash(b) & 63u) * 0.1f));
    return box(float3(x, y, z), float3(kCellWidth, 1.0f, 2.0f), color);
}

static AoCInstance pierDeck(constant Day04VizParams& p) {
    const uint piles = (p.layout.barcodeCount + DAY04_STACK - 1u) / DAY04_STACK;
    const float width = float(p.pier.bays * (p.layout.maxLength + 1u));
    const float depth = float((piles + p.pier.bays - 1u) / p.pier.bays) * kPileGap;

    return box(float3(width * 0.5f - 1.0f, -0.1f, depth * 0.5f - 1.2f), float3(width + 1.0f, 0.2f, depth + 0.6f),
               float3(0.22f, 0.24f, 0.27f));
}

// ---- Part 2: one thread's tape over its raster ----

/// A point in the close-up, which leans back to face the camera: `row` 0 (the tape) on top, `out`
/// toward the viewer.
static float3 onTape(float column, float row, float out) {
    return float3(column, -row * cos(kTapeTilt) + out * sin(kTapeTilt) + 1.0f,
                  row * sin(kTapeTilt) + out * cos(kTapeTilt));
}

/// Instruction `c`'s slot on the tape.
static float3 slotAt(uint c, float out) {
    return onTape(float(c), 0.0f, out);
}

/// Where color `k` sits in the raster window, under its instruction.
static float3 cellAt(uint k, constant Day04VizParams& p, float out) {
    return onTape(float(k % p.tape.period), kRasterGap + float(k / p.tape.period - p.tape.rowStart), out);
}

/// Whether color `k` is in the window.
static bool inWindow(uint k, constant Day04VizParams& p) {
    const uint row = k / p.tape.period;

    return k < p.layout.colorCount && k % p.tape.period < p.tape.closeCols && row >= p.tape.rowStart &&
           row < p.tape.rowStart + p.tape.rowCount;
}

/// Colors the thread has finished checking: those before the head, the one under it once it has
/// landed, and none past its clash.
static uint checkedEnd(constant Day04VizParams& p) {
    const uint i = uint(max(p.tape.head, 0.0f));
    const uint end = i + (p.tape.head - float(i) >= 0.5f ? 1u : 0u);

    return min(min(end, p.tape.clashesAt + 1u), p.layout.colorCount);
}

/// The instruction in `slot`: the first readable color among slot, slot + p, … before `end`.
static uchar instruction(const device uchar* colors, uint slot, uint end, uint period) {
    for (uint k = slot; k < end; k += period) {
        if (colors[k] != 0) {
            return colors[k];
        }
    }

    return 0;
}

static bool threadDead(constant Day04VizParams& p) {
    return p.tape.clashesAt < p.layout.colorCount && p.tape.head >= float(p.tape.clashesAt) + 0.5f;
}

/// What color `i` does to its instruction: 0 skipped (`?`), 1 writes it, 2 matches, 3 clashes.
static uint outcome(const device uchar* colors, uint i, constant Day04VizParams& p) {
    const uchar code = colors[i];

    if (code == 0) {
        return 0;
    }

    const uchar prior = instruction(colors, i % p.tape.period, i, p.tape.period);

    return prior == 0 ? 1u : prior == code ? 2u : 3u;
}

/// How far the finale's fill has reached row `row` of the answer's raster (0..1).
static float fillReached(float row, constant Day04VizParams& p) {
    return saturate(p.board.finale * (float(p.tape.rowCount) + 3.0f) - row);
}

static bool justWroteSlot(uint c, uint end, const device uchar* colors, constant Day04VizParams& p, thread uint& i) {
    i = uint(max(p.tape.head, 0.0f));
    return i < end && i % p.tape.period == c && colors[i] != 0 && instruction(colors, c, i, p.tape.period) == 0;
}

/// Instruction `c` on the tape: the first readable color its column has shown, rust until then.
static AoCInstance tapeSlot(uint c, const device uchar* colors, constant Day04VizParams& p) {
    if (p.tape.period == 0 || c >= p.tape.closeCols) {
        return hidden();
    }

    const uint end = checkedEnd(p);
    const uchar code = instruction(colors, c, end, p.tape.period);
    float3 color = code != 0 ? kPalette[code] : kPalette[0] * 0.7f;
    float depth = code != 0 ? 0.7f : 0.3f;
    float out = 0.0f;
    uint i = 0;

    if (justWroteSlot(c, end, colors, p, i)) {
        const float pop = sin(aoc::linear(p.tape.head - float(i), 0.5f, 1.0f) * M_PI_F);

        depth *= 1.0f + 0.8f * pop;
        color = mix(color, float3(1.0f), 0.3f * pop);
    }

    if (threadDead(p)) {
        if (c == p.tape.clashesAt % p.tape.period) {
            color = mix(color, kClash, 0.35f + 0.25f * sin(p.board.time * 7.0f));
            out = 0.2f;
        } else {
            color *= 0.45f;
        }
    } else if (code == 0 && p.board.finale > 0.0f) {
        color = mix(color, kPrimer, ease(fillReached(0.0f, p)));
        depth = 0.7f;
    }

    return box(slotAt(c, out + depth * 0.5f), float3(0.86f, 0.86f, depth), color);
}

static void styleUnknownRasterCell(uint k, uint row, const device uchar* colors, constant Day04VizParams& p,
                                   thread float3& color, thread float& depth) {
    color *= 0.6f;

    if (p.board.finale > 0.0f) {
        const float reached = ease(fillReached(float(row - p.tape.rowStart) + 1.0f, p) * 1.5f);
        const uchar column = instruction(colors, k % p.tape.period, p.layout.colorCount, p.tape.period);

        color = mix(color, column != 0 ? kPalette[column] : kPrimer, reached);
        depth = mix(depth, 0.5f, reached);
    }
}

static void styleRasterCell(uint k, uint row, uchar code, const device uchar* colors, constant Day04VizParams& p,
                            thread float3& color, thread float& depth, thread float& alpha) {
    const uint i = uint(max(p.tape.head, 0.0f));

    if (k > i || k > p.tape.clashesAt) {
        color *= 0.4f;
        alpha = 0.8f;
    } else if (k == i && !threadDead(p) && (p.tape.flags & DAY04_TAPE_STEPPING) != 0) {
        depth *= 1.6f;
    } else if (code == 0) {
        styleUnknownRasterCell(k, row, colors, p, color, depth);
    } else {
        const uint result = outcome(colors, k, p);

        color = mix(color, result == 3u ? kClash : float3(1.0f), result == 3u ? 0.35f : 0.08f);
    }
}

/// Window cell `n` (row-major): a color of the raster.
static AoCInstance rasterCell(uint n, const device uchar* colors, constant Day04VizParams& p) {
    if (p.tape.period == 0 || n / p.tape.closeCols >= p.tape.rowCount) {
        return hidden();
    }

    const uint row = p.tape.rowStart + n / p.tape.closeCols;
    const uint k = row * p.tape.period + n % p.tape.closeCols;

    if (k >= p.layout.colorCount) {
        return hidden();
    }

    const uchar code = colors[k];
    float3 color = kPalette[code];
    float depth = code != 0 ? 0.5f : 0.2f;
    float alpha = 1.0f;

    styleRasterCell(k, row, code, colors, p, color, depth, alpha);

    if (k == p.tape.clashesAt && threadDead(p)) {
        color = mix(kPalette[code], float3(1.0f), 0.15f + 0.1f * sin(p.board.time * 7.0f));
        depth = 0.9f;
    }

    if (p.board.finale > 0.0f) {
        color *=
            1.0f + 0.2f * p.board.finale * (0.5f + 0.5f * sin(p.board.time * 4.0f + float(k % p.tape.period) * 0.37f));
    }

    return box(cellAt(k, p, depth * 0.5f), float3(0.86f, 0.86f, depth), color, alpha);
}

/// The read head: a frame around the color being checked while it is in the window, red around
/// the clash once the thread has stopped.
static AoCInstance readHead(constant Day04VizParams& p) {
    const bool dead = threadDead(p);
    const uint i = dead ? p.tape.clashesAt : uint(max(p.tape.head, 0.0f));

    if (p.tape.period == 0 || !inWindow(i, p) || p.board.finale > 0.0f) {
        return hidden();
    }

    const float pulse = dead ? 1.0f + 0.08f * sin(p.board.time * 7.0f) : 1.0f;

    return box(cellAt(i, p, -0.15f), float3(1.2f, 1.2f, 0.2f) * pulse, dead ? kClash : float3(0.95f, 0.97f, 1.0f),
               0.9f);
}

/// While stepping: a copy of the color being checked rises up its column to the instruction and
/// shows the outcome.
static AoCInstance incomingColor(const device uchar* colors, constant Day04VizParams& p) {
    const uint i = uint(max(p.tape.head, 0.0f));

    if ((p.tape.flags & DAY04_TAPE_STEPPING) == 0 || p.tape.period == 0 || !inWindow(i, p) || colors[i] == 0) {
        return hidden();
    }

    const float frac = p.tape.head - float(i);
    const uint result = outcome(colors, i, p);
    const uint c = i % p.tape.period;
    float3 at = mix(cellAt(i, p, 0.9f), slotAt(c, 0.9f), ease(frac * 2.0f));
    float3 color = kPalette[colors[i]];
    float alpha = 1.0f;
    const float after = aoc::linear(frac, 0.5f, 1.0f);

    if (frac >= 0.5f) {
        if (result == 1u) {
            at = slotAt(c, 0.9f * (1.0f - ease(after * 2.0f)));  // sinks into the instruction
            alpha = after < 0.5f ? 1.0f : 0.0f;
        } else if (result == 2u) {
            color = mix(color, kFits, 0.6f * (1.0f - after));
            alpha = 1.0f - ease(after);
        } else {
            color = mix(color, kClash, 0.3f + 0.2f * sin(p.board.time * 7.0f));
            at = slotAt(c, 1.2f);
        }
    }

    if (alpha <= 0.01f) {
        return hidden();
    }

    return box(at, float3(0.7f, 0.7f, 0.45f), color, alpha);
}

static float3 outcomeColor(uint result) {
    if (result == 3u) {
        return kClash;
    }

    return result == 2u ? kFits : float3(0.9f, 0.92f, 1.0f);
}

/// While stepping: the column from the color being checked up to its instruction (and from the
/// clash, once the thread has stopped).
static AoCInstance checkLink(const device uchar* colors, constant Day04VizParams& p) {
    const bool dead = threadDead(p);
    const uint i = dead ? p.tape.clashesAt : uint(max(p.tape.head, 0.0f));
    const bool active = dead || (p.tape.flags & DAY04_TAPE_STEPPING) != 0;

    if (!active || p.tape.period == 0 || !inWindow(i, p) || colors[i] == 0) {
        return hidden();
    }

    const float3 from = cellAt(i, p, 0.05f);
    const float3 to = slotAt(i % p.tape.period, 0.05f);
    const float span = distance(from, to);
    const float alpha = dead ? 0.85f : 0.7f * aoc::phase(p.tape.head - float(i), 0.0f, 0.15f);

    return box((from + to) * 0.5f, float3(dead ? 0.18f : 0.12f, span * cos(kTapeTilt), span * sin(kTapeTilt) + 0.05f),
               outcomeColor(outcome(colors, i, p)), alpha);
}

// ---- Part 2: the race ----

/// Lane geometry on the minimap: x along the colors checked, z down the periods (1 on top), both
/// logarithmic so the near misses around the answer get room.
static float raceX(float colors, constant Day04VizParams& p) {
    return log(1.0f + colors) / log(1.0f + float(p.layout.colorCount)) * p.race.size.x;
}

static float raceZ(float period, constant Day04VizParams& p) {
    return log(max(period, 1.0f)) / log(float(p.race.lanes) + 1.0f) * p.race.size.y;
}

static AoCInstance laneBar(float from, float to, float z, float thickness, float3 color, constant Day04VizParams& p,
                           float alpha = 1.0f) {
    const float x0 = raceX(from, p);
    const float x1 = raceX(to, p);

    if (x1 - x0 <= 0.001f) {
        return hidden();
    }

    return box(float3((x0 + x1) * 0.5f, 0.1f, z), float3(x1 - x0, 0.2f, thickness), color, alpha);
}

/// Row `r` of lanes (its periods: Day04Scene.rowPeriods): a bar to where its last wrong period
/// clashes, or a red cap there once it has (`cap`).
static AoCInstance raceRow(uint r, bool cap, const device uint* rowClashes, constant Day04VizParams& p) {
    if (r >= p.race.rows) {
        return hidden();
    }

    const uint fail = rowClashes[r];

    if (fail == 0) {
        return hidden();
    }

    const float rowHeight = p.race.size.y / float(p.race.rows);
    const float z = (float(r) + 0.5f) * rowHeight;
    const bool dead = p.race.clock >= float(fail) + 0.5f;

    if (cap) {
        if (!dead) {
            return hidden();
        }

        const float x = raceX(float(fail), p);

        return box(float3(x, 0.15f, z), float3(0.35f, 0.25f, rowHeight * 1.05f), kClash);
    }

    const float3 running = float3(0.45f, 0.70f, 0.95f);
    const float3 stopped = float3(0.24f, 0.12f, 0.12f);

    return laneBar(0.0f, min(p.race.clock, float(fail)), z, rowHeight * 1.02f, dead ? stopped : running, p);
}

/// Lane of a period that fits: green once it has checked every color; when the atomic minimum's
/// line passes it, gray (discarded), or gold if it is the answer.
static AoCInstance survivorLane(uint s, const device uint* survivors, constant Day04VizParams& p) {
    if (s >= min(p.race.survivorCount, uint(DAY04_SURVIVORS))) {
        return hidden();
    }

    const uint period = survivors[s];
    const bool done = p.race.clock >= float(p.layout.colorCount);
    float3 color = done ? kFits : float3(0.55f, 0.80f, 1.0f);
    float thickness = max(p.race.size.y / float(p.race.rows) * 1.6f, 0.45f);

    if (p.race.bestLane >= 0.0f && p.race.bestLane <= float(period) + 0.5f) {
        if (period == p.race.best && p.race.bestLane <= float(p.race.best) + 0.01f) {
            color = mix(float3(1.0f, 0.80f, 0.25f), float3(1.0f), 0.25f * (0.5f + 0.5f * sin(p.board.time * 5.0f)));
            thickness *= 1.6f;
        } else if (period != p.race.best) {
            color = float3(0.35f, 0.40f, 0.38f);
        }
    }

    return laneBar(0.0f, min(p.race.clock, float(p.layout.colorCount)), raceZ(float(period) + 0.5f, p), thickness,
                   color, p);
}

/// The close-up's thread, outlined in its lane.
static AoCInstance featuredLane(const device uint* clashes, constant Day04VizParams& p) {
    if (p.tape.period == 0 || p.tape.period > p.race.lanes || p.board.finale > 0.0f) {
        return hidden();
    }

    const float end = min(p.race.clock, float(clashes[p.tape.period - 1u]));

    return laneBar(0.0f, max(end, 1.0f), raceZ(float(p.tape.period) + 0.5f, p), 0.3f, float3(1.0f), p, 0.9f);
}

/// The colors every thread has checked so far.
static AoCInstance raceFront(constant Day04VizParams& p) {
    if (p.race.clock <= 0.0f || p.race.clock >= float(p.layout.colorCount)) {
        return hidden();
    }

    return box(float3(raceX(p.race.clock, p), 0.3f, p.race.size.y * 0.5f), float3(0.12f, 0.1f, p.race.size.y),
               float3(0.9f, 0.95f, 1.0f), 0.45f);
}

/// The atomic minimum's line.
static AoCInstance bestLine(constant Day04VizParams& p) {
    if (p.race.bestLane < 0.0f) {
        return hidden();
    }

    return box(float3(p.race.size.x * 0.5f, 0.35f, raceZ(p.race.bestLane + 0.5f, p)),
               float3(p.race.size.x + 2.0f, 0.1f, 0.22f), float3(1.0f, 0.80f, 0.25f), 0.9f);
}

static AoCInstance raceBacking(constant Day04VizParams& p) {
    return box(float3(p.race.size.x * 0.5f, -0.1f, p.race.size.y * 0.5f),
               float3(p.race.size.x + 2.0f, 0.2f, p.race.size.y + 2.0f), float3(0.07f, 0.08f, 0.10f));
}

// ---- Score board ----

static uint digitCount(uint value) {
    uint digits = 1;

    for (; value >= 10u; value /= 10u) {
        ++digits;
    }

    return digits;
}

/// Digit `index` (0 = leftmost) of `value`, which has `digits` digits.
static uint digitAt(uint value, uint index, uint digits) {
    for (uint i = index + 1; i < digits; ++i) {
        value /= 10u;
    }

    return value % 10u;
}

static AoCInstance scorePixel(uint slot, uint pixel, constant Day04VizParams& p) {
    const uint digits = digitCount(p.board.score);
    const uint col = pixel % 5u;
    const uint row = pixel / 5u;

    if (slot >= digits || !aoc::glyphPixel(uchar('0' + digitAt(p.board.score, slot, digits)), col, row)) {
        return hidden();
    }

    const float settle = saturate(1.0f - p.board.scoreAge);
    const float pop =
        p.board.scorePop * settle * settle * 0.22f + p.board.finale * 0.12f * (0.5f + 0.5f * sin(p.board.time * 6.0f));
    const float pixelSize = 1.0f + pop;
    const float x = kScoreX + (float(slot * 6u + col) - (float(digits * 6u) - 1.0f) * 0.5f + 0.5f) * pixelSize;
    const float y = (3.0f - float(row)) * pixelSize;
    const float3 color = mix(float3(1.0f, 0.80f, 0.28f), float3(1.0f), saturate(0.6f * pop / 0.22f));

    return box(float3(x, y, 0.0f), float3(pixelSize * 0.92f, pixelSize * 0.92f, 0.6f), color);
}

/// The DAY04_LABEL_* words, then a number at character 7 for the words that take one.
constant uchar kLabelWords[7][7] = {
    {' ', ' ', ' ', ' ', ' ', ' ', ' '}, {'t', 'a', 'p', 'e', ' ', ' ', ' '}, {'d', 'o', 'n', 'e', ' ', ' ', ' '},
    {'t', 'h', 'r', 'e', 'a', 'd', ' '}, {'a', 'l', 'i', 'v', 'e', ' ', ' '}, {'f', 'i', 't', ' ', ' ', ' ', ' '},
    {'b', 'e', 's', 't', ' ', ' ', ' '},
};

static uchar labelChar(uint index, constant Day04VizParams& p) {
    const uint word = min(p.board.labelWord, 6u);

    if (index < 7u) {
        return kLabelWords[word][index];
    }

    const bool hasNumber =
        word == DAY04_LABEL_TAPE || word == DAY04_LABEL_THREAD || word == DAY04_LABEL_ALIVE || word == DAY04_LABEL_FIT;
    const uint digits = digitCount(p.board.labelNumber);

    return hasNumber && index - 7u < digits ? uchar('0' + digitAt(p.board.labelNumber, index - 7u, digits))
                                            : uchar(' ');
}

static AoCInstance labelPixel(uint index, uint pixel, constant Day04VizParams& p) {
    const uchar c = labelChar(index, p);
    const uint col = pixel % 5u;
    const uint row = pixel / 5u;

    if (!aoc::glyphPixel(c, col, row)) {
        return hidden();
    }

    const float3 color = p.board.labelTone == 1u   ? float3(0.55f, 1.0f, 0.60f)
                         : p.board.labelTone == 2u ? float3(1.0f, 0.55f, 0.50f)
                                                   : float3(0.62f, 0.74f, 0.80f);
    const float pixelSize = 0.6f;
    const float x = -56.0f + float(index * 6u + col) * pixelSize;
    const float y = (3.0f - float(row)) * pixelSize;

    return box(float3(x, y, 0.0f), float3(pixelSize * 0.9f, pixelSize * 0.9f, 0.4f), color);
}

// ---- Kernels ----

/// Inputs: the joined barcode (`colors`, parsed in `Day04.init`) and its length (`params.count`).
/// GPU computation: thread `i` repeats `day04_giant_period`'s check for the period `p = i + 1`, but records
/// where it clashes instead of whether.
/// Output -> `clashes[i]`: the first color that clashes with the nearest readable color a whole number
/// of periods before it, or `params.count` when `p` fits. Day04Scene reads it once to draw the race.
[[kernel]] void day04_first_clash(const device uchar* colors [[buffer(0)]], device uint* clashes [[buffer(1)]],
                                  constant Day04Params& params [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint period = i + 1;

    if (period >= params.count) {
        return;
    }

    uint fail = params.count;

    for (uint k = period; k < params.count && fail == params.count; ++k) {
        if (colors[k] == 0) {
            continue;
        }

        for (uint j = k - period;; j -= period) {
            if (colors[j] != 0) {
                fail = colors[j] != colors[k] ? k : fail;
                break;
            }

            if (j < period) {
                break;
            }
        }
    }

    clashes[i] = fail;
}

/// Inputs: the barcodes (`colors`, `barcodes`), their periods and dock order (Day04Scene), every
/// period's first clash (`day04_first_clash`) and per race row (Day04Scene), the periods that fit,
/// and the frame's params.
/// GPU computation: one thread per instance, in the main view / minimap / board layout above.
/// Output -> `out`, drawn by the renderer.
static AoCInstance part1MainBox(uint i, const device uchar* colors, const device uint2* barcodes,
                                constant Day04VizParams& p) {
    if (i == 0) {
        return dock(p);
    }

    if (p.trial.barcode == DAY04_NONE) {
        return hidden();
    }

    const uint2 barcode = barcodes[p.trial.barcode];
    const device uchar* codes = colors + barcode.x;
    const uint length = p.layout.maxLength;
    const uint j = i - 1u;

    if (j < length) {
        return containerCell(j, codes, barcode.y, p);
    }

    if (j < 2u * length) {
        return tapeCell(j - length, codes, barcode.y, p);
    }

    if (j < 3u * length) {
        return ghostCell(j - 2u * length, codes, barcode.y, p);
    }

    return j < 3u * length + DAY04_ARC_BEADS ? arcBead(j - 3u * length, barcode.y, p) : hidden();
}

static AoCInstance part2MainBox(uint i, const device uchar* colors, constant Day04VizParams& p) {
    if (i == 0) {
        return readHead(p);
    }

    if (i == 1) {
        return incomingColor(colors, p);
    }

    if (i == 2) {
        return checkLink(colors, p);
    }

    if (i - 3u < DAY04_CLOSE_COLS) {
        return tapeSlot(i - 3u, colors, p);
    }

    const uint cell = i - 3u - DAY04_CLOSE_COLS;

    return cell < DAY04_CLOSE_CELLS ? rasterCell(cell, colors, p) : hidden();
}

static AoCInstance part2MiniBox(uint j, const device uint* clashes, const device uint* rowClashes,
                                const device uint* survivors, constant Day04VizParams& p) {
    const uint rows = DAY04_RACE_ROWS;

    if (j == 0) {
        return raceBacking(p);
    }

    if (j - 1u < 2u * rows) {
        return raceRow((j - 1u) % rows, (j - 1u) >= rows, rowClashes, p);
    }

    if (j - 1u - 2u * rows < DAY04_SURVIVORS) {
        return survivorLane(j - 1u - 2u * rows, survivors, p);
    }

    const uint tail = j - 1u - 2u * rows - DAY04_SURVIVORS;

    if (tail == 0u) {
        return raceFront(p);
    }

    if (tail == 1u) {
        return featuredLane(clashes, p);
    }

    return tail == 2u ? bestLine(p) : hidden();
}

[[kernel]] void day04_instances(const device uchar* colors [[buffer(0)]], const device uint2* barcodes [[buffer(1)]],
                                const device uint* periods [[buffer(2)]], const device uint* order [[buffer(3)]],
                                const device uint* clashes [[buffer(4)]], const device uint* rowClashes [[buffer(5)]],
                                const device uint* survivors [[buffer(6)]], device AoCInstance* out [[buffer(7)]],
                                constant Day04VizParams& p [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.layout.mainCount + p.layout.miniCount + DAY04_BOARD_COUNT) {
        return;
    }

    if (i < p.layout.mainCount) {
        out[i] = p.layout.part == 1 ? part1MainBox(i, colors, barcodes, p) : part2MainBox(i, colors, p);
        return;
    }

    if (i < p.layout.mainCount + p.layout.miniCount) {
        const uint j = i - p.layout.mainCount;
        const uint length = p.layout.maxLength;

        if (p.layout.part != 1) {
            out[i] = part2MiniBox(j, clashes, rowClashes, survivors, p);
        } else if (j == 0) {
            out[i] = pierDeck(p);
        } else if (j - 1u < p.layout.barcodeCount * length) {
            out[i] = pierCell((j - 1u) / length, (j - 1u) % length, colors, barcodes, periods, order, p);
        } else {
            out[i] = hidden();
        }

        return;
    }

    const uint j = i - p.layout.mainCount - p.layout.miniCount;
    const uint scorePixels = DAY04_SCORE_DIGITS * DAY04_GLYPH_PIXELS;

    out[i] = j < scorePixels
                 ? scorePixel(j / DAY04_GLYPH_PIXELS, j % DAY04_GLYPH_PIXELS, p)
                 : labelPixel((j - scorePixels) / DAY04_GLYPH_PIXELS, (j - scorePixels) % DAY04_GLYPH_PIXELS, p);
}
