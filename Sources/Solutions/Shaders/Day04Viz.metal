// Day 4 — Barcode reprints (visualization kernels)
//
// One instance buffer, three views (see Day04Types.h for the layout):
//   * main view (left)    part 1: the dock, with one container (a barcode) and the instruction
//                         tape being tried on it; part 2: the top-left corner of the joined
//                         barcode laid out as a raster `p` colors wide
//   * minimap (right)     part 1: the pier, where finished containers stack four high;
//                         part 2: the whole raster, like a TV picture
//   * score board (top)   the running total (part 1) or `p` (part 2), and a label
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
// Part 2, per period `p`:
//   0    -> 0.30  the raster re-wraps from `p - 1` colors per row to `p` (a slipping horizontal hold)
//   0.30 -> 0.45  column markers turn red (two colors clash in that column) or green, and the
//                 clashing pair rises out of the raster
//   0.45 -> 0.95  at the answer only: the `?` cells take their column's color, row by row
//
// `day04_clear` and `day04_columns` run before `day04_instances` in part 2, to find each column's
// color and first clash for the current `p`.
#include "AoCKernels.h"
#include "Day04Types.h"

using namespace metal;

constant float kScoreX = 12.0f;
constant float kCellWidth = 0.96f;
constant float kContainerY = 0.85f;  // container cells' center on the dock
constant float kTapeY = 3.7f;
constant float kGhostY = 2.5f;
constant float kArcZ = 1.35f;
constant float kPileGap = 2.4f;      // rows of piles on the pier
constant float kScreenTilt = 0.32f;  // part 2's screen leans back to face the camera (Day04Scene.screenTilt)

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
    const float slide = 1.0f - ease(p.slideIn);
    const float lift = p.lift * p.lift;
    return float3(-slide * (float(p.maxLength) + 10.0f) + lift * 3.0f, lift * 7.0f, 0.0f);
}

static AoCInstance containerCell(uint i, const device uchar* codes, uint length, constant Day04VizParams& p) {
    if (i >= length) {
        return hidden();
    }
    const float3 at = float3(cellX(i, length), kContainerY, 0.0f) + containerOffset(p);
    float3 color = kPalette[codes[i]];
    float3 scale = float3(kCellWidth, 1.4f, 2.2f);
    // Repainting sweeps left to right; a fresh coat bulges for a moment.
    const float coat = saturate(p.repaint * (float(length) + 1.0f) - float(i));
    if (codes[i] == 0 && coat > 0.0f) {
        color = mix(color, reprinted(codes, length, p.period, i), ease(coat * 2.0f));
        scale *= 1.0f + 0.12f * sin(saturate(coat) * M_PI_F);
    }
    // The clashing pair flashes while the arc between them shows.
    if ((i == p.clashFrom || i == p.clashTo) && p.trial != 0) {
        const float flash =
            aoc::phase(p.trialProgress, 0.5f, 0.6f) * (1.0f - aoc::linear(p.trialProgress, 0.85f, 1.0f));
        color = mix(color, float3(1.0f), 0.35f * flash);
        scale.y *= 1.0f + 0.15f * flash;
    }
    return box(at, scale, color, 1.0f - p.lift * p.lift);
}

/// Instruction `c` of the tape being tried, above the container.
static AoCInstance tapeCell(uint c, const device uchar* codes, uint length, constant Day04VizParams& p) {
    if (p.trial == 0 || c >= p.trial || p.lift > 0.0f) {
        return hidden();
    }
    const bool fits = p.clashFrom == DAY04_NONE;
    const float drop = ease(aoc::linear(p.trialProgress, 0.0f, 0.3f));
    const float fade = fits ? aoc::linear(p.repaint, 0.6f, 1.0f) : aoc::linear(p.trialProgress, 0.85f, 1.0f);
    if (drop <= 0.0f || fade >= 1.0f) {
        return hidden();
    }
    const uchar code = classColor(codes, length, p.trial, c);
    float3 color = code != 0 ? kPalette[code] : kPrimer;
    const float glow = fits ? aoc::linear(p.trialProgress, 0.6f, 0.8f) : 0.0f;
    color = mix(color, kFits, 0.25f * glow * (0.6f + 0.4f * sin(p.time * 8.0f)));
    const float y = kTapeY + (1.0f - drop) * 2.5f;
    return box(float3(cellX(c, length), y, 0.0f), float3(kCellWidth, 0.7f, 1.0f) * (1.0f + 0.1f * glow), color,
               drop * (1.0f - fade));
}

/// The tape's repeat over stripe `i`, printed between the tape and the container.
static AoCInstance ghostCell(uint i, const device uchar* codes, uint length, constant Day04VizParams& p) {
    if (p.trial == 0 || i >= length || p.lift > 0.0f) {
        return hidden();
    }
    const bool fits = p.clashFrom == DAY04_NONE;
    const float printed = aoc::linear(p.trialProgress, 0.15f, 0.6f) * float(length) - float(i);
    const float fade = fits ? aoc::linear(p.repaint, 0.0f, 0.7f) : aoc::linear(p.trialProgress, 0.85f, 1.0f);
    if (printed <= 0.0f || fade >= 1.0f) {
        return hidden();
    }
    const uchar code = classColor(codes, length, p.trial, i % p.trial);
    float3 color = code != 0 ? kPalette[code] : kPrimer;
    const bool wrong = codes[i] != 0 && code != codes[i];
    float y = kGhostY;
    if (fits) {
        // Slides down into the container as it repaints.
        y = mix(kGhostY, kContainerY + 0.75f, ease(p.repaint * 1.4f));
    }
    if (i == p.clashTo && wrong) {
        color = mix(color, kClash, 0.5f * aoc::phase(p.trialProgress, 0.5f, 0.6f));
    }
    const float grow = ease(saturate(printed));
    return box(float3(cellX(i, length), y, 0.0f), float3(kCellWidth * 0.9f, 0.45f, 0.8f) * grow, color,
               0.75f * (1.0f - fade));
}

/// Bead `b` of the red arc between the clashing pair, in front of the container.
static AoCInstance arcBead(uint b, uint length, constant Day04VizParams& p) {
    if (p.trial == 0 || p.clashFrom == DAY04_NONE || p.lift > 0.0f) {
        return hidden();
    }
    const float along = (float(b) + 0.5f) / float(DAY04_ARC_BEADS);
    const float drawn = aoc::linear(p.trialProgress, 0.5f, 0.7f);
    const float fade = aoc::linear(p.trialProgress, 0.85f, 1.0f);
    if (along > drawn || fade >= 1.0f) {
        return hidden();
    }
    const float from = cellX(p.clashFrom, length);
    const float to = cellX(p.clashTo, length);
    const float x = mix(from, to, along);
    const float y = kContainerY + 0.9f + sin(along * M_PI_F) * (0.6f + 0.25f * (to - from));
    return box(float3(x, y, kArcZ), float3(0.2f), kClash, 1.0f - fade);
}

static AoCInstance dock(constant Day04VizParams& p) {
    return box(float3(0.0f, -0.15f, 0.0f), float3(float(p.maxLength) + 3.0f, 0.3f, 4.0f), float3(0.30f, 0.24f, 0.17f));
}

// ---- Part 1: the pier ----

/// Stripe `i` of the container that visited the dock `b`-th, on the pier.
static AoCInstance pierCell(uint b, uint i, const device uchar* colors, const device uint2* barcodes,
                            const device uint* periods, const device uint* order, constant Day04VizParams& p) {
    if (b >= p.placed || i >= barcodes[order[b]].y) {
        return hidden();
    }
    const uint2 barcode = barcodes[order[b]];
    const device uchar* codes = colors + barcode.x;
    const uint pile = b / DAY04_STACK;
    const uint level = b % DAY04_STACK;
    const float drop = b + 1u == p.placed ? 1.0f - p.placedDrop : 0.0f;
    const float x = float((pile % p.bays) * (p.maxLength + 1u) + i);
    const float z = float(pile / p.bays) * kPileGap;
    const float y = float(level) * 1.05f + 0.5f + drop * drop * 6.0f;
    float3 color = reprinted(codes, barcode.y, periods[order[b]], i);
    color *= 1.0f + 0.3f * p.finale * (0.5f + 0.5f * sin(p.time * 4.0f + float(aoc::hash(b) & 63u) * 0.1f));
    return box(float3(x, y, z), float3(kCellWidth, 1.0f, 2.0f), color);
}

static AoCInstance pierDeck(constant Day04VizParams& p) {
    const uint piles = (p.barcodeCount + DAY04_STACK - 1u) / DAY04_STACK;
    const float width = float(p.bays * (p.maxLength + 1u));
    const float depth = float((piles + p.bays - 1u) / p.bays) * kPileGap;
    return box(float3(width * 0.5f - 1.0f, -0.1f, depth * 0.5f - 1.2f), float3(width + 1.0f, 0.2f, depth + 0.6f),
               float3(0.22f, 0.24f, 0.27f));
}

// ---- Part 2: the raster ----

/// Where color `k` sits in a raster `width` colors wide: (column, row). A fractional width is the
/// slipping picture between two periods.
static float2 rasterAt(uint k, float width) {
    const float row = floor((float(k) + 0.5f) / width);
    return float2(float(k) - row * width, row);
}

/// A point on the close-up's screen, which stands like a monitor leaning back to face the camera:
/// `row` 0 on top, `out` toward the viewer.
static float3 onScreen(float column, float row, float out) {
    const float height = float(DAY04_WINDOW_ROWS) - row;
    return float3(column, height * cos(kScreenTilt) + out * sin(kScreenTilt),
                  -height * sin(kScreenTilt) + out * cos(kScreenTilt));
}

static float rasterWidth(constant Day04VizParams& p) {
    return p.p <= 1u ? 1.0f : mix(float(p.p - 1u), float(p.p), p.wrap);
}

/// Color of cell `k`: its own, or at the answer its column's once the fill reaches its row.
static float3 rasterColor(uint k, float row, float rows, const device uchar* colors, const device uint4* columns,
                          constant Day04VizParams& p) {
    const uchar code = colors[k];
    if (code != 0 || p.fill <= 0.0f) {
        return kPalette[code];
    }
    const float reached = saturate(p.fill * (rows + 2.0f) - row);
    const uint column = columns[k % p.p].x;
    return mix(kPalette[0], column != 0 ? kPalette[column] : kPrimer, ease(reached * 1.5f));
}

static AoCInstance windowCell(uint k, const device uchar* colors, const device uint4* columns,
                              constant Day04VizParams& p) {
    if (k >= p.colorCount) {
        return hidden();
    }
    const float width = rasterWidth(p);
    const float2 at = rasterAt(k, width);
    if (at.x > float(DAY04_WINDOW_COLS) - 0.5f || at.y > float(DAY04_WINDOW_ROWS) - 0.5f) {
        return hidden();
    }
    const float rows = ceil(float(p.colorCount) / float(p.p));
    float3 color = rasterColor(k, at.y, rows, colors, columns, p);
    float z = 0.0f;
    float depth = 0.5f;
    if (p.marks > 0.0f && colors[k] != 0) {
        // The clashing pair rises out of its column.
        const uint4 column = columns[k % p.p];
        const uint row = k / p.p;
        if (column.z != DAY04_NONE && (row == column.y || row == column.z)) {
            const float rise = ease(p.marks);
            z += rise * 0.8f;
            depth *= 1.0f + rise;
            color = mix(color, float3(1.0f), 0.2f * rise * (0.5f + 0.5f * sin(p.time * 7.0f)));
        }
    }
    const float wave = p.fill > 0.0f ? sin(saturate(p.fill * (rows + 2.0f) - at.y) * M_PI_F) : 0.0f;
    return box(onScreen(at.x, at.y, z + 0.4f * wave), float3(0.88f, 0.88f, depth), color);
}

/// Column `c`'s marker above the raster: red when it holds two different colors, green otherwise.
static AoCInstance columnMarker(uint c, const device uint4* columns, constant Day04VizParams& p) {
    if (c >= p.p || p.marks <= 0.0f) {
        return hidden();
    }
    const bool clash = columns[c].z != DAY04_NONE;
    const float grow = ease(p.marks * 1.5f - float(c) / float(DAY04_WINDOW_COLS) * 0.5f);
    const float3 color = clash ? kClash : kFits;
    return box(onScreen(float(c), -1.4f, 0.0f), float3(0.88f, 1.2f * grow, 0.3f), color, grow);
}

/// Color `k` on the minimap, which fits the whole raster into `miniSize`.
static AoCInstance tvCell(uint k, const device uchar* colors, const device uint4* columns, constant Day04VizParams& p) {
    if (k >= p.colorCount) {
        return hidden();
    }
    const float width = rasterWidth(p);
    const float2 at = rasterAt(k, width);
    const float rows = ceil(float(p.colorCount) / width);
    const float2 cell = p.miniSize / float2(width, rows);
    const float3 color = rasterColor(k, at.y, ceil(float(p.colorCount) / float(p.p)), colors, columns, p);
    return box(float3((at.x + 0.5f) * cell.x, 0.1f, (at.y + 0.5f) * cell.y), float3(cell.x, 0.2f, cell.y), color);
}

/// Side `side` of the main view's frame on the minimap: top, bottom, left, right.
static AoCInstance tvFrame(uint side, constant Day04VizParams& p) {
    if (p.finale > 0.0f) {
        return hidden();
    }
    const float width = rasterWidth(p);
    const float rows = ceil(float(p.colorCount) / width);
    const float2 cell = p.miniSize / float2(width, rows);
    const float2 hi = min(float2(DAY04_WINDOW_COLS, DAY04_WINDOW_ROWS), float2(width, rows)) * cell;
    const float2 c = hi * 0.5f;
    const float thick = 0.5f;
    const float3 color = float3(0.95f, 0.97f, 1.0f);
    return side < 2u ? box(float3(c.x, 0.5f, side == 0u ? 0.0f : hi.y), float3(hi.x + thick, 0.2f, thick), color, 0.8f)
                     : box(float3(side == 2u ? 0.0f : hi.x, 0.5f, c.y), float3(thick, 0.2f, hi.y + thick), color, 0.8f);
}

static AoCInstance tvBacking(constant Day04VizParams& p) {
    return box(float3(p.miniSize.x * 0.5f, -0.1f, p.miniSize.y * 0.5f),
               float3(p.miniSize.x + 2.0f, 0.2f, p.miniSize.y + 2.0f), float3(0.05f, 0.05f, 0.06f));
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
    const uint digits = digitCount(p.score);
    const uint col = pixel % 5u;
    const uint row = pixel / 5u;
    if (slot >= digits || !aoc::glyphPixel(uchar('0' + digitAt(p.score, slot, digits)), col, row)) {
        return hidden();
    }
    const float settle = saturate(1.0f - p.scoreAge);
    const float pop = p.scorePop * settle * settle * 0.22f + p.finale * 0.12f * (0.5f + 0.5f * sin(p.time * 6.0f));
    const float pixelSize = 1.0f + pop;
    const float x = kScoreX + (float(slot * 6u + col) - (float(digits * 6u) - 1.0f) * 0.5f + 0.5f) * pixelSize;
    const float y = (3.0f - float(row)) * pixelSize;
    const float3 color = mix(float3(1.0f, 0.80f, 0.28f), float3(1.0f), saturate(0.6f * pop / 0.22f));
    return box(float3(x, y, 0.0f), float3(pixelSize * 0.92f, pixelSize * 0.92f, 0.6f), color);
}

constant uchar kLabelWords[5][6] = {
    {' ', ' ', ' ', ' ', ' ', ' '}, {'t', 'a', 'p', 'e', ' ', ' '}, {'d', 'o', 'n', 'e', ' ', ' '},
    {'c', 'l', 'a', 's', 'h', ' '}, {'f', 'i', 't', 's', ' ', ' '},
};

/// Character `index` of the label: "tape 3" / "done" (part 1), "clash 12" / "fits" (part 2).
static uchar labelChar(uint index, uint clashes, constant Day04VizParams& p) {
    uint word = 0;
    uint number = 0;
    if (p.part == 1) {
        word = p.barcode == DAY04_NONE ? 2u : p.trial != 0 ? 1u : 0u;
        number = word == 1u ? p.trial : 0u;
    } else {
        word = clashes == 0 ? 4u : 3u;
        number = clashes;
    }
    if (index < 6u) {
        return kLabelWords[word][index];
    }
    const uint digits = digitCount(number);
    const bool hasNumber = word == 1u || word == 3u;
    return hasNumber && index - 6u < digits ? uchar('0' + digitAt(number, index - 6u, digits)) : uchar(' ');
}

static AoCInstance labelPixel(uint index, uint pixel, uint clashes, constant Day04VizParams& p) {
    const uchar c = labelChar(index, clashes, p);
    const uint col = pixel % 5u;
    const uint row = pixel / 5u;
    if (!aoc::glyphPixel(c, col, row)) {
        return hidden();
    }
    const bool good = (p.part == 2 && clashes == 0) || (p.part == 1 && p.trial != 0 && p.clashFrom == DAY04_NONE);
    const bool bad = (p.part == 2 && clashes != 0) || (p.part == 1 && p.trial != 0 && p.clashFrom != DAY04_NONE);
    const float3 color = good  ? float3(0.55f, 1.0f, 0.60f)
                         : bad ? float3(1.0f, 0.55f, 0.50f)
                               : float3(0.62f, 0.74f, 0.80f);
    const float pixelSize = 0.6f;
    const float x = -56.0f + float(index * 6u + col) * pixelSize;
    const float y = (3.0f - float(row)) * pixelSize;
    return box(float3(x, y, 0.0f), float3(pixelSize * 0.9f, pixelSize * 0.9f, 0.4f), color);
}

// ---- Kernels ----

/// Resets the clashing-column count before `day04_columns`.
[[kernel]] void day04_clear(device atomic_uint* clashes [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) {
        atomic_store_explicit(clashes, 0u, memory_order_relaxed);
    }
}

/// Inputs: the joined barcode (`colors`) and `p`.
/// GPU computation: thread `c` walks column `c` of the raster `p` colors wide, top to bottom.
/// Output -> `columns[c]` = (first readable color, its row, the first row with a different color or
/// DAY04_NONE, 0), and `clashes` counts the columns that hold two colors.
[[kernel]] void day04_columns(const device uchar* colors [[buffer(0)]], device uint4* columns [[buffer(1)]],
                              device atomic_uint* clashes [[buffer(2)]], constant Day04VizParams& p [[buffer(3)]],
                              uint c [[thread_position_in_grid]]) {
    if (c >= p.p) {
        return;
    }
    uint4 column = uint4(0u, DAY04_NONE, DAY04_NONE, 0u);
    for (uint k = c, row = 0; k < p.colorCount; k += p.p, ++row) {
        const uchar code = colors[k];
        if (code == 0) {
            continue;
        }
        if (column.x == 0) {
            column.x = code;
            column.y = row;
        } else if (code != column.x) {
            column.z = row;
            break;
        }
    }
    columns[c] = column;
    if (column.z != DAY04_NONE) {
        atomic_fetch_add_explicit(clashes, 1u, memory_order_relaxed);
    }
}

/// Inputs: the barcodes (`colors`, `barcodes`), their periods and dock order (Day04Scene), part 2's
/// `columns` and
/// `clashes` (`day04_columns`), and the frame's params.
/// GPU computation: one thread per instance, in the main view / minimap / board layout above.
/// Output -> `out`, drawn by the renderer.
[[kernel]] void day04_instances(const device uchar* colors [[buffer(0)]], const device uint2* barcodes [[buffer(1)]],
                                const device uint* periods [[buffer(2)]], const device uint* order [[buffer(3)]],
                                const device uint4* columns [[buffer(4)]], const device uint* clashes [[buffer(5)]],
                                device AoCInstance* out [[buffer(6)]], constant Day04VizParams& p [[buffer(7)]],
                                uint i [[thread_position_in_grid]]) {
    if (i >= p.mainCount + p.miniCount + DAY04_BOARD_COUNT) {
        return;
    }
    AoCInstance inst = hidden();
    const uint length = p.maxLength;
    if (i < p.mainCount) {
        // ---- main view ----
        if (p.part == 1) {
            if (i == 0) {
                inst = dock(p);
            } else if (p.barcode != DAY04_NONE) {
                const uint2 barcode = barcodes[p.barcode];
                const device uchar* codes = colors + barcode.x;
                const uint j = i - 1u;
                if (j < length) {
                    inst = containerCell(j, codes, barcode.y, p);
                } else if (j < 2u * length) {
                    inst = tapeCell(j - length, codes, barcode.y, p);
                } else if (j < 3u * length) {
                    inst = ghostCell(j - 2u * length, codes, barcode.y, p);
                } else if (j < 3u * length + DAY04_ARC_BEADS) {
                    inst = arcBead(j - 3u * length, barcode.y, p);
                }
            }
        } else {
            if (i == 0) {
                inst = hidden();  // part 1's dock
            } else if (i <= p.colorCount) {
                inst = windowCell(i - 1u, colors, columns, p);
            } else if (i - 1u - p.colorCount < DAY04_WINDOW_COLS) {
                inst = columnMarker(i - 1u - p.colorCount, columns, p);
            }
        }
    } else if (i < p.mainCount + p.miniCount) {
        // ---- minimap ----
        const uint j = i - p.mainCount;
        if (p.part == 1) {
            if (j == 0) {
                inst = pierDeck(p);
            } else if (j - 1u < p.barcodeCount * length) {
                inst = pierCell((j - 1u) / length, (j - 1u) % length, colors, barcodes, periods, order, p);
            }
        } else {
            if (j == 0) {
                inst = tvBacking(p);
            } else if (j <= p.colorCount) {
                inst = tvCell(j - 1u, colors, columns, p);
            } else if (j - 1u - p.colorCount < 4u) {
                inst = tvFrame(j - 1u - p.colorCount, p);
            }
        }
    } else {
        // ---- score board ----
        const uint j = i - p.mainCount - p.miniCount;
        const uint scorePixels = DAY04_SCORE_DIGITS * DAY04_GLYPH_PIXELS;
        const uint clashCount = p.part == 2 ? clashes[0] : 0u;
        inst = j < scorePixels ? scorePixel(j / DAY04_GLYPH_PIXELS, j % DAY04_GLYPH_PIXELS, p)
                               : labelPixel((j - scorePixels) / DAY04_GLYPH_PIXELS,
                                            (j - scorePixels) % DAY04_GLYPH_PIXELS, clashCount, p);
    }
    out[i] = inst;
}
