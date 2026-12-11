// Day 1 — Dusty Shed (visualization kernels)
//
// Three rendering kernels driven by `Day01Scene`:
//   * `day01_instances` — the leaderboard race rows and place labels
//   * `day01_minimap`   — bird's-eye view of the entire field beside the board
//   * `day01_finale`    — the three answer IDs flying up as "a x b x c" and smashing into the product
#include "AoCKernels.h"
#include "Day01Types.h"

using namespace metal;

static_assert(DAY01_ROW_ELEMENTS ==
                  (DAY01_ID_DIGITS + 2 * DAY01_COUNT_DIGITS + DAY01_PLACE_DIGITS) * DAY01_GLYPH_PIXELS + 1 +
                      DAY01_SPARKS,
              "DAY01_ROW_ELEMENTS out of date");
static_assert(DAY01_RANK_LABEL_ELEMENTS == DAY01_PLACE_DIGITS * DAY01_GLYPH_PIXELS,
              "DAY01_RANK_LABEL_ELEMENTS out of date");

namespace {

constant float kRowHeight = 12.0f;  // keep in step with Day01Scene.rowHeight
constant float kAdvance = 6.0f;     // glyph advance (5 px + 1 gap)
constant float kBarMax = 48.0f;     // bar length of the final top count
constant float3 kWhite = float3(0.95f, 0.96f, 1.0f);
constant float3 kGold = float3(1.0f, 0.78f, 0.22f);
constant float3 kSilver = float3(0.80f, 0.83f, 0.90f);
constant float3 kBronze = float3(0.80f, 0.48f, 0.22f);
constant float3 kField = float3(0.16f, 0.36f, 0.66f);
constant float3 kDarkGray = float3(0.24f, 0.25f, 0.28f);  // part 2's last three

/// Bar color by medal position (0 = gold, 1 = silver, 2 = bronze, 3+ = the field), blended
/// between neighbors so an overtake changes color as it happens.
float3 medalColor(float position) {
    const float3 colors[4] = {kGold, kSilver, kBronze, kField};
    const float x = clamp(position, 0.0f, 3.0f);
    const uint lo = min(uint(x), 2u);

    return mix(colors[lo], colors[lo + 1], x - float(lo));
}

/// Color of the bar at `place` (0 = first): medals for the front three, the field color after;
/// in part 2 the last three, its answer, are dark gray.
float3 standingsColor(float place, uint part, uint racers) {
    if (part == 2 && place > float(racers) - 3.5f) {
        return kDarkGray;
    }

    return medalColor(place);
}

constant uint kIDEnd = DAY01_ID_DIGITS * DAY01_GLYPH_PIXELS;
constant uint kCountEnd = kIDEnd + DAY01_COUNT_DIGITS * DAY01_GLYPH_PIXELS;
constant uint kOldCountEnd = kCountEnd + DAY01_COUNT_DIGITS * DAY01_GLYPH_PIXELS;
constant uint kBar = kOldCountEnd;
constant uint kSparksEnd = kBar + 1 + DAY01_SPARKS;

uint digitCount(uint value) {
    uint digits = 1;

    for (; value >= 10; value /= 10) {
        ++digits;
    }

    return digits;
}

/// Digit `index` (0 = leftmost) of `value`, which has `digits` digits.
uint digitAt(uint value, uint index, uint digits) {
    for (uint i = index + 1; i < digits; ++i) {
        value /= 10;
    }

    return value % 10;
}

/// Ball dropped onto the floor: three ever smaller bounces, at rest at x = 1.
float bounceOut(float x) {
    const float n = 7.5625f;
    const float d = 2.75f;

    if (x < 1.0f / d) {
        return n * x * x;
    }

    if (x < 2.0f / d) {
        x -= 1.5f / d;
        return n * x * x + 0.75f;
    }

    if (x < 2.5f / d) {
        x -= 2.25f / d;
        return n * x * x + 0.9375f;
    }

    x -= 2.625f / d;
    return n * x * x + 0.984375f;
}

/// Pseudo-random unit-ish direction for burst particles, biased upward.
float3 burstDirection(uint seed) {
    const uint h = aoc::hash(seed);
    const float angle = float(h & 0xffffu) / 65535.0f * 2.0f * M_PI_F;
    const float lift = float((h >> 16) & 0xffu) / 255.0f;

    return float3(cos(angle), 0.4f + abs(sin(angle)) + lift, 0.6f + lift);
}

bool glyph(uint digit, uint pixel) {
    return aoc::glyphPixel(uchar('0' + digit), pixel % 5, pixel / 5);
}

float3 glyphOffset(uint pixel) {
    return float3(float(pixel % 5), float(6 - pixel / 5), 0.0f);
}

/// Pixel `pixel` of digit `d` (0 = ones) of a place number, right-aligned to end just left of the
/// IDs. False when that pixel is blank.
bool placePixel(uint place, uint d, uint pixel, thread float3& offset) {
    const uint digits = digitCount(place);

    if (place == 0 || d >= digits || !glyph(digitAt(place, digits - 1 - d, digits), pixel)) {
        return false;
    }

    offset = float3(-4.0f - float(d + 1) * kAdvance, 0.0f, 0.0f) + glyphOffset(pixel);
    return true;
}

AoCInstance hiddenInst() {
    AoCInstance inst;

    inst.position = float3(0.0f);
    inst.scale = float3(0.0f);
    inst.color = float4(0.0f);
    return inst;
}

AoCInstance glyphInst(float3 pos, float size, float3 color, float alpha) {
    AoCInstance inst;

    inst.position = pos;
    inst.scale = float3(0.92f, 0.92f, 1.4f) * size;
    inst.color = float4(color, alpha);
    return inst;
}

AoCInstance rankLabelInst(uint li, constant Day01VizParams& p) {
    const uint k = li / DAY01_RANK_LABEL_ELEMENTS;
    const uint d = (li % DAY01_RANK_LABEL_ELEMENTS) / DAY01_GLYPH_PIXELS;
    float3 offset;

    if (p.part != 1 || k >= p.places || !placePixel(p.firstPlace + k, d, li % DAY01_GLYPH_PIXELS, offset)) {
        return hiddenInst();
    }

    AoCInstance inst;

    inst.position = float3(0.0f, -float(k) * kRowHeight, 0.0f) + offset;
    inst.scale = float3(0.92f, 0.92f, 1.0f);
    inst.color = float4(float3(0.42f), 1.0f);
    return inst;
}

struct RowFrame {
    float3 base;
    float grow;
    float alpha;
    float x;
    bool popping;
    float unit;
    float barStart;
    float barLength;
    float countX;
};

RowFrame makeRowFrame(Day01Row row, constant Day01VizParams& p) {
    const float rel = row.rank - p.viewTop;
    const bool winner = row.winner != 0;
    float alpha = saturate(1.0f + 2.0f * rel) * saturate(2.0f * (float(p.boardSize) - 0.5f - rel));

    alpha *= winner ? 1.0f : mix(1.0f, 0.22f, p.highlight);

    const float z = clamp(-row.velocity * 3.0f, -4.0f, 9.0f);
    const float x = row.pop;
    const bool popping = x >= 0.0f && x < 1.0f;
    const float unit = kBarMax / float(max(p.maxCount, 1u));
    const float barCount =
        popping ? float(row.count - 1) + aoc::easeOutBack(aoc::linear(x, 0.1f, 0.6f)) : float(row.count);
    const float barStart = float(p.idDigits) * kAdvance + 2.0f;
    const float barLength = 1.0f + barCount * unit;

    return RowFrame{
        float3(0.0f, -rel * kRowHeight, z), 1.0f + 0.03f * max(z, 0.0f), alpha, x, popping, unit, barStart, barLength,
        barStart + barLength + 3.0f};
}

AoCInstance rowIDInst(uint e, Day01Row row, RowFrame rf, constant Day01VizParams& p) {
    const uint d = e / DAY01_GLYPH_PIXELS;
    const uint pixel = e % DAY01_GLYPH_PIXELS;
    const uint digits = digitCount(row.id);
    const uint lead = p.idDigits - min(digits, p.idDigits);

    if ((row.winner != 0 && p.liftOff != 0) || d >= p.idDigits || d < lead ||
        !glyph(digitAt(row.id, d - lead, digits), pixel)) {
        return hiddenInst();
    }

    const float3 pos = rf.base + float3(float(d) * kAdvance, 0.0f, 0.0f) + glyphOffset(pixel);

    return glyphInst(pos, rf.grow, kWhite, rf.alpha);
}

AoCInstance rowCountInst(uint e, Day01Row row, RowFrame rf) {
    const uint d = (e - kIDEnd) / DAY01_GLYPH_PIXELS;
    const uint pixel = e % DAY01_GLYPH_PIXELS;
    const uint digits = digitCount(row.count);

    if (d >= digits || (rf.popping && rf.x < 0.15f) || !glyph(digitAt(row.count, d, digits), pixel)) {
        return hiddenInst();
    }

    float drop = 0.0f;
    float squash = 0.0f;
    float flash = 0.0f;

    if (rf.popping) {
        drop = 1.0f - bounceOut(aoc::linear(rf.x, 0.15f, 0.6f));
        squash = aoc::springBack(aoc::linear(rf.x, 0.45f, 1.0f));
        flash = 1.0f - aoc::linear(rf.x, 0.45f, 0.9f);
    }

    const float3 pos = rf.base + float3(rf.countX + float(d) * kAdvance, 16.0f * drop, 0.0f) + glyphOffset(pixel);

    return glyphInst(pos, rf.grow * (1.0f + 0.45f * squash), mix(kWhite, kGold, flash), rf.alpha);
}

AoCInstance rowOldCountInst(uint i, uint e, Day01Row row, RowFrame rf) {
    const uint d = (e - kCountEnd) / DAY01_GLYPH_PIXELS;
    const uint pixel = e % DAY01_GLYPH_PIXELS;
    const uint old = row.count - 1;
    const uint digits = digitCount(old);

    if (!rf.popping || old == 0 || rf.x >= 0.4f || d >= digits || !glyph(digitAt(old, d, digits), pixel)) {
        return hiddenInst();
    }

    const float b = aoc::linear(rf.x, 0.0f, 0.4f);
    const float oldX = rf.barStart + 1.0f + float(old) * rf.unit + 3.0f;
    float3 pos = rf.base + float3(oldX + float(d) * kAdvance, 0.0f, 0.0f) + glyphOffset(pixel);

    pos += burstDirection(i * 7919u + row.id) * aoc::easeOutCubic(b) * 9.0f;
    pos.y -= 10.0f * b * b;
    return glyphInst(pos, rf.grow * (1.0f - b), mix(kGold, aoc::idColor(i), b), rf.alpha);
}

AoCInstance rowBarInst(Day01Row row, RowFrame rf, constant Day01VizParams& p) {
    float3 color = standingsColor(row.rank, p.part, p.racers) * 0.85f;

    if (rf.popping) {
        color = mix(color, float3(1.0f), 0.55f * (1.0f - aoc::linear(rf.x, 0.0f, 0.35f)));
    }

    AoCInstance inst;

    inst.position = rf.base + float3(rf.barStart + rf.barLength * 0.5f, 3.0f, -1.2f);
    inst.scale = float3(rf.barLength, 8.6f, 1.0f) * float3(1.0f, rf.grow, 1.0f);
    inst.color = float4(color, rf.alpha);
    return inst;
}

AoCInstance rowSparkInst(uint e, Day01Row row, RowFrame rf) {
    const uint k = e - kBar - 1;

    if (!rf.popping || rf.x < 0.55f) {
        return hiddenInst();
    }

    const float t = aoc::linear(rf.x, 0.55f, 1.0f);
    const uint digits = digitCount(row.count);
    const float3 origin = rf.base + float3(rf.countX + float(digits) * kAdvance * 0.5f, 3.5f, 1.0f);
    const float angle =
        (float(k) + 0.5f * float(aoc::hash(k + row.id) & 0xffu) / 255.0f) / float(DAY01_SPARKS) * 2.0f * M_PI_F;
    float3 pos = origin + float3(cos(angle), sin(angle), 0.3f) * aoc::easeOutCubic(t) * 10.0f;

    pos.y -= 5.0f * t * t;
    return glyphInst(pos, 1.1f * (1.0f - t), aoc::idColor(k * 31u + row.id * 7u), rf.alpha);
}

AoCInstance rowElementInst(uint i, uint e, Day01Row row, RowFrame rf, constant Day01VizParams& p) {
    if (e < kIDEnd) {
        return rowIDInst(e, row, rf, p);
    }

    if (e < kCountEnd) {
        return rowCountInst(e, row, rf);
    }

    if (e < kOldCountEnd) {
        return rowOldCountInst(i, e, row, rf);
    }

    if (e == kBar) {
        return rowBarInst(row, rf, p);
    }

    if (e >= kSparksEnd) {
        const uint li = e - kSparksEnd;
        float3 offset = float3(0.0f);
        const bool ok = p.part == 2 && placePixel(row.place, li / DAY01_GLYPH_PIXELS, li % DAY01_GLYPH_PIXELS, offset);

        return ok ? glyphInst(rf.base + offset, rf.grow, float3(0.42f), rf.alpha) : hiddenInst();
    }

    return rowSparkInst(e, row, rf);
}

}  // namespace

[[kernel]] void day01_instances(constant Day01Row* rows [[buffer(0)]], device AoCInstance* out [[buffer(1)]],
                                constant Day01VizParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint rowElements = DAY01_MAX_ROWS * DAY01_ROW_ELEMENTS;

    if (i >= rowElements + p.boardSize * DAY01_RANK_LABEL_ELEMENTS) {
        return;
    }

    if (i >= rowElements) {
        out[i] = rankLabelInst(i - rowElements, p);
        return;
    }

    const uint r = i / DAY01_ROW_ELEMENTS;

    if (r >= p.rowCount) {
        out[i] = hiddenInst();
        return;
    }

    const Day01Row row = rows[r];

    out[i] = rowElementInst(i, i % DAY01_ROW_ELEMENTS, row, makeRowFrame(row, p), p);
}

// ---------------------------------------------------------------------------------------------
// Mini-map: the whole field, one thread per racer (slot = order of first draw), plus one for the
// bracket around the places the board shows. Places come from the precomputed standings table
// and ease exactly like the board's rows.
// ---------------------------------------------------------------------------------------------

namespace {

/// Place of `slot` after `line`; before its first draw, the place it enters at.
float placeAfter(int line, uint slot, uint firstOccurrence, const device uint* places, const device uint* placeStart,
                 const device uint* field) {
    const uint at = uint(max(line, int(firstOccurrence)));

    return slot < field[at] ? float(places[placeStart[at] + slot]) : 0.0f;
}

AoCInstance minimapBracket(uint slot, float rowHeight, constant Day01MinimapParams& p) {
    const float rows = float(min(p.state.boardSize, p.state.racers));
    const float top = p.bounds.origin.y - p.state.windowTop * rowHeight;
    const float height = rows * rowHeight;
    const float fade = p.state.racers == 0 ? 0.0f : 1.0f - 0.6f * p.motion.highlight;
    AoCInstance inst;

    if (slot == p.state.maxField) {
        inst.position = float3(p.bounds.origin.x + p.bounds.size.x * 0.5f, top - height * 0.5f, -0.6f);
        inst.scale = float3(p.bounds.size.x + 3.0f, height + 0.6f, 0.2f);
        inst.color = float4(1.0f, 1.0f, 1.0f, 0.12f * fade);
    } else {
        const float marker = max(height, 3.0f);
        const float center = clamp(top - height * 0.5f, p.bounds.origin.y - p.bounds.size.y + marker * 0.5f,
                                   p.bounds.origin.y - marker * 0.5f);

        inst.position = float3(p.bounds.origin.x - 2.2f, center, 0.0f);
        inst.scale = float3(1.2f, marker, 1.0f);
        inst.color = float4(kWhite, 0.85f * fade);
    }

    return inst;
}

uint occurrencesUpToLine(uint begin, uint end, uint line, const device uint* occurrenceLines) {
    uint lo = begin;
    uint hi = end;

    while (lo < hi) {
        const uint mid = (lo + hi) / 2;

        if (occurrenceLines[mid] <= line) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    return lo;
}

float easedMinimapPlace(uint slot, uint firstOccurrence, const device uint* places, const device uint* placeStart,
                        const device uint* field, constant Day01MinimapParams& p) {
    const int window = int(ceil(p.motion.overtakeSteps));
    const int first = int(p.state.line) - window;
    float place = placeAfter(first - 1, slot, firstOccurrence, places, placeStart, field);
    float previous = place;

    for (int j = max(first, 0); j <= int(p.state.line); ++j) {
        const float next = placeAfter(j, slot, firstOccurrence, places, placeStart, field);

        place += (next - previous) * smoothstep(0.0f, 1.0f, (p.state.time - float(j)) / p.motion.overtakeSteps);
        previous = next;
    }

    return place;
}

float3 minimapBarColor(float place, constant Day01MinimapParams& p) {
    const bool onBoard =
        place > p.state.windowTop - 0.5f && place < p.state.windowTop + float(p.state.boardSize) - 0.5f;
    const bool answer = p.state.part == 1 ? place < 3.0f : place > float(p.state.racers) - 3.5f;
    float3 color =
        answer || place < 3.0f ? standingsColor(place, p.state.part, p.state.racers) : kField * (onBoard ? 1.0f : 0.6f);

    return color * mix(1.0f, answer ? 1.0f : 0.35f, p.motion.highlight);
}

}  // namespace

[[kernel]] void day01_minimap(const device uint* places [[buffer(0)]], const device uint* placeStart [[buffer(1)]],
                              const device uint* field [[buffer(2)]], const device uint* occurrenceLines [[buffer(3)]],
                              const device uint* occurrenceStart [[buffer(4)]], device AoCInstance* out [[buffer(5)]],
                              constant Day01MinimapParams& p [[buffer(6)]], uint slot [[thread_position_in_grid]]) {
    if (slot > p.state.maxField + 1) {
        return;
    }

    const float rowHeight = p.bounds.size.y / float(max(p.state.maxField, 1u));

    if (slot >= p.state.maxField) {
        out[slot] = minimapBracket(slot, rowHeight, p);
        return;
    }

    if (slot >= p.state.racers) {
        out[slot] = hiddenInst();
        return;
    }

    const uint begin = occurrenceStart[slot];
    const uint lo = occurrencesUpToLine(begin, occurrenceStart[slot + 1], p.state.line, occurrenceLines);
    const uint count = lo - begin;
    const float x = (p.state.time - float(occurrenceLines[lo - 1])) / p.motion.popSteps;
    const bool flashing = x >= 0.0f && x < 1.0f;
    const float place = easedMinimapPlace(slot, occurrenceLines[begin], places, placeStart, field, p);

    const float unit = p.bounds.size.x / float(max(p.state.maxCount, 1u));
    const float grow = flashing ? aoc::easeOutBack(aoc::linear(x, 0.0f, 0.5f)) : 1.0f;
    const float length = max((float(count - 1) + grow) * unit, 0.4f);
    float3 color = minimapBarColor(place, p);
    float z = 0.0f;

    if (flashing) {
        const float f = (1.0f - x) * (1.0f - x);

        color = mix(color, float3(1.0f), f);
        z = 2.0f * f;
    }

    AoCInstance inst;

    inst.position = float3(p.bounds.origin.x + length * 0.5f, p.bounds.origin.y - (place + 0.5f) * rowHeight, z);
    const float thickness = max(rowHeight * 0.85f, 0.06f) + (flashing ? 1.2f * (1.0f - x) : 0.0f);

    inst.scale = float3(length, thickness, 0.6f);
    inst.color = float4(color, 1.0f);
    out[slot] = inst;
}

// ---------------------------------------------------------------------------------------------
// Finale: the three answer IDs lift off their rows and fly to the top as "a x b x c"; the "x"
// signs pop in; the numbers accelerate into each other, squash, and burst; out of the flash the
// product drops in, overshoots and wobbles. Phases are fractions of `progress`.
// ---------------------------------------------------------------------------------------------

static_assert(DAY01_FINALE_ELEMENTS ==
                  (3 * DAY01_ID_DIGITS + 2 + DAY01_PRODUCT_DIGITS) * DAY01_GLYPH_PIXELS + 1 + DAY01_FINALE_SPARKS,
              "DAY01_FINALE_ELEMENTS out of date");

namespace {

constant float kLiftOff = 0.12f;    // IDs leave their rows (staggered)
constant float kArrived = 0.44f;    // all three in the equation
constant float kTimesIn = 0.40f;    // "x" signs pop in until kTimesIn + 0.1
constant float kSmash = 0.56f;      // numbers start accelerating into each other
constant float kImpact = 0.70f;     // they hit: burst, flash, product appears
constant float kProductIn = 0.80f;  // product has popped in
constant float kEquationScale = 1.6f;
constant float kProductScale = 2.6f;

uint digitCount64(ulong value) {
    uint digits = 1;

    for (; value >= 10; value /= 10) {
        ++digits;
    }

    return digits;
}

uint digitAt64(ulong value, uint index, uint digits) {
    for (uint i = index + 1; i < digits; ++i) {
        value /= 10;
    }

    return uint(value % 10);
}

struct FinaleLayout {
    uint digits[3];
    uint start[5];
    float advance;
    float left;
    float squeeze;
    float squashX;
    float stretch;
    float burst;
};

FinaleLayout makeFinaleLayout(constant Day01FinaleParams& p) {
    FinaleLayout lay;

    lay.digits[0] = digitCount(p.ids[0]);
    lay.digits[1] = digitCount(p.ids[1]);
    lay.digits[2] = digitCount(p.ids[2]);
    lay.start[0] = 0;
    lay.start[1] = lay.digits[0] + 1;
    lay.start[2] = lay.digits[0] + 3;
    lay.start[3] = lay.digits[0] + lay.digits[1] + 4;
    lay.start[4] = lay.digits[0] + lay.digits[1] + 6;
    lay.advance = kAdvance * kEquationScale;
    const float chars = float(lay.digits[0] + lay.digits[1] + lay.digits[2] + 6);

    lay.left = p.centerX - (chars * lay.advance - kEquationScale) * 0.5f;
    const float f = p.progress;

    lay.squeeze = 1.0f - pow(aoc::linear(f, kSmash, kImpact), 3.0f);
    const float squash = aoc::linear(f, kImpact - 0.035f, kImpact);

    lay.squashX = 1.0f - 0.5f * squash;
    lay.stretch = 1.0f + 0.4f * squash;
    lay.burst = aoc::linear(f, kImpact, 0.9f);
    return lay;
}

float3 smashTarget(uint slot, uint firstSlot, float span, uint pixel, FinaleLayout lay, constant Day01FinaleParams& p) {
    float3 to = float3(lay.left + float(slot) * lay.advance, p.topY, 0.0f) + glyphOffset(pixel) * kEquationScale;
    const float center = lay.left + (float(firstSlot) + span * 0.5f) * lay.advance - kEquationScale * 0.5f;

    to.x = p.centerX + (center - p.centerX) * lay.squeeze + (to.x - center) * lay.squashX;
    to.y = p.topY + (to.y - p.topY) * lay.stretch;
    return to;
}

AoCInstance applyBurst(uint i, float3 pos, float size, float3 color, float burst) {
    if (burst > 0.0f) {
        pos += burstDirection(i * 2654435761u) * aoc::easeOutCubic(burst) * 34.0f;
        pos.y -= 18.0f * burst * burst;
        size *= 1.0f - burst;
        color = mix(color, aoc::idColor(i), burst);
    }

    return glyphInst(pos, size, color, 1.0f);
}

AoCInstance finaleTokenInst(uint i, uint pixel, FinaleLayout lay, constant Day01FinaleParams& p) {
    const uint k = i / (DAY01_ID_DIGITS * DAY01_GLYPH_PIXELS);
    const uint d = (i / DAY01_GLYPH_PIXELS) % DAY01_ID_DIGITS;

    if (d >= lay.digits[k] || p.progress >= 0.9f || !glyph(digitAt(p.ids[k], d, lay.digits[k]), pixel)) {
        return hiddenInst();
    }

    const float3 from =
        float3(float(p.idDigits - lay.digits[k] + d) * kAdvance, -p.rows[k] * p.rowHeight, 0.0f) + glyphOffset(pixel);
    const float3 to = smashTarget(lay.start[2 * k] + d, lay.start[2 * k], float(lay.digits[k]), pixel, lay, p);
    const float lift = kLiftOff + 0.05f * float(k);
    const float fly = aoc::phase(p.progress, lift, kArrived - 0.1f + 0.05f * float(k));
    float3 pos = mix(from, to, fly);

    pos.z += 10.0f * sin(M_PI_F * fly);
    pos.y += 6.0f * sin(M_PI_F * fly);
    const float3 color = p.part == 1 ? mix(kWhite, medalColor(p.medals[k]), 0.75f) : mix(kWhite, kDarkGray, 0.45f);

    return applyBurst(i, pos, mix(1.0f, kEquationScale, fly), color, lay.burst);
}

AoCInstance finaleTimesInst(uint i, uint xIdx, uint pixel, FinaleLayout lay, constant Day01FinaleParams& p) {
    const float appear = aoc::easeOutBack(aoc::linear(p.progress, kTimesIn, kTimesIn + 0.1f)) *
                         (1.0f - aoc::linear(p.progress, kSmash, kSmash + 0.08f));

    if (!aoc::glyphPixel(uchar('x'), pixel % 5, pixel / 5) || appear <= 0.0f) {
        return hiddenInst();
    }

    const uint slot = lay.start[2 * xIdx + 1];
    const float3 pos = smashTarget(slot, slot, 1.0f, pixel, lay, p);

    return applyBurst(i, pos, kEquationScale * appear, kWhite, lay.burst);
}

AoCInstance finaleProductInst(uint d, uint pixel, constant Day01FinaleParams& p) {
    const ulong product = (ulong(p.productHi) << 32) | ulong(p.productLo);
    const uint total = digitCount64(product);

    if (p.progress < kImpact || d >= total || !glyph(digitAt64(product, d, total), pixel)) {
        return hiddenInst();
    }

    const float f = p.progress;
    const float grow = aoc::easeOutBack(aoc::linear(f, kImpact, kProductIn));
    const float wobble = aoc::springBack(aoc::linear(f, kProductIn, 1.0f));
    const float scale = kProductScale * grow * (1.0f + 0.18f * wobble);
    const float hopAt = kProductIn + 0.012f * float(d);
    const float hop = sin(M_PI_F * aoc::linear(f, hopAt, hopAt + 0.06f));
    const float width = float(total) * kAdvance * scale;
    float3 pos = float3(p.centerX - width * 0.5f + float(d) * kAdvance * scale, p.topY - 3.0f + 3.0f * hop, 0.0f) +
                 glyphOffset(pixel) * scale;

    pos.z += 6.0f * (1.0f - aoc::linear(f, kImpact, 0.9f));
    return glyphInst(pos, scale, mix(float3(1.0f), kGold, aoc::linear(f, kImpact, kProductIn)), 1.0f);
}

AoCInstance finaleFlashInst(constant Day01FinaleParams& p) {
    const float t = aoc::linear(p.progress, kImpact - 0.02f, 0.86f);

    if (t <= 0.0f || t >= 1.0f) {
        return hiddenInst();
    }

    const float grow = aoc::easeOutCubic(t);
    AoCInstance inst;

    inst.position = float3(p.centerX, p.topY + 4.0f, 2.0f);
    inst.scale = float3(10.0f + 90.0f * grow, 6.0f + 30.0f * grow, 0.5f);
    inst.color = float4(1.0f, 0.95f, 0.8f, 0.55f * (1.0f - t));
    return inst;
}

AoCInstance finaleSparkInst(uint k, constant Day01FinaleParams& p) {
    const float t = aoc::linear(p.progress, kImpact, 1.0f);

    if (t <= 0.0f || t >= 1.0f) {
        return hiddenInst();
    }

    const uint h = aoc::hash(k * 977u + 11u);
    const float angle = (float(k) + float(h & 0xffu) / 255.0f) / float(DAY01_FINALE_SPARKS) * 2.0f * M_PI_F;
    const float reach = 26.0f + 14.0f * float((h >> 8) & 0xffu) / 255.0f;
    float3 pos = float3(p.centerX, p.topY + 4.0f, 3.0f) +
                 float3(cos(angle), 0.6f * sin(angle), 0.4f) * aoc::easeOutCubic(t) * reach;

    pos.y -= 14.0f * t * t;
    return glyphInst(pos, 1.6f * (1.0f - t), aoc::idColor(k * 13u + 5u), 1.0f);
}

}  // namespace

[[kernel]] void day01_finale(device AoCInstance* out [[buffer(0)]], constant Day01FinaleParams& p [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= DAY01_FINALE_ELEMENTS) {
        return;
    }

    if (p.progress < kLiftOff) {
        out[i] = hiddenInst();
        return;
    }

    const FinaleLayout lay = makeFinaleLayout(p);
    const uint tokenEnd = 3 * DAY01_ID_DIGITS * DAY01_GLYPH_PIXELS;
    const uint timesEnd = tokenEnd + 2 * DAY01_GLYPH_PIXELS;
    const uint productEnd = timesEnd + DAY01_PRODUCT_DIGITS * DAY01_GLYPH_PIXELS;
    const uint pixel = i % DAY01_GLYPH_PIXELS;

    if (i < tokenEnd) {
        out[i] = finaleTokenInst(i, pixel, lay, p);
    } else if (i < timesEnd) {
        out[i] = finaleTimesInst(i, (i - tokenEnd) / DAY01_GLYPH_PIXELS, pixel, lay, p);
    } else if (i < productEnd) {
        out[i] = finaleProductInst((i - timesEnd) / DAY01_GLYPH_PIXELS, pixel, p);
    } else if (i == productEnd) {
        out[i] = finaleFlashInst(p);
    } else {
        out[i] = finaleSparkInst(i - productEnd - 1, p);
    }
}
