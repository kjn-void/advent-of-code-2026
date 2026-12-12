#ifndef DAY04_PERIOD_H
#define DAY04_PERIOD_H

#include <metal_stdlib>

namespace day04 {

/// Position `i` uses printer instruction `i % period`. Walk back by whole periods, skipping
/// unreadable colors. Comparing consecutive readable colors checks every use of that instruction.
inline bool clashesAt(const device uchar* colors, uint i, uint period) {
    constexpr uchar kUnreadable = 0;  // `?`
    const uchar color = colors[i];

    if (color == kUnreadable) {
        return false;
    }

    while (i >= period) {
        i -= period;

        if (colors[i] != kUnreadable) {
            return colors[i] != color;
        }
    }

    return false;
}

/// The first position that disagrees with an earlier one, or `length` if the period fits.
inline uint firstClash(const device uchar* colors, uint length, uint period) {
    for (uint i = period; i < length; ++i) {
        if (clashesAt(colors, i, period)) {
            return i;
        }
    }

    return length;
}

}  // namespace day04

#endif  // DAY04_PERIOD_H
