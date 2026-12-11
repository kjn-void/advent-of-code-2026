// Visualization pacing shared by the scenes.

/// Maps a part's timeline onto its items (Day 4's barcodes or periods, Day 5's reached numbers).
/// Each segment of items gets its own number of steps per item, so one playback speed shows a slow,
/// readable intro, a fast middle and, if wanted, a slow ending.
struct Pace {
    struct Segment {
        let items: Int
        let stepsPerItem: Double
    }

    let segments: [Segment]

    init(_ segments: [Segment]) {
        self.segments = segments.filter { $0.items > 0 }
    }

    var itemCount: Int { segments.reduce(0) { $0 + $1.items } }
    /// Timeline steps until the last item ends.
    var itemSteps: Double { segments.reduce(0) { $0 + Double($1.items) * $1.stepsPerItem } }

    /// The item at timeline position `time` (in steps) and the progress through it, or nil past the
    /// last item.
    func item(at time: Double) -> (index: Int, progress: Float)? {
        var time = max(time, 0)
        var first = 0

        for segment in segments {
            let span = Double(segment.items) * segment.stepsPerItem

            if time < span {
                let position = time / segment.stepsPerItem
                let index = min(Int(position), segment.items - 1)

                return (first + index, Float(position - Double(index)))
            }

            time -= span
            first += segment.items
        }

        return nil
    }

    /// Timeline steps one item takes.
    func stepsPerItem(_ index: Int) -> Double {
        var first = 0

        for segment in segments {
            if index < first + segment.items {
                return segment.stepsPerItem
            }

            first += segment.items
        }

        return segments.last?.stepsPerItem ?? 1
    }

    /// Timeline position where item `index` starts.
    func start(of index: Int) -> Double {
        var time = 0.0
        var first = 0

        for segment in segments {
            if index < first + segment.items {
                return time + Double(index - first) * segment.stepsPerItem
            }

            time += Double(segment.items) * segment.stepsPerItem
            first += segment.items
        }

        return time
    }
}
