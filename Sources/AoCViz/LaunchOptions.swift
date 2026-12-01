import AoCRender
import CoreGraphics

/// Options for opening the window (see the usage in main.swift), e.g. for scripted recordings:
///
///     aoc2026-viz 1 --part 2 --speed main=200 --window 1280x720 --hold 1 --quit-at-end
struct LaunchOptions: Sendable {
    /// Puzzle to select ("e1", "1", "day1", ...).
    var puzzle: String?
    /// Start on the puzzle's worked example instead of the real input.
    var example = false
    /// Part to show first.
    var part = 1
    /// Speeds replacing the scene's own, per chapter (`--speed 200` sets all of them).
    var speeds: [Chapter.Name: Double] = [:]
    /// Window frame size in points (title bar included).
    var windowSize: CGSize?
    /// Seconds to hold the first frame before playing, e.g. to let a recording start.
    var hold: Double = 0
    /// Quit once the first scene has played to the end.
    var quitAtEnd = false

    /// The options this process was started with (validated in main.swift before the app starts).
    static let current = (try? Self(Array(CommandLine.arguments.dropFirst()))) ?? Self()

    init() {}

    init(_ arguments: [String]) throws(VizError) {
        var iterator = arguments.makeIterator()
        func value(_ option: String) throws(VizError) -> String {
            guard let raw = iterator.next() else { throw VizError.usage("\(option) requires a value") }
            return raw
        }
        while let argument = iterator.next() {
            switch argument {
            case "--example": example = true
            case "--quit-at-end": quitAtEnd = true
            case "--part":
                guard let part = Int(try value(argument)), [1, 2].contains(part) else {
                    throw VizError.usage("--part must be 1 or 2")
                }
                self.part = part
            case "--speed": speeds = try Self.speeds(try value(argument))
            case "--window":
                let parts = try value(argument).split(separator: "x").compactMap { Double($0) }
                guard parts.count == 2, parts[0] > 0, parts[1] > 0 else {
                    throw VizError.usage("--window must be WxH in points, e.g. 1280x720")
                }
                windowSize = CGSize(width: parts[0], height: parts[1])
            case "--hold":
                guard let seconds = Double(try value(argument)), seconds >= 0 else {
                    throw VizError.usage("--hold must be a number of seconds")
                }
                hold = seconds
            case let option where option.hasPrefix("-"):
                throw VizError.usage("unknown option \(option)")
            default:
                guard puzzle == nil else { throw VizError.usage("more than one puzzle given (\(argument))") }
                puzzle = argument
            }
        }
    }

    /// "200" (every chapter) or "intro=30,main=200,ending=30".
    private static func speeds(_ spec: String) throws(VizError) -> [Chapter.Name: Double] {
        if let all = Double(spec), all > 0 {
            return Dictionary(uniqueKeysWithValues: Chapter.Name.allCases.map { ($0, all) })
        }
        var speeds: [Chapter.Name: Double] = [:]
        for entry in spec.split(separator: ",") {
            let pair = entry.split(separator: "=", maxSplits: 1)
            guard pair.count == 2, let name = Chapter.Name(rawValue: String(pair[0])),
                let speed = Double(pair[1]), speed > 0
            else {
                let names = Chapter.Name.allCases.map(\.rawValue).joined(separator: ", ")
                throw VizError.usage("--speed must be a number or name=speed,... with names \(names)")
            }
            speeds[name] = speed
        }
        return speeds
    }
}
