import AoCKit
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
    var part = PuzzlePart.one
    /// Chapter cues: the speed to switch to at each named chapter (`--speed 200` sets all of
    /// them). Without `--speed` the speed set in the window holds for the whole scene.
    var speeds: [Chapter.Name: Double] = [:]
    /// Chapter cues: switch to the scene's own speed at chapters not named in `speeds`.
    var sceneSpeeds = false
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
            guard let raw = iterator.next() else {
                throw VizError.usage("\(option) requires a value")
            }

            return raw
        }

        while let argument = iterator.next() {
            switch argument {
            case "--example": example = true

            case "--quit-at-end": quitAtEnd = true

            case "--part": part = try Self.parsePart(try value(argument))

            case "--speed": (speeds, sceneSpeeds) = try Self.speeds(try value(argument))

            case "--window": windowSize = try Self.parseWindow(try value(argument))

            case "--hold": hold = try Self.parseHold(try value(argument))

            case let option where option.hasPrefix("-"):
                throw VizError.usage("unknown option \(option)")

            default:
                guard puzzle == nil else {
                    throw VizError.usage("more than one puzzle given (\(argument))")
                }

                puzzle = argument
            }
        }
    }

    static func parsePart(_ raw: String?) throws(VizError) -> PuzzlePart {
        guard let raw, let number = Int(raw), let part = PuzzlePart(rawValue: number) else {
            throw VizError.usage("--part must be 1 or 2")
        }

        return part
    }

    private static func parseWindow(_ raw: String) throws(VizError) -> CGSize {
        let rawParts = raw.split(separator: "x", omittingEmptySubsequences: false)

        guard rawParts.count == 2,
            let width = Double(rawParts[0]), width.isFinite, width > 0,
            let height = Double(rawParts[1]), height.isFinite, height > 0
        else {
            throw VizError.usage("--window must be WxH in points, e.g. 1280x720")
        }

        return CGSize(width: width, height: height)
    }

    private static func parseHold(_ raw: String) throws(VizError) -> Double {
        guard let seconds = Double(raw), seconds.isFinite, seconds >= 0 else {
            throw VizError.usage("--hold must be a number of seconds")
        }

        return seconds
    }

    /// "200" (every chapter), "intro=30,main=200,ending=30", "scene" (the scene's own chapter
    /// speeds) or a mix such as "scene,main=300".
    private static func speeds(_ spec: String) throws(VizError) -> ([Chapter.Name: Double], Bool) {
        if let all = Double(spec), all.isFinite, all > 0 {
            return (
                Dictionary(uniqueKeysWithValues: Chapter.Name.allCases.map { ($0, all) }), false
            )
        }

        let entries = spec.split(separator: ",", omittingEmptySubsequences: false)
        var speeds: [Chapter.Name: Double] = [:]
        var scene = false

        for entry in entries {
            if entry == "scene" {
                scene = true
                continue
            }

            let pair = entry.split(separator: "=", maxSplits: 1)

            guard pair.count == 2, let name = Chapter.Name(rawValue: String(pair[0])),
                let speed = Double(pair[1]), speed.isFinite, speed > 0
            else {
                let names = Chapter.Name.allCases.map(\.rawValue).joined(separator: ", ")

                throw VizError.usage(
                    "--speed must be a number, \"scene\" or name=speed,... with names \(names)"
                )
            }

            speeds[name] = speed
        }

        return (speeds, scene)
    }
}
