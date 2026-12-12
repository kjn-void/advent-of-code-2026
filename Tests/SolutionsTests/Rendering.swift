import AoCKit
import AoCRender
import CoreGraphics
import Foundation
import Testing

extension Renderer {
    /// Sample each part on its own timeline. Compare frames within one run so rendering
    /// differences between Metal devices never need a new reference image.
    func checkFrames(
        _ scene: any VisualizationScene,
        parts: [PuzzlePart] = PuzzlePart.allCases,
        emptyInput: Bool = false,
        width: Int = 64,
        height: Int = 36,
        sourceLocation: SourceLocation = #_sourceLocation,
        positions: (_ steps: Double) -> [Double]
    ) throws {
        // The interactive renderer reports update errors through this callback and keeps drawing.
        onError = { Issue.record($0, sourceLocation: sourceLocation) }
        self.scene = scene
        playback.reset(for: scene, parts: parts)

        for part in parts {
            playback.part = part
            let steps = Double(scene.stepCount(part: part))
            let label = "\(type(of: scene)), part \(part.rawValue)"
            var frames = Set<Data>()

            for position in positions(steps) where position >= 0 {
                playback.position = position
                let caption = scene.caption(step: playback.step, part: part)
                let image = try snapshot(width: width, height: height)

                #expect(
                    image.width == width && image.height == height,
                    sourceLocation: sourceLocation
                )

                // Empty inputs can legitimately show no content and have no timeline.
                guard !emptyInput else {
                    continue
                }

                let context = "\(label), position \(position)"
                let pixels =
                    try #require(image.dataProvider?.data, sourceLocation: sourceLocation) as Data

                #expect(
                    scene.instanceCount > 0 && scene.instanceCount <= scene.instances.count,
                    "Invalid instance count at \(context)",
                    sourceLocation: sourceLocation
                )

                #expect(
                    caption.contains { $0.isLetter },
                    "Missing caption at \(context)",
                    sourceLocation: sourceLocation
                )

                #expect(
                    hasVisibleContent(pixels),
                    "Blank frame at \(context)",
                    sourceLocation: sourceLocation
                )

                frames.insert(pixels)
            }

            if !emptyInput {
                #expect(
                    frames.count > 1,
                    "Animation never changed for \(label)",
                    sourceLocation: sourceLocation
                )
            }
        }
    }

    /// Renderer.snapshot returns tightly packed BGRA pixels. A clear-only frame is a single color.
    private func hasVisibleContent(_ data: Data) -> Bool {
        data.withUnsafeBytes { bytes in
            let pixels = bytes.bindMemory(to: UInt32.self)

            return pixels.contains { $0 != pixels.first }
        }
    }
}
