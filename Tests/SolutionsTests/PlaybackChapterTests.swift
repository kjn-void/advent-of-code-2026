import AoCKit
import AoCRender
import AoCShared
import Testing

@Suite("Playback chapters")
@MainActor
struct PlaybackChapterTests {
    final class ChapterScene: VisualizationScene {
        let instances = GPU.shared.buffer(count: 1, of: AoCInstance.self)
        let instanceCount = 0
        let bounds = SceneBounds(min: .zero, max: SIMD3(1, 1, 1))
        let stepCount = 100
        func chapters(part _: Int) -> [Chapter] {
            [
                Chapter(.intro, start: 0, stepsPerSecond: 10),
                Chapter(.main, start: 20, stepsPerSecond: 100),
                Chapter(.ending, start: 90, stepsPerSecond: 5),
            ]
        }
        func update(_: FrameContext) throws {}
    }

    @Test func speedFollowsChaptersAndOverrides() {
        guard GPU.isAvailable else { return }
        let playback = Playback()
        playback.reset(for: ChapterScene())
        #expect(playback.chapter?.name == .intro)
        #expect(playback.stepsPerSecond == 10)

        playback.advance(by: 2.5)  // 25 steps at the intro's speed: past the main chapter's start
        #expect(playback.chapter?.name == .main)
        #expect(playback.stepsPerSecond == 100)

        playback.stepsPerSecond = 50  // the user's own speed holds until the next chapter
        playback.advance(by: 0.1)
        #expect(playback.stepsPerSecond == 50)
        playback.advance(by: 2)
        #expect(playback.chapter?.name == .ending)
        #expect(playback.stepsPerSecond == 5)

        playback.speedOverrides = [.intro: 30, .main: 200]
        playback.reset(for: ChapterScene())
        #expect(playback.stepsPerSecond == 30)
        playback.advance(by: 1)
        #expect(playback.stepsPerSecond == 200)
    }
}
