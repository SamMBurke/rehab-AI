import Foundation
import AVFoundation
import CoreImage
import QuartzCore

final class VideoPoseRunner: NSObject, ObservableObject, PoseSource {

    @Published var latestPose: Pose?
    @Published var imageSize: CGSize = .zero
    @Published var errorMessage: String?
    @Published var displayImage: CGImage?
    @Published var fps: Double = 0
    @Published var inferenceMs: Double = 0
    @Published var assessment: SquatAssessment?

    private let ciContext = CIContext()
    private let modelType: ModelType
    private let workQueue = DispatchQueue(label: "rehab.video.runner")
    private var isRunning = false
    private let perf = PerformanceMonitor()
    private let classifier = SquatClassifier()
    private var buffer = AngleBuffer()

    private struct AngleBuffer {
        var kneeL: [Double] = [], kneeR: [Double] = []
        var hipL: [Double] = [], hipR: [Double] = []
        var trunk: [Double] = []
        var kneeVisL: [Double] = [], kneeVisR: [Double] = []

        mutating func reset() { self = AngleBuffer() }

        mutating func append(_ pose: Pose?) {
            let a = pose.map(PoseAnalyzer.init(pose:))
            kneeL.append(a?.leftKnee ?? .nan)
            kneeR.append(a?.rightKnee ?? .nan)
            hipL.append(a?.leftHip ?? .nan)
            hipR.append(a?.rightHip ?? .nan)
            trunk.append(a?.trunk ?? .nan)
            kneeVisL.append(pose?.getLandmark(.leftKnee)?.visibility?.doubleValue ?? .nan)
            kneeVisR.append(pose?.getLandmark(.rightKnee)?.visibility?.doubleValue ?? .nan)
        }
    }

    init(modelType: ModelType = .full) {
        self.modelType = modelType
        super.init()
    }

    func start() {}

    func stop() {
        isRunning = false
    }

    func play(url: URL) {
        stop()
        workQueue.async { [weak self] in
            guard let self else { return }
            DispatchQueue.main.async {
                self.errorMessage = nil
                self.imageSize = .zero
                self.displayImage = nil
                self.assessment = nil
            }
            guard let extractor = VideoFrameExtractor(url: url) else {
                DispatchQueue.main.async { self.errorMessage = "Could not read the selected video." }
                return
            }
            let estimator: PoseEstimator
            do {
                estimator = try PoseEstimator(modelType: self.modelType, runningMode: .video)
            } catch {
                DispatchQueue.main.async { self.errorMessage = error.localizedDescription }
                return
            }
            self.isRunning = true
            self.playLoop(extractor: extractor, estimator: estimator)
        }
    }

    private func playLoop(extractor: VideoFrameExtractor, estimator: PoseEstimator) {
        // MediaPipe vide mode wants timestamps that always go up. but every time
        // we loop the clip the timestamps restart at 0, which it hates; so keep
        // adding this base offset each loop so they keep climbing.
        var timestampBase = 0
        let frameIntervalMs = Int(1000.0 / Double(max(extractor.nominalFrameRate, 1)))

        while isRunning {
            extractor.rewind()
            buffer.reset()
            var lastClipMs = 0
            var playStart: CFTimeInterval?
            var firstMs: Int?

            while isRunning, let frame = extractor.nextFrame() {
                if firstMs == nil {
                    firstMs = frame.timestampMs
                    playStart = CACurrentMediaTime()
                }
                lastClipMs = frame.timestampMs
                let t0 = CACurrentMediaTime()
                let pose = estimator.detect(videoFrame: frame.sampleBuffer,
                                            timestampMs: timestampBase + frame.timestampMs)
                self.perf.addInference(ms: (CACurrentMediaTime() - t0) * 1000)
                let image = renderFrame(frame.sampleBuffer)
                buffer.append(pose)

                // wait until this frame's scheduled moment (real-time playback)
                let target = playStart! + Double(frame.timestampMs - firstMs!) / 1000.0
                let now = CACurrentMediaTime()
                if target > now { Thread.sleep(forTimeInterval: target - now) }

                self.perf.tick()
                DispatchQueue.main.async {
                    self.latestPose = pose
                    self.fps = self.perf.fps
                    self.inferenceMs = self.perf.inferenceMs
                    if let image { self.displayImage = image }
                }
            }
            if isRunning { assessRep(fps: Double(extractor.nominalFrameRate)) }
            timestampBase += lastClipMs + frameIntervalMs
        }
    }

    private func assessRep(fps: Double) {
        guard let classifier else { return }
        let feats = RepFeatures.build(
            kneeL: buffer.kneeL, kneeR: buffer.kneeR,
            hipL: buffer.hipL, hipR: buffer.hipR, trunk: buffer.trunk,
            kneeVisL: buffer.kneeVisL, kneeVisR: buffer.kneeVisR,
            fps: fps
        )
        let result = feats.map(classifier.assess)
        DispatchQueue.main.async { self.assessment = result }
    }

    private func renderFrame(_ sampleBuffer: CMSampleBuffer) -> CGImage? {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return nil }
        if imageSize == .zero {
            let size = CGSize(width: CVPixelBufferGetWidth(pixelBuffer),
                              height: CVPixelBufferGetHeight(pixelBuffer))
            DispatchQueue.main.async { self.imageSize = size }
        }
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        return ciContext.createCGImage(ciImage, from: ciImage.extent)
    }
}
