import Foundation
import QuartzCore

final class PerformanceMonitor {
    private let window = 30

    private var frameDeltas: [CFTimeInterval] = []
    private var lastTime: CFTimeInterval?
    private var inferenceSamples: [Double] = []

    func tick() {
        let now = CACurrentMediaTime()
        if let last = lastTime {
            frameDeltas.append(now - last)
            if frameDeltas.count > window { frameDeltas.removeFirst() }
        }
        lastTime = now
    }
    func addInference(ms: Double) {
        inferenceSamples.append(ms)
        if inferenceSamples.count > window { inferenceSamples.removeFirst() }
    }

    var fps: Double {
        guard !frameDeltas.isEmpty else { return 0 }
        let avg = frameDeltas.reduce(0, +) / Double(frameDeltas.count)
        return avg > 0 ? 1.0 / avg : 0
    }

    var inferenceMs: Double {
        guard !inferenceSamples.isEmpty else { return 0 }
        return inferenceSamples.reduce(0, +) / Double(inferenceSamples.count)
    }
}
