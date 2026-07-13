import Foundation

protocol PoseSource: ObservableObject {
    var latestPose: Pose? { get }
    var imageSize: CGSize { get }
    var errorMessage: String? { get }

    // performance stats
    var fps: Double { get }
    var inferenceMs: Double { get }

    func start()
    func stop()
}
