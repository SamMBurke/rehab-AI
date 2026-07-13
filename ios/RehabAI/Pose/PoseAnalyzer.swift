import Foundation
import simd
import MediaPipeTasksVision

struct PoseAnalyzer {
    let pose: Pose

    init(pose: Pose) {
        self.pose = pose
    }

    var leftElbow: Double? {
        if !pose.isDetected { return nil }

        guard let shoulder = pose.getLandmark(.leftShoulder),
              let elbow = pose.getLandmark(.leftElbow),
              let wrist = pose.getLandmark(.leftWrist) else { return nil }

        let shoulderVector = SIMD3<Double>(Double(shoulder.x), Double(shoulder.y), Double(shoulder.z))
        let elbowVector = SIMD3<Double>(Double(elbow.x), Double(elbow.y), Double(elbow.z))
        let wristVector = SIMD3<Double>(Double(wrist.x), Double(wrist.y), Double(wrist.z))

        let angle = getJointAngle(elbowVector, wristVector, shoulderVector)
        return angle
    }

    var rightElbow: Double? {
        if !pose.isDetected { return nil }

        guard let shoulder = pose.getLandmark(.rightShoulder),
              let elbow = pose.getLandmark(.rightElbow),
              let wrist = pose.getLandmark(.rightWrist) else { return nil }

        let shoulderVector = SIMD3<Double>(Double(shoulder.x), Double(shoulder.y), Double(shoulder.z))
        let elbowVector = SIMD3<Double>(Double(elbow.x), Double(elbow.y), Double(elbow.z))
        let wristVector = SIMD3<Double>(Double(wrist.x), Double(wrist.y), Double(wrist.z))

        let angle = getJointAngle(elbowVector, wristVector, shoulderVector)
        return angle
    }

    var leftShoulder: Double? {
        if !pose.isDetected { return nil }

        guard let shoulder = pose.getLandmark(.leftShoulder),
              let elbow = pose.getLandmark(.leftElbow),
              let hip = pose.getLandmark(.leftHip) else { return nil }

        let shoulderVector = SIMD3<Double>(Double(shoulder.x), Double(shoulder.y), Double(shoulder.z))
        let elbowVector = SIMD3<Double>(Double(elbow.x), Double(elbow.y), Double(elbow.z))
        let hipVector = SIMD3<Double>(Double(hip.x), Double(hip.y), Double(hip.z))

        let angle = getJointAngle(shoulderVector, elbowVector, hipVector)
        return angle
    }

    var rightShoulder: Double? {
        if !pose.isDetected { return nil }

        guard let shoulder = pose.getLandmark(.rightShoulder),
              let elbow = pose.getLandmark(.rightElbow),
              let hip = pose.getLandmark(.rightHip) else { return nil }

        let shoulderVector = SIMD3<Double>(Double(shoulder.x), Double(shoulder.y), Double(shoulder.z))
        let elbowVector = SIMD3<Double>(Double(elbow.x), Double(elbow.y), Double(elbow.z))
        let hipVector = SIMD3<Double>(Double(hip.x), Double(hip.y), Double(hip.z))

        let angle = getJointAngle(shoulderVector, elbowVector, hipVector)
        return angle
    }

    // all leg angles including joint angles that involve the knee, hip and ankle landmarks
    var leftHip: Double? {
        if !pose.isDetected { return nil }

        guard let hip = pose.getLandmark(.leftHip),
              let knee = pose.getLandmark(.leftKnee),
              let shoulder = pose.getLandmark(.leftShoulder) else { return nil }

        let hipVector = SIMD3<Double>(Double(hip.x), Double(hip.y), Double(hip.z))
        let kneeVector = SIMD3<Double>(Double(knee.x), Double(knee.y), Double(knee.z))
        let shoulderVector = SIMD3<Double>(Double(shoulder.x), Double(shoulder.y), Double(shoulder.z))

        let angle = getJointAngle(hipVector, kneeVector, shoulderVector)
        return angle
    }

    var rightHip: Double? {
        if !pose.isDetected { return nil }

        guard let hip = pose.getLandmark(.rightHip),
              let knee = pose.getLandmark(.rightKnee),
              let shoulder = pose.getLandmark(.rightShoulder) else { return nil }

        let hipVector = SIMD3<Double>(Double(hip.x), Double(hip.y), Double(hip.z))
        let kneeVector = SIMD3<Double>(Double(knee.x), Double(knee.y), Double(knee.z))
        let shoulderVector = SIMD3<Double>(Double(shoulder.x), Double(shoulder.y), Double(shoulder.z))

        let angle = getJointAngle(hipVector, kneeVector, shoulderVector)
        return angle
    }

    var leftKnee: Double? {
        if !pose.isDetected { return nil }

        guard let hip = pose.getLandmark(.leftHip),
              let knee = pose.getLandmark(.leftKnee),
              let ankle = pose.getLandmark(.leftAnkle) else { return nil }

        let hipVector = SIMD3<Double>(Double(hip.x), Double(hip.y), Double(hip.z))
        let kneeVector = SIMD3<Double>(Double(knee.x), Double(knee.y), Double(knee.z))
        let ankleVector = SIMD3<Double>(Double(ankle.x), Double(ankle.y), Double(ankle.z))

        let angle = getJointAngle(kneeVector, hipVector, ankleVector)
        return angle
    }

    var rightKnee: Double? {
        if !pose.isDetected { return nil }

        guard let hip = pose.getLandmark(.rightHip),
              let knee = pose.getLandmark(.rightKnee),
              let ankle = pose.getLandmark(.rightAnkle) else { return nil }

        let hipVector = SIMD3<Double>(Double(hip.x), Double(hip.y), Double(hip.z))
        let kneeVector = SIMD3<Double>(Double(knee.x), Double(knee.y), Double(knee.z))
        let ankleVector = SIMD3<Double>(Double(ankle.x), Double(ankle.y), Double(ankle.z))

        let angle = getJointAngle(kneeVector, hipVector, ankleVector)
        return angle
    }

    var leftAnkle: Double? {
        if !pose.isDetected { return nil }

        guard let foot = pose.getLandmark(.leftFootIndex),
              let knee = pose.getLandmark(.leftKnee),
              let ankle = pose.getLandmark(.leftAnkle) else { return nil }

        let footVector = SIMD3<Double>(Double(foot.x), Double(foot.y), Double(foot.z))
        let kneeVector = SIMD3<Double>(Double(knee.x), Double(knee.y), Double(knee.z))
        let ankleVector = SIMD3<Double>(Double(ankle.x), Double(ankle.y), Double(ankle.z))

        let angle = getJointAngle(ankleVector, kneeVector, footVector)
        return angle
    }

    var rightAnkle: Double? {
        if !pose.isDetected { return nil }

        guard let foot = pose.getLandmark(.rightFootIndex),
              let knee = pose.getLandmark(.rightKnee),
              let ankle = pose.getLandmark(.rightAnkle) else { return nil }

        let footVector = SIMD3<Double>(Double(foot.x), Double(foot.y), Double(foot.z))
        let kneeVector = SIMD3<Double>(Double(knee.x), Double(knee.y), Double(knee.z))
        let ankleVector = SIMD3<Double>(Double(ankle.x), Double(ankle.y), Double(ankle.z))

        let angle = getJointAngle(ankleVector, kneeVector, footVector)
        return angle
    }

    var trunk: Double? {
        if !pose.isDetected { return nil }

        guard let leftShoulder = pose.getLandmark(.leftShoulder),
              let rightShoulder = pose.getLandmark(.rightShoulder),
              let leftHip = pose.getLandmark(.leftHip),
              let rightHip = pose.getLandmark(.rightHip) else { return nil }

        let midShoulder = (vector(leftShoulder) + vector(rightShoulder)) / 2
        let midHip = (vector(leftHip) + vector(rightHip)) / 2

        let v = midShoulder - midHip
        let up = SIMD3<Double>(0, -1, 0)
        // Michael clamps the cosine here (unlike the arm/leg angles above)
        let cosine = simd_dot(v, up) / simd_length(v)
        let clamped = min(max(cosine, -1.0), 1.0)
        return acos(clamped) * 180.0 / .pi
    }

    private func getJointAngle(_ vertexPoint: SIMD3<Double>, _ endPoint1: SIMD3<Double>, _ endPoint2: SIMD3<Double>) -> Double {
        let ba = endPoint1 - vertexPoint
        let bc = endPoint2 - vertexPoint

        let cosineAngle = simd_dot(ba, bc) / (simd_length(ba) * simd_length(bc))

        let angle = acos(cosineAngle) * 180.0 / .pi
        return angle
    }

    private func vector(_ landmark: Landmark) -> SIMD3<Double> {
        SIMD3<Double>(Double(landmark.x), Double(landmark.y), Double(landmark.z))
    }
}
