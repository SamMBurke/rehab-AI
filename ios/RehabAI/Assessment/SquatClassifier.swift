import Foundation

private struct SquatModel: Codable {
    let features: [String]
    let medians: [Double]
    let mean: [Double]
    let scale: [Double]
    let coef: [Double]
    let intercept: Double
    let classes: [Int]
    let n_train: Int
}

struct SquatAssessment {
    let isCorrect: Bool
    let probabilityCorrect: Double
    let feedback: [String]
    let features: RepFeatures
}

final class SquatClassifier {

    private let model: SquatModel

    init?(resource: String = "squat_model") {
        guard let url = Bundle.main.url(forResource: resource, withExtension: "json"),
              let data = try? Data(contentsOf: url),
              let model = try? JSONDecoder().decode(SquatModel.self, from: data) else {
            return nil
        }
        self.model = model
    }

    func assess(_ features: RepFeatures) -> SquatAssessment {
        var logit = model.intercept
        var contributions: [String: Double] = [:]

        for (i, name) in model.features.enumerated() {
            var x = features[name]
            if x.isNaN { x = model.medians[i] }
            let z = model.scale[i] != 0 ? (x - model.mean[i]) / model.scale[i] : 0
            let contribution = model.coef[i] * z
            logit += contribution
            contributions[name] = contribution
        }

        let p = 1.0 / (1.0 + exp(-logit))
        let isCorrect = p >= 0.5
        return SquatAssessment(
            isCorrect: isCorrect,
            probabilityCorrect: p,
            feedback: makeFeedback(isCorrect: isCorrect, contributions: contributions),
            features: features
        )
    }

    // TODO: check the feedback one more time & polish it
    private static let groups: [(names: [String], cue: String)] = [
        (["standing_knee_deg", "min_knee_deg", "knee_rom_deg"],
         "Watch your squat depth — aim for thighs about parallel to the floor."),
        (["peak_trunk_deg", "trunk_at_bottom_deg", "hip_at_bottom_deg"],
         "Too much forward lean — keep your chest up and torso more upright."),
        (["final_knee_deg", "lockout_deficit_deg"],
         "Finish each rep — stand all the way up with hips and knees extended."),
        (["duration_s", "descent_frac", "descent_ascent_ratio",
          "bottom_len_s", "descent_speed_deg_s"],
         "Work on tempo — control the descent and keep a steady pace."),
        (["knee_asym_max_deg"],
         "Keep your knees even — both should track in line with your toes."),
    ]

    private func makeFeedback(isCorrect: Bool, contributions: [String: Double]) -> [String] {
        if isCorrect { return ["Good rep — form looks solid."] }

        let ranked = Self.groups
            .map { group -> (cue: String, score: Double) in
                let score = group.names.reduce(0) { $0 + (contributions[$1] ?? 0) }
                return (group.cue, score)
            }
            .filter { $0.score < 0 }
            .sorted { $0.score < $1.score }

        guard !ranked.isEmpty else {
            return ["This rep was flagged — check your depth and posture."]
        }
        return ranked.prefix(2).map { $0.cue }
    }
}
