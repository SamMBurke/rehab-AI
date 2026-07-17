import Foundation

struct RepFeatures {

    static let columns = [
        "standing_knee_deg", "min_knee_deg", "knee_rom_deg",
        "peak_trunk_deg", "trunk_at_bottom_deg", "hip_at_bottom_deg",
        "final_knee_deg", "lockout_deficit_deg",
        "duration_s", "descent_frac", "descent_ascent_ratio",
        "bottom_len_s", "descent_speed_deg_s", "knee_asym_max_deg",
    ]
    static let kneeVisGate = 0.7
    let values: [String: Double]
    subscript(_ name: String) -> Double { values[name] ?? .nan }

    static func build(kneeL: [Double], kneeR: [Double],
                      hipL: [Double], hipR: [Double], trunk: [Double],
                      kneeVisL: [Double], kneeVisR: [Double],
                      fps: Double) -> RepFeatures? {
        let n = kneeL.count
        guard n > 0 else { return nil }

        let kneeMean = (0..<n).map { nanMean([kneeL[$0], kneeR[$0]]) }
        guard let seg = Segmentation.segment(kneeMean: kneeMean) else { return nil }
        let iMin = seg.iMin

        let kneeVisMin = min(nanMean(kneeVisL), nanMean(kneeVisR))
        let asymMeasurable = kneeVisMin >= kneeVisGate

        let standing = nanMean(Array(kneeMean.prefix(5)))
        let vMin = seg.vMin
        let final = nanMean(Array(kneeMean.suffix(5)))
        let nDesc = seg.descent.count
        let nAsc = seg.ascent.count
        let descS = Double(nDesc) / fps

        let hipBottom = nanMean([hipL[iMin], hipR[iMin]])
        let asym = asymMeasurable
            ? nanMax((0..<n).map { abs(kneeL[$0] - kneeR[$0]) })
            : Double.nan

        let v: [String: Double] = [
            "standing_knee_deg": standing,
            "min_knee_deg": vMin,
            "knee_rom_deg": standing - vMin,
            "peak_trunk_deg": nanMax(trunk),
            "trunk_at_bottom_deg": trunk[iMin],
            "hip_at_bottom_deg": hipBottom,
            "final_knee_deg": final,
            "lockout_deficit_deg": standing - final,
            "duration_s": Double(n) / fps,
            "descent_frac": Double(nDesc) / Double(n),
            "descent_ascent_ratio": nAsc > 0 ? Double(nDesc) / Double(nAsc) : .nan,
            "bottom_len_s": Double(seg.bottom.count) / fps,
            "descent_speed_deg_s": descS > 0 ? (standing - vMin) / descS : .nan,
            "knee_asym_max_deg": asym,
        ]
        return RepFeatures(values: v)
    }

    private static func nanMean(_ xs: [Double]) -> Double {
        var sum = 0.0
        var count = 0
        for x in xs where !x.isNaN { sum += x; count += 1 }
        return count > 0 ? sum / Double(count) : .nan
    }

    private static func nanMax(_ xs: [Double]) -> Double {
        var m = -Double.infinity
        var any = false
        for x in xs where !x.isNaN { m = Swift.max(m, x); any = true }
        return any ? m : .nan
    }
}
