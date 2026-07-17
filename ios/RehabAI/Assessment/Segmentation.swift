import Foundation
enum Segmentation {

    struct Result {
        let descent: Range<Int>
        let bottom: ClosedRange<Int>
        let ascent: Range<Int>
        let iMin: Int
        let vMin: Double
        let smoothed: [Double]
    }

    static func nanMovingAvg(_ x: [Double], win: Int = 7) -> [Double] {
        let n = x.count
        let h = win / 2
        var out = [Double](repeating: .nan, count: n)
        for i in 0..<n {
            let lo = max(0, i - h)
            let hi = min(n, i + h + 1)
            var sum = 0.0
            var count = 0
            for j in lo..<hi where !x[j].isNaN {
                sum += x[j]
                count += 1
            }
            if count > 0 { out[i] = sum / Double(count) }
        }
        return out
    }

    static func segment(kneeMean: [Double], bottomBand: Double = 5.0, win: Int = 7) -> Result? {
        let s = nanMovingAvg(kneeMean, win: win)
        guard s.contains(where: { !$0.isNaN }) else { return nil }

        var iMin = -1
        var vMin = Double.infinity
        for (i, v) in s.enumerated() where !v.isNaN && v < vMin {
            vMin = v
            iMin = i
        }
        guard iMin >= 0 else { return nil }

        var bot: [Int] = []
        for (i, v) in s.enumerated() where !v.isNaN && v <= vMin + bottomBand {
            bot.append(i)
        }
        guard let b0 = bot.min(), let b1 = bot.max() else { return nil }

        return Result(
            descent: 0..<b0,
            bottom: b0...b1,
            ascent: (b1 + 1)..<s.count,
            iMin: iMin,
            vMin: vMin,
            smoothed: s
        )
    }
}
