import Foundation

/// Raw value is a String — compatible with @AppStorage.
enum WeightUnit: String, CaseIterable, Identifiable {
    case grams  = "g"
    case ounces = "oz"
    case pounds = "lbs"

    var id: String { rawValue }

    var label: String {
        switch self {
        case .grams:   return "grams"
        case .ounces:  return "ounces"
        case .pounds:  return "pounds"
        }
    }
}

struct WeightCalculator {
    /// Calibration constant: 1.0 pressure maps to this many grams.
    /// Adjust here to recalibrate without touching conversion logic.
    static let maxGrams: Float = 500.0

    static func convert(_ pressure: Float, to unit: WeightUnit) -> Float {
        let grams = pressure * maxGrams
        switch unit {
        case .grams:   return grams
        case .ounces:  return grams / 28.3495
        case .pounds:  return grams / 453.592
        }
    }
}
