import SwiftUI

// MARK: - Root

struct ContentView: View {

    @StateObject private var monitor = TrackpadPressureMonitor()
    @AppStorage("selectedUnit") private var selectedUnitRaw: String = WeightUnit.grams.rawValue

    private var unit: WeightUnit { WeightUnit(rawValue: selectedUnitRaw) ?? .grams }
    private var displayValue: Float { WeightCalculator.convert(monitor.pressure, to: unit) }
    private var isMeasuring: Bool { monitor.pressure > 0.01 }

    var body: some View {
        Group {
            if monitor.isForceTouchAvailable {
                ScaleBody(
                    pressure: monitor.pressure,
                    displayValue: displayValue,
                    isMeasuring: isMeasuring,
                    unit: unit,
                    selectedUnitRaw: $selectedUnitRaw
                )
            } else {
                UnsupportedView()
            }
        }
        .frame(width: 300, height: 440)
        .ignoresSafeArea()
        .background { PressureConfigView().frame(width: 0, height: 0) }
    }
}

// MARK: - Scale body

struct ScaleBody: View {
    let pressure: Float
    let displayValue: Float
    let isMeasuring: Bool
    let unit: WeightUnit
    @Binding var selectedUnitRaw: String

    var body: some View {
        VStack(spacing: 0) {
            Spacer(minLength: 20)

            // App label
            Text("SCALE")
                .font(.system(size: 9, weight: .semibold, design: .default))
                .kerning(4)
                .foregroundStyle(.tertiary)

            Spacer(minLength: 16)

            // Dial
            ScaleDial(pressure: pressure)
                .frame(width: 240, height: 130)

            Spacer(minLength: 20)

            // Weight readout
            WeightReadout(
                displayValue: displayValue,
                unit: unit,
                isMeasuring: isMeasuring
            )

            Spacer(minLength: 24)

            // Unit picker
            UnitPicker(selectedUnitRaw: $selectedUnitRaw)
                .padding(.horizontal, 28)
                .padding(.bottom, 24)
                .padding(.top, 8)
        }
    }
}

// MARK: - Dial

struct ScaleDial: View {
    let pressure: Float

    // Arc spans 200° — starts at 190° (left-ish), sweeps clockwise to 350°
    private let startAngle: Double = 190
    private let totalSweep: Double = 160
    private let tickCount   = 20   // 20 segments → 21 ticks
    private let majorEvery  = 5

    var body: some View {
        Canvas { ctx, size in
            let cx = size.width  / 2
            let cy = size.height * 0.92   // dial sits near bottom of frame
            let R: CGFloat = size.width * 0.46

            drawTrack(ctx, cx: cx, cy: cy, R: R)
            drawFill(ctx,  cx: cx, cy: cy, R: R)
            drawTicks(ctx, cx: cx, cy: cy, R: R)
            drawNeedle(ctx, cx: cx, cy: cy, R: R)
            drawPivot(ctx, cx: cx, cy: cy)
        }
        .animation(.spring(response: 0.2, dampingFraction: 0.7), value: pressure)
    }

    private func angle(for frac: Double) -> Double {
        startAngle + totalSweep * frac
    }

    private func point(cx: CGFloat, cy: CGFloat, r: CGFloat, deg: Double) -> CGPoint {
        let rad = deg * .pi / 180
        return CGPoint(x: cx + r * CGFloat(cos(rad)), y: cy + r * CGFloat(sin(rad)))
    }

    private func drawTrack(_ ctx: GraphicsContext, cx: CGFloat, cy: CGFloat, R: CGFloat) {
        var p = Path()
        p.addArc(center: CGPoint(x: cx, y: cy),
                 radius: R,
                 startAngle: .degrees(startAngle),
                 endAngle:   .degrees(startAngle + totalSweep),
                 clockwise:  false)
        ctx.stroke(p, with: .color(.primary.opacity(0.07)),
                   style: StrokeStyle(lineWidth: 10, lineCap: .round))
    }

    private func drawFill(_ ctx: GraphicsContext, cx: CGFloat, cy: CGFloat, R: CGFloat) {
        guard pressure > 0.005 else { return }
        let fillEnd = angle(for: Double(pressure))
        var p = Path()
        p.addArc(center: CGPoint(x: cx, y: cy),
                 radius: R,
                 startAngle: .degrees(startAngle),
                 endAngle:   .degrees(fillEnd),
                 clockwise:  false)
        ctx.stroke(p, with: .color(.primary.opacity(0.75)),
                   style: StrokeStyle(lineWidth: 4, lineCap: .round))
    }

    private func drawTicks(_ ctx: GraphicsContext, cx: CGFloat, cy: CGFloat, R: CGFloat) {
        for i in 0...tickCount {
            let frac    = Double(i) / Double(tickCount)
            let deg     = angle(for: frac)
            let isMajor = i % majorEvery == 0
            let outerR  = R - 14
            let innerR  = outerR - (isMajor ? 11 : 6)
            let a = point(cx: cx, cy: cy, r: outerR, deg: deg)
            let b = point(cx: cx, cy: cy, r: innerR, deg: deg)
            var tick = Path()
            tick.move(to: a)
            tick.addLine(to: b)
            ctx.stroke(tick,
                       with: .color(.primary.opacity(isMajor ? 0.35 : 0.15)),
                       style: StrokeStyle(lineWidth: isMajor ? 1.5 : 0.8, lineCap: .round))
        }
    }

    private func drawNeedle(_ ctx: GraphicsContext, cx: CGFloat, cy: CGFloat, R: CGFloat) {
        let deg = angle(for: Double(pressure))
        let tip  = point(cx: cx, cy: cy, r: R - 20, deg: deg)
        let tail = point(cx: cx, cy: cy, r: -10,     deg: deg)   // tiny tail past pivot
        var p = Path()
        p.move(to: tail)
        p.addLine(to: tip)
        ctx.stroke(p, with: .color(.primary), style: StrokeStyle(lineWidth: 1.5, lineCap: .round))
    }

    private func drawPivot(_ ctx: GraphicsContext, cx: CGFloat, cy: CGFloat) {
        let r: CGFloat = 4
        let rect = CGRect(x: cx - r, y: cy - r, width: r * 2, height: r * 2)
        ctx.fill(Path(ellipseIn: rect), with: .color(.primary))

        // inner white dot
        let ir: CGFloat = 1.5
        let irect = CGRect(x: cx - ir, y: cy - ir, width: ir * 2, height: ir * 2)
        ctx.fill(Path(ellipseIn: irect), with: .color(.white.opacity(0.6)))
    }
}

// MARK: - Weight readout

struct WeightReadout: View {
    let displayValue: Float
    let unit: WeightUnit
    let isMeasuring: Bool

    var body: some View {
        VStack(spacing: 4) {

            // Status dot + label
            HStack(spacing: 5) {
                Circle()
                    .fill(isMeasuring ? Color.primary : Color.primary.opacity(0.2))
                    .frame(width: 5, height: 5)
                    .animation(.easeInOut(duration: 0.2), value: isMeasuring)

                Text(isMeasuring ? "measuring" : "ready")
                    .font(.system(size: 10, weight: .regular))
                    .kerning(1.5)
                    .foregroundStyle(.secondary)
            }

            // Main number
            HStack(alignment: .lastTextBaseline, spacing: 4) {
                Text(String(format: "%.1f", displayValue))
                    .font(.system(size: 72, weight: .ultraLight, design: .default))
                    .foregroundStyle(.primary)
                    .contentTransition(.numericText())
                    .animation(.spring(response: 0.2, dampingFraction: 0.7), value: displayValue)
                    .monospacedDigit()

                Text(unit.rawValue)
                    .font(.system(size: 16, weight: .light))
                    .foregroundStyle(.tertiary)
                    .offset(y: -8)
            }
        }
    }
}

// MARK: - Unit picker

struct UnitPicker: View {
    @Binding var selectedUnitRaw: String

    var body: some View {
        HStack(spacing: 0) {
            ForEach(WeightUnit.allCases) { u in
                let selected = selectedUnitRaw == u.rawValue
                Button {
                    withAnimation(.spring(response: 0.25, dampingFraction: 0.7)) {
                        selectedUnitRaw = u.rawValue
                    }
                } label: {
                    Text(u.rawValue)
                        .font(.system(size: 12, weight: selected ? .medium : .regular))
                        .foregroundStyle(selected ? .primary : .secondary)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 7)
                        .background {
                            if selected {
                                RoundedRectangle(cornerRadius: 7)
                                    .fill(.primary.opacity(0.1))
                            }
                        }
                }
                .buttonStyle(.plain)
            }
        }
        .padding(3)
        .background(
            RoundedRectangle(cornerRadius: 10)
                .fill(.primary.opacity(0.05))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .stroke(.primary.opacity(0.08), lineWidth: 1)
        )
    }
}

// MARK: - Unsupported

struct UnsupportedView: View {
    var body: some View {
        VStack(spacing: 10) {
            Text("Force Touch Required")
                .font(.headline)
                .foregroundStyle(.primary)
            Text("This app requires a Mac with a Force Touch trackpad.")
                .font(.callout)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 40)
        }
    }
}
