import SwiftUI
import AppKit

/// Zero-size NSViewRepresentable that configures continuous Force Touch pressure
/// on the window, so readings happen without requiring a physical click.
struct PressureConfigView: NSViewRepresentable {
    func makeNSView(context: Context) -> NSView {
        let view = NSView()
        view.pressureConfiguration = NSPressureConfiguration(
            pressureBehavior: .primaryDeepDrag
        )
        return view
    }

    func updateNSView(_ nsView: NSView, context: Context) {}
}
