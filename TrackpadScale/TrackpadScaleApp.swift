import SwiftUI

@main
struct TrackpadScaleApp: App {
    var body: some Scene {
        Window("TrackpadScale", id: "main") {
            ContentView()
        }
        .defaultPosition(.center)
        .windowResizability(.contentSize)
        .windowStyle(.hiddenTitleBar)
    }
}
