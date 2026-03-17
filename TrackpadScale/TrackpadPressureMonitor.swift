import AppKit
import Combine

final class TrackpadPressureMonitor: ObservableObject {

    // MARK: - Published

    @Published private(set) var pressure: Float = 0.0
    @Published private(set) var isForceTouchAvailable: Bool = true

    // MARK: - Private

    private var globalMonitor: Any?
    private var localMonitor: Any?
    private var debounceTimer: Timer?
    private var detectionWorkItem: DispatchWorkItem?
    private var buffer: [Float] = []
    private let bufferCapacity = 5

    // MARK: - Init / deinit

    init() {
        installMonitors()
        scheduleDetection()
    }

    deinit {
        if let m = globalMonitor { NSEvent.removeMonitor(m) }
        if let m = localMonitor  { NSEvent.removeMonitor(m) }
        debounceTimer?.invalidate()
        detectionWorkItem?.cancel()
    }

    // MARK: - Monitors

    private func installMonitors() {
        // Global monitor: fires even when cursor is outside the app window.
        // This is the key fix — objects placed on the trackpad move the cursor
        // outside the window, so local monitors never fire.
        // Monitors both mouse events (no-click pressure) and .pressure events.
        let mask: NSEvent.EventTypeMask = [.leftMouseDown, .leftMouseDragged, .leftMouseUp, .pressure]

        globalMonitor = NSEvent.addGlobalMonitorForEvents(matching: mask) { [weak self] event in
            guard let self else { return }
            if event.type == .leftMouseUp {
                self.handleRelease()
            } else {
                self.handle(event)
            }
        }

        // Local monitor: fires when cursor is inside the window (normal usage).
        localMonitor = NSEvent.addLocalMonitorForEvents(matching: mask) { [weak self] event in
            guard let self else { return event }
            if event.type == .leftMouseUp {
                self.handleRelease()
            } else {
                self.handle(event)
            }
            return event
        }
    }

    // MARK: - Event handling

    private func handle(_ event: NSEvent) {
        let value = event.pressure
        guard value > 0 else { return }

        // First event cancels the "unsupported hardware" detection timer
        if let workItem = detectionWorkItem {
            workItem.cancel()
            detectionWorkItem = nil
        }

        addSample(value)
        armDebounce()
    }

    private func handleRelease() {
        debounceTimer?.invalidate()
        buffer.removeAll()
        DispatchQueue.main.async { self.pressure = 0.0 }
    }

    // MARK: - Rolling average

    private func addSample(_ value: Float) {
        buffer.append(value)
        if buffer.count > bufferCapacity { buffer.removeFirst() }
        let avg = buffer.reduce(0, +) / Float(buffer.count)
        DispatchQueue.main.async { [weak self] in
            self?.pressure = avg
        }
    }

    // MARK: - Debounce reset

    private func armDebounce() {
        debounceTimer?.invalidate()
        debounceTimer = Timer.scheduledTimer(withTimeInterval: 0.15, repeats: false) { [weak self] _ in
            self?.buffer.removeAll()
            DispatchQueue.main.async { self?.pressure = 0.0 }
        }
    }

    // MARK: - Force Touch detection

    private func scheduleDetection() {
        let item = DispatchWorkItem { [weak self] in
            DispatchQueue.main.async { self?.isForceTouchAvailable = false }
        }
        detectionWorkItem = item
        DispatchQueue.main.asyncAfter(deadline: .now() + 3.0, execute: item)
    }
}
