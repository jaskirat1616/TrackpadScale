<div align="center">
  <img src="TrackpadScale/Assets.xcassets/AppIcon.appiconset/icon_256x256.png" width="160" />
</div>

# TrackpadScale

Turn your Mac's Force Touch trackpad into a digital weighing scale.

Place any object on the trackpad — the needle moves, the number updates live.

---

## Requirements

- Mac with a Force Touch trackpad
- macOS 13.0 or later
- Input Monitoring permission (prompted on first launch)

## Setup

1. Open `TrackpadScale.xcodeproj` in Xcode
2. Press **⌘R** to build and run
3. Grant Input Monitoring permission when prompted
4. Place an object on the trackpad

## Units

Switch between **g**, **oz**, and **lbs** using the picker at the bottom.

## Notes

- Reads force, not true physical weight — calibrated to 0–500g
- App must be open and focused to receive readings
- No data is stored or transmitted

## License

MIT — see [LICENSE](LICENSE)
