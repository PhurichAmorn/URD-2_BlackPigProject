# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**DooMoo** (BlackPig) is a Flutter mobile application for capturing and analyzing pig images. It runs on-device YOLOv8 pig detection + RF-DETR segmentation (both ONNX), extracts camera metadata (EXIF + native hardware info), converts pixel measurements to real-world sizes, and estimates pig weight using a regression model. The app targets Android and iOS primarily.

## Common Commands

```bash
# Install dependencies
flutter pub get

# Run on connected device (dev flavor — shows debug features)
flutter run --flavor dev --dart-define=APP_FLAVOR=dev

# Run production flavor (clean UI, debug features hidden in release)
flutter run --flavor prod --dart-define=APP_FLAVOR=prod

# Run tests
flutter test

# Run a single test file
flutter test test/weight_calculation_test.dart

# Static analysis / lint
flutter analyze

# Build release APK (prod flavor)
flutter clean && flutter build apk --release --flavor prod --dart-define=APP_FLAVOR=prod
# Output: build/app/outputs/flutter-apk/app-prod-release.apk

# Build Android App Bundle (for Play Store)
flutter clean && flutter build appbundle --release --flavor prod --dart-define=APP_FLAVOR=prod
# Output: build/app/outputs/bundle/prodRelease/app-prod-release.aab
```

See `README.md` for the full flavor/build matrix.

## Architecture

### Navigation Flow

```
MyApp
└── HomePage
    ├── Camera button → CameraPage → DetailsPage
    └── Upload button → image_picker → DetailsPage
```

`CameraPage` uses `image_picker` to capture a photo, then extracts `CameraMetadata` and runs YOLOv8 detection before navigating to `DetailsPage`. RF-DETR segmentation runs lazily on `DetailsPage` when the user taps a detected pig. The Upload path skips `CameraPage` and calls the metadata extractor + YOLO detector directly on the picked file.

### Key Directories

- `lib/pages/` — Full-screen routes: `home.dart`, `camera.dart`, `details.dart`
- `lib/components/` — Widget components scoped by page (`HomePage/`, `DetailsPage/`)
- `lib/services/` — `yolo_detector.dart` (YOLOv8 ONNX detection), `pig_detector.dart` (RF-DETR ONNX segmentation)
- `lib/models/` — `detection_result.dart` (PigDetection, DetectionResult)
- `lib/utils/` — `camera_metadata.dart` (EXIF + platform channel), `pig_measurements.dart` (PCA-based length/width extraction from mask), `pig_math.dart` (pinhole-camera conversions + weight regression), `coordinate_utils.dart` (YOLO box → image pixels), `image_preprocessing.dart`, `responsive.dart`, `config.dart` (`AppConfig`), `flavor.dart` (`Flavor`)

### Pig Detection Pipeline

Two-stage pipeline:

**Stage 1 — YOLOv8** (`YoloDetector` in `lib/services/yolo_detector.dart`):
1. Loads ONNX model: `assets/models/yolov8_pig.onnx`
2. Runs inference on full image → bounding boxes with confidence
3. Filters by confidence (0.5), returns `List<PigDetection>` with bounding boxes (no masks)

**Stage 2 — RF-DETR** (`PigDetector` in `lib/services/pig_detector.dart`):
1. Runs lazily when user taps a pig on `DetailsPage`
2. Loads ONNX model: `assets/models/rf_detr_pig.onnx` (input: `[1, 3, 432, 432]`)
3. Crops image to YOLO's bounding box (with 10% padding)
4. Preprocesses: resize to 432x432, normalize with ImageNet stats, NCHW format
5. Runs inference → outputs: bounding boxes, class logits, segmentation masks
6. Postprocesses: filter by confidence (0.5), extracts segmentation mask
7. Returns `PigDetection` with mask attached

### Size Calculation & Weight Estimation Pipeline

`PigInfo` (in `lib/components/DetailsPage/PigInfo.dart`) is a StatefulWidget that:
1. User selects a detected pig by tapping its bounding box
2. `PigMeasurements.fromMask` (`lib/utils/pig_measurements.dart`) runs PCA on the segmentation mask edge pixels to get body length plus **distinct** chest/abdominal/hip widths (measured at fixed fractions along the main axis). If no mask is available yet (YOLO-only detection), all three widths fall back to the bounding-box height.
3. User inputs camera-to-pig distance in **meters** — this is a manual text field; see "Height/distance input" below.
4. Converts pixel measurements to real-world size via the pinhole camera model (`PigMath.pixelToMm`), using EXIF/Camera2 focal length + sensor size + the distance value.
5. Estimates weight (`PigMath.estimateWeightKg`):
   ```
   Weight(kg) = -21.95431 + 0.31079(Body Length cm) + 0.43166(Chest Width cm)
              + 0.47990(Abdominal Width cm) + 0.42656(Hip Width cm)
   ```

#### Height/distance input

Manual entry is the shipped, user-facing path. There is also a geometric auto-estimate (`PigMath.estimateHeightGeometric` + `_autoEstimateHeight` in `PigInfo.dart`) that back-solves distance from the pinhole formula using a fixed average pig length/chest reference (not breed-specific). **This auto-estimate is folded for now** — it's gated behind `AppConfig.debugMode` (dev flavor / debug builds only, see below) and is not exposed to end users. Don't build on top of it or promote it to prod without an explicit decision to un-fold it.

### App Flavors & Debug Gating

The app uses Flutter flavors (`lib/utils/flavor.dart`, set via `--dart-define=APP_FLAVOR=dev|prod`) plus `AppConfig.debugMode` (`lib/utils/config.dart`, true when `kDebugMode || Flavor.isDev`) to gate developer-only UI: camera metadata panel, PCA overlay, the auto height-estimate button, etc.
- **Dev flavor**: debug features visible by default, even in release builds — used for internal testing.
- **Prod flavor**: debug features hidden in release builds, visible only under `flutter run` (debug build).
- Debug features can also be toggled at runtime by long-pressing the "รายละเอียด" title on `DetailsPage`.

### Camera Metadata Pipeline

`CameraMetadataExtractor.extractFromImage(filePath)` (in `lib/utils/camera_metadata.dart`):
1. Decodes the image to get pixel dimensions
2. Parses EXIF tags (focal length, f-number, ISO, sensor dimensions)
3. Falls back to native platform channel `"camera_info"` for hardware sensor size
   - Android: `android/app/src/main/kotlin/com/example/blackpig/MainActivity.kt` (Camera2 API `SENSOR_INFO_PHYSICAL_SIZE`)
   - iOS: `ios/Runner/AppDelegate.swift` (AVFoundation) — currently returns a stubbed `0.0` for sensor width/height, real lookup not implemented
4. Returns a `CameraMetadata` object passed via route arguments to `DetailsPage`

`CameraMetadataCache` persists hardware metadata to the app documents directory to avoid repeated native calls.

### Responsive Design

All sizes go through `ResponsiveUtils` (`lib/utils/responsive.dart`), which scales dimensions as a percentage of screen width/height relative to a 375 px base (iPhone 6/7/8). Use `ResponsiveUtils.wp(x)` / `ResponsiveUtils.hp(x)` for widths/heights.

### State Management

No external state management library. Pages use minimal `StatefulWidget`. Data is passed directly as constructor arguments through `Navigator.push`.

## Tech Stack

| Area | Library |
|---|---|
| Image pick / camera | `image_picker ^1.2.0` |
| EXIF parsing | `exif ^3.3.0` |
| ONNX inference | `onnxruntime_v2 ^1.23.2+2` |
| Image processing | `image ^4.3.0` |
| SVG rendering | `flutter_svg ^2.2.0` |
| File paths | `path_provider ^2.1.2` |
| Fonts | DB HelvethaicaMon X (Thai) |

## Current Limitations

- Distance/height is manually entered by the user; the on-device geometric auto-estimate exists but is deliberately folded (debug-only, not launched — see "Height/distance input" above).
- Depth Pro 2 test hook (debug-only, `lib/services/depth_pro_service.dart`): median metric depth inside the RF-DETR mask, EXIF 35mm focal. B 768×576 is bundled (`assets/models/depthpro2-b_768x576.onnx`, 386 MB, research-only license), copied to app storage on first use. Other sizes: export with `../depth/depth_pro_2/export_depth_pro_2.py` and `adb push` to `Android/data/<appId>/files/depth_models/` (name must end `_<H>x<W>.onnx`).
- iOS sensor physical size returns `0.0` (AVFoundation lookup incomplete).
- Chest/abdominal/hip widths are PCA-derived when a segmentation mask is present; without one (YOLO-only detection) they all fall back to the same bounding-box height value.
