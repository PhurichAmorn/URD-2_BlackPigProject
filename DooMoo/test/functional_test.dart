import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:flutter_svg/flutter_svg.dart';
import 'app_font.dart';
import 'package:DooMoo/pages/details.dart';
import 'package:DooMoo/models/detection_result.dart';
import 'package:DooMoo/utils/camera_metadata.dart';
import 'package:DooMoo/utils/config.dart';
import 'package:DooMoo/components/DetailsPage/PigImageWithOverlay.dart';
import 'package:DooMoo/components/DetailsPage/CameraMetadataInfo.dart';

// ── Navigator observer ────────────────────────────────────────────────────────

class _ReplaceObserver extends NavigatorObserver {
  final VoidCallback onReplace;
  _ReplaceObserver({required this.onReplace});

  @override
  void didReplace({Route? newRoute, Route? oldRoute}) {
    onReplace();
    super.didReplace(newRoute: newRoute, oldRoute: oldRoute);
  }
}

// ── Fixtures ──────────────────────────────────────────────────────────────────

// Camera: sensorWidth=6.17mm, sensorHeight=4.55mm, focalLength=4.25mm, 1000×1000px
final _meta = CameraMetadata(
  sensorWidth: 6.17,
  sensorHeight: 4.55,
  focalLength: 4.25,
  imageWidth: 1000,
  imageHeight: 1000,
);

// Pig with a 50×50 fully-filled mask inside a 400×400 bounding box.
// PCA on the square boundary gives: length = widthTop = widthMiddle = widthBottom = 392 px.
// Each dimension = 494.38 mm per metre of distance, so weight = -21.954 + 81.52 × d(m):
//   0.4 m → 10.7 กก.   0.5 m → 18.8 กก.   1.0 m → 59.6 kg raw, shown capped at 30.0 กก.
DetectionResult _makeResult({int count = 1}) => DetectionResult(
      imageWidth: 1000,
      imageHeight: 1000,
      detections: List.generate(count, (i) {
        final offset = i * 50.0;
        return PigDetection(
          boundingBox: Rect.fromLTRB(100 + offset, 100, 500 + offset, 500),
          confidence: 0.9 - i * 0.05,
          classId: 0,
          mask: List.generate(50, (_) => List.generate(50, (_) => 1.0)),
          maskRect: Rect.fromLTRB(100 + offset, 100, 500 + offset, 500),
        );
      }),
    );

// ── Helpers ───────────────────────────────────────────────────────────────────

Future<void> _pumpDetails(
  WidgetTester tester, {
  DetectionResult? result,
}) async {
  // Redmi Note 14 screen (≈393×873 logical).
  tester.view.physicalSize = const Size(1080, 2400);
  tester.view.devicePixelRatio = 2.75;
  addTearDown(tester.view.resetPhysicalSize);
  addTearDown(tester.view.resetDevicePixelRatio);

  await tester.pumpWidget(
    MaterialApp(
      theme: ThemeData(fontFamily: appFontFamily),
      home: DetailsPage(
        imagePath: 'test_assets/pig.jpg',
        cameraMetadata: _meta,
        detectionResult: result ?? _makeResult(),
      ),
    ),
  );
  await tester.pump(const Duration(milliseconds: 100));
  await tester.pump();
}

Future<void> _selectPig(WidgetTester tester, int index) async {
  final overlay = tester.widget<PigImageWithOverlay>(
    find.byType(PigImageWithOverlay),
  );
  overlay.onPigSelected?.call(index);
  await tester.pump();
  await tester.pump(const Duration(milliseconds: 300));
}

Future<void> _calculate(WidgetTester tester, String distance) async {
  await tester.enterText(find.byType(TextField), distance);
  final btn = find.text('คำนวณ');
  await tester.ensureVisible(btn);
  await tester.tap(btn, warnIfMissed: false);
  await tester.pump();
}

String? _weightText(WidgetTester tester) {
  for (final w in tester.widgetList<Text>(find.byType(Text))) {
    if (w.data?.startsWith('น้ำหนัก:') ?? false) return w.data;
  }
  return null;
}

double? _parseWeight(String? text) {
  if (text == null) return null;
  final m = RegExp(r'น้ำหนัก: (\d+\.?\d*) กก\.').firstMatch(text);
  return m == null ? null : double.tryParse(m.group(1)!);
}

// ── Tests ─────────────────────────────────────────────────────────────────────

void main() {
  setUpAll(loadAppFont);

  setUp(() => AppConfig.debugMode = false);
  tearDown(() => AppConfig.debugMode = false);

  // ── 1. Weight calculation pipeline ─────────────────────────────────────────

  group('functional: weight calculation pipeline', () {
    testWidgets(
      'when pig selected and no distance entered then weight shows dash',
      (tester) async {
        await _pumpDetails(tester);
        await _selectPig(tester, 0);

        expect(find.text('น้ำหนัก: -'), findsOneWidget);
      },
    );

    testWidgets(
      'when valid distance entered then weight shown in กก. format with positive value',
      (tester) async {
        await _pumpDetails(tester);
        await _selectPig(tester, 0);
        await _calculate(tester, '0.5');

        final text = _weightText(tester);
        expect(text, isNotNull);
        expect(text, matches(RegExp(r'น้ำหนัก: \d+\.?\d* กก\.')));
        final kg = _parseWeight(text);
        expect(kg, isNotNull);
        expect(kg! > 0, isTrue);
      },
    );

    testWidgets(
      'when distance is 0.5 m then weight matches pinhole model calculation',
      (tester) async {
        // Precomputed: all dims 392 px → 247.19 mm each at 0.5 m → 18.8 กก.
        await _pumpDetails(tester);
        await _selectPig(tester, 0);
        await _calculate(tester, '0.5');

        expect(_weightText(tester), 'น้ำหนัก: 18.8 กก.');
      },
    );

    testWidgets(
      'when distance increases then weight is larger and updates',
      (tester) async {
        await _pumpDetails(tester);
        await _selectPig(tester, 0);

        await _calculate(tester, '0.4');
        final w1 = _parseWeight(_weightText(tester));

        await _calculate(tester, '0.5');
        final w2 = _parseWeight(_weightText(tester));

        expect(w1, isNotNull);
        expect(w2, isNotNull);
        expect(w2! > w1!, isTrue);
        expect(_weightText(tester), 'น้ำหนัก: 18.8 กก.');
      },
    );

    testWidgets(
      'when distance input is replaced then weight reflects the latest value',
      (tester) async {
        await _pumpDetails(tester);
        await _selectPig(tester, 0);

        await _calculate(tester, '0.4');
        final before = _weightText(tester);

        await _calculate(tester, '0.5');
        final after = _weightText(tester);

        expect(before, isNot(equals(after)));
        expect(after, 'น้ำหนัก: 18.8 กก.');
      },
    );
  });

  group('functional: weight display cap', () {
    testWidgets('when computed weight exceeds 30 kg then display is capped', (
      tester,
    ) async {
      // 1.0 m → 59.6 kg raw; the app caps the displayed weight at 30.0 กก.
      await _pumpDetails(tester);
      await _selectPig(tester, 0);
      await _calculate(tester, '1.0');

      expect(_weightText(tester), 'น้ำหนัก: 30.0 กก.');
    });
  });

  // ── 2. Distance input error recovery ───────────────────────────────────────

  group('functional: distance input error recovery', () {
    testWidgets(
      'when invalid text entered then corrected then error clears and weight shown',
      (tester) async {
        await _pumpDetails(tester);
        await _selectPig(tester, 0);

        // Bad input → error visible, no weight
        await _calculate(tester, 'abc');
        expect(find.text('ความสูงไม่ถูกต้อง'), findsOneWidget);
        expect(find.text('น้ำหนัก: -'), findsOneWidget);

        // Fix → error gone, weight shown
        await _calculate(tester, '0.5');
        expect(find.text('ความสูงไม่ถูกต้อง'), findsNothing);
        expect(_weightText(tester), 'น้ำหนัก: 18.8 กก.');
      },
    );

    testWidgets('when negative distance entered then error is shown', (
      tester,
    ) async {
      await _pumpDetails(tester);
      await _selectPig(tester, 0);

      await _calculate(tester, '-1.0');

      expect(find.text('ความสูงไม่ถูกต้อง'), findsOneWidget);
      expect(find.text('น้ำหนัก: -'), findsOneWidget);
    });

    testWidgets('when zero distance entered then error is shown', (
      tester,
    ) async {
      await _pumpDetails(tester);
      await _selectPig(tester, 0);

      await _calculate(tester, '0');

      expect(find.text('ความสูงไม่ถูกต้อง'), findsOneWidget);
      expect(find.text('น้ำหนัก: -'), findsOneWidget);
    });

    testWidgets('when empty field submitted then error is shown not a crash', (
      tester,
    ) async {
      await _pumpDetails(tester);
      await _selectPig(tester, 0);

      await _calculate(tester, '');

      expect(tester.takeException(), isNull);
      expect(find.text('ความสูงไม่ถูกต้อง'), findsOneWidget);
    });
  });

  // ── 3. Debug mode lifecycle ─────────────────────────────────────────────────

  group('functional: debug mode lifecycle', () {
    testWidgets(
      'when title long pressed twice then metadata panel appears then disappears',
      (tester) async {
        AppConfig.debugMode = false;
        await _pumpDetails(tester);

        // Off → panel hidden
        expect(find.byType(CameraMetadataInfo), findsNothing);

        // First long press → on
        await tester.longPress(find.text('รายละเอียด'));
        await tester.pump();
        expect(AppConfig.debugMode, isTrue);
        expect(find.byType(CameraMetadataInfo), findsOneWidget);
        expect(find.byType(SnackBar), findsOneWidget);

        // Second long press → off
        await tester.longPress(find.text('รายละเอียด'));
        await tester.pump();
        expect(AppConfig.debugMode, isFalse);
        expect(find.byType(CameraMetadataInfo), findsNothing);
      },
    );

    testWidgets('when debug mode is on then snackbar text reflects state', (
      tester,
    ) async {
      AppConfig.debugMode = false;
      await _pumpDetails(tester);

      await tester.longPress(find.text('รายละเอียด'));
      await tester.pump();
      expect(find.textContaining('Enabled'), findsOneWidget);

      // Dismiss the first snackbar so the second one appears immediately.
      ScaffoldMessenger.of(
        tester.element(find.byType(Scaffold)),
      ).hideCurrentSnackBar();
      await tester.pump();

      await tester.longPress(find.text('รายละเอียด'));
      await tester.pump();
      expect(find.textContaining('Disabled'), findsOneWidget);
    });
  });

  // ── 4. Navigation: Details → Home ──────────────────────────────────────────

  group('functional: navigation', () {
    testWidgets(
      'when back button tapped from details page then home page shown',
      (tester) async {
        tester.view.physicalSize = const Size(1080, 2400);
        tester.view.devicePixelRatio = 2.75;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        bool didNavigate = false;
        final observer = _ReplaceObserver(onReplace: () => didNavigate = true);

        await tester.pumpWidget(
          MaterialApp(
            theme: ThemeData(fontFamily: appFontFamily),
            home: DetailsPage(
              imagePath: 'test_assets/pig.jpg',
              cameraMetadata: _meta,
              detectionResult: _makeResult(),
            ),
            navigatorObservers: [observer],
          ),
        );
        await tester.pump(const Duration(milliseconds: 100));
        await tester.pump();

        expect(find.text('รายละเอียด'), findsOneWidget);

        // The back button is the GestureDetector around the app bar's arrow icon.
        final backButton = find
            .ancestor(
              of: find.byType(SvgPicture),
              matching: find.byType(GestureDetector),
            )
            .first;
        expect(backButton, findsOneWidget);
        await tester.tap(backButton);
        await tester.pump(); // process tap → pushReplacement fires

        // NavigatorObserver.didReplace fires synchronously on route replacement.
        expect(
          didNavigate,
          isTrue,
          reason: 'Back button should have called Navigator.pushReplacement',
        );

        // Let the route transition finish.
        await tester.pumpAndSettle();

        // DetailsPage title is gone; HomePage title is visible.
        expect(find.text('รายละเอียด'), findsNothing);
        expect(find.text('DooMoo'), findsOneWidget);
      },
    );
  });

  // ── 5. Multi-pig selection cycle ───────────────────────────────────────────

  group('functional: multi-pig selection cycle', () {
    testWidgets(
      'when two pigs exist then selecting each shows correct pig label',
      (tester) async {
        await _pumpDetails(tester, result: _makeResult(count: 2));

        // Initially shows count
        expect(find.textContaining('ตรวจพบหมู: 2 ตัว'), findsOneWidget);

        // Select pig 1
        await _selectPig(tester, 0);
        expect(find.textContaining('หมูตัวที่ 1'), findsOneWidget);
        expect(find.textContaining('หมูตัวที่ 2'), findsNothing);

        // Reset
        await tester.tap(find.text('เลือกตัวอื่น'));
        await tester.pump();
        expect(find.textContaining('ตรวจพบหมู: 2 ตัว'), findsOneWidget);

        // Select pig 2
        await _selectPig(tester, 1);
        expect(find.textContaining('หมูตัวที่ 2'), findsOneWidget);
        expect(find.textContaining('หมูตัวที่ 1'), findsNothing);
      },
    );

    testWidgets(
      'when pig selected with distance then reset then weight panel is gone',
      (tester) async {
        await _pumpDetails(tester);
        await _selectPig(tester, 0);
        await _calculate(tester, '1.0');

        // Weight is visible
        expect(_weightText(tester), isNotNull);

        // Reset clears selection → weight panel gone
        await tester.tap(find.text('เลือกตัวอื่น'));
        await tester.pump();

        expect(find.textContaining('น้ำหนัก:'), findsNothing);
      },
    );

    testWidgets('when three pigs detected then count label shows 3', (
      tester,
    ) async {
      await _pumpDetails(tester, result: _makeResult(count: 3));

      expect(find.textContaining('ตรวจพบหมู: 3 ตัว'), findsOneWidget);
    });
  });
}
