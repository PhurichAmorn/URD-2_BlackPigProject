import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'app_font.dart';
import 'package:DooMoo/pages/details.dart';
import 'package:DooMoo/models/detection_result.dart';
import 'package:DooMoo/utils/camera_metadata.dart';
import 'package:DooMoo/utils/config.dart';
import 'package:DooMoo/components/DetailsPage/CameraMetadataInfo.dart';
import 'package:DooMoo/components/DetailsPage/PigImageWithOverlay.dart';

void main() {
  setUpAll(loadAppFont);

  // Test the user-facing (prod) screen. Debug-only rows are tested by toggling
  // debug mode explicitly below.
  setUp(() => AppConfig.debugMode = false);
  tearDown(() => AppConfig.debugMode = false);

  group('test details page ui', () {
    Future<void> setupPage(
      WidgetTester tester, {
      DetectionResult? result,
    }) async {
      // Redmi Note 14 screen (≈393×873 logical); the app scales fonts by
      // screen width, so an unrealistically wide test screen overflows rows.
      tester.view.physicalSize = const Size(1080, 2400);
      tester.view.devicePixelRatio = 2.75;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      final metadata = CameraMetadata(
        sensorWidth: 6.17,
        sensorHeight: 4.55,
        focalLength: 4.25,
        imageWidth: 1000,
        imageHeight: 1000,
      );

      final detectionResult = result ??
          DetectionResult(
            imageWidth: 1000,
            imageHeight: 1000,
            detections: [
              PigDetection(
                boundingBox: const Rect.fromLTRB(100, 100, 500, 500),
                confidence: 0.9,
                classId: 0,
                mask: List.generate(50, (y) => List.generate(50, (x) => 1.0)),
                maskRect: const Rect.fromLTRB(100, 100, 500, 500),
              ),
            ],
          );

      await tester.pumpWidget(
        MaterialApp(
          theme: ThemeData(fontFamily: appFontFamily),
          home: DetailsPage(
            imagePath: 'test_assets/pig.jpg',
            cameraMetadata: metadata,
            detectionResult: detectionResult,
          ),
        ),
      );
      await tester.pump(const Duration(milliseconds: 100));
      await tester.pump();
    }

    testWidgets('where page loads then it displays basic info', (
      WidgetTester tester,
    ) async {
      await setupPage(tester);
      expect(find.text('รายละเอียด'), findsOneWidget);
      expect(find.textContaining('ตรวจพบหมู'), findsWidgets);
    });

    testWidgets('where no pigs are detected then it shows empty state', (
      WidgetTester tester,
    ) async {
      final emptyResult = DetectionResult(
        imageWidth: 1000,
        imageHeight: 1000,
        detections: [],
      );
      await setupPage(tester, result: emptyResult);

      expect(find.textContaining('ไม่พบ'), findsWidgets);
    });

    testWidgets('where title is long pressed then debug mode toggles', (
      WidgetTester tester,
    ) async {
      await setupPage(tester);
      final initialDebugMode = AppConfig.debugMode;

      await tester.longPress(find.text('รายละเอียด'));
      await tester.pump();

      expect(AppConfig.debugMode, !initialDebugMode);
      expect(find.byType(SnackBar), findsOneWidget);

      if (AppConfig.debugMode) {
        expect(find.byType(CameraMetadataInfo), findsOneWidget);
      } else {
        expect(find.byType(CameraMetadataInfo), findsNothing);
      }

      await tester.longPress(find.text('รายละเอียด'));
      await tester.pump();
      expect(AppConfig.debugMode, initialDebugMode);
    });

    testWidgets(
      'where a pig is selected then it shows details and allow reset',
      (WidgetTester tester) async {
        await setupPage(tester);

        final overlay = tester.widget<PigImageWithOverlay>(
          find.byType(PigImageWithOverlay),
        );
        overlay.onPigSelected?.call(0);
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 500));

        expect(find.textContaining('หมูตัวที่ 1'), findsOneWidget);

        final resetButton = find.text('เลือกตัวอื่น');
        await tester.tap(resetButton);
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 500));

        expect(find.textContaining('ตรวจพบหมู: 1 ตัว'), findsOneWidget);
      },
    );

    testWidgets('where multiple pigs exist then it can select different pigs', (
      WidgetTester tester,
    ) async {
      final multipleResult = DetectionResult(
        imageWidth: 1000,
        imageHeight: 1000,
        detections: [
          PigDetection(
            boundingBox: const Rect.fromLTWH(0, 0, 100, 100),
            confidence: 0.9,
            classId: 0,
            mask: List.generate(10, (y) => List.generate(10, (x) => 1.0)),
          ),
          PigDetection(
            boundingBox: const Rect.fromLTWH(200, 200, 100, 100),
            confidence: 0.8,
            classId: 0,
            mask: List.generate(10, (y) => List.generate(10, (x) => 1.0)),
          ),
        ],
      );
      await setupPage(tester, result: multipleResult);

      final overlay = tester.widget<PigImageWithOverlay>(
        find.byType(PigImageWithOverlay),
      );
      overlay.onPigSelected?.call(1);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 500));

      expect(find.textContaining('หมูตัวที่ 2'), findsOneWidget);
    });

    testWidgets('where a distance is entered then weight is calculated', (
      WidgetTester tester,
    ) async {
      await setupPage(tester);

      final overlay = tester.widget<PigImageWithOverlay>(
        find.byType(PigImageWithOverlay),
      );
      overlay.onPigSelected?.call(0);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 500));

      final textField = find.byType(TextField);
      await tester.enterText(textField, '0.5');
      await tester.pump();

      final calcButton = find.text('คำนวณ');
      await tester.ensureVisible(calcButton);
      await tester.tap(calcButton, warnIfMissed: false);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 500));

      expect(find.textContaining('น้ำหนัก:'), findsOneWidget);
      expect(find.textContaining('น้ำหนัก: -'), findsNothing);
    });

    testWidgets('where invalid distance is entered then it shows error', (
      WidgetTester tester,
    ) async {
      await setupPage(tester);

      final overlay = tester.widget<PigImageWithOverlay>(
        find.byType(PigImageWithOverlay),
      );
      overlay.onPigSelected?.call(0);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 500));

      await tester.enterText(find.byType(TextField), 'abc');
      final calcButton = find.text('คำนวณ');
      await tester.ensureVisible(calcButton);
      await tester.tap(calcButton, warnIfMissed: false);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 500));

      expect(find.text('ความสูงไม่ถูกต้อง'), findsOneWidget);
    });

    testWidgets(
      'where pig without mask is selected then it triggers loading state',
      (WidgetTester tester) async {
        final noMaskResult = DetectionResult(
          imageWidth: 1000,
          imageHeight: 1000,
          detections: [
            PigDetection(
              boundingBox: const Rect.fromLTRB(100, 100, 500, 500),
              confidence: 0.9,
              classId: 0,
            ),
          ],
        );
        await setupPage(tester, result: noMaskResult);

        final overlay = tester.widget<PigImageWithOverlay>(
          find.byType(PigImageWithOverlay),
        );

        // Trigger selection
        overlay.onPigSelected?.call(0);

        // Verify loading indicator is shown
        await tester.pump();
        expect(find.text('กำลังวิเคราะห์ส่วนต่าง ๆ...'), findsOneWidget);

        // Target the CircularProgressIndicator that is a sibling of the loading text
        expect(
          find.descendant(
            of: find.ancestor(
              of: find.text('กำลังวิเคราะห์ส่วนต่าง ๆ...'),
              matching: find.byType(Column),
            ),
            matching: find.byType(CircularProgressIndicator),
          ),
          findsOneWidget,
        );

        // No real model in tests: RF-DETR load fails, the page's try/catch
        // logs it and clears the loading overlay.
        await tester.pump(const Duration(seconds: 1));
        await tester.pump();

        // Verify loading indicator is gone
        expect(find.text('กำลังวิเคราะห์ส่วนต่าง ๆ...'), findsNothing);
        expect(find.textContaining('หมูตัวที่ 1'), findsOneWidget);
      },
    );

    testWidgets('where back button is present then it can be tapped', (
      WidgetTester tester,
    ) async {
      await setupPage(tester);
      final backButton = find.byType(GestureDetector).first;
      expect(backButton, findsOneWidget);
      await tester.tap(backButton, warnIfMissed: false);
      await tester.pump();
    });
  });
}
