import 'dart:ui';
import 'package:flutter_test/flutter_test.dart';
import 'package:DooMoo/utils/pig_measurements.dart';

void main() {
  group('test PCA measurement', () {
    test(
      'where the mask is a 10x20 rectangle then measurements are correct',
      () {
        final mask = List.generate(
          50,
          (y) => List.generate(
            50,
            (x) => (x >= 15 && x < 25 && y >= 15 && y < 35) ? 1.0 : 0.0,
          ),
        );
        final boundingBox = const Rect.fromLTWH(15, 15, 10, 20);

        final measurements = PigMeasurements.fromMask(mask, boundingBox);

        expect(measurements, isNotNull);
        expect(measurements!.length, closeTo(19.0, 1.0));
        expect(measurements.widthTop, closeTo(9.0, 1.0));
        expect(measurements.widthMiddle, closeTo(9.0, 1.0));
        expect(measurements.widthBottom, closeTo(9.0, 1.0));
      },
    );

    test('where the mask is a single pixel then it returns null', () {
      final mask = List.generate(
        50,
        (y) => List.generate(50, (x) => (x == 25 && y == 25) ? 1.0 : 0.0),
      );
      final boundingBox = const Rect.fromLTWH(20, 20, 10, 10);

      final measurements = PigMeasurements.fromMask(mask, boundingBox);

      expect(measurements, isNull);
    });

    test(
      'where the mask has no pixels above threshold then it returns null',
      () {
        final mask = List.generate(50, (y) => List.generate(50, (x) => 0.0));
        final boundingBox = const Rect.fromLTWH(0, 0, 50, 50);

        final measurements = PigMeasurements.fromMask(mask, boundingBox);

        expect(measurements, isNull);
      },
    );

    test(
      'where the mask is a trapezoid then fracShift affects measurement',
      () {
        final mask = List.generate(50, (y) => List.generate(50, (x) => 0.0));
        for (int y = 10; y <= 30; y++) {
          double widthAtY = 10 + (y - 10) * (10 / 20);
          int startX = (25 - widthAtY / 2).round();
          int endX = (25 + widthAtY / 2).round();
          for (int x = startX; x <= endX; x++) {
            mask[y][x] = 1.0;
          }
        }
        final boundingBox = const Rect.fromLTWH(10, 10, 30, 20);

        final m1 = PigMeasurements.fromMask(mask, boundingBox, fracShift: 0.1);
        final m2 = PigMeasurements.fromMask(mask, boundingBox, fracShift: 0.4);

        expect(m1, isNotNull);
        expect(m2, isNotNull);
        expect(m1!.widthTop, isNot(closeTo(m2!.widthTop, 0.001)));
        expect(m1.widthBottom, isNot(closeTo(m2.widthBottom, 0.001)));
        expect(m1.widthTop, isNot(closeTo(m1.widthBottom, 0.001)));
      },
    );

    test(
      'where the mask is a rotated rectangle then length is calculated correctly',
      () {
        final mask = List.generate(50, (y) => List.generate(50, (x) => 0.0));
        for (int i = 10; i < 30; i++) {
          for (int w = -3; w <= 3; w++) {
            int x = i;
            int y = i + w;
            if (x >= 0 && x < 50 && y >= 0 && y < 50) {
              mask[y][x] = 1.0;
            }
          }
        }
        final boundingBox = const Rect.fromLTWH(10, 10, 30, 30);

        final measurements = PigMeasurements.fromMask(mask, boundingBox);

        expect(measurements, isNotNull);
        expect(measurements!.length, closeTo(30.5, 1.0));
      },
    );

    test('where mask has noise then it still produces stable measurement', () {
      final mask = List.generate(
        50,
        (y) => List.generate(
          50,
          (x) => (x >= 15 && x < 25 && y >= 15 && y < 35) ? 1.0 : 0.0,
        ),
      );
      mask[10][10] = 1.0;
      mask[40][40] = 1.0;
      final boundingBox = const Rect.fromLTRB(15, 15, 25, 35);

      final measurements = PigMeasurements.fromMask(mask, boundingBox);

      expect(measurements, isNotNull);
      expect(measurements!.length, closeTo(20.0, 2.0));
    });
  });
}
