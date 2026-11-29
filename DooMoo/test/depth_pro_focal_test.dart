import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:DooMoo/services/depth_pro_service.dart';

// Reference values from depth_pro_2.load_rgb (Python) on the same photos.
void main() {
  const root = '../../images/';

  Future<void> check(String name, int w, int h, double expected) async {
    final f = File('$root$name');
    if (!f.existsSync()) return markTestSkipped('missing $name');
    final px = await DepthProService.focalFromExif(f.readAsBytesSync(), w, h);
    expect(px, closeTo(expected, 0.5));
  }

  test('Xiaomi Redmi Note 14 EXIF focal',
      () => check('height0.838m.jpg', 3000, 4000, 2773.50));
  test('iPhone 16 EXIF focal',
      () => check('mouse30cm-verticle.jpeg', 4284, 5712, 4290.61));
}
