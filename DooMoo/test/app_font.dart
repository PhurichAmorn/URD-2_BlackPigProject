import 'dart:io';

import 'package:flutter/services.dart';

/// The app's Thai font (see main.dart theme). Widget tests otherwise render text
/// with a square-glyph test font that makes Thai far wider than on a phone.
const appFontFamily = 'DB HelvethaicaMon X';

Future<void> loadAppFont() async {
  final loader = FontLoader(appFontFamily);
  for (final f in [
    'fonts/DB HelvethaicaMon X.ttf',
    'fonts/DB HelvethaicaMon X Med.ttf',
    'fonts/DB HelvethaicaMon X Bd v3.2.ttf',
  ]) {
    loader
        .addFont(Future.value(ByteData.sublistView(File(f).readAsBytesSync())));
  }
  await loader.load();
}
