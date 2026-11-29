import 'dart:io';
import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui';

import 'package:exif/exif.dart';
import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:onnxruntime_v2/onnxruntime_v2.dart';
import 'package:path_provider/path_provider.dart';

/// Debug-only camera-to-pig distance from Depth Pro 2 (Apple, research-only weights).
///
/// B 768×576 is bundled as an asset. On first use it is copied out of the APK to
/// app storage once (ORT needs a real file; avoids holding 386 MB in Dart memory).
/// Extra models can still be pushed for comparison:
///   adb push depthpro2-l_768x576.onnx /sdcard/Android/data/<appId>/files/depth_models/
/// Export with `depth/depth_pro_2/export_depth_pro_2.py`; name must end in `_<H>x<W>.onnx`.
///
/// Output of the ONNX model is focal-normalised inverse depth `inv` (1,1,H,W);
/// metric depth = f_px(model input) / (W * inv).
class DepthProService {
  static final Map<String, OrtSession> _sessions = {};
  static final RegExp _sizeRe = RegExp(r'_(\d+)x(\d+)\.onnx$');
  static const String bundledAsset = 'assets/models/depthpro2-b_768x576.onnx';

  /// Where the bundled model lives once copied out of the APK.
  static Future<File> _bundledFile() async {
    final dir = await getApplicationSupportDirectory();
    return File('${dir.path}/${bundledAsset.split('/').last}');
  }

  static Future<void> _extractBundled(File dest) async {
    final data = await rootBundle.load(bundledAsset);
    final tmp = File('${dest.path}.part');
    await tmp.writeAsBytes(
        data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes),
        flush: true);
    await tmp.rename(dest.path); // atomic: half-written file never looks valid
  }

  /// Folder the user pushes models into.
  static Future<Directory?> modelDir() async {
    final base = await getExternalStorageDirectory();
    if (base == null) return null;
    final dir = Directory('${base.path}/depth_models');
    if (!await dir.exists()) await dir.create(recursive: true);
    return dir;
  }

  /// Bundled model first, then any `.onnx` pushed into [modelDir].
  static Future<List<File>> availableModels() async {
    final bundled = await _bundledFile();
    final dir = await modelDir();
    final pushed = dir == null
        ? <File>[]
        : (dir
            .listSync()
            .whereType<File>()
            .where((f) => _sizeRe.hasMatch(f.path))
            .toList()
          ..sort((a, b) => a.path.compareTo(b.path)));
    return [bundled, ...pushed];
  }

  /// Estimate camera → pig distance (median depth inside the mask).
  ///
  /// [mask] / [maskRect] / [boundingBox] are as in [PigDetection]. Without a mask,
  /// the central half of [boundingBox] is used.
  /// [fallbackFocalPx] is used when the photo has no 35 mm-equivalent EXIF tag.
  static Future<DepthEstimate> estimate({
    required File model,
    required String imagePath,
    required Rect boundingBox,
    List<List<double>>? mask,
    Rect? maskRect,
    double? fallbackFocalPx,
  }) async {
    final total = Stopwatch()..start();
    final m = _sizeRe.firstMatch(model.path)!;
    final hm = int.parse(m.group(1)!), wm = int.parse(m.group(2)!);

    // 1. Session (cached; first load of a big model is slow, so time it separately).
    final loadSw = Stopwatch()..start();
    if (!_sessions.containsKey(model.path) && !await model.exists()) {
      if (model.path != (await _bundledFile()).path) {
        throw StateError('Model file missing: ${model.path}');
      }
      await _extractBundled(model);
    }
    final session = _sessions[model.path] ??=
        OrtSession.fromFile(model, OrtSessionOptions());
    final loadMs = loadSw.elapsedMilliseconds;

    // 2. Decode + resize + normalise off the UI isolate.
    final preSw = Stopwatch()..start();
    final pre = await Isolate.run(() => _preprocess(imagePath, wm, hm));
    final preMs = preSw.elapsedMilliseconds;

    final double? fPx = pre.focalPx ?? fallbackFocalPx;
    if (fPx == null || fPx <= 0) {
      throw StateError(
          'No focal length (EXIF FocalLengthIn35mmFilm or camera metadata)');
    }
    final geo = _Geometry(pre.width, pre.height, wm, hm);

    // 3. Inference.
    final input =
        OrtValueTensor.createTensorWithDataList(pre.tensor, [1, 3, hm, wm]);
    final runOptions = OrtRunOptions();
    final infSw = Stopwatch()..start();
    final outputs = await session.runAsync(runOptions, {'input': input});
    final infMs = infSw.elapsedMilliseconds;
    final inv = outputs![0]!.value as List; // [1][1][hm][wm]
    final invMap = (inv[0] as List)[0] as List;
    input.release();
    runOptions.release();
    for (final o in outputs) {
      o?.release();
    }

    // 4. Depth at every target pixel, then median.
    final fModel = fPx * geo.focalScale;
    final depths = <double>[];
    void addAt(double ox, double oy) {
      final p = geo.toModel(ox, oy);
      final v = ((invMap[p.y] as List)[p.x] as num).toDouble();
      if (v > 0) depths.add(fModel / (wm * v));
    }

    if (mask != null && mask.isNotEmpty) {
      final r = maskRect ??
          Rect.fromLTWH(0, 0, pre.width.toDouble(), pre.height.toDouble());
      final mh = mask.length, mw = mask[0].length;
      for (int y = 0; y < mh; y++) {
        for (int x = 0; x < mw; x++) {
          if (mask[y][x] <= 0.5) continue; // same threshold as PigMeasurements
          addAt(r.left + (x + 0.5) / mw * r.width,
              r.top + (y + 0.5) / mh * r.height);
        }
      }
    }
    final usedMask = depths.isNotEmpty;
    if (!usedMask) {
      final b = boundingBox;
      for (double fy = 0.25; fy <= 0.75; fy += 0.05) {
        for (double fx = 0.25; fx <= 0.75; fx += 0.05) {
          addAt(b.left + fx * b.width, b.top + fy * b.height);
        }
      }
    }
    if (depths.isEmpty) throw StateError('No valid depth inside target region');
    depths.sort();

    return DepthEstimate(
      meters: depths[depths.length ~/ 2],
      modelName: model.uri.pathSegments.last,
      focalPx: fPx,
      focalFromExif: pre.focalPx != null,
      usedMask: usedMask,
      loadMs: loadMs,
      preprocessMs: preMs,
      inferenceMs: infMs,
      totalMs: total.elapsedMilliseconds,
    );
  }

  static Future<_Preprocessed> _preprocess(String path, int wm, int hm) async {
    final bytes = File(path).readAsBytesSync();
    final decoded =
        img.decodeImage(bytes); // bakes EXIF orientation, like the detectors
    if (decoded == null) throw Exception('Failed to decode $path');
    final w = decoded.width, h = decoded.height;
    final geo = _Geometry(w, h, wm, hm);

    // Resize in the image's own orientation, then rotate while filling the tensor.
    final resized = img.copyResize(decoded,
        width: geo.landscape ? hm : wm,
        height: geo.landscape ? wm : hm,
        interpolation: img.Interpolation.linear);

    const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
    final plane = wm * hm;
    final data = Float32List(3 * plane);
    for (int my = 0; my < hm; my++) {
      for (int mx = 0; mx < wm; mx++) {
        final s = geo.landscape ? (x: hm - 1 - my, y: mx) : (x: mx, y: my);
        final px = resized.getPixel(s.x, s.y);
        final i = my * wm + mx;
        data[i] = (px.r / 255.0 - mean[0]) / std[0];
        data[plane + i] = (px.g / 255.0 - mean[1]) / std[1];
        data[2 * plane + i] = (px.b / 255.0 - mean[2]) / std[2];
      }
    }

    return _Preprocessed(data, w, h, await focalFromExif(bytes, w, h));
  }

  /// f_px from EXIF FocalLengthIn35mmFilm, same as depth_pro_2.load_rgb:
  /// f35 / diag(36x24 mm) * diag(px).
  static Future<double?> focalFromExif(Uint8List bytes, int w, int h) async {
    try {
      final tag =
          (await readExifFromBytes(bytes))['EXIF FocalLengthIn35mmFilm'];
      final f35 = tag == null
          ? null
          : num.tryParse(tag.values.toList().first.toString());
      if (f35 == null || f35 <= 0) return null;
      return focalPxFrom35mm(f35.toDouble(), w, h);
    } catch (_) {
      return null;
    }
  }

  /// 35 mm-equivalent focal length → pixels for a w×h image.
  static double focalPxFrom35mm(double f35, int w, int h) =>
      f35 * math.sqrt(w * w + h * h) / math.sqrt(36 * 36 + 24 * 24);
}

/// Maps original (upright) image coords to portrait model coords.
/// Landscape images are rotated 90° CCW (same as np.rot90(img, 1) in the eval script).
class _Geometry {
  final int w, h, wm, hm;
  _Geometry(this.w, this.h, this.wm, this.hm);

  bool get landscape => w > h;

  /// Model-input focal length = original focal × horizontal resize factor.
  double get focalScale => wm / (landscape ? h : w);

  ({int x, int y}) toModel(double ox, double oy) {
    final double mx, my;
    if (landscape) {
      mx = oy / h * wm;
      my = (w - 1 - ox) / w * hm;
    } else {
      mx = ox / w * wm;
      my = oy / h * hm;
    }
    return (x: mx.floor().clamp(0, wm - 1), y: my.floor().clamp(0, hm - 1));
  }
}

class _Preprocessed {
  final Float32List tensor;
  final int width, height;
  final double? focalPx;
  _Preprocessed(this.tensor, this.width, this.height, this.focalPx);
}

class DepthEstimate {
  final double meters;
  final String modelName;
  final double focalPx;
  final bool focalFromExif;
  final bool usedMask;
  final int loadMs, preprocessMs, inferenceMs, totalMs;

  const DepthEstimate({
    required this.meters,
    required this.modelName,
    required this.focalPx,
    required this.focalFromExif,
    required this.usedMask,
    required this.loadMs,
    required this.preprocessMs,
    required this.inferenceMs,
    required this.totalMs,
  });

  @override
  String toString() =>
      '$modelName: ${meters.toStringAsFixed(3)} m | f=${focalPx.toStringAsFixed(0)}px'
      '${focalFromExif ? " (EXIF)" : " (camera)"} | ${usedMask ? "mask" : "box"} | '
      'load ${loadMs}ms, pre ${preprocessMs}ms, infer ${inferenceMs}ms, total ${totalMs}ms';
}
