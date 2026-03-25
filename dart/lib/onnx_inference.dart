import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:onnxruntime/onnxruntime.dart';

import 'models.dart';

class OnnxPerceptionRunner {
  final OrtSession _session;
  final Map<int, TxnType> idxToTxnType;
  final double suspiciousThreshold;

  OnnxPerceptionRunner._(
    this._session, {
    required this.idxToTxnType,
    required this.suspiciousThreshold,
  });

  static Future<OnnxPerceptionRunner> create({
    required String modelPath,
    required Map<int, TxnType> idxToTxnType,
    double suspiciousThreshold = 0.65,
  }) async {
    OrtEnv.instance.init();
    final sessionOptions = OrtSessionOptions();
    final session = OrtSession.fromFile(File(modelPath), sessionOptions);
    return OnnxPerceptionRunner._(
      session,
      idxToTxnType: idxToTxnType,
      suspiciousThreshold: suspiciousThreshold,
    );
  }

  PerceptionPrediction inferSingle(List<double> features) {
    if (features.length != 7) {
      throw ArgumentError('Beklenen feature sayisi 7, gelen: ${features.length}');
    }

    final tensorData = Float32List.fromList(features);
    final shape = [1, features.length];
    final inputTensor = OrtValueTensor.createTensorWithDataList(tensorData, shape);

    final outputs = _session.run(
      OrtRunOptions(),
      {'x': inputTensor},
    );

    final riskLogit = _readScalar(outputs[0]);
    final typeLogits = _readVector(outputs[1]);
    final suspLogit = _readScalar(outputs[2]);

    final risk = _sigmoid(riskLogit);
    final susp = _sigmoid(suspLogit);

    final typeIdx = _argmax(typeLogits);
    final type = idxToTxnType[typeIdx] ?? TxnType.unknown;

    final typeSoftmax = _softmax(typeLogits);
    final typeConf = typeSoftmax.reduce(math.max);
    final riskConf = (risk - 0.5).abs() * 2.0;
    final guven = (0.6 * typeConf + 0.4 * riskConf).clamp(0.0, 1.0);

    // Cleanup runtime objects.
    inputTensor.release();
    for (final out in outputs) {
      out?.release();
    }

    return PerceptionPrediction(
      riskSeviyesi: risk,
      islemTuru: type,
      supheliAktivite: susp >= suspiciousThreshold,
      guvenSkoru: guven,
    );
  }

  void close() {
    _session.release();
    OrtEnv.instance.release();
  }

  static double _readScalar(OrtValue? value) {
    final raw = value?.value;
    if (raw is List && raw.isNotEmpty && raw.first is num) {
      return (raw.first as num).toDouble();
    }
    throw StateError('ONNX scalar output parse edilemedi');
  }

  static List<double> _readVector(OrtValue? value) {
    final raw = value?.value;
    if (raw is List && raw.isNotEmpty && raw.first is List) {
      return (raw.first as List).map((e) => (e as num).toDouble()).toList();
    }
    throw StateError('ONNX vector output parse edilemedi');
  }

  static int _argmax(List<double> x) {
    var bestIdx = 0;
    var best = x.first;
    for (var i = 1; i < x.length; i++) {
      if (x[i] > best) {
        best = x[i];
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  static List<double> _softmax(List<double> x) {
    final maxV = x.reduce(math.max);
    final exps = x.map((v) => math.exp(v - maxV)).toList();
    final sum = exps.reduce((a, b) => a + b);
    return exps.map((e) => e / sum).toList();
  }

  static double _sigmoid(double x) => 1.0 / (1.0 + math.exp(-x));
}

