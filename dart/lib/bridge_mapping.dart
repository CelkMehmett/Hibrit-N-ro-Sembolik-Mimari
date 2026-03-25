import 'dart:math' as math;

import 'models.dart';

class TensorBridgeMapper {
  const TensorBridgeMapper();

  /// Python tarafindan gelen normalize edilmis 7 ozellikli vektor:
  /// [amount_log, hour_sin, hour_cos, is_new_device, geo_distance_scaled, recipient_blacklisted_signal, velocity_1h_scaled]
  List<double> mapDomainToModelInput({
    required double amountTry,
    required int hour,
    required bool isNewDevice,
    required double geoDistanceKm,
    required bool recipientBlacklistedSignal,
    required int velocityLastHour,
  }) {
    final amountLog = _clamp((amountTry <= 0 ? 0.0 : math.log(amountTry + 1)) / 12.0, 0.0, 1.5);
    final hourSin = _sinHour(hour);
    final hourCos = _cosHour(hour);
    final geoScaled = _clamp(geoDistanceKm / 2000.0, 0.0, 1.0);
    final velocityScaled = _clamp(velocityLastHour / 30.0, 0.0, 1.0);

    return [
      amountLog,
      hourSin,
      hourCos,
      isNewDevice ? 1.0 : 0.0,
      geoScaled,
      recipientBlacklistedSignal ? 1.0 : 0.0,
      velocityScaled,
    ];
  }

  Map<String, dynamic> mapPredictionToJson(PerceptionPrediction p) {
    return {
      'risk_seviyesi': p.riskSeviyesi,
      'islem_turu': p.islemTuru.wireName,
      'supheli_aktivite': p.supheliAktivite,
      'guven_skoru': p.guvenSkoru,
    };
  }

  double _sinHour(int h) {
    final hour = h % 24;
    final angle = (2 * 3.141592653589793 * hour) / 24.0;
    return math.sin(angle);
  }

  double _cosHour(int h) {
    final hour = h % 24;
    final angle = (2 * 3.141592653589793 * hour) / 24.0;
    return math.cos(angle);
  }

  double _clamp(double x, double lo, double hi) => x < lo ? lo : (x > hi ? hi : x);
}

