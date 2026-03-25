enum RiskBand { low, medium, high }

enum TxnType { transfer, payment, cashWithdrawal, cardPurchase, unknown }

extension TxnTypeX on TxnType {
  String get wireName => switch (this) {
        TxnType.transfer => 'transfer',
        TxnType.payment => 'payment',
        TxnType.cashWithdrawal => 'cash_withdrawal',
        TxnType.cardPurchase => 'card_purchase',
        TxnType.unknown => 'unknown',
      };

  static TxnType fromWire(String value) => switch (value) {
        'transfer' => TxnType.transfer,
        'payment' => TxnType.payment,
        'cash_withdrawal' => TxnType.cashWithdrawal,
        'card_purchase' => TxnType.cardPurchase,
        _ => TxnType.unknown,
      };
}

class PerceptionPrediction {
  final double riskSeviyesi; // 0..1
  final TxnType islemTuru;
  final bool supheliAktivite;
  final double guvenSkoru; // 0..1
  final bool dusukGuven;
  final double oodSkoru;
  final List<Map<String, Object?>> etkiliRiskFaktorleri;

  const PerceptionPrediction({
    required this.riskSeviyesi,
    required this.islemTuru,
    required this.supheliAktivite,
    required this.guvenSkoru,
    this.dusukGuven = false,
    this.oodSkoru = 0.0,
    this.etkiliRiskFaktorleri = const [],
  });

  RiskBand get riskBand {
    if (riskSeviyesi >= 0.75) return RiskBand.high;
    if (riskSeviyesi >= 0.45) return RiskBand.medium;
    return RiskBand.low;
  }

  factory PerceptionPrediction.fromJson(Map<String, dynamic> json) {
    final kalite = (json['kalite_bayraklari'] as Map?)?.cast<String, dynamic>() ?? const {};
    final acik = (json['aciklanabilirlik'] as Map?)?.cast<String, dynamic>() ?? const {};
    final faktorler = (acik['en_etkili_risk_faktorleri'] as List?)
            ?.map((e) => (e as Map).cast<String, Object?>())
            .toList() ??
        const <Map<String, Object?>>[];
    return PerceptionPrediction(
      riskSeviyesi: (json['risk_seviyesi'] as num).toDouble(),
      islemTuru: TxnTypeX.fromWire(json['islem_turu'] as String),
      supheliAktivite: json['supheli_aktivite'] as bool,
      guvenSkoru: (json['guven_skoru'] as num).toDouble(),
      dusukGuven: (kalite['dusuk_guven'] as bool?) ?? false,
      oodSkoru: (kalite['ood_skoru'] as num?)?.toDouble() ?? 0.0,
      etkiliRiskFaktorleri: faktorler,
    );
  }
}

class TransactionContext {
  final String transactionId;
  final double amountTry;
  final String receiverId;
  final bool receiverBlacklisted;
  final bool gdprConsentAvailable;
  final DateTime createdAt;

  const TransactionContext({
    required this.transactionId,
    required this.amountTry,
    required this.receiverId,
    required this.receiverBlacklisted,
    required this.gdprConsentAvailable,
    required this.createdAt,
  });
}

class ReasoningStep {
  final String source; // neural | symbolic | compliance
  final String message;
  final DateTime at;
  final Map<String, Object?> evidence;

  const ReasoningStep({
    required this.source,
    required this.message,
    required this.at,
    this.evidence = const {},
  });
}

sealed class Decision {
  const Decision();
}

class Approved extends Decision {
  final String rationale;
  const Approved(this.rationale);
}

class Rejected extends Decision {
  final String rationale;
  const Rejected(this.rationale);
}

class Escalated extends Decision {
  final String rationale;
  const Escalated(this.rationale);
}

class DecisionReport {
  final Decision decision;
  final List<ReasoningStep> steps;

  const DecisionReport({required this.decision, required this.steps});

  String prettyPrint() {
    final b = StringBuffer();
    b.writeln('=== Karar Raporu ===');
    b.writeln('Karar: ${_decisionText(decision)}');
    b.writeln('Adimlar:');
    for (final s in steps) {
      b.writeln(
        '- [${s.source}] ${s.message} | kanit=${s.evidence}',
      );
    }
    return b.toString();
  }

  static String _decisionText(Decision d) => switch (d) {
      Approved(:final rationale) => 'ONAY ($rationale)',
      Rejected(:final rationale) => 'RED ($rationale)',
      Escalated(:final rationale) => 'INCELEME ($rationale)',
      };
}

