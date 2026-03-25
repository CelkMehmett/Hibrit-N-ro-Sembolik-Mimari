import 'models.dart';

class RulesEngine {
  const RulesEngine();

  DecisionReport evaluate({
    required PerceptionPrediction prediction,
    required TransactionContext txn,
  }) {
    final steps = <ReasoningStep>[
      ReasoningStep(
        source: 'neural',
        at: DateTime.now(),
        message:
            'Noral model sonucu: risk=${prediction.riskSeviyesi.toStringAsFixed(2)}, tur=${prediction.islemTuru.wireName}, supheli=${prediction.supheliAktivite}, guven=${prediction.guvenSkoru.toStringAsFixed(2)}, dusuk_guven=${prediction.dusukGuven}, ood=${prediction.oodSkoru.toStringAsFixed(2)}',
        evidence: {
          'risk_seviyesi': prediction.riskSeviyesi,
          'islem_turu': prediction.islemTuru.wireName,
          'supheli_aktivite': prediction.supheliAktivite,
          'guven_skoru': prediction.guvenSkoru,
          'dusuk_guven': prediction.dusukGuven,
          'ood_skoru': prediction.oodSkoru,
        },
      ),
    ];

    if (prediction.dusukGuven || prediction.oodSkoru > 0.15) {
      steps.add(
        ReasoningStep(
          source: 'symbolic',
          at: DateTime.now(),
          message: 'Model kalite bayragi aktif (dusuk guven/OOD). Islem incelemeye alindi.',
          evidence: {
            'dusuk_guven': prediction.dusukGuven,
            'ood_skoru': prediction.oodSkoru,
          },
        ),
      );
      return DecisionReport(
        decision: const Escalated('Model kalite bayragi'),
        steps: steps,
      );
    }

    // Pattern matching style dispatch: first hard-stop compliance rules.
    if (txn.receiverBlacklisted) {
      steps.add(
        ReasoningStep(
          source: 'compliance',
          at: DateTime.now(),
          message: 'Alici kara listede. Kesin kural ihlali nedeniyle reddedildi.',
          evidence: {
            'aml_blacklist': true,
            'receiver_id': txn.receiverId,
          },
        ),
      );
      return DecisionReport(
        decision: const Rejected('Kesin kural: kara liste'),
        steps: steps,
      );
    }

    if (!txn.gdprConsentAvailable) {
      steps.add(
        ReasoningStep(
          source: 'compliance',
          at: DateTime.now(),
          message: 'GDPR onayi yok. Islem guvenli dahi olsa karar incelemeye alindi.',
          evidence: const {'gdpr_consent_available': false},
        ),
      );
      return DecisionReport(
        decision: const Escalated('GDPR onayi eksik'),
        steps: steps,
      );
    }

    // Core symbolic override rules.
    final decision = switch ((prediction.riskBand, txn.amountTry)) {
      (RiskBand.high, < 500) => const Approved('Dusuk limit muafiyeti'),
      (RiskBand.high, >= 500) => const Escalated('Yuksek risk, manuel inceleme'),
      (RiskBand.medium, >= 5000) => const Escalated('Orta risk + yuksek tutar'),
      (_, _) when prediction.supheliAktivite => const Escalated('Supheli aktivite sinyali'),
      (_, _) => const Approved('Kural ihlali yok'),
    };

    steps.add(
      ReasoningStep(
        source: 'symbolic',
        at: DateTime.now(),
        message: _rationale(decision),
        evidence: {
          'risk_band': prediction.riskBand.name,
          'amount_try': txn.amountTry,
        },
      ),
    );

    return DecisionReport(decision: decision, steps: steps);
  }

  String _rationale(Decision d) => switch (d) {
        Approved(:final rationale) => 'Kural motoru karari: ONAY ($rationale)',
        Rejected(:final rationale) => 'Kural motoru karari: RED ($rationale)',
        Escalated(:final rationale) => 'Kural motoru karari: INCELEME ($rationale)',
      };
}

