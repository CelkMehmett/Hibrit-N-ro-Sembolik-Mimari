import 'package:neuro_symbolic_engine/models.dart';
import 'package:neuro_symbolic_engine/neuro_symbolic_service.dart';
import 'package:neuro_symbolic_engine/rules_engine.dart';

void main() {
  final service = NeuroSymbolicService(const RulesEngine());

  final scenarios = <({PerceptionPrediction p, TransactionContext t, String name})>[
    (
      name: 'Model riskli ama tutar dusuk -> ONAY',
      p: const PerceptionPrediction(
        riskSeviyesi: 0.88,
        islemTuru: TxnType.transfer,
        supheliAktivite: false,
        guvenSkoru: 0.81,
      ),
      t: TransactionContext(
        transactionId: 'TX-1001',
        amountTry: 420,
        receiverId: 'R-100',
        receiverBlacklisted: false,
        gdprConsentAvailable: true,
        createdAt: DateTime.now(),
      ),
    ),
    (
      name: 'Model guvenli ama kara liste -> RED',
      p: const PerceptionPrediction(
        riskSeviyesi: 0.12,
        islemTuru: TxnType.payment,
        supheliAktivite: false,
        guvenSkoru: 0.90,
      ),
      t: TransactionContext(
        transactionId: 'TX-1002',
        amountTry: 2200,
        receiverId: 'R-BLACKLISTED',
        receiverBlacklisted: true,
        gdprConsentAvailable: true,
        createdAt: DateTime.now(),
      ),
    ),
    (
      name: 'Orta risk + yuksek tutar -> INCELEME',
      p: const PerceptionPrediction(
        riskSeviyesi: 0.53,
        islemTuru: TxnType.transfer,
        supheliAktivite: false,
        guvenSkoru: 0.67,
      ),
      t: TransactionContext(
        transactionId: 'TX-1003',
        amountTry: 8600,
        receiverId: 'R-320',
        receiverBlacklisted: false,
        gdprConsentAvailable: true,
        createdAt: DateTime.now(),
      ),
    ),
  ];

  for (final s in scenarios) {
    final report = service.decide(prediction: s.p, txn: s.t);
    print('\n=== Senaryo: ${s.name} ===');
    print('Islem ID: ${s.t.transactionId} | Tutar: ${s.t.amountTry.toStringAsFixed(2)} TL');
    print(report.prettyPrint());
  }
}

