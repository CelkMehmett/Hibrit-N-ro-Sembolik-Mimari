import 'models.dart';
import 'rules_engine.dart';

class NeuroSymbolicService {
  final RulesEngine _rulesEngine;

  const NeuroSymbolicService(this._rulesEngine);

  DecisionReport decide({
    required PerceptionPrediction prediction,
    required TransactionContext txn,
  }) {
    return _rulesEngine.evaluate(prediction: prediction, txn: txn);
  }
}

