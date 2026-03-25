import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

void main() {
  runApp(const NeuroSymbolicApp());
}

class NeuroSymbolicApp extends StatelessWidget {
  const NeuroSymbolicApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Noro-Sembolik Karar',
      theme: ThemeData(useMaterial3: true, colorSchemeSeed: Colors.indigo),
      home: const DecisionScreen(),
    );
  }
}

enum DecisionType { approve, reject, review }

class DecisionScreen extends StatefulWidget {
  const DecisionScreen({super.key});

  @override
  State<DecisionScreen> createState() => _DecisionScreenState();
}

class _DecisionScreenState extends State<DecisionScreen> {
  final _apiBaseCtrl = TextEditingController(text: 'http://127.0.0.1:8000');
  final _amountCtrl = TextEditingController(text: '1200');
  final _distanceCtrl = TextEditingController(text: '50');
  final _velocityCtrl = TextEditingController(text: '2');
  bool _newDevice = false;
  bool _blacklisted = false;
  bool _gdprConsent = true;
  bool _loading = false;
  Map<String, dynamic>? _prediction;
  String? _qualityGate;
  DecisionType? _decision;
  String _reason = '';
  List<String> _steps = [];
  final _versionACtrl = TextEditingController(text: 'v1');
  final _versionBCtrl = TextEditingController(text: 'v2');
  Map<String, dynamic>? _abResult;

  @override
  void dispose() {
    _apiBaseCtrl.dispose();
    _amountCtrl.dispose();
    _distanceCtrl.dispose();
    _velocityCtrl.dispose();
    _versionACtrl.dispose();
    _versionBCtrl.dispose();
    super.dispose();
  }

  Future<void> _runDecision() async {
    setState(() => _loading = true);
    try {
      final reqBody = {
        'amount_try': double.tryParse(_amountCtrl.text) ?? 0,
        'timestamp_iso': DateTime.now().toIso8601String(),
        'is_new_device': _newDevice,
        'geo_distance_km': double.tryParse(_distanceCtrl.text) ?? 0,
        'recipient_blacklisted_signal': _blacklisted,
        'velocity_last_hour': int.tryParse(_velocityCtrl.text) ?? 0,
      };

      final uri = Uri.parse('${_apiBaseCtrl.text}/predict');
      final res = await http.post(
        uri,
        headers: {'Content-Type': 'application/json'},
        body: jsonEncode(reqBody),
      );
      if (res.statusCode != 200) {
        throw Exception('API hatasi: ${res.statusCode}');
      }

      final json = jsonDecode(res.body) as Map<String, dynamic>;
      final pred = (json['prediction'] as Map).cast<String, dynamic>();
      final qualityGate = (json['quality_gate'] as String?) ?? 'auto_decision_allowed';
      final decision = _applyRules(
        risk: (pred['risk_seviyesi'] as num).toDouble(),
        suspicious: pred['supheli_aktivite'] as bool,
        amount: double.tryParse(_amountCtrl.text) ?? 0,
        blacklisted: _blacklisted,
        gdprConsent: _gdprConsent,
        qualityGate: qualityGate,
      );

      setState(() {
        _prediction = pred;
        _qualityGate = qualityGate;
        _decision = decision.$1;
        _reason = decision.$2;
        _steps = decision.$3;
      });
    } catch (e) {
      setState(() {
        _prediction = null;
        _qualityGate = 'manual_review_recommended';
        _decision = DecisionType.review;
        _reason = 'Teknik hata nedeniyle manuel inceleme gerekiyor.';
        _steps = ['API erisimi basarisiz: $e'];
      });
    } finally {
      setState(() => _loading = false);
    }
  }

  Future<void> _runABCompare() async {
    setState(() => _loading = true);
    try {
      final reqBody = {
        'version_a': _versionACtrl.text.trim(),
        'version_b': _versionBCtrl.text.trim(),
        'input': {
          'amount_try': double.tryParse(_amountCtrl.text) ?? 0,
          'timestamp_iso': DateTime.now().toIso8601String(),
          'is_new_device': _newDevice,
          'geo_distance_km': double.tryParse(_distanceCtrl.text) ?? 0,
          'recipient_blacklisted_signal': _blacklisted,
          'velocity_last_hour': int.tryParse(_velocityCtrl.text) ?? 0,
        }
      };
      final uri = Uri.parse('${_apiBaseCtrl.text}/ab/compare');
      final res = await http.post(uri, headers: {'Content-Type': 'application/json'}, body: jsonEncode(reqBody));
      if (res.statusCode != 200) {
        throw Exception('A/B API hatasi: ${res.statusCode}');
      }
      final json = jsonDecode(res.body) as Map<String, dynamic>;
      setState(() => _abResult = json);
    } catch (e) {
      setState(() => _abResult = {'error': '$e'});
    } finally {
      setState(() => _loading = false);
    }
  }

  (DecisionType, String, List<String>) _applyRules({
    required double risk,
    required bool suspicious,
    required double amount,
    required bool blacklisted,
    required bool gdprConsent,
    required String qualityGate,
  }) {
    final steps = <String>[
      'Noral model: risk=${risk.toStringAsFixed(2)}, supheli=$suspicious',
      'API quality_gate: $qualityGate',
    ];

    if (qualityGate == 'manual_review_recommended') {
      steps.add('Kural: Model kalite bayragi -> INCELEME');
      return (DecisionType.review, 'Model guveni dusuk veya OOD riski var', steps);
    }

    if (blacklisted) {
      steps.add('Kural: Alici kara listede -> RED');
      return (DecisionType.reject, 'Kesin kural ihlali: kara liste', steps);
    }
    if (!gdprConsent) {
      steps.add('Kural: GDPR onayi yok -> INCELEME');
      return (DecisionType.review, 'GDPR onayi eksik', steps);
    }

    if (risk >= 0.75 && amount < 500) {
      steps.add('Kural: Yuksek risk + dusuk limit muafiyeti -> ONAY');
      return (DecisionType.approve, 'Dusuk limit muafiyeti', steps);
    }
    if (risk >= 0.75 && amount >= 500) {
      steps.add('Kural: Yuksek risk -> INCELEME');
      return (DecisionType.review, 'Yuksek risk nedeniyle manuel kontrol', steps);
    }
    if (suspicious) {
      steps.add('Kural: Supheli aktivite -> INCELEME');
      return (DecisionType.review, 'Supheli aktivite sinyali', steps);
    }

    steps.add('Kural: Ihlal yok -> ONAY');
    return (DecisionType.approve, 'Kural ihlali yok', steps);
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Hibrit Noro-Sembolik Karar')),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: ListView(
          children: [
            TextField(
              controller: _apiBaseCtrl,
              decoration: const InputDecoration(labelText: 'Python API Adresi'),
            ),
            TextField(
              controller: _amountCtrl,
              keyboardType: TextInputType.number,
              decoration: const InputDecoration(labelText: 'Islem Tutari (TL)'),
            ),
            TextField(
              controller: _distanceCtrl,
              keyboardType: TextInputType.number,
              decoration: const InputDecoration(labelText: 'Cografi Mesafe (km)'),
            ),
            TextField(
              controller: _velocityCtrl,
              keyboardType: TextInputType.number,
              decoration: const InputDecoration(labelText: 'Son 1 saatte islem sayisi'),
            ),
            SwitchListTile(
              value: _newDevice,
              onChanged: (v) => setState(() => _newDevice = v),
              title: const Text('Yeni cihaz'),
            ),
            SwitchListTile(
              value: _blacklisted,
              onChanged: (v) => setState(() => _blacklisted = v),
              title: const Text('Alici kara listede'),
            ),
            SwitchListTile(
              value: _gdprConsent,
              onChanged: (v) => setState(() => _gdprConsent = v),
              title: const Text('GDPR onayi mevcut'),
            ),
            const SizedBox(height: 12),
            FilledButton(
              onPressed: _loading ? null : _runDecision,
              child: Text(_loading ? 'Hesaplaniyor...' : 'Karar Olustur'),
            ),
            const SizedBox(height: 8),
            Row(
              children: [
                Expanded(
                  child: TextField(
                    controller: _versionACtrl,
                    decoration: const InputDecoration(labelText: 'A Versiyon (or: v1)'),
                  ),
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: TextField(
                    controller: _versionBCtrl,
                    decoration: const InputDecoration(labelText: 'B Versiyon (or: v2)'),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 8),
            OutlinedButton(
              onPressed: _loading ? null : _runABCompare,
              child: const Text('A/B Karar Karsilastir'),
            ),
            const SizedBox(height: 20),
            if (_prediction != null) _PredictionCard(prediction: _prediction!),
            if (_qualityGate != null) Text('Quality Gate: $_qualityGate'),
            if (_decision != null)
              _DecisionCard(decision: _decision!, reason: _reason, steps: _steps),
            if (_abResult != null) _ABCard(result: _abResult!),
          ],
        ),
      ),
    );
  }
}

class _ABCard extends StatefulWidget {
  final Map<String, dynamic> result;
  const _ABCard({required this.result});

  @override
  State<_ABCard> createState() => _ABCardState();
}

class _ABCardState extends State<_ABCard> {
  double _riskWeight = 0.70;
  double _confidenceWeight = 0.20;
  double _suspiciousWeight = 0.10;

  (String winner, String summary, double scoreA, double scoreB) _simulateWinner() {
    final pa = (widget.result['prediction_a'] as Map?)?.cast<String, dynamic>() ?? const {};
    final pb = (widget.result['prediction_b'] as Map?)?.cast<String, dynamic>() ?? const {};
    if (pa.isEmpty || pb.isEmpty) {
      return ('unknown', 'Tahmin verisi yok.', 0, 0);
    }

    final riskA = (pa['risk_seviyesi'] as num?)?.toDouble() ?? 0.0;
    final riskB = (pb['risk_seviyesi'] as num?)?.toDouble() ?? 0.0;
    final confA = (pa['guven_skoru'] as num?)?.toDouble() ?? 0.0;
    final confB = (pb['guven_skoru'] as num?)?.toDouble() ?? 0.0;
    final suspA = (pa['supheli_aktivite'] as bool?) == true ? 1.0 : 0.0;
    final suspB = (pb['supheli_aktivite'] as bool?) == true ? 1.0 : 0.0;

    final scoreA = _riskWeight * riskA - _confidenceWeight * confA + _suspiciousWeight * suspA;
    final scoreB = _riskWeight * riskB - _confidenceWeight * confB + _suspiciousWeight * suspB;
    final delta = scoreB - scoreA;

    if (delta.abs() <= 0.02) {
      return ('tie', 'What-if sonucu: iki model benzer konservatiflikte.', scoreA, scoreB);
    }
    if (scoreB < scoreA) {
      final vb = widget.result['version_b']?.toString() ?? 'B';
      return (vb, 'What-if sonucu: $vb daha konservatif.', scoreA, scoreB);
    }
    final va = widget.result['version_a']?.toString() ?? 'A';
    return (va, 'What-if sonucu: $va daha konservatif.', scoreA, scoreB);
  }

  @override
  Widget build(BuildContext context) {
    final backendWinner = widget.result['winner']?.toString();
    final backendSummary = widget.result['winner_summary']?.toString();
    final (simWinner, simSummary, scoreA, scoreB) = _simulateWinner();

    final (backendText, backendColor) = switch (backendWinner) {
      'tie' => ('WINNER: BERABERE', Colors.blueGrey),
      final String v when v.isNotEmpty => ('WINNER: $v', Colors.green),
      _ => ('WINNER: BELIRSIZ', Colors.orange),
    };
    final (simText, simColor) = switch (simWinner) {
      'tie' => ('WHAT-IF WINNER: BERABERE', Colors.blueGrey),
      final String v when v.isNotEmpty => ('WHAT-IF WINNER: $v', Colors.deepPurple),
      _ => ('WHAT-IF WINNER: BELIRSIZ', Colors.orange),
    };

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text('A/B Karar Paneli', style: TextStyle(fontWeight: FontWeight.bold)),
            Text(widget.result.containsKey('error') ? 'Hata: ${widget.result['error']}' : 'A: ${widget.result['version_a']} | B: ${widget.result['version_b']}'),
            const SizedBox(height: 6),
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
              decoration: BoxDecoration(
                color: backendColor.withValues(alpha: 0.15),
                borderRadius: BorderRadius.circular(8),
              ),
              child: Text(
                backendText,
                style: TextStyle(color: backendColor, fontWeight: FontWeight.bold),
              ),
            ),
            if (backendSummary != null) Padding(
              padding: const EdgeInsets.only(top: 6),
              child: Text(backendSummary),
            ),
            const SizedBox(height: 10),
            const Text('What-if Agirlik Simulasyonu', style: TextStyle(fontWeight: FontWeight.bold)),
            Text('Risk agirligi: ${_riskWeight.toStringAsFixed(2)}'),
            Slider(
              value: _riskWeight,
              min: 0,
              max: 1,
              divisions: 20,
              onChanged: (v) => setState(() => _riskWeight = v),
            ),
            Text('Guven agirligi: ${_confidenceWeight.toStringAsFixed(2)}'),
            Slider(
              value: _confidenceWeight,
              min: 0,
              max: 1,
              divisions: 20,
              onChanged: (v) => setState(() => _confidenceWeight = v),
            ),
            Text('Supheli sinyal agirligi: ${_suspiciousWeight.toStringAsFixed(2)}'),
            Slider(
              value: _suspiciousWeight,
              min: 0,
              max: 1,
              divisions: 20,
              onChanged: (v) => setState(() => _suspiciousWeight = v),
            ),
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
              decoration: BoxDecoration(
                color: simColor.withValues(alpha: 0.15),
                borderRadius: BorderRadius.circular(8),
              ),
              child: Text(
                simText,
                style: TextStyle(color: simColor, fontWeight: FontWeight.bold),
              ),
            ),
            const SizedBox(height: 6),
            Text(simSummary),
            Text('What-if skor A: ${scoreA.toStringAsFixed(4)} | B: ${scoreB.toStringAsFixed(4)}'),
            if (widget.result['prediction_a'] != null) Text('A Tahmin: ${widget.result['prediction_a']}'),
            if (widget.result['prediction_b'] != null) Text('B Tahmin: ${widget.result['prediction_b']}'),
            if (widget.result['delta'] != null) Text('Delta: ${widget.result['delta']}'),
          ],
        ),
      ),
    );
  }
}

class _PredictionCard extends StatelessWidget {
  final Map<String, dynamic> prediction;
  const _PredictionCard({required this.prediction});

  @override
  Widget build(BuildContext context) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text('Neural Cikti', style: TextStyle(fontWeight: FontWeight.bold)),
            Text('Risk: ${prediction['risk_seviyesi']}'),
            Text('Islem Turu: ${prediction['islem_turu']}'),
            Text('Supheli Aktivite: ${prediction['supheli_aktivite']}'),
            Text('Guven Skoru: ${prediction['guven_skoru']}'),
            if (prediction['kalite_bayraklari'] != null)
              Text('Kalite Bayraklari: ${prediction['kalite_bayraklari']}'),
            if (prediction['aciklanabilirlik'] != null)
              Text('Aciklanabilirlik: ${prediction['aciklanabilirlik']}'),
          ],
        ),
      ),
    );
  }
}

class _DecisionCard extends StatelessWidget {
  final DecisionType decision;
  final String reason;
  final List<String> steps;
  const _DecisionCard({required this.decision, required this.reason, required this.steps});

  @override
  Widget build(BuildContext context) {
    final (title, color) = switch (decision) {
      DecisionType.approve => ('ONAY', Colors.green),
      DecisionType.reject => ('RED', Colors.red),
      DecisionType.review => ('INCELEME', Colors.orange),
    };
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text('Nihai Karar: $title', style: TextStyle(color: color, fontWeight: FontWeight.bold)),
            Text('Gerekce: $reason'),
            const SizedBox(height: 8),
            const Text('Reasoning Steps:', style: TextStyle(fontWeight: FontWeight.bold)),
            ...steps.map((s) => Text('- $s')),
          ],
        ),
      ),
    );
  }
}

