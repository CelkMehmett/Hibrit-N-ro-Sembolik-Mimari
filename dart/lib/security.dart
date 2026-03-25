class SecurityPolicy {
  const SecurityPolicy();

  String maskAccount(String raw) {
    if (raw.length <= 4) return '****';
    final suffix = raw.substring(raw.length - 4);
    return '****$suffix';
  }

  Map<String, Object?> redactPii(Map<String, Object?> payload) {
    final out = <String, Object?>{};
    payload.forEach((k, v) {
      if (_isSensitiveKey(k)) {
        out[k] = 'REDACTED';
      } else {
        out[k] = v;
      }
    });
    return out;
  }

  bool _isSensitiveKey(String k) {
    final key = k.toLowerCase();
    return key.contains('iban') ||
        key.contains('email') ||
        key.contains('phone') ||
        key.contains('tcno');
  }
}

