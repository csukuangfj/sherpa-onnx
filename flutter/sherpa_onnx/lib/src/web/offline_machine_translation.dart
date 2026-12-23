// Copyright (c)  2026  Xiaomi Corporation
// Web stub for offline machine translation. The FFI backend is native only.

import '../offline_machine_translation_config.dart';

export '../offline_machine_translation_config.dart';

/// One completed translation chunk.
class OfflineTranslationChunkResult {
  const OfflineTranslationChunkResult({
    required this.sourceBegin,
    required this.sourceEnd,
    required this.sourceText,
    required this.text,
    required this.tokenIds,
    required this.inputTokens,
    required this.generatedTokens,
    required this.finishReason,
    required this.progress,
  });

  final int sourceBegin;
  final int sourceEnd;
  final String sourceText;
  final String text;
  final List<int> tokenIds;
  final int inputTokens;
  final int generatedTokens;
  final String finishReason;
  final double progress;
}

/// Complete translation result for one stream.
class OfflineTranslationResult {
  const OfflineTranslationResult({
    required this.text,
    required this.sourceLanguage,
    required this.targetLanguage,
    required this.chunks,
    required this.inputTokens,
    required this.generatedTokens,
    required this.complete,
    required this.cancelled,
    required this.error,
  });

  final String text;
  final String sourceLanguage;
  final String targetLanguage;
  final List<OfflineTranslationChunkResult> chunks;
  final int inputTokens;
  final int generatedTokens;
  final bool complete;
  final bool cancelled;
  final String error;
}

/// Callback invoked after each translated chunk. Return false to cancel.
typedef OfflineTranslationCallback = bool Function(
    OfflineTranslationChunkResult chunk, Object? userData);

/// Offline machine translation is currently available on native platforms.
class OfflineMachineTranslation {
  factory OfflineMachineTranslation(OfflineMachineTranslationConfig config) {
    throw UnsupportedError(
      'Offline machine translation is not supported on web',
    );
  }

  OfflineTextStream createStream() => throw UnsupportedError(
        'Offline machine translation is not supported on web',
      );

  void translateStream({
    required OfflineTextStream stream,
    OfflineTranslationCallback? callback,
    Object? userData,
  }) {
    throw UnsupportedError(
      'Offline machine translation is not supported on web',
    );
  }

  void free() {}
}

/// A stream for one UTF-8 translation request.
class OfflineTextStream {
  void setSourceText(String text) {}
  void setOption({required String key, required String value}) {}
  bool hasOption({required String key}) => false;
  String getOption({required String key}) => '';
  OfflineTranslationResult getResult() => throw UnsupportedError(
        'Offline machine translation is not supported on web',
      );
  void free() {}
}
