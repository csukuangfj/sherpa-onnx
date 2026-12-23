// Copyright (c)  2026  Xiaomi Corporation
import 'dart:convert';
import 'dart:ffi';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

import './offline_machine_translation_config.dart';
import './sherpa_onnx_bindings.dart';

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

  factory OfflineTranslationResult.fromJson(
    Map<String, dynamic> json, {
    required String sourceText,
  }) {
    final sourceBytes = Uint8List.fromList(utf8.encode(sourceText));
    final chunks = (json['chunks'] as List<dynamic>? ?? const [])
        .map((chunk) => chunk as Map<String, dynamic>)
        .map((chunk) {
      final begin = chunk['source_begin'] as int? ?? 0;
      final end = chunk['source_end'] as int? ?? 0;
      final safeBegin = begin.clamp(0, sourceBytes.length).toInt();
      final safeEnd = end.clamp(safeBegin, sourceBytes.length).toInt();
      return OfflineTranslationChunkResult(
        sourceBegin: begin,
        sourceEnd: end,
        sourceText: utf8.decode(
          sourceBytes.sublist(safeBegin, safeEnd),
          allowMalformed: true,
        ),
        text: chunk['text'] as String? ?? '',
        tokenIds: (chunk['token_ids'] as List<dynamic>? ?? const [])
            .map((token) => token as int)
            .toList(),
        inputTokens: chunk['input_tokens'] as int? ?? 0,
        generatedTokens: chunk['generated_tokens'] as int? ?? 0,
        finishReason: chunk['finish_reason'] as String? ?? '',
        progress: sourceBytes.isEmpty ? 0 : end / sourceBytes.length,
      );
    }).toList();

    return OfflineTranslationResult(
      text: json['text'] as String? ?? '',
      sourceLanguage: json['source_language'] as String? ?? '',
      targetLanguage: json['target_language'] as String? ?? '',
      chunks: chunks,
      inputTokens: json['input_tokens'] as int? ?? 0,
      generatedTokens: json['generated_tokens'] as int? ?? 0,
      complete: json['complete'] as bool? ?? false,
      cancelled: json['cancelled'] as bool? ?? false,
      error: json['error'] as String? ?? '',
    );
  }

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

/// A completed chunk callback. Return false to stop before the next chunk.
typedef OfflineTranslationCallback = bool Function(
    OfflineTranslationChunkResult chunk, Object? userData);

class _TranslationCallbackState {
  _TranslationCallbackState(this.callback, this.userData);

  final OfflineTranslationCallback callback;
  final Object? userData;
  Object? error;
}

final Map<int, _TranslationCallbackState> _translationCallbacks = {};
int _nextTranslationCallbackId = 1;

int _invokeTranslationCallback(
  Pointer<Utf8> source,
  Pointer<Utf8> target,
  int sourceBegin,
  int sourceEnd,
  int inputTokens,
  int generatedTokens,
  double progress,
  Pointer<Void> userData,
) {
  final state = _translationCallbacks[userData.address];
  if (state == null) {
    return 0;
  }

  try {
    final chunk = OfflineTranslationChunkResult(
      sourceBegin: sourceBegin,
      sourceEnd: sourceEnd,
      sourceText: source.toDartString(),
      text: target.toDartString(),
      tokenIds: const [],
      inputTokens: inputTokens,
      generatedTokens: generatedTokens,
      finishReason: '',
      progress: progress,
    );
    return state.callback(chunk, state.userData) ? 1 : 0;
  } catch (e) {
    state.error = e;
    return 0;
  }
}

final Pointer<NativeFunction<OfflineMachineTranslationCallbackNative>>
    _nativeTranslationCallback = Pointer.fromFunction(
  _invokeTranslationCallback,
  0,
);

/// A stream for one UTF-8 translation request.
class OfflineTextStream {
  OfflineTextStream._(this.ptr);

  /// Set source text and clear the previous result.
  void setSourceText(String text) {
    _sourceText = text;
    final p = text.toNativeUtf8();
    SherpaOnnxBindings.offlineTextStreamSetSourceText?.call(ptr, p);
    calloc.free(p);
  }

  /// Set a string-valued per-request option.
  void setOption({required String key, required String value}) {
    final pKey = key.toNativeUtf8();
    final pValue = value.toNativeUtf8();
    SherpaOnnxBindings.offlineTextStreamSetOption?.call(ptr, pKey, pValue);
    calloc.free(pValue);
    calloc.free(pKey);
  }

  /// Return whether this stream has an option named [key].
  bool hasOption({required String key}) {
    final pKey = key.toNativeUtf8();
    final result =
        SherpaOnnxBindings.offlineTextStreamHasOption?.call(ptr, pKey) ?? 0;
    calloc.free(pKey);
    return result != 0;
  }

  /// Return an option value, or an empty string when it is unset.
  String getOption({required String key}) {
    final pKey = key.toNativeUtf8();
    final pValue =
        SherpaOnnxBindings.offlineTextStreamGetOption?.call(ptr, pKey) ??
            nullptr;
    calloc.free(pKey);
    return pValue == nullptr ? '' : pValue.toDartString();
  }

  /// Get the result from the most recent translation call.
  OfflineTranslationResult getResult() {
    final p = SherpaOnnxBindings.getOfflineTranslationResultAsJson?.call(ptr) ??
        nullptr;
    if (p == nullptr) {
      return const OfflineTranslationResult(
        text: '',
        sourceLanguage: '',
        targetLanguage: '',
        chunks: [],
        inputTokens: 0,
        generatedTokens: 0,
        complete: false,
        cancelled: false,
        error: '',
      );
    }

    final jsonText = p.toDartString();
    SherpaOnnxBindings.freeOfflineTranslationText?.call(p);
    return OfflineTranslationResult.fromJson(
      jsonDecode(jsonText) as Map<String, dynamic>,
      sourceText: _sourceText,
    );
  }

  /// Release the native stream.
  void free() {
    if (ptr == nullptr) {
      return;
    }
    SherpaOnnxBindings.destroyOfflineTextStream?.call(ptr);
    ptr = nullptr;
  }

  Pointer<SherpaOnnxOfflineTextStream> ptr;
  String _sourceText = '';
}

/// Offline machine translation.
///
/// Call [createStream], set its source text, then call [translateStream]. The
/// callback receives copied Dart strings and may stop translation by returning
/// false. The optional [userData] object is forwarded to each callback.
class OfflineMachineTranslation {
  OfflineMachineTranslation(OfflineMachineTranslationConfig config) {
    final p = calloc<SherpaOnnxOfflineMachineTranslationConfig>();
    final encoder = config.model.voxnexus.encoder.toNativeUtf8();
    final decoder = config.model.voxnexus.decoder.toNativeUtf8();
    final tokenizer = config.model.voxnexus.tokenizer.toNativeUtf8();
    final provider = config.model.provider.toNativeUtf8();
    final sourceLanguage = config.sourceLanguage.toNativeUtf8();
    final targetLanguage = config.targetLanguage.toNativeUtf8();

    p.ref.model.voxnexus.encoder = encoder;
    p.ref.model.voxnexus.decoder = decoder;
    p.ref.model.voxnexus.tokenizer = tokenizer;
    p.ref.model.numThreads = config.model.numThreads;
    p.ref.model.provider = provider;
    p.ref.model.debug = config.model.debug ? 1 : 0;
    p.ref.sourceLanguage = sourceLanguage;
    p.ref.targetLanguage = targetLanguage;
    p.ref.maxSourceTokens = config.maxSourceTokens;
    p.ref.maxNewTokens = config.maxNewTokens;
    p.ref.splitText = config.splitText ? 1 : -1;

    ptr =
        SherpaOnnxBindings.createOfflineMachineTranslation?.call(p) ?? nullptr;

    calloc.free(targetLanguage);
    calloc.free(sourceLanguage);
    calloc.free(provider);
    calloc.free(tokenizer);
    calloc.free(decoder);
    calloc.free(encoder);
    calloc.free(p);
  }

  /// Create a text stream for one translation request.
  OfflineTextStream createStream() {
    final p = SherpaOnnxBindings.createOfflineTextStream?.call(ptr) ?? nullptr;
    return OfflineTextStream._(p);
  }

  /// Translate one stream and call [callback] after each completed chunk.
  void translateStream({
    required OfflineTextStream stream,
    OfflineTranslationCallback? callback,
    Object? userData,
  }) {
    var callbackId = 0;
    var callbackPointer =
        nullptr.cast<NativeFunction<OfflineMachineTranslationCallbackNative>>();

    if (callback != null) {
      callbackId = _nextTranslationCallbackId++;
      _translationCallbacks[callbackId] = _TranslationCallbackState(
        callback,
        userData,
      );
      callbackPointer = _nativeTranslationCallback;
    }

    SherpaOnnxBindings.translateOfflineTextStream?.call(
      ptr,
      stream.ptr,
      callbackPointer,
      Pointer<Void>.fromAddress(callbackId),
    );

    final callbackState = _translationCallbacks.remove(callbackId);
    if (callbackState?.error != null) {
      throw callbackState!.error!;
    }
  }

  /// Release the native translator.
  void free() {
    if (ptr == nullptr) {
      return;
    }
    SherpaOnnxBindings.destroyOfflineMachineTranslation?.call(ptr);
    ptr = nullptr;
  }

  Pointer<SherpaOnnxOfflineMachineTranslation> ptr = nullptr;
}
