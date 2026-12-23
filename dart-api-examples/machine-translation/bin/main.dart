// Copyright (c)  2026  Xiaomi Corporation
import 'dart:io';
import 'dart:math' as math;

import 'package:sherpa_onnx/sherpa_onnx.dart' as sherpa_onnx;

Future<void> main() async {
  await sherpa_onnx.initBindingsAsync();

  const modelDir = './sherpa-onnx-voxnexus-mt-0.6b-int4';
  final config = sherpa_onnx.OfflineMachineTranslationConfig(
    model: sherpa_onnx.OfflineMachineTranslationModelConfig(
      voxnexus: const sherpa_onnx.OfflineMachineTranslationVoxNexusModelConfig(
        encoder: '$modelDir/encoder.onnx',
        decoder: '$modelDir/decoder.onnx',
        tokenizer: '$modelDir/tokenizer.json',
      ),
    ),
    sourceLanguage: 'en',
    targetLanguage: 'zh',
  );

  stdout.writeln('Loading the machine translation model...');
  final translator = sherpa_onnx.OfflineMachineTranslation(config);
  final stream = translator.createStream();
  stream.setSourceText(
    'Most of us take life for granted. We know that one day we must die, but '
    'usually we picture that day as far in the future. When we are in buoyant '
    'health, death is all but unimaginable. We seldom think of it. The days '
    'stretch out in an endless vista. So we go about our petty tasks, hardly '
    'aware of our listless attitude toward life.',
  );
  stream.setOption(key: 'max_source_tokens', value: '64');
  stdout.writeln(
    'max_source_tokens set: ${stream.hasOption(key: 'max_source_tokens')}, '
    'value: ${stream.getOption(key: 'max_source_tokens')}',
  );

  var inputTokens = 0;
  var generatedTokens = 0;
  final stopwatch = Stopwatch()..start();
  translator.translateStream(
    stream: stream,
    callback: (chunk, userData) {
      inputTokens += chunk.inputTokens;
      generatedTokens += chunk.generatedTokens;
      stdout.writeln('Progress: ${(chunk.progress * 100).toStringAsFixed(0)}%');
      stdout.writeln('Source: ${chunk.sourceText}');
      stdout.writeln('Target: ${chunk.text}');
      return true;
    },
    userData: 'machine-translation-example',
  );
  stopwatch.stop();

  final seconds = math.max(stopwatch.elapsedMilliseconds / 1000.0, 0.001);
  stdout.writeln('Translation time: ${seconds.toStringAsFixed(3)} s');
  stdout.writeln('Input tokens: $inputTokens');
  stdout.writeln('Generated tokens: $generatedTokens');
  stdout.writeln(
    'Input/output tokens per second: '
    '${(inputTokens / seconds).toStringAsFixed(2)} / '
    '${(generatedTokens / seconds).toStringAsFixed(2)}',
  );

  final result = stream.getResult();
  stdout.writeln('Complete: ${result.complete}');
  stdout.writeln('Translated text: ${result.text}');
  stream.free();
  translator.free();
}
