/// VoxNexus model files used by offline machine translation.
class OfflineMachineTranslationVoxNexusModelConfig {
  const OfflineMachineTranslationVoxNexusModelConfig({
    this.encoder = '',
    this.decoder = '',
    this.tokenizer = '',
  });

  final String encoder;
  final String decoder;
  final String tokenizer;
}

/// Model and ONNX Runtime settings for offline machine translation.
class OfflineMachineTranslationModelConfig {
  const OfflineMachineTranslationModelConfig({
    this.voxnexus = const OfflineMachineTranslationVoxNexusModelConfig(),
    this.numThreads = 1,
    this.provider = 'cpu',
    this.debug = false,
  });

  final OfflineMachineTranslationVoxNexusModelConfig voxnexus;
  final int numThreads;
  final String provider;
  final bool debug;
}

/// Configuration for an offline machine translation model.
class OfflineMachineTranslationConfig {
  const OfflineMachineTranslationConfig({
    required this.model,
    required this.sourceLanguage,
    required this.targetLanguage,
    this.maxSourceTokens = 64,
    this.maxNewTokens = 128,
    this.splitText = true,
  });

  final OfflineMachineTranslationModelConfig model;
  final String sourceLanguage;
  final String targetLanguage;
  final int maxSourceTokens;
  final int maxNewTokens;
  final bool splitText;
}
