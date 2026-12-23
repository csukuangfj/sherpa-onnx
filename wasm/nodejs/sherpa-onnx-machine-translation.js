function createString(Module, value) {
  const text = value || '';
  const ptr = Module._malloc(Module.lengthBytesUTF8(text) + 1);
  Module.stringToUTF8(text, ptr, Module.lengthBytesUTF8(text) + 1);
  return ptr;
}

function readAndFreeText(Module, ptr) {
  if (!ptr) {
    return '';
  }

  const text = Module.UTF8ToString(ptr);
  Module._SherpaOnnxOfflineMachineTranslationFreeText(ptr);
  return text;
}

class OfflineTextStream {
  constructor(Module, ptr) {
    this.Module = Module;
    this.ptr = ptr;
  }

  setSourceText(text) {
    const Module = this.Module;
    const ptr = createString(Module, text);
    Module._SherpaOnnxOfflineTextStreamSetSourceText(this.ptr, ptr);
    Module._free(ptr);
  }

  setOption(key, value) {
    const Module = this.Module;
    const keyPtr = createString(Module, key);
    const valuePtr = createString(Module, value);
    Module._SherpaOnnxOfflineTextStreamSetOption(this.ptr, keyPtr, valuePtr);
    Module._free(valuePtr);
    Module._free(keyPtr);
  }

  hasOption(key) {
    const Module = this.Module;
    const keyPtr = createString(Module, key);
    const ans = Module._SherpaOnnxOfflineTextStreamHasOption(this.ptr, keyPtr);
    Module._free(keyPtr);
    return ans !== 0;
  }

  getOption(key) {
    const Module = this.Module;
    const keyPtr = createString(Module, key);
    const valuePtr = Module._SherpaOnnxOfflineTextStreamGetOption(
        this.ptr, keyPtr);
    Module._free(keyPtr);
    return valuePtr ? Module.UTF8ToString(valuePtr) : '';
  }

  getResultAsJson() {
    return readAndFreeText(
        this.Module,
        this.Module._SherpaOnnxOfflineMachineTranslationGetResultAsJson(
            this.ptr));
  }

  free() {
    if (this.ptr) {
      this.Module._SherpaOnnxOfflineMachineTranslationDestroyStream(this.ptr);
      this.ptr = 0;
    }
  }
}

class OfflineMachineTranslation {
  constructor(config, Module) {
    this.Module = Module;
    const model = config.model || {};
    const voxnexus = model.voxnexus || {};
    const paths = [
      createString(Module, voxnexus.encoder),
      createString(Module, voxnexus.decoder),
      createString(Module, voxnexus.tokenizer),
      createString(Module, model.provider || 'cpu'),
      createString(Module, config.sourceLanguage),
      createString(Module, config.targetLanguage),
    ];

    const configPtr = Module._malloc(44);
    Module.setValue(configPtr, paths[0], 'i8*');
    Module.setValue(configPtr + 4, paths[1], 'i8*');
    Module.setValue(configPtr + 8, paths[2], 'i8*');
    Module.setValue(configPtr + 12, model.numThreads || 1, 'i32');
    Module.setValue(configPtr + 16, paths[3], 'i8*');
    Module.setValue(configPtr + 20, model.debug || 0, 'i32');
    Module.setValue(configPtr + 24, paths[4], 'i8*');
    Module.setValue(configPtr + 28, paths[5], 'i8*');
    Module.setValue(configPtr + 32, config.maxSourceTokens || 64, 'i32');
    Module.setValue(configPtr + 36, config.maxNewTokens || 128, 'i32');
    Module.setValue(configPtr + 40, config.splitText === false ? -1 : 1, 'i32');

    this.ptr = Module._SherpaOnnxCreateOfflineMachineTranslation(configPtr);

    Module._free(configPtr);
    paths.forEach((ptr) => Module._free(ptr));

    if (!this.ptr) {
      throw new Error('Failed to create OfflineMachineTranslation');
    }
  }

  createStream() {
    const ptr = this.Module._SherpaOnnxOfflineMachineTranslationCreateStream(
        this.ptr);
    return new OfflineTextStream(this.Module, ptr);
  }

  translateStream(stream, callback = null, userData = 0) {
    let callbackPtr = 0;
    if (callback) {
      callbackPtr = this.Module.addFunction(
          (source, target, begin, end, input, generated, progress, arg) =>
            callback({
              sourceText: this.Module.UTF8ToString(source),
              text: this.Module.UTF8ToString(target),
              sourceBegin: Number(begin),
              sourceEnd: Number(end),
              inputTokens: Number(input),
              generatedTokens: Number(generated),
              progress,
              userData: arg,
            }) ? 1 : 0,
          'iiijjjjfi');
    }

    try {
      this.Module._SherpaOnnxOfflineMachineTranslationTranslateStream(
          this.ptr, stream.ptr, callbackPtr, userData);
    } finally {
      if (callbackPtr) {
        this.Module.removeFunction(callbackPtr);
      }
    }
  }

  free() {
    if (this.ptr) {
      this.Module._SherpaOnnxDestroyOfflineMachineTranslation(this.ptr);
      this.ptr = 0;
    }
  }
}

if (typeof module != 'undefined') {
  module.exports = {OfflineMachineTranslation, OfflineTextStream};
} else {
  globalThis.SherpaOnnxMachineTranslation = {
    OfflineMachineTranslation,
    OfflineTextStream,
  };
}
