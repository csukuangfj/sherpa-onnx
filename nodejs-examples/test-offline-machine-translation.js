// Copyright (c)  2026  Xiaomi Corporation
const sherpa_onnx = require('sherpa-onnx');

const modelDir = './sherpa-onnx-voxnexus-mt-0.6b-int4';
const translator = sherpa_onnx.createOfflineMachineTranslation({
  model: {
    voxnexus: {
      encoder: `${modelDir}/encoder.onnx`,
      decoder: `${modelDir}/decoder.onnx`,
      tokenizer: `${modelDir}/tokenizer.json`,
    },
  },
  sourceLanguage: 'en',
  targetLanguage: 'zh',
});

const stream = translator.createStream();
stream.setSourceText(
    'Most of us take life for granted. We know that one day we must die, but ' +
    'usually we picture that day as far in the future. When we are in buoyant ' +
    'health, death is all but unimaginable. We seldom think of it. The days ' +
    'stretch out in an endless vista. So we go about our petty tasks, hardly ' +
    'aware of our listless attitude toward life.');

let inputTokens = 0;
let generatedTokens = 0;
const start = Date.now();
translator.translateStream(stream, (chunk) => {
  inputTokens += chunk.inputTokens;
  generatedTokens += chunk.generatedTokens;
  console.log(`Progress: ${(chunk.progress * 100).toFixed(0)}%`);
  console.log(`Source: ${chunk.sourceText}`);
  console.log(`Target: ${chunk.text}`);
  return true;
});

const seconds = (Date.now() - start) / 1000;
console.log(`Translation time: ${seconds.toFixed(3)} s`);
console.log(`Input tokens: ${inputTokens}`);
console.log(`Generated tokens: ${generatedTokens}`);
console.log(`Input/output tokens per second: ` +
    `${(inputTokens / seconds).toFixed(2)} / ` +
    `${(generatedTokens / seconds).toFixed(2)}`);
console.log(stream.getResultAsJson());
stream.free();
translator.free();
