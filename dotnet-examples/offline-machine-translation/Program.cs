// Copyright (c)  2026  Xiaomi Corporation
//
// Download the model from:
// https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models
//
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
// tar xvf sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
// rm sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2

using System.Diagnostics;
using System;
using SherpaOnnx;

var config = new OfflineMachineTranslationConfig();
config.Model.VoxNexus.Encoder =
    "./sherpa-onnx-voxnexus-mt-0.6b-int4/encoder.onnx";
config.Model.VoxNexus.Decoder =
    "./sherpa-onnx-voxnexus-mt-0.6b-int4/decoder.onnx";
config.Model.VoxNexus.Tokenizer =
    "./sherpa-onnx-voxnexus-mt-0.6b-int4/tokenizer.json";
config.SourceLanguage = "en";
config.TargetLanguage = "zh";

using var translator = new OfflineMachineTranslation(config);
using var stream = translator.CreateStream();
stream.SetSourceText(
    "Most of us take life for granted. We know that one day we must die, but " +
    "usually we picture that day as far in the future. When we are in buoyant " +
    "health, death is all but unimaginable. We seldom think of it. The days " +
    "stretch out in an endless vista. So we go about our petty tasks, hardly " +
    "aware of our listless attitude toward life.");

var timer = Stopwatch.StartNew();
long inputTokens = 0;
long outputTokens = 0;
translator.TranslateStream(stream, chunk =>
{
    inputTokens += chunk.InputTokens;
    outputTokens += chunk.GeneratedTokens;
    Console.WriteLine($"Chunk {chunk.Progress * 100:F0}%");
    Console.WriteLine($"Source: {chunk.SourceText}");
    Console.WriteLine($"Target: {chunk.Text}");
    return true;
});
timer.Stop();

Console.WriteLine($"Translation time: {timer.Elapsed.TotalSeconds:F3} s");
Console.WriteLine($"Input tokens: {inputTokens}");
Console.WriteLine($"Output tokens: {outputTokens}");
if (timer.Elapsed.TotalSeconds > 0)
{
    Console.WriteLine($"Input/output tokens per second: " +
        $"{inputTokens / timer.Elapsed.TotalSeconds:F2} / " +
        $"{outputTokens / timer.Elapsed.TotalSeconds:F2}");
}
Console.WriteLine(stream.GetResultAsJson());
