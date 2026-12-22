program machine_translation;

{$mode objfpc}

uses
  sherpa_onnx;

var
  Config: TSherpaOnnxOfflineMachineTranslationConfig;
  Translator: TSherpaOnnxOfflineMachineTranslation;
  Stream: Pointer;
  ResultJson: AnsiString;
begin
  Config := Default(TSherpaOnnxOfflineMachineTranslationConfig);
  Config.Model.VoxNexus.Encoder := './sherpa-onnx-voxnexus-mt-0.6b-int4/encoder.onnx';
  Config.Model.VoxNexus.Decoder := './sherpa-onnx-voxnexus-mt-0.6b-int4/decoder.onnx';
  Config.Model.VoxNexus.Tokenizer := './sherpa-onnx-voxnexus-mt-0.6b-int4/tokenizer.json';
  Config.Model.NumThreads := 1;
  Config.Model.Provider := 'cpu';
  Config.SourceLanguage := 'en';
  Config.TargetLanguage := 'zh';
  Config.MaxSourceTokens := 64;
  Config.MaxNewTokens := 128;
  Config.SplitText := 1;
  Translator := TSherpaOnnxOfflineMachineTranslation.Create(Config);
  Stream := Translator.CreateStream;
  Translator.SetSourceText(Stream,
    'Most of us take life for granted. We know that one day we must die, but usually we picture that day as far in the future. When we are in buoyant health, death is all but unimaginable. We seldom think of it. The days stretch out in an endless vista. So we go about our petty tasks, hardly aware of our listless attitude toward life.');
  Translator.SetOption(Stream, 'max_source_tokens', '64');
  if Translator.HasOption(Stream, 'max_source_tokens') then
    WriteLn('max_source_tokens = ',
      Translator.GetOption(Stream, 'max_source_tokens'));
  Translator.TranslateStream(Stream);
  ResultJson := Translator.GetResultAsJson(Stream);
  WriteLn(ResultJson);
  Translator.DestroyStream(Stream);
  Translator.Free;
end.
