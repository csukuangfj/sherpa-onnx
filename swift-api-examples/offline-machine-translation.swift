import Foundation

@main
struct App {
  static func main() {
    let model = sherpaOnnxOfflineMachineTranslationVoxNexusModelConfig(
      encoder: "./sherpa-onnx-voxnexus-mt-0.6b-int4/encoder.onnx",
      decoder: "./sherpa-onnx-voxnexus-mt-0.6b-int4/decoder.onnx",
      tokenizer: "./sherpa-onnx-voxnexus-mt-0.6b-int4/tokenizer.json")
    let runtime = sherpaOnnxOfflineMachineTranslationModelConfig(
      voxnexus: model)
    var config = sherpaOnnxOfflineMachineTranslationConfig(
      model: runtime, sourceLanguage: "en", targetLanguage: "zh")
    let translator = SherpaOnnxOfflineMachineTranslationWrapper(config: &config)
    let stream = translator.createStream()
    stream.setSourceText(
      "Most of us take life for granted. We know that one day we must die, " +
      "but usually we picture that day as far in the future. When we are in " +
      "buoyant health, death is all but unimaginable. We seldom think of it. " +
      "The days stretch out in an endless vista. So we go about our petty " +
      "tasks, hardly aware of our listless attitude toward life.")
    let start = Date()
    translator.translateStream(stream) { chunk in
      print("Progress: \(chunk.progress * 100)%")
      print("Source: \(chunk.sourceText)")
      print("Target: \(chunk.targetText)")
      return true
    }
    let seconds = Date().timeIntervalSince(start)
    print("Translation time: \(seconds) s")
    print(stream.getResultAsJson())
  }
}
