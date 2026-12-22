use sherpa_onnx::{OfflineMachineTranslation, OfflineMachineTranslationConfig};
use std::time::Instant;

fn main() {
    let mut config = OfflineMachineTranslationConfig::default();
    config.model.voxnexus.encoder = Some("./sherpa-onnx-voxnexus-mt-0.6b-int4/encoder.onnx".into());
    config.model.voxnexus.decoder = Some("./sherpa-onnx-voxnexus-mt-0.6b-int4/decoder.onnx".into());
    config.model.voxnexus.tokenizer = Some("./sherpa-onnx-voxnexus-mt-0.6b-int4/tokenizer.json".into());
    let translator = OfflineMachineTranslation::create(&config).expect("create translator");
    let stream = translator.create_stream();
    stream.set_source_text("Most of us take life for granted. We know that one day we must die, but usually we picture that day as far in the future. When we are in buoyant health, death is all but unimaginable. We seldom think of it. The days stretch out in an endless vista. So we go about our petty tasks, hardly aware of our listless attitude toward life.");
    let start = Instant::now();
    translator.translate_stream(&stream);
    println!("Translation time: {:.3} s", start.elapsed().as_secs_f64());
    println!("{}", stream.result_as_json());
}
