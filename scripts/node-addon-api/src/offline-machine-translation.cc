// scripts/node-addon-api/src/offline-machine-translation.cc
//
// Copyright (c)  2026  Xiaomi Corporation
#include <cstdint>
#include <string>

#include "napi.h"  // NOLINT
#include "sherpa-onnx/c-api/c-api.h"

namespace {

std::string GetString(Napi::Object obj, const char *name) {
  Napi::Value value = obj.Get(name);
  return value.IsString() ? value.As<Napi::String>().Utf8Value() : "";
}

int32_t GetInt32(Napi::Object obj, const char *name) {
  Napi::Value value = obj.Get(name);
  return value.IsNumber() ? value.As<Napi::Number>().Int32Value() : 0;
}

bool GetBool(Napi::Object obj, const char *name) {
  Napi::Value value = obj.Get(name);
  return value.IsBoolean() && value.As<Napi::Boolean>().Value();
}

struct CallbackData {
  Napi::Env env;
  Napi::Function callback;
  Napi::Value user_data;
};

int32_t TranslationCallback(const char *source, const char *target,
                            int64_t source_begin, int64_t source_end,
                            int64_t input_tokens, int64_t generated_tokens,
                            float progress, void *user_data) {
  auto *data = static_cast<CallbackData *>(user_data);
  Napi::Object chunk = Napi::Object::New(data->env);
  chunk.Set("sourceText", Napi::String::New(data->env, source));
  chunk.Set("text", Napi::String::New(data->env, target));
  chunk.Set("sourceBegin", Napi::Number::New(data->env, source_begin));
  chunk.Set("sourceEnd", Napi::Number::New(data->env, source_end));
  chunk.Set("inputTokens", Napi::Number::New(data->env, input_tokens));
  chunk.Set("generatedTokens", Napi::Number::New(data->env, generated_tokens));
  chunk.Set("progress", Napi::Number::New(data->env, progress));
  chunk.Set("userData", data->user_data);
  Napi::Value result = data->callback.Call({chunk});
  return result.ToBoolean().Value() ? 1 : 0;
}

Napi::External<SherpaOnnxOfflineMachineTranslation> CreateMachineTranslation(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 1 || !info[0].IsObject()) {
    Napi::TypeError::New(env, "Pass a machine translation config object")
        .ThrowAsJavaScriptException();
    return {};
  }

  Napi::Object config = info[0].As<Napi::Object>();
  Napi::Object model = config.Get("model").IsObject()
                           ? config.Get("model").As<Napi::Object>()
                           : Napi::Object::New(env);
  Napi::Object voxnexus = model.Get("voxnexus").IsObject()
                              ? model.Get("voxnexus").As<Napi::Object>()
                              : Napi::Object::New(env);
  std::string encoder = GetString(voxnexus, "encoder");
  std::string decoder = GetString(voxnexus, "decoder");
  std::string tokenizer = GetString(voxnexus, "tokenizer");
  std::string source_language = GetString(config, "sourceLanguage");
  std::string target_language = GetString(config, "targetLanguage");
  std::string provider = GetString(model, "provider");
  if (provider.empty()) {
    provider = "cpu";
  }

  SherpaOnnxOfflineMachineTranslationConfig c{};
  c.model.voxnexus.encoder = encoder.c_str();
  c.model.voxnexus.decoder = decoder.c_str();
  c.model.voxnexus.tokenizer = tokenizer.c_str();
  c.model.num_threads = GetInt32(model, "numThreads");
  c.model.provider = provider.c_str();
  c.model.debug = GetBool(model, "debug") ? 1 : 0;
  c.source_language = source_language.c_str();
  c.target_language = target_language.c_str();
  c.max_source_tokens = GetInt32(config, "maxSourceTokens");
  c.max_new_tokens = GetInt32(config, "maxNewTokens");
  c.split_text =
      config.Has("splitText") && !GetBool(config, "splitText") ? -1 : 0;

  const SherpaOnnxOfflineMachineTranslation *translator =
      SherpaOnnxCreateOfflineMachineTranslation(&c);
  if (!translator) {
    Napi::Error::New(env, "Failed to create OfflineMachineTranslation")
        .ThrowAsJavaScriptException();
    return {};
  }

  return Napi::External<SherpaOnnxOfflineMachineTranslation>::New(
      env, const_cast<SherpaOnnxOfflineMachineTranslation *>(translator),
      [](Napi::Env, SherpaOnnxOfflineMachineTranslation *p) {
        SherpaOnnxDestroyOfflineMachineTranslation(p);
      });
}

Napi::External<SherpaOnnxOfflineTextStream> CreateTextStream(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 1 || !info[0].IsExternal()) {
    Napi::TypeError::New(env, "Pass a machine translation handle")
        .ThrowAsJavaScriptException();
    return {};
  }

  auto *translator =
      info[0].As<Napi::External<SherpaOnnxOfflineMachineTranslation>>().Data();
  auto *stream = SherpaOnnxOfflineMachineTranslationCreateStream(translator);
  return Napi::External<SherpaOnnxOfflineTextStream>::New(
      env, stream, [](Napi::Env, SherpaOnnxOfflineTextStream *p) {
        SherpaOnnxOfflineMachineTranslationDestroyStream(p);
      });
}

Napi::Value StreamSetSourceText(const Napi::CallbackInfo &info) {
  if (info.Length() == 2 && info[0].IsExternal() && info[1].IsString()) {
    SherpaOnnxOfflineTextStreamSetSourceText(
        info[0].As<Napi::External<SherpaOnnxOfflineTextStream>>().Data(),
        info[1].As<Napi::String>().Utf8Value().c_str());
  }
  return info.Env().Undefined();
}

Napi::Value StreamSetOption(const Napi::CallbackInfo &info) {
  if (info.Length() == 3 && info[0].IsExternal() && info[1].IsString() &&
      info[2].IsString()) {
    std::string key = info[1].As<Napi::String>().Utf8Value();
    std::string value = info[2].As<Napi::String>().Utf8Value();
    SherpaOnnxOfflineTextStreamSetOption(
        info[0].As<Napi::External<SherpaOnnxOfflineTextStream>>().Data(),
        key.c_str(), value.c_str());
  }
  return info.Env().Undefined();
}

Napi::Value StreamHasOption(const Napi::CallbackInfo &info) {
  if (info.Length() != 2 || !info[0].IsExternal() || !info[1].IsString()) {
    return Napi::Boolean::New(info.Env(), false);
  }

  std::string key = info[1].As<Napi::String>().Utf8Value();
  return Napi::Boolean::New(
      info.Env(),
      SherpaOnnxOfflineTextStreamHasOption(
          info[0].As<Napi::External<SherpaOnnxOfflineTextStream>>().Data(),
          key.c_str()) != 0);
}

Napi::Value StreamGetOption(const Napi::CallbackInfo &info) {
  if (info.Length() != 2 || !info[0].IsExternal() || !info[1].IsString()) {
    return Napi::String::New(info.Env(), "");
  }

  std::string key = info[1].As<Napi::String>().Utf8Value();
  const char *value = SherpaOnnxOfflineTextStreamGetOption(
      info[0].As<Napi::External<SherpaOnnxOfflineTextStream>>().Data(),
      key.c_str());
  return Napi::String::New(info.Env(), value ? value : "");
}

Napi::Value TranslateStream(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || info.Length() > 4 || !info[0].IsExternal() ||
      !info[1].IsExternal()) {
    Napi::TypeError::New(env, "Pass translator and stream handles")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }

  auto *translator =
      info[0].As<Napi::External<SherpaOnnxOfflineMachineTranslation>>().Data();
  auto *stream =
      info[1].As<Napi::External<SherpaOnnxOfflineTextStream>>().Data();
  SherpaOnnxOfflineMachineTranslationCallback callback = nullptr;
  CallbackData callback_data{
      env, Napi::Function::New(env, [](const Napi::CallbackInfo &) {}),
      env.Undefined()};
  if (info.Length() >= 3 && !info[2].IsNull() && !info[2].IsUndefined()) {
    if (!info[2].IsFunction()) {
      Napi::TypeError::New(env, "The chunk callback must be a function")
          .ThrowAsJavaScriptException();
      return env.Undefined();
    }
    callback_data.callback = info[2].As<Napi::Function>();
    if (info.Length() == 4) {
      callback_data.user_data = info[3];
    }
    callback = TranslationCallback;
  }

  SherpaOnnxOfflineMachineTranslationTranslateStream(
      translator, stream, callback, callback ? &callback_data : nullptr);
  return env.Undefined();
}

Napi::String StreamGetResultAsJson(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 1 || !info[0].IsExternal()) {
    return Napi::String::New(env, "");
  }

  const char *text = SherpaOnnxOfflineMachineTranslationGetResultAsJson(
      info[0].As<Napi::External<SherpaOnnxOfflineTextStream>>().Data());
  std::string result = text ? text : "";
  SherpaOnnxOfflineMachineTranslationFreeText(text);
  return Napi::String::New(env, result);
}

}  // namespace

void InitOfflineMachineTranslation(Napi::Env env, Napi::Object exports) {
  exports.Set("createOfflineMachineTranslation",
              Napi::Function::New(env, CreateMachineTranslation));
  exports.Set("offlineMachineTranslationCreateStream",
              Napi::Function::New(env, CreateTextStream));
  exports.Set("offlineTextStreamSetSourceText",
              Napi::Function::New(env, StreamSetSourceText));
  exports.Set("offlineTextStreamSetOption",
              Napi::Function::New(env, StreamSetOption));
  exports.Set("offlineTextStreamHasOption",
              Napi::Function::New(env, StreamHasOption));
  exports.Set("offlineTextStreamGetOption",
              Napi::Function::New(env, StreamGetOption));
  exports.Set("offlineMachineTranslationTranslateStream",
              Napi::Function::New(env, TranslateStream));
  exports.Set("offlineMachineTranslationGetResultAsJson",
              Napi::Function::New(env, StreamGetResultAsJson));
}
