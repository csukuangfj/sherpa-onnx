//! Offline machine translation through the VoxNexus C API.

use crate::utils::to_c_ptr;
use sherpa_onnx_sys as sys;
use std::ffi::{CStr, CString};

#[derive(Clone, Debug, Default)]
pub struct OfflineMachineTranslationVoxNexusModelConfig {
    pub encoder: Option<String>,
    pub decoder: Option<String>,
    pub tokenizer: Option<String>,
}

#[derive(Clone, Debug)]
pub struct OfflineMachineTranslationModelConfig {
    pub voxnexus: OfflineMachineTranslationVoxNexusModelConfig,
    pub num_threads: i32,
    pub provider: Option<String>,
    pub debug: bool,
}

impl Default for OfflineMachineTranslationModelConfig {
    fn default() -> Self {
        Self { voxnexus: Default::default(), num_threads: 1,
               provider: Some("cpu".to_string()), debug: false }
    }
}

#[derive(Clone, Debug)]
pub struct OfflineMachineTranslationConfig {
    pub model: OfflineMachineTranslationModelConfig,
    pub source_language: String,
    pub target_language: String,
    pub max_source_tokens: i32,
    pub max_new_tokens: i32,
    pub split_text: bool,
}

impl Default for OfflineMachineTranslationConfig {
    fn default() -> Self {
        Self { model: Default::default(), source_language: "en".into(),
               target_language: "zh".into(), max_source_tokens: 64,
               max_new_tokens: 128, split_text: true }
    }
}

pub struct OfflineTextStream { ptr: *const sys::OfflineTextStream }
unsafe impl Send for OfflineTextStream {}
unsafe impl Sync for OfflineTextStream {}

impl OfflineTextStream {
    pub fn set_source_text(&self, text: &str) {
        if let Ok(text) = CString::new(text) {
            unsafe { sys::SherpaOnnxOfflineTextStreamSetSourceText(self.ptr, text.as_ptr()) }
        }
    }

    pub fn set_option(&self, key: &str, value: &str) {
        if let (Ok(key), Ok(value)) = (CString::new(key), CString::new(value)) {
            unsafe { sys::SherpaOnnxOfflineTextStreamSetOption(self.ptr, key.as_ptr(), value.as_ptr()) }
        }
    }

    pub fn has_option(&self, key: &str) -> bool {
        CString::new(key).map(|key| unsafe {
            sys::SherpaOnnxOfflineTextStreamHasOption(self.ptr, key.as_ptr()) != 0
        }).unwrap_or(false)
    }

    pub fn get_option(&self, key: &str) -> String {
        let Ok(key) = CString::new(key) else { return String::new() };
        unsafe {
            let value = sys::SherpaOnnxOfflineTextStreamGetOption(self.ptr, key.as_ptr());
            if value.is_null() { String::new() } else { CStr::from_ptr(value).to_string_lossy().into_owned() }
        }
    }

    pub fn result_as_json(&self) -> String {
        unsafe {
            let value = sys::SherpaOnnxOfflineMachineTranslationGetResultAsJson(self.ptr);
            if value.is_null() { return String::new() }
            let result = CStr::from_ptr(value).to_string_lossy().into_owned();
            sys::SherpaOnnxOfflineMachineTranslationFreeText(value);
            result
        }
    }
}

impl Drop for OfflineTextStream {
    fn drop(&mut self) { unsafe { sys::SherpaOnnxOfflineMachineTranslationDestroyStream(self.ptr) } }
}

pub struct OfflineMachineTranslation { ptr: *const sys::OfflineMachineTranslation }

impl OfflineMachineTranslation {
    pub fn create(config: &OfflineMachineTranslationConfig) -> Option<Self> {
        let mut strings = Vec::new();
        let c = sys::OfflineMachineTranslationConfig {
            model: sys::OfflineMachineTranslationModelConfig {
                voxnexus: sys::OfflineMachineTranslationVoxNexusModelConfig {
                    encoder: to_c_ptr(&config.model.voxnexus.encoder, &mut strings),
                    decoder: to_c_ptr(&config.model.voxnexus.decoder, &mut strings),
                    tokenizer: to_c_ptr(&config.model.voxnexus.tokenizer, &mut strings),
                }, num_threads: config.model.num_threads,
                provider: to_c_ptr(&config.model.provider, &mut strings),
                debug: config.model.debug as i32,
            }, source_language: to_c_ptr(&Some(config.source_language.clone()), &mut strings),
            target_language: to_c_ptr(&Some(config.target_language.clone()), &mut strings),
            max_source_tokens: config.max_source_tokens, max_new_tokens: config.max_new_tokens,
            split_text: if config.split_text { 1 } else { -1 },
        };
        let ptr = unsafe { sys::SherpaOnnxCreateOfflineMachineTranslation(&c) };
        if ptr.is_null() { None } else { Some(Self { ptr }) }
    }

    pub fn create_stream(&self) -> OfflineTextStream {
        OfflineTextStream { ptr: unsafe { sys::SherpaOnnxOfflineMachineTranslationCreateStream(self.ptr) } }
    }

    pub fn translate_stream(&self, stream: &OfflineTextStream) {
        unsafe { sys::SherpaOnnxOfflineMachineTranslationTranslateStream(self.ptr, stream.ptr, None, std::ptr::null_mut()) }
    }
}

impl Drop for OfflineMachineTranslation {
    fn drop(&mut self) { unsafe { sys::SherpaOnnxDestroyOfflineMachineTranslation(self.ptr) } }
}
