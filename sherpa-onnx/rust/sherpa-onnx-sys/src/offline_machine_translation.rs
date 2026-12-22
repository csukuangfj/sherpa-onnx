#![allow(non_camel_case_types)]

use std::os::raw::{c_char, c_void};

#[repr(C)]
pub struct OfflineMachineTranslationVoxNexusModelConfig {
    pub encoder: *const c_char,
    pub decoder: *const c_char,
    pub tokenizer: *const c_char,
}

#[repr(C)]
pub struct OfflineMachineTranslationModelConfig {
    pub voxnexus: OfflineMachineTranslationVoxNexusModelConfig,
    pub num_threads: i32,
    pub provider: *const c_char,
    pub debug: i32,
}

#[repr(C)]
pub struct OfflineMachineTranslationConfig {
    pub model: OfflineMachineTranslationModelConfig,
    pub source_language: *const c_char,
    pub target_language: *const c_char,
    pub max_source_tokens: i32,
    pub max_new_tokens: i32,
    pub split_text: i32,
}

#[repr(C)]
pub struct OfflineMachineTranslation {
    _private: [u8; 0],
}

#[repr(C)]
pub struct OfflineTextStream {
    _private: [u8; 0],
}

pub type Callback = Option<unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    i64,
    i64,
    i64,
    i64,
    f32,
    *mut c_void,
) -> i32>;

extern "C" {
    pub fn SherpaOnnxCreateOfflineMachineTranslation(
        config: *const OfflineMachineTranslationConfig,
    ) -> *const OfflineMachineTranslation;
    pub fn SherpaOnnxDestroyOfflineMachineTranslation(
        translator: *const OfflineMachineTranslation,
    );
    pub fn SherpaOnnxOfflineMachineTranslationCreateStream(
        translator: *const OfflineMachineTranslation,
    ) -> *const OfflineTextStream;
    pub fn SherpaOnnxOfflineMachineTranslationDestroyStream(stream: *const OfflineTextStream);
    pub fn SherpaOnnxOfflineTextStreamSetSourceText(
        stream: *const OfflineTextStream,
        text: *const c_char,
    );
    pub fn SherpaOnnxOfflineTextStreamSetOption(
        stream: *const OfflineTextStream,
        key: *const c_char,
        value: *const c_char,
    );
    pub fn SherpaOnnxOfflineTextStreamHasOption(
        stream: *const OfflineTextStream,
        key: *const c_char,
    ) -> i32;
    pub fn SherpaOnnxOfflineTextStreamGetOption(
        stream: *const OfflineTextStream,
        key: *const c_char,
    ) -> *const c_char;
    pub fn SherpaOnnxOfflineMachineTranslationTranslateStream(
        translator: *const OfflineMachineTranslation,
        stream: *const OfflineTextStream,
        callback: Callback,
        user_data: *mut c_void,
    );
    pub fn SherpaOnnxOfflineMachineTranslationGetResultAsJson(
        stream: *const OfflineTextStream,
    ) -> *const c_char;
    pub fn SherpaOnnxOfflineMachineTranslationFreeText(text: *const c_char);
}
