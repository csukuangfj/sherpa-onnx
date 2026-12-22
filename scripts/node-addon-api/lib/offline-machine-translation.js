/** @typedef {import('./types').OfflineMachineTranslationConfig} OfflineMachineTranslationConfig */
/** @typedef {import('./types').OfflineTranslationChunkResult} OfflineTranslationChunkResult */

const addon = require('./addon.js');

class OfflineTextStream {
  constructor(handle) {
    this.handle = handle;
  }

  /** Set UTF-8 source text and clear the previous translation result. */
  setSourceText(text) {
    addon.offlineTextStreamSetSourceText(this.handle, text);
  }

  /** Set a string-valued per-request option. */
  setOption(key, value) {
    addon.offlineTextStreamSetOption(this.handle, key, value);
  }

  /** Return whether the stream has an option named `key`. */
  hasOption(key) {
    return addon.offlineTextStreamHasOption(this.handle, key);
  }

  /** Return an option value or an empty string when it is unset. */
  getOption(key) {
    return addon.offlineTextStreamGetOption(this.handle, key);
  }

  /** Return the complete translation result as an indented JSON string. */
  getResultAsJson() {
    return addon.offlineMachineTranslationGetResultAsJson(this.handle);
  }

  free() {
    this.handle = null;
  }
}

class OfflineMachineTranslation {
  /** @param {OfflineMachineTranslationConfig} config */
  constructor(config) {
    this.handle = addon.createOfflineMachineTranslation(config);
  }

  createStream() {
    return new OfflineTextStream(
        addon.offlineMachineTranslationCreateStream(this.handle));
  }

  /**
   * Translate one stream. Each completed chunk is copied into a JavaScript
   * object before the callback is called. Return false to cancel after that
   * chunk. `userData` is passed back on every callback.
   *
   * @param {OfflineTextStream} stream
   * @param {(chunk: OfflineTranslationChunkResult, userData: *) => boolean} [callback]
   * @param {*} [userData]
   */
  translateStream(stream, callback = null, userData = null) {
    addon.offlineMachineTranslationTranslateStream(
        this.handle, stream.handle, callback, userData);
  }

  free() {
    this.handle = null;
  }
}

module.exports = {OfflineMachineTranslation, OfflineTextStream};
