/// Copyright (c)  2026  Xiaomi Corporation

namespace SherpaOnnx
{
    public sealed class OfflineTranslationChunkResult
    {
        public long SourceBegin { get; internal set; }
        public long SourceEnd { get; internal set; }
        public string SourceText { get; internal set; } = "";
        public string Text { get; internal set; } = "";
        public long InputTokens { get; internal set; }
        public long GeneratedTokens { get; internal set; }
        public float Progress { get; internal set; }
    }
}
