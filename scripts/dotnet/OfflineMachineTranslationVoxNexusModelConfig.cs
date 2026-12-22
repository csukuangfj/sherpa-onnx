/// Copyright (c)  2026  Xiaomi Corporation

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct OfflineMachineTranslationVoxNexusModelConfig
    {
        public OfflineMachineTranslationVoxNexusModelConfig()
        {
            Encoder = "";
            Decoder = "";
            Tokenizer = "";
        }

        [MarshalAs(UnmanagedType.LPStr)]
        public string Encoder;

        [MarshalAs(UnmanagedType.LPStr)]
        public string Decoder;

        [MarshalAs(UnmanagedType.LPStr)]
        public string Tokenizer;
    }
}
