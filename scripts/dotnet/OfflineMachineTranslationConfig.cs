/// Copyright (c)  2026  Xiaomi Corporation

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct OfflineMachineTranslationModelConfig
    {
        public OfflineMachineTranslationModelConfig()
        {
            VoxNexus = new OfflineMachineTranslationVoxNexusModelConfig();
            NumThreads = 1;
            Provider = "cpu";
            Debug = 0;
        }

        public OfflineMachineTranslationVoxNexusModelConfig VoxNexus;
        public int NumThreads;

        [MarshalAs(UnmanagedType.LPStr)]
        public string Provider;

        public int Debug;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct OfflineMachineTranslationConfig
    {
        public OfflineMachineTranslationConfig()
        {
            Model = new OfflineMachineTranslationModelConfig();
            SourceLanguage = "";
            TargetLanguage = "";
            MaxSourceTokens = 64;
            MaxNewTokens = 128;
            SplitText = 1;
        }

        public OfflineMachineTranslationModelConfig Model;

        [MarshalAs(UnmanagedType.LPStr)]
        public string SourceLanguage;

        [MarshalAs(UnmanagedType.LPStr)]
        public string TargetLanguage;

        public int MaxSourceTokens;
        public int MaxNewTokens;
        public int SplitText;
    }
}
