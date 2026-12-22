/// Copyright (c)  2026  Xiaomi Corporation

using System;
using System.Runtime.InteropServices;
using System.Text;

namespace SherpaOnnx
{
    public delegate bool OfflineTranslationCallback(
        OfflineTranslationChunkResult chunk);

    public sealed class OfflineTextStream : IDisposable
    {
        internal OfflineTextStream(IntPtr handle)
        {
            _handle = new HandleRef(this, handle);
        }

        internal IntPtr Handle => _handle.Handle;

        public void SetSourceText(string text)
        {
            byte[] bytes = Utf8Bytes(text);
            SherpaOnnxOfflineTextStreamSetSourceText(Handle, bytes);
        }

        public void SetOption(string key, string value)
        {
            SherpaOnnxOfflineTextStreamSetOption(Handle, key, value);
        }

        public bool HasOption(string key)
        {
            return SherpaOnnxOfflineTextStreamHasOption(Handle, key) != 0;
        }

        public string GetOption(string key)
        {
            IntPtr p = SherpaOnnxOfflineTextStreamGetOption(Handle, key);
            return ReadUtf8(p);
        }

        public string GetResultAsJson()
        {
            IntPtr p = SherpaOnnxOfflineMachineTranslationGetResultAsJson(Handle);
            return ReadAndFreeUtf8(p);
        }

        public void Dispose()
        {
            Cleanup();
            GC.SuppressFinalize(this);
        }

        ~OfflineTextStream()
        {
            Cleanup();
        }

        private void Cleanup()
        {
            SherpaOnnxOfflineMachineTranslationDestroyStream(Handle);
            _handle = new HandleRef(this, IntPtr.Zero);
        }

        private HandleRef _handle;

        private static byte[] Utf8Bytes(string text)
        {
            byte[] utf8 = Encoding.UTF8.GetBytes(text ?? "");
            byte[] result = new byte[utf8.Length + 1];
            Array.Copy(utf8, result, utf8.Length);
            return result;
        }

        private static string ReadUtf8(IntPtr p)
        {
            if (p == IntPtr.Zero)
            {
                return "";
            }

            int length = 0;
            while (Marshal.ReadByte(p, length) != 0)
            {
                ++length;
            }

            byte[] bytes = new byte[length];
            Marshal.Copy(p, bytes, 0, length);
            return Encoding.UTF8.GetString(bytes);
        }

        private static string ReadAndFreeUtf8(IntPtr p)
        {
            if (p == IntPtr.Zero)
            {
                return "";
            }

            try
            {
                int length = 0;
                while (Marshal.ReadByte(p, length) != 0)
                {
                    ++length;
                }

                byte[] bytes = new byte[length];
                Marshal.Copy(p, bytes, 0, length);
                return Encoding.UTF8.GetString(bytes);
            }
            finally
            {
                SherpaOnnxOfflineMachineTranslationFreeText(p);
            }
        }

        [DllImport(Dll.Filename)]
        private static extern void SherpaOnnxOfflineTextStreamSetSourceText(
            IntPtr stream, [MarshalAs(UnmanagedType.LPArray)] byte[] text);

        [DllImport(Dll.Filename)]
        private static extern void SherpaOnnxOfflineTextStreamSetOption(
            IntPtr stream, [MarshalAs(UnmanagedType.LPStr)] string key,
            [MarshalAs(UnmanagedType.LPStr)] string value);

        [DllImport(Dll.Filename)]
        private static extern int SherpaOnnxOfflineTextStreamHasOption(
            IntPtr stream, [MarshalAs(UnmanagedType.LPStr)] string key);

        [DllImport(Dll.Filename)]
        private static extern IntPtr SherpaOnnxOfflineTextStreamGetOption(
            IntPtr stream, [MarshalAs(UnmanagedType.LPStr)] string key);

        [DllImport(Dll.Filename)]
        private static extern IntPtr
            SherpaOnnxOfflineMachineTranslationGetResultAsJson(IntPtr stream);

        [DllImport(Dll.Filename)]
        private static extern void SherpaOnnxOfflineMachineTranslationFreeText(
            IntPtr text);

        [DllImport(Dll.Filename)]
        private static extern void SherpaOnnxOfflineMachineTranslationDestroyStream(
            IntPtr stream);
    }

    public sealed class OfflineMachineTranslation : IDisposable
    {
        public OfflineMachineTranslation(OfflineMachineTranslationConfig config)
        {
            IntPtr p = SherpaOnnxCreateOfflineMachineTranslation(ref config);
            _handle = new HandleRef(this, p);
        }

        public OfflineTextStream CreateStream()
        {
            IntPtr p = SherpaOnnxOfflineMachineTranslationCreateStream(Handle);
            return new OfflineTextStream(p);
        }

        public void TranslateStream(OfflineTextStream stream,
            OfflineTranslationCallback callback = null)
        {
            Callback callbackWrapper = null;
            if (callback != null)
            {
                callbackWrapper = (source, target, begin, end, input, output,
                                   progress, userData) =>
                {
                    var chunk = new OfflineTranslationChunkResult
                    {
                        SourceText = ReadUtf8(source),
                        Text = ReadUtf8(target),
                        SourceBegin = begin,
                        SourceEnd = end,
                        InputTokens = input,
                        GeneratedTokens = output,
                        Progress = progress,
                    };
                    return callback(chunk) ? 1 : 0;
                };
            }

            SherpaOnnxOfflineMachineTranslationTranslateStream(
                Handle, stream.Handle, callbackWrapper, IntPtr.Zero);
        }

        public void Dispose()
        {
            Cleanup();
            GC.SuppressFinalize(this);
        }

        ~OfflineMachineTranslation()
        {
            Cleanup();
        }

        private IntPtr Handle => _handle.Handle;

        private void Cleanup()
        {
            SherpaOnnxDestroyOfflineMachineTranslation(Handle);
            _handle = new HandleRef(this, IntPtr.Zero);
        }

        private static string ReadUtf8(IntPtr p)
        {
            if (p == IntPtr.Zero)
            {
                return "";
            }

            int length = 0;
            while (Marshal.ReadByte(p, length) != 0)
            {
                ++length;
            }

            byte[] bytes = new byte[length];
            Marshal.Copy(p, bytes, 0, length);
            return Encoding.UTF8.GetString(bytes);
        }

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        private delegate int Callback(IntPtr sourceText, IntPtr targetText,
                                      long sourceBegin, long sourceEnd,
                                      long inputTokens, long generatedTokens,
                                      float progress, IntPtr userData);

        private HandleRef _handle;

        [DllImport(Dll.Filename)]
        private static extern IntPtr SherpaOnnxCreateOfflineMachineTranslation(
            ref OfflineMachineTranslationConfig config);

        [DllImport(Dll.Filename)]
        private static extern void SherpaOnnxDestroyOfflineMachineTranslation(
            IntPtr translator);

        [DllImport(Dll.Filename)]
        private static extern IntPtr
            SherpaOnnxOfflineMachineTranslationCreateStream(IntPtr translator);

        [DllImport(Dll.Filename)]
        private static extern void
            SherpaOnnxOfflineMachineTranslationTranslateStream(
                IntPtr translator, IntPtr stream, Callback callback,
                IntPtr userData);
    }
}
