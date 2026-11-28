using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using static ParakeetRuntime.Net.Transcription.Gpu.Direct3D.D3D12Native;

namespace ParakeetRuntime.Net.Transcription.Gpu.Direct3D;

internal static unsafe class EmbeddedShaders
{
    private const string ComputeShaderTarget = "cs_5_1";

    public static byte[] Bytecode(string shaderFile, string entryPoint)
    {
        using var bytecode = Assembly.GetExecutingAssembly().GetManifestResourceStream(EmbeddedBytecodeName(shaderFile, entryPoint));
        if (bytecode is null)
            return CompileToBytecode(EmbeddedSource(shaderFile), shaderFile, entryPoint);
        var bytes = new byte[bytecode.Length];
        bytecode.ReadExactly(bytes);
        return bytes;
    }

    internal static string EmbeddedBytecodeName(string shaderFile, string entryPoint) => $"Shaders/{shaderFile}.{entryPoint}.dxbc";

    internal static string EmbeddedSource(string shaderFile)
    {
        var asm = Assembly.GetExecutingAssembly();
        var name = asm.GetManifestResourceNames().FirstOrDefault(n => n.EndsWith("." + shaderFile, StringComparison.OrdinalIgnoreCase))
            ?? throw new InvalidOperationException($"Embedded HLSL shader resource ending with '{shaderFile}' was not found.");
        using var stream = asm.GetManifestResourceStream(name)!;
        using var reader = new StreamReader(stream, Encoding.UTF8);
        return reader.ReadToEnd();
    }

    internal static byte[] CompileToBytecode(string hlslSource, string sourceName, string entryPoint)
    {
        var srcBytes = Encoding.UTF8.GetBytes(hlslSource);
        var nameBytes = Encoding.ASCII.GetBytes(sourceName + '\0');
        var entryBytes = Encoding.ASCII.GetBytes(entryPoint + '\0');
        var targetBytes = Encoding.ASCII.GetBytes(ComputeShaderTarget + '\0');

        nint codeBlob = 0, errBlob = 0;
        try
        {
            fixed (byte* pSrc = srcBytes, pName = nameBytes, pEntry = entryBytes, pTarget = targetBytes)
            {
                int hr = D3DCompile(
                    pSrc, (nuint)srcBytes.Length, pName, 0, 0, pEntry, pTarget,
                    D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &codeBlob, &errBlob);
                if (hr < 0)
                    throw new InvalidOperationException($"HLSL compile failed for {sourceName}:{entryPoint}: {CompileError(hr, errBlob)}");
            }
            return new ReadOnlySpan<byte>((void*)GetBufferPointer(codeBlob), checked((int)GetBufferSize(codeBlob))).ToArray();
        }
        finally
        {
            SafeRelease(ref errBlob);
            SafeRelease(ref codeBlob);
        }
    }

    private static string? CompileError(int hr, nint errBlob) => errBlob != 0
        ? Marshal.PtrToStringAnsi(GetBufferPointer(errBlob), (int)GetBufferSize(errBlob))
        : $"HRESULT 0x{hr:X8}";
}
