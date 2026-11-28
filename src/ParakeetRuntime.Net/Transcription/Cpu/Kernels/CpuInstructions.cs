// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Runtime.Intrinsics.X86;

namespace ParakeetRuntime.Net.Transcription.Cpu.Kernels;

internal static class CpuInstructions
{
    public static readonly bool HasAvx2AndFma = Avx2.IsSupported && Fma.IsSupported;

    public static readonly Int8Path BestInt8Path =
        Supports(Int8Path.AvxVnniInt8) ? Int8Path.AvxVnniInt8
        : Supports(Int8Path.AvxVnni) ? Int8Path.AvxVnni
        : Supports(Int8Path.Avx2) ? Int8Path.Avx2
        : Int8Path.Portable;

    public static bool Supports(Int8Path path) => path switch
    {
        Int8Path.Portable => true,
        Int8Path.Avx2 => HasAvx2AndFma,
        Int8Path.AvxVnni => HasAvx2AndFma && AvxVnni.IsSupported,
        Int8Path.AvxVnniInt8 => HasAvx2AndFma && AvxVnniInt8.IsSupported,
        _ => false,
    };
}
