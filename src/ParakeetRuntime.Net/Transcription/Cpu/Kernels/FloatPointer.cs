// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Runtime.CompilerServices;

namespace ParakeetRuntime.Net.Transcription.Cpu.Kernels;

internal static unsafe class FloatPointer
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float* OffsetOrNull(float* start, int by) => start == null ? null : start + by;
}
