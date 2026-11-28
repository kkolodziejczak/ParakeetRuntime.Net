// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.X86;
using System.Runtime.Intrinsics;

namespace ParakeetRuntime.Net.Transcription.Cpu.Kernels;

internal struct VnniDot : IInt8Dot
{
    const int UnsignedWeightOffset = 128;
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector256<int> Start(int blockSum) => Vector256.Create(-UnsignedWeightOffset * blockSum);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector256<sbyte> Weights(Vector256<sbyte> w) => w ^ Vector256.Create(sbyte.MinValue);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector256<int> Add(Vector256<int> sum, Vector256<sbyte> x, Vector256<sbyte> w) => AvxVnni.MultiplyWideningAndAdd(sum, w.AsByte(), x);
}
