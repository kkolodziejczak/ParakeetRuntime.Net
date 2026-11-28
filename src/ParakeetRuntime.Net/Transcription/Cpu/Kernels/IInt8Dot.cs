// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Runtime.Intrinsics;

namespace ParakeetRuntime.Net.Transcription.Cpu.Kernels;

internal interface IInt8Dot
{
    static abstract Vector256<int> Start(int blockSum);
    static abstract Vector256<sbyte> Weights(Vector256<sbyte> w);
    static abstract Vector256<int> Add(Vector256<int> sum, Vector256<sbyte> x, Vector256<sbyte> w);
}
