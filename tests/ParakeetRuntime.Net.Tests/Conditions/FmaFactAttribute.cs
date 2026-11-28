using System.Numerics;

namespace ParakeetRuntime.Net.Tests.Conditions;

internal sealed class FmaFactAttribute : FactAttribute
{
    public FmaFactAttribute()
    {
        if (Vector<float>.Count != 8 || !System.Runtime.Intrinsics.X86.Fma.IsSupported)
            Skip = "The pinned bits are for 256-bit vectors with FMA.";
    }
}
