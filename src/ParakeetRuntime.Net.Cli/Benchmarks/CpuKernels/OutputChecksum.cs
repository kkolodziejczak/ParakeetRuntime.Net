namespace ParakeetRuntime.Net.Cli.Benchmarks.CpuKernels;

internal static class OutputChecksum
{
    private const ulong FnvOffsetBasis = 14695981039346656037UL, FnvPrime = 1099511628211UL;

    public static string Of(float[] values)
    {
        var hash = FnvOffsetBasis;
        foreach (var value in values)
            hash = (hash ^ (uint)BitConverter.SingleToInt32Bits(value)) * FnvPrime;
        return $"bits {hash:X16}";
    }
}
