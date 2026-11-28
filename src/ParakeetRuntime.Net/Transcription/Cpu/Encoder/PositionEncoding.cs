// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
namespace ParakeetRuntime.Net.Transcription.Cpu.Encoder;

internal sealed class PositionEncoding(float[] table, int width)
{
    public const int TwentySecondsOfEncoderFrames = 251;

    public int Rows { get; } = table.Length / width;

    public (float[] Slice, int Count) RelativePositionsOf(int T)
    {
        int start = (Rows + 1) / 2 - T, P = 2 * T - 1;
        var pos = EncoderScratch.Rent(P * width);
        Array.Copy(table, (long)start * width, pos, 0, (long)P * width);
        return (pos, P);
    }
}
