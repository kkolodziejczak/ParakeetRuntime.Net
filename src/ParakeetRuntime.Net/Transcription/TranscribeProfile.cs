// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Diagnostics;

namespace ParakeetRuntime.Net.Transcription;

internal readonly record struct TranscribeProfile(double MelMs, double SubsampleMs, double EncoderMs, double DecodeMs)
{
    public double TotalMs => MelMs + SubsampleMs + EncoderMs + DecodeMs;

    public static double Milliseconds(long fromTimestamp, long toTimestamp) => (toTimestamp - fromTimestamp) * (1000.0 / Stopwatch.Frequency);
}
