namespace ParakeetRuntime.Net.AudioConversion;

internal static class WavRejection
{
    public static InvalidDataException Because(WavProblem problem, string message) =>
        new(message) { Data = { [nameof(WavProblem)] = problem } };

    public static InvalidDataException TooLong(TimeSpan longest) =>
        Because(WavProblem.TooLong, $"The audio is longer than {longest.TotalMinutes:0.##} minutes, the most one call transcribes.");

    public static WavProblem ProblemOf(InvalidDataException rejection) =>
        rejection.Data[nameof(WavProblem)] is WavProblem problem ? problem : WavProblem.Damaged;
}
