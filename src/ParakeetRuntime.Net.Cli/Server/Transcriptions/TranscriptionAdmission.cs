namespace ParakeetRuntime.Net.Cli.Server.Transcriptions;

internal sealed class TranscriptionAdmission
{
    private const int MostRunning = 1, MostWaiting = 1;
    private readonly SemaphoreSlim admitted = new(MostRunning + MostWaiting);
    private readonly SemaphoreSlim running = new(MostRunning);

    public bool TryAdmit() => admitted.Wait(0);

    public async Task RunInTurnAsync(Func<Task> transcription, CancellationToken aborted)
    {
        try
        {
            await running.WaitAsync(aborted);
            try
            {
                await transcription();
            }
            finally
            {
                running.Release();
            }
        }
        finally
        {
            admitted.Release();
        }
    }
}
