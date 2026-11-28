namespace ParakeetRuntime.Net.Testing;

internal static class CompletedTask
{
    public static Task<T> Of<T>(Func<T> result, CancellationToken cancellationToken)
    {
        if (cancellationToken.IsCancellationRequested)
            return Task.FromCanceled<T>(cancellationToken);
        try
        {
            return Task.FromResult(result());
        }
        catch (Exception exception)
        {
            return Task.FromException<T>(exception);
        }
    }

    public static Task Of(Action work, CancellationToken cancellationToken) =>
        Of(() =>
        {
            work();
            return true;
        }, cancellationToken);
}
