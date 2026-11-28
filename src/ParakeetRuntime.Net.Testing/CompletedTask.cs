namespace ParakeetRuntime.Net.Testing;

internal static class CompletedTask
{
    public static Task<T> Of<T>(Func<T> result)
    {
        try
        {
            return Task.FromResult(result());
        }
        catch (OperationCanceledException cancelled)
        {
            return Cancelled<T>(cancelled.CancellationToken);
        }
        catch (Exception exception)
        {
            return Task.FromException<T>(exception);
        }
    }

    private static Task<T> Cancelled<T>(CancellationToken cancellationToken)
    {
        var cancelled = new TaskCompletionSource<T>();
        cancelled.SetCanceled(cancellationToken);
        return cancelled.Task;
    }

    public static Task Of(Action work) =>
        Of(() =>
        {
            work();
            return true;
        });
}
