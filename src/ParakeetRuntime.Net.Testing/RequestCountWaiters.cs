namespace ParakeetRuntime.Net.Testing;

internal sealed class RequestCountWaiters
{
    private readonly List<(int Count, TaskCompletionSource Reached)> waiting = [];

    public Task WhenReached(int count, int current)
    {
        if (current >= count)
            return Task.CompletedTask;
        var reached = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        waiting.Add((count, reached));
        return reached.Task;
    }

    public void Reached(int current)
    {
        foreach (var waiter in waiting.Where(waiter => waiter.Count <= current))
            waiter.Reached.TrySetResult();
        waiting.RemoveAll(waiter => waiter.Count <= current);
    }

    public void Fail(Exception failure)
    {
        foreach (var waiter in waiting)
            waiter.Reached.TrySetException(failure);
        waiting.Clear();
    }
}
