namespace ParakeetRuntime.Net.Transcription.Gpu.Direct3D;

internal sealed record AdapterChoice(long MinimumMemoryBytes, string? NameFilter, bool IntegratedGpuAllowed)
{
    public bool Accepts(AdapterDescription adapter) => !adapter.IsSoftware && IsNamed(adapter.Name);

    private bool IsNamed(string adapterName) =>
        string.IsNullOrWhiteSpace(NameFilter) || adapterName.Contains(NameFilter, StringComparison.OrdinalIgnoreCase);
}
