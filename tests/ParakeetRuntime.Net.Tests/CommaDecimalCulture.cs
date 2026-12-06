using System.Globalization;

namespace ParakeetRuntime.Net.Tests;

internal sealed class CommaDecimalCulture : IDisposable
{
    private readonly CultureInfo previous = CultureInfo.CurrentCulture;

    public CommaDecimalCulture() => CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("pl-PL");

    public void Dispose() => CultureInfo.CurrentCulture = previous;
}
