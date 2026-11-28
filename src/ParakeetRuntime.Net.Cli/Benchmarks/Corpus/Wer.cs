using System.Globalization;
using System.Text;

namespace ParakeetRuntime.Net.Cli.Benchmarks.Corpus;

internal sealed record Wer(int Errors, int Words)
{
    public string Percent => $"{100.0 * Errors / Words:0.00}%";

    public override string ToString() => $"{Percent} ({Errors} of {Words} words)";

    public static Wer Measure(IEnumerable<(string Expected, string Actual)> pairs)
    {
        int errors = 0, words = 0;
        foreach (var (expected, actual) in pairs)
        {
            var e = LowercaseWordsBetweenNonAlphanumerics(expected);
            errors += Edits(e, LowercaseWordsBetweenNonAlphanumerics(actual));
            words += e.Length;
        }
        return new Wer(errors, words);
    }

    private static string[] LowercaseWordsBetweenNonAlphanumerics(string text)
    {
        var kept = new StringBuilder();
        foreach (var rune in text.ToLowerInvariant().EnumerateRunes())
            kept.Append(Rune.GetUnicodeCategory(rune) is >= UnicodeCategory.UppercaseLetter and <= UnicodeCategory.OtherLetter
                or UnicodeCategory.DecimalDigitNumber or UnicodeCategory.LetterNumber or UnicodeCategory.OtherNumber
                ? rune.ToString() : " ");
        return kept.ToString().Split(' ', StringSplitOptions.RemoveEmptyEntries);
    }

    private static int Edits(string[] a, string[] b)
    {
        var row = Enumerable.Range(0, b.Length + 1).ToArray();
        for (var i = 1; i <= a.Length; i++)
        {
            int previous = row[0];
            row[0] = i;
            for (var j = 1; j <= b.Length; j++)
            {
                var substitution = previous + (a[i - 1] == b[j - 1] ? 0 : 1);
                previous = row[j];
                row[j] = Math.Min(Math.Min(row[j] + 1, row[j - 1] + 1), substitution);
            }
        }
        return row[b.Length];
    }
}
