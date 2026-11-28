// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Text;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription;

internal sealed class Vocabulary(string[] pieces)
{
    const char WordStart = '▁';
    const string NoSpaceBefore = ".,?!;:%)]}-", NoSpaceAfter = "([{-";

    public static Vocabulary Read(Gguf g) => new(g.Strings("asr.tokenizer.vocab"));

    public string TextOf(List<int> tokens)
    {
        var bytes = new List<byte>();
        foreach (var t in tokens)
        {
            var piece = pieces[t];
            if (IsRawByte(piece)) bytes.Add(Convert.ToByte(piece.Substring(3, 2), 16));
            else bytes.AddRange(Encoding.UTF8.GetBytes(piece.Replace(WordStart, ' ')));
        }
        return WithNemoPunctuationSpacing(Encoding.UTF8.GetString(bytes.ToArray()).Trim());
    }

    static bool IsRawByte(string piece) => piece.Length == 6 && piece.StartsWith("<0x") && piece.EndsWith('>');

    static string WithNemoPunctuationSpacing(string s)
    {
        var o = new StringBuilder();
        for (int i = 0; i < s.Length; i++)
        {
            char ch = s[i];
            if (NoSpaceBefore.Contains(ch)) DropTrailingSpaces(o);
            o.Append(ch);
            if (NoSpaceAfter.Contains(ch)) i = IndexOfLastSpaceAfter(s, i);
        }
        return o.ToString();
    }

    static void DropTrailingSpaces(StringBuilder o)
    {
        while (o.Length > 0 && o[^1] == ' ') o.Length--;
    }

    static int IndexOfLastSpaceAfter(string s, int i)
    {
        while (i + 1 < s.Length && s[i + 1] == ' ') i++;
        return i;
    }
}
