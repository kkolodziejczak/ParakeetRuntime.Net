// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Text;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription;

internal sealed class Vocabulary(string[] pieces)
{
    const char WordStart = '▁';
    const string NoSpaceBefore = ".,?!;:%)]}-", NoSpaceAfter = "([{-";
    internal const int SamplesPerEncoderFrame = 1280;

    public static Vocabulary Read(Gguf g) => new(g.Strings("asr.tokenizer.vocab"));

    public string TextOf(List<int> tokens)
    {
        var bytes = new List<byte>();
        foreach (var t in tokens)
            AppendPieceBytes(bytes, pieces[t]);
        return WithNemoPunctuationSpacing(Encoding.UTF8.GetString(bytes.ToArray()).Trim());
    }

    public List<TimedWord> TimedWordsOf(IReadOnlyList<DecodedToken> tokens, long baseSampleOffset, long maxSample)
    {
        var taggedBytes = TaggedBytesOf(tokens);
        var taggedChars = DecodeUtf8TaggedChars(taggedBytes);
        var spaced = ApplyNemoSpacing(taggedChars);
        return SplitIntoTimedWords(spaced, baseSampleOffset, maxSample);
    }

    private void AppendPieceBytes(List<byte> bytes, string piece)
    {
        if (IsRawByte(piece))
            bytes.Add(Convert.ToByte(piece.Substring(3, 2), 16));
        else
            bytes.AddRange(Encoding.UTF8.GetBytes(piece.Replace(WordStart, ' ')));
    }

    private List<(byte Value, int TokenIndex, DecodedToken Token)> TaggedBytesOf(IReadOnlyList<DecodedToken> tokens)
    {
        var tagged = new List<(byte, int, DecodedToken)>();
        var scratch = new List<byte>(16);
        for (int i = 0; i < tokens.Count; i++)
        {
            scratch.Clear();
            AppendPieceBytes(scratch, pieces[tokens[i].Id]);
            foreach (var b in scratch)
                tagged.Add((b, i, tokens[i]));
        }
        return tagged;
    }

    private static List<(char Ch, int TokenIndex, DecodedToken Token)> DecodeUtf8TaggedChars(
        List<(byte Value, int TokenIndex, DecodedToken Token)> tagged)
    {
        var raw = new byte[tagged.Count];
        for (int i = 0; i < tagged.Count; i++)
            raw[i] = tagged[i].Value;
        var chars = new List<(char, int, DecodedToken)>(tagged.Count);
        int pos = 0;
        while (pos < raw.Length)
            pos += AppendNextDecodedChar(raw, pos, tagged, chars);
        return chars;
    }

    private static int AppendNextDecodedChar(
        byte[] raw,
        int pos,
        List<(byte Value, int TokenIndex, DecodedToken Token)> tagged,
        List<(char Ch, int TokenIndex, DecodedToken Token)> chars)
    {
        var status = Rune.DecodeFromUtf8(raw.AsSpan(pos), out var rune, out int consumed);
        int step = status == System.Buffers.OperationStatus.Done ? consumed : 1;
        string text = status == System.Buffers.OperationStatus.Done ? rune.ToString() : "\uFFFD";
        var source = tagged[pos];
        foreach (char ch in text)
            chars.Add((ch, source.TokenIndex, source.Token));
        return step;
    }

    private static List<(char Ch, int TokenIndex, DecodedToken Token)> ApplyNemoSpacing(
        List<(char Ch, int TokenIndex, DecodedToken Token)> input)
    {
        var result = new List<(char, int, DecodedToken)>(input.Count);
        for (int i = 0; i < input.Count; i++)
        {
            var item = input[i];
            if (NoSpaceBefore.Contains(item.Ch))
                DropTrailingSpaces(result);
            result.Add(item);
            if (NoSpaceAfter.Contains(item.Ch))
                i = IndexOfLastSpaceAfter(input, i);
        }
        return result;
    }

    private static List<TimedWord> SplitIntoTimedWords(
        List<(char Ch, int TokenIndex, DecodedToken Token)> chars,
        long baseSampleOffset,
        long maxSample)
    {
        var words = new List<TimedWord>();
        int i = 0;
        while (i < chars.Count)
        {
            i = SkipSpaces(chars, i);
            if (i >= chars.Count)
                break;
            int end = FindWordEnd(chars, i);
            words.Add(BuildTimedWord(chars, i, end, baseSampleOffset, maxSample));
            i = end;
        }
        return words;
    }

    private static int SkipSpaces(List<(char Ch, int TokenIndex, DecodedToken Token)> chars, int start)
    {
        int i = start;
        while (i < chars.Count && chars[i].Ch == ' ')
            i++;
        return i;
    }

    private static int FindWordEnd(List<(char Ch, int TokenIndex, DecodedToken Token)> chars, int start)
    {
        int i = start;
        while (i < chars.Count && chars[i].Ch != ' ')
            i++;
        return i;
    }

    private static TimedWord BuildTimedWord(
        List<(char Ch, int TokenIndex, DecodedToken Token)> chars,
        int start,
        int end,
        long baseSampleOffset,
        long maxSample)
    {
        var text = new StringBuilder(end - start);
        int minFrame = int.MaxValue, maxFrame = 0, lastTokenIndex = -1, tokenCount = 0;
        double confSum = 0.0;
        for (int i = start; i < end; i++)
        {
            text.Append(chars[i].Ch);
            if (chars[i].TokenIndex != lastTokenIndex)
            {
                lastTokenIndex = chars[i].TokenIndex;
                var tok = chars[i].Token;
                minFrame = Math.Min(minFrame, tok.Frame);
                maxFrame = Math.Max(maxFrame, tok.Frame);
                confSum += tok.Confidence;
                tokenCount++;
            }
        }
        long startSample = Math.Clamp(baseSampleOffset + (long)minFrame * SamplesPerEncoderFrame, baseSampleOffset, maxSample);
        long endSample = Math.Clamp(baseSampleOffset + (long)(maxFrame + 1) * SamplesPerEncoderFrame, startSample, maxSample);
        return new TimedWord(text.ToString(), startSample, endSample, (float)(confSum / Math.Max(tokenCount, 1)));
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

    static void DropTrailingSpaces(List<(char Ch, int TokenIndex, DecodedToken Token)> o)
    {
        while (o.Count > 0 && o[^1].Ch == ' ') o.RemoveAt(o.Count - 1);
    }

    static int IndexOfLastSpaceAfter(string s, int i)
    {
        while (i + 1 < s.Length && s[i + 1] == ' ') i++;
        return i;
    }

    static int IndexOfLastSpaceAfter(List<(char Ch, int TokenIndex, DecodedToken Token)> s, int i)
    {
        while (i + 1 < s.Count && s[i + 1].Ch == ' ') i++;
        return i;
    }
}
