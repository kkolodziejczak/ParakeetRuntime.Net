// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Buffers;
using System.Text;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription;

internal sealed class Vocabulary(string[] pieces)
{
    const char WordStart = '▁';
    const string NoSpaceBefore = ".,?!;:%)]}-", NoSpaceAfter = "([{-";
    internal const int SamplesPerEncoderFrame = 1280;

    private readonly record struct TaggedByte(byte Value, int TokenIndex, DecodedToken Token);
    private readonly record struct TaggedChar(char Ch, int ByteStart, int ByteCount);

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
        var trimmed = TrimWhitespace(taggedChars);
        var spaced = ApplyNemoSpacing(trimmed);
        return SplitIntoTimedWords(spaced, taggedBytes, baseSampleOffset, maxSample);
    }

    private void AppendPieceBytes(List<byte> bytes, string piece)
    {
        if (IsRawByte(piece))
            bytes.Add(Convert.ToByte(piece.Substring(3, 2), 16));
        else
            bytes.AddRange(Encoding.UTF8.GetBytes(piece.Replace(WordStart, ' ')));
    }

    private List<TaggedByte> TaggedBytesOf(IReadOnlyList<DecodedToken> tokens)
    {
        var tagged = new List<TaggedByte>();
        var scratch = new List<byte>(16);
        for (int i = 0; i < tokens.Count; i++)
        {
            scratch.Clear();
            AppendPieceBytes(scratch, pieces[tokens[i].Id]);
            foreach (var b in scratch)
                tagged.Add(new TaggedByte(b, i, tokens[i]));
        }
        return tagged;
    }

    private static List<TaggedChar> DecodeUtf8TaggedChars(List<TaggedByte> tagged)
    {
        var raw = new byte[tagged.Count];
        for (int i = 0; i < tagged.Count; i++)
            raw[i] = tagged[i].Value;
        var chars = new List<TaggedChar>(tagged.Count);
        int pos = 0;
        while (pos < raw.Length)
            pos += AppendNextDecodedChar(raw, pos, chars);
        return chars;
    }

    private static int AppendNextDecodedChar(byte[] raw, int pos, List<TaggedChar> chars)
    {
        var status = Rune.DecodeFromUtf8(raw.AsSpan(pos), out var rune, out int consumed);
        int step = Math.Max(consumed, 1);
        string text = status == OperationStatus.Done ? rune.ToString() : "\uFFFD";
        for (int i = 0; i < text.Length; i++)
            chars.Add(new TaggedChar(text[i], pos, i == 0 ? step : 0));
        return step;
    }

    private static List<TaggedChar> TrimWhitespace(List<TaggedChar> chars)
    {
        int start = 0, end = chars.Count;
        while (start < end && char.IsWhiteSpace(chars[start].Ch))
            start++;
        while (end > start && char.IsWhiteSpace(chars[end - 1].Ch))
            end--;
        return chars.GetRange(start, end - start);
    }

    private static List<TaggedChar> ApplyNemoSpacing(List<TaggedChar> input)
    {
        var result = new List<TaggedChar>(input.Count);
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
        List<TaggedChar> chars,
        List<TaggedByte> taggedBytes,
        long baseSampleOffset,
        long maxSample)
    {
        var words = new List<TimedWord>();
        int i = 0;
        while (i < chars.Count)
        {
            i = SkipWhitespace(chars, i);
            if (i >= chars.Count)
                break;
            int end = FindWordEnd(chars, i);
            words.Add(BuildTimedWord(chars, i, end, taggedBytes, baseSampleOffset, maxSample));
            i = end;
        }
        return words;
    }

    private static int SkipWhitespace(List<TaggedChar> chars, int start)
    {
        int i = start;
        while (i < chars.Count && char.IsWhiteSpace(chars[i].Ch))
            i++;
        return i;
    }

    private static int FindWordEnd(List<TaggedChar> chars, int start)
    {
        int i = start;
        while (i < chars.Count && !char.IsWhiteSpace(chars[i].Ch))
            i++;
        return i;
    }

    private static TimedWord BuildTimedWord(
        List<TaggedChar> chars,
        int start,
        int end,
        List<TaggedByte> taggedBytes,
        long baseSampleOffset,
        long maxSample)
    {
        var text = new StringBuilder(end - start);
        var stats = new TokenStats();
        for (int i = start; i < end; i++)
        {
            text.Append(chars[i].Ch);
            stats.IncludeByteRange(taggedBytes, chars[i].ByteStart, chars[i].ByteCount);
        }
        long maxBound = Math.Max(baseSampleOffset, maxSample);
        long startSample = Math.Clamp(baseSampleOffset + (long)stats.MinFrame * SamplesPerEncoderFrame, baseSampleOffset, maxBound);
        long endSample = Math.Clamp(baseSampleOffset + ((long)stats.MaxFrame + 1) * SamplesPerEncoderFrame, startSample, maxBound);
        return new TimedWord(text.ToString(), startSample, endSample, stats.MeanConfidence);
    }

    private sealed class TokenStats
    {
        private int lastTokenIndex = -1;
        private int tokenCount;
        private double confSum;

        public int MinFrame { get; private set; } = int.MaxValue;
        public int MaxFrame { get; private set; }
        public float MeanConfidence => (float)(confSum / Math.Max(tokenCount, 1));

        public void IncludeByteRange(List<TaggedByte> taggedBytes, int byteStart, int byteCount)
        {
            int limit = Math.Min(taggedBytes.Count, byteStart + byteCount);
            for (int b = byteStart; b < limit; b++)
                IncludeByte(taggedBytes[b]);
        }

        private void IncludeByte(TaggedByte tb)
        {
            if (tb.TokenIndex <= lastTokenIndex)
                return;
            lastTokenIndex = tb.TokenIndex;
            MinFrame = Math.Min(MinFrame, tb.Token.Frame);
            MaxFrame = Math.Max(MaxFrame, tb.Token.Frame);
            confSum += tb.Token.Confidence;
            tokenCount++;
        }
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

    static void DropTrailingSpaces(List<TaggedChar> o)
    {
        while (o.Count > 0 && o[^1].Ch == ' ') o.RemoveAt(o.Count - 1);
    }

    static int IndexOfLastSpaceAfter(string s, int i)
    {
        while (i + 1 < s.Length && s[i + 1] == ' ') i++;
        return i;
    }

    static int IndexOfLastSpaceAfter(List<TaggedChar> s, int i)
    {
        while (i + 1 < s.Count && s[i + 1].Ch == ' ') i++;
        return i;
    }
}
