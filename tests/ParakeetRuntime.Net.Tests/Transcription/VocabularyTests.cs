using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Tests.Transcription;

public sealed class VocabularyTests
{
    private static string TextOf(params string[] pieces) =>
        new Vocabulary(pieces).TextOf([.. Enumerable.Range(0, pieces.Length)]);

    [Fact]
    public void Word_pieces_join_into_words_separated_by_one_space()
    {
        Assert.Equal("Hello world", TextOf("▁Hel", "lo", "▁world"));
    }

    [Fact]
    public void Punctuation_sticks_to_the_word_before_it()
    {
        Assert.Equal("Hello, world. 50% done!", TextOf("▁Hello", "▁,", "▁world", "▁.", "▁50", "▁%", "▁done", "▁!"));
    }

    [Fact]
    public void An_opening_bracket_sticks_to_the_word_after_it()
    {
        Assert.Equal("a (b) c", TextOf("▁a", "▁(", "▁", "▁b", "▁)", "▁c"));
    }

    [Fact]
    public void A_hyphen_joins_the_words_on_both_sides()
    {
        Assert.Equal("well-known", TextOf("▁well", "▁-", "▁known"));
    }

    [Fact]
    public void Byte_pieces_combine_into_the_character_they_encode()
    {
        Assert.Equal("łódź", TextOf("<0xC5>", "<0x82>", "ó", "d", "<0xC5>", "<0xBA>"));
    }

    [Fact]
    public void A_piece_that_only_looks_like_a_byte_is_kept_as_text()
    {
        Assert.Equal("<tag> <0x4", TextOf("▁<tag>", "▁", "<0x4"));
    }

    [Fact]
    public void Punctuation_or_a_bracket_at_either_end_is_kept()
    {
        Assert.Equal(". Hi (", TextOf("▁.", "▁Hi", "▁("));
    }

    [Fact]
    public void Spaces_at_the_start_and_end_are_trimmed()
    {
        Assert.Equal("Hi", TextOf("▁", "▁Hi", "▁"));
    }
}
