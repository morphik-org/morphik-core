import time
from types import SimpleNamespace

from core.parser.xml_chunker import XMLChunker


def test_attribute_only_xml_falls_back_to_raw_text():
    content = '\ufeff<Settings>\n  <Option name="retries" value="3" />\n</Settings>'.encode("utf-8")

    chunks = XMLChunker(content=content, config={}).chunk()

    assert len(chunks) == 1
    assert chunks[0]["unit"] == "fallback_text"
    assert 'name="retries"' in chunks[0]["text"]
    assert not chunks[0]["text"].startswith("\ufeff")


def test_xml_with_text_is_chunked_normally():
    content = b"<doc><section><p>Hello world</p></section><section><p>Second part</p></section></doc>"

    chunks = XMLChunker(content=content, config={}).chunk()

    assert chunks
    assert all(chunk["unit"] != "fallback_text" for chunk in chunks)


def test_deeply_nested_text_is_kept_in_document_order():
    content = b"""<contract>
      <section><title>Payment</title><clause><p>The buyer shall pay <b>USD 5,000</b> within 30 days.</p></clause></section>
      <section><title>Term</title><clause><p>This agreement ends in 2027.</p></clause></section>
    </contract>"""

    clauses = XMLChunker(content=content, config={}).chunk()
    sections = XMLChunker(content=content, config={"preferred_unit_tags": ["section"]}).chunk()

    assert [chunk["text"] for chunk in clauses] == [
        "The buyer shall pay USD 5,000 within 30 days.",
        "This agreement ends in 2027.",
    ]
    assert [chunk["text"] for chunk in sections] == [
        "Payment The buyer shall pay USD 5,000 within 30 days.",
        "Term This agreement ends in 2027.",
    ]


def test_nested_unit_text_is_not_repeated_in_outer_unit():
    content = b"""<doc>
      <section>Outer <div><section><p>Inner <b>text</b></p></section> after</div></section>
      <section><section><p>Only inner</p></section></section>
    </doc>"""

    chunks = XMLChunker(content=content, config={"preferred_unit_tags": ["section"]}).chunk()

    assert [chunk["text"] for chunk in chunks] == ["Outer after", "Inner text", "Only inner"]


def test_oversized_unit_keeps_all_text_within_token_limit():
    words = [f"word{i}" for i in range(3000)]
    sentences = [" ".join(words[i : i + 5]) + "." for i in range(0, len(words), 5)]
    # Text directly in the unit, in a long nested child and in the tails; the child alone is over 10,000 characters.
    content = (
        f"<doc><clause>{' '.join(sentences[:50])}"
        f"<list><item>{' '.join(sentences[50:300])}</item><item><p>{' '.join(sentences[300:500])}</p> a | b</item></list>"
        f"{' '.join(sentences[500:])}</clause></doc>"
    ).encode("utf-8")
    chunker = XMLChunker(content=content, config={"max_tokens": 60})

    chunks = chunker.chunk()

    expected = " ".join(sentences[:500] + ["a | b"] + sentences[500:])
    assert " ".join(chunk["text"] for chunk in chunks).split() == expected.split()
    assert all(chunker._count_tokens(chunk["text"]) <= 60 for chunk in chunks)


def test_nested_special_token_text_is_kept():
    content = b"<doc><clause><p>a <b>b <i>&lt;|endoftext|&gt;</i></b> c</p></clause></doc>"

    chunks = XMLChunker(content=content, config={}).chunk()

    assert [chunk["text"] for chunk in chunks] == ["a b <|endoftext|> c"]


def test_long_sentence_is_split_without_losing_text():
    # No full stop anywhere: normal words, then single words that are too long on their own.
    long_words = ["a" * 2000, "条款" * 300, "👩‍👩‍👧" * 100, "e\u0301" * 500]
    text = " ".join([f"word{i}" for i in range(500)] + long_words)
    chunker = XMLChunker(content=f"<doc><clause>{text}</clause></doc>".encode("utf-8"), config={"max_tokens": 60})

    chunks = [chunk["text"] for chunk in chunker.chunk()]

    assert "".join(chunks).replace(" ", "") == text.replace(" ", "")
    assert set(text.split()[:500]) <= set(" ".join(chunks).split())
    assert all(chunker._count_tokens(chunk) <= 60 for chunk in chunks)
    assert not any(chunk.startswith(("\u200d", "\u0301")) or chunk.endswith("\u200d") for chunk in chunks)


def test_long_run_without_breaks_is_counted_in_parts():
    parts = []
    chunker = XMLChunker(content=b"<doc/>", config={})
    chunker.tokenizer = SimpleNamespace(encode=lambda part, **_: parts.append(part) or [part])

    chunker._tiktoken_count_tokens("a" * 5000 + " " * 5000 + "short words stay together")

    assert "".join(parts) == "a" * 5000 + " " * 5000 + "short words stay together"
    assert max(len(part) for part in parts) <= 1000


def test_zero_max_tokens_finishes_and_keeps_text():
    chunker = XMLChunker(content=b"<doc><clause>Pay <b>USD 5,000</b> now.</clause></doc>", config={"max_tokens": 0})
    count_tokens = chunker._count_tokens
    deadline = time.monotonic() + 5

    def count_tokens_in_time(text):
        assert time.monotonic() < deadline, "chunking did not finish"
        return count_tokens(text)

    chunker._count_tokens = count_tokens_in_time

    chunks = chunker.chunk()

    assert "".join(chunk["text"] for chunk in chunks) == "PayUSD5,000now."
