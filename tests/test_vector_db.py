"""VectorDBWrapper: add, dedupe and search, in memory, one index per run (fake embeddings)."""
import pytest

CHUNKS = [
    {"text": "CsSnI3 is a lead-free perovskite material studied as a less toxic alternative to lead-halide perovskites."},
    {"text": "The cubic phase of CsSnI3 has a theoretical bandgap near 1.3 eV, which suits solar cells."},
    {"text": "Rapid oxidation of Sn2+ to Sn4+ leads to poor long-term stability."},
    {"text": "Excess SnF2 during solution processing partly mitigates the instability."},
    {"text": "An irrelevant chunk about quantum computing algorithms."},
]


@pytest.fixture
def db(vector_db_module):
    return vector_db_module.VectorDBWrapper()


def test_new_database_is_empty(db):
    assert db.index.ntotal == 0
    assert db.text_store == []


def test_add_chunks_indexes_every_unique_text(db):
    db.add_chunks(CHUNKS)
    assert db.index.ntotal == len(CHUNKS)
    assert len(db.text_store) == len(CHUNKS)


def test_adding_the_same_text_twice_does_not_duplicate_it(db):
    db.add_chunks(CHUNKS)
    db.add_chunks(CHUNKS)
    assert db.index.ntotal == len(CHUNKS)


def test_blank_chunks_are_ignored(db):
    db.add_chunks([{"text": "   "}, {"text": ""}, {}])
    assert db.index.ntotal == 0


def test_the_same_text_twice_in_one_batch_is_stored_once(db):
    db.add_chunks([CHUNKS[0], dict(CHUNKS[0])])
    assert db.index.ntotal == 1


def test_two_indexes_never_share_chunks(vector_db_module):
    # Each research run builds its own index: what one run adds must be invisible to another run.
    first, second = vector_db_module.VectorDBWrapper(), vector_db_module.VectorDBWrapper()
    first.add_chunks(CHUNKS[:2])
    second.add_chunks(CHUNKS[2:])

    assert [c["text"] for c in first.text_store] == [c["text"] for c in CHUNKS[:2]]
    assert all(chunk in CHUNKS[2:] for chunk, _ in second.search("cubic phase bandgap", k=30))


def test_nothing_is_written_to_disk(db, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    db.add_chunks(CHUNKS)
    db.search("perovskite")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "query, expected_word",
    [
        ("cubic phase bandgap", "cubic"),
        ("oxidation of Sn2+ to Sn4+", "oxidation"),
        ("quantum computing algorithms", "quantum"),
    ],
)
def test_search_ranks_the_matching_chunk_first(db, query, expected_word):
    db.add_chunks(CHUNKS)
    results = db.search(query, k=3)
    top_chunk, top_score = results[0]
    assert expected_word in top_chunk["text"].lower()
    assert top_score > results[-1][1]


def test_search_returns_at_most_the_number_of_stored_chunks(db):
    db.add_chunks(CHUNKS[:2])
    assert len(db.search("perovskite", k=30)) == 2


def test_search_on_an_empty_database_returns_nothing(db):
    assert db.search("anything") == []


def test_query_with_no_embeddable_words_returns_nothing(db):
    db.add_chunks(CHUNKS)
    assert db.search("??? !!!") == []

