"""Regression test: a punctuation-only chunk must not reach the
BM25 corpus.

A chunk that is only punctuation / symbols (e.g. a page of dashes)
tokenizes to an empty list, so it carries no keywords — but the
retriever used to hand it to ``BM25Okapi`` anyway, and BM25 still
counts it as a document. That inflates the corpus size N (and
shrinks the average document length), which shifts IDF: a term in
exactly half the inflated corpus scores IDF 0, so the keyword leg
silently dropped real hits for it — e.g. with 3 real chunks and 1
punctuation-only chunk, a term in 2 of the 3 real chunks scored 0
for every document and ``search("zebra")`` returned nothing from
the keyword leg, even though the term was right there in the
documents. (Verified against the real ``rank_bm25``: the same
corpus without the punctuation-only chunk returns both matching
chunks.)

Only chunks with searchable words may go into the BM25 corpus, and
BM25 result indexes must map back to the right document — not to
``self.documents`` positions, which still include the chunks that
were left out.

Runs with the standard library only (``python3 -m unittest
tests.test_bm25_empty_chunks``); the heavy langchain/faiss/sentence-
transformers dependencies are stubbed out, and BM25 itself is
replaced by a recording fake that captures the exact tokens it is
handed, so the test asserts on the corpus rather than on BM25
internals.
"""

import sys
import types
import unittest
from unittest.mock import MagicMock


def _install_stubs():
    lc_vs = types.ModuleType("langchain_community.vectorstores")
    lc_vs.FAISS = MagicMock()
    lc_community = types.ModuleType("langchain_community")
    lc_community.vectorstores = lc_vs
    lh = types.ModuleType("langchain_huggingface")
    lh.HuggingFaceEmbeddings = MagicMock()
    bm25_mod = types.ModuleType("rank_bm25")
    bm25_mod.BM25Okapi = RecordingBM25
    sys.modules.update({
        "langchain_community": lc_community,
        "langchain_community.vectorstores": lc_vs,
        "langchain_huggingface": lh,
        "rank_bm25": bm25_mod,
    })


class RecordingBM25:
    """Stands in for BM25Okapi, recording the tokens it receives.

    Scores rank the second corpus document first, so a wrong index
    mapping shows up end to end through search(): if the
    punctuation-only chunk were left in the corpus, the second
    entry would be that chunk instead of the real document.
    """

    instances = []

    def __init__(self, tokenized):
        self.tokenized_documents = tokenized
        RecordingBM25.instances.append(self)

    def get_scores(self, query_tokens):
        n = len(self.tokenized_documents)
        return [0.0] + [10.0] + [0.0] * (n - 2)


_install_stubs()

# Sibling test modules install their own stubs for ``src.*``; evict
# any cached copy so this module is imported against the stubs above
# (same pattern as test_bm25_tokenization.py).
for _mod in [m for m in list(sys.modules) if m.startswith("src")]:
    del sys.modules[_mod]

from src.vector_store import create_vector_store


class FakeDoc:
    def __init__(self, content):
        self.page_content = content
        self.metadata = {}


class TestBm25EmptyChunks(unittest.TestCase):
    def setUp(self):
        RecordingBM25.instances.clear()
        self.docs = [
            FakeDoc("The zebra roams the savanna plains."),
            FakeDoc("--------------------"),
            FakeDoc("Photosynthesis powers green plants daily."),
            FakeDoc("A zebra herd migrates across the river."),
        ]
        self.retriever = create_vector_store(self.docs)
        # Semantic leg returns nothing, so the result depends on
        # the BM25 leg alone.
        self.retriever.vector_store.similarity_search.return_value = []

    def test_punctuation_only_chunk_not_in_bm25_corpus(self):
        # Regression test: the empty token list used to be handed to
        # BM25Okapi, inflating the corpus size and zeroing IDF for
        # terms in half the corpus. Only word-bearing chunks may go
        # in.
        tokenized = RecordingBM25.instances[-1].tokenized_documents
        self.assertEqual(len(tokenized), 3)
        self.assertNotIn([], tokenized)

    def test_keyword_hit_maps_to_right_document(self):
        # The BM25 top hit is the second corpus document. With the
        # punctuation-only chunk filtered out that is the
        # photosynthesis chunk — not the punctuation chunk, which
        # used to sit at that position and would have been returned
        # as the "keyword hit" instead.
        result = self.retriever.search("photosynthesis", k=5)
        self.assertEqual(result, [self.docs[2]])
        self.assertNotIn(self.docs[1], result)


if __name__ == "__main__":
    unittest.main()
