# Decisions

*Written on 2026-12-17, about two months after the code (October 2026): the decisions are reconstructed from the code, the README and the evaluation results, not recorded at the time.*

**One passage per article or annex, at most 220 words.** The unit of the answer is the article, so a retrieved passage maps to something a reader can look up. Long articles are split, which is why *k* counts chunks, not distinct articles.

**Dense retrieval as the default.** In the evaluation it is the best mode (hit@1 0.93 against 0.73 for the hybrid), so `ask` uses it. The hybrid is available with `--mode hybrid`.

**BM25 written by hand, rank fusion with k=60.** Writing it myself showed where it fails: with an English corpus and no Italian handling it matches accidental words in Italian questions, and in the hybrid such a chunk can outrank the right one.

**Answer only from the passages, `NOT_FOUND` if absent, mechanical citation check.** Every `[S1]`, `[S2]` must point to a passage that was provided. The check proves the source exists, not that it supports the sentence; this is stated as a limit.

**Evaluate retrieval before generation.** Retrieval has a checkable answer (the expected article), generation does not yet. The gold is coarse on purpose and generation is not evaluated, both listed as limits.

**A LlamaIndex version of the same pipeline.** Same chunks and vectors, to compare a framework against the hand-written code.