# AI-act-QA

![tests](https://github.com/MMaglians/AI-act-QA/actions/workflows/tests.yml/badge.svg)

Question answering on the EU AI Act (Regulation (EU) 2024/1689) with cited sources. It uses Gemini embeddings, FAISS and BM25 with rank fusion, and a measured retrieval evaluation.

## Problem

The AI Act is long, and finding the article that answers a concrete question means reading a lot of text. A model can answer quickly, but an answer without a verifiable source is a risk in a legal setting. This project answers only from the retrieved passages, checks that every citation points to a passage that was provided, and measures how often the right article is retrieved.

## What it does

You ask a question in English or Italian. The tool retrieves the most relevant passages of the regulation, asks a Gemini model to answer **only** from those passages, and checks that every citation (`[S1]`, `[S2]`...) points to a passage that was actually provided. If the passages do not contain the answer, the model must reply `NOT_FOUND`.

This is a learning project. It is not intended as a legal advice.

## Quickstart

```powershell
uv sync
copy .env.example .env        # then write your GEMINI_API_KEY in .env
```

1. Save the consolidated English HTML of the regulation as `data/ai_act_en.html`
   (EUR-Lex, consolidated version of 27 July 2026, CELEX 02024R1689-20260727).
2. Build the passages and the vectors:

```powershell
uv run python -m ai_act_qa.cli chunks
uv run python -m ai_act_qa.cli embed
```

3. Ask a question:

```powershell
uv run python -m ai_act_qa.cli ask "Which AI practices are prohibited?" -k 5
uv run python -m ai_act_qa.cli search "Which AI practices are prohibited?"   # dense vs bm25 vs hybrid
uv run python -m ai_act_qa.cli eval                                           # retrieval evaluation
```

## How it works

```mermaid
flowchart LR
    R[EUR-Lex HTML] --> C[361 chunks<br/>per article or annex, max 220 words]
    C --> D[Embeddings 768d<br/>FAISS exact search]
    C --> B[BM25<br/>written by hand]
    Q[Question<br/>English or Italian] --> D
    Q --> B
    D -->|default mode| S[Top-k passages]
    B -.->|hybrid: rank fusion| S
    S --> G[Gemini answers only<br/>from the passages]
    G --> K{Every citation S1, S2...<br/>was actually provided?}
    K --> O[Answer with sources<br/>or NOT_FOUND]
```

1. **Chunking**: structure-aware, one passage per article or annex, split in parts of at most 220 words (361 chunks, 119 articles, 14 annexes).
2. **Dense retrieval**: `gemini-embedding-2` (768 dimensions), with different formats for documents and queries, exact search with FAISS `IndexFlatIP`.
3. **Lexical retrieval**: BM25 (Okapi, k1=1.5, b=0.75) written by hand, no stemming, English stop words only.
4. **Hybrid**: Reciprocal Rank Fusion (k=60) of the first 30 results of each list. `ask` uses dense retrieval by default, the best mode in the evaluation; use `--mode hybrid` for the fusion.
5. **Generation**: `gemini-3.5-flash-lite`, temperature 0, answers only from the retrieved passages, mechanical check of the citations.
6. **LlamaIndex version**: the same chunks and vectors, to compare a framework against the hand-written pipeline.

## Evaluation

30 hand-written questions (15 English, 15 Italian), each with the expected article or annex and a reference answer. Every expected article was checked against the text. Metric: **hit@k**, the fraction of questions for which at least one of the first *k* retrieved chunks belongs to the expected article. *k* counts chunks, not distinct articles. Intervals are Wilson 95%.

| mode | hit@1 | hit@3 | hit@5 | hit@10 |
|---|---|---|---|---|
| dense | 0.93 (0.79-0.98) | 1.00 (0.89-1.00) | 1.00 (0.89-1.00) | 1.00 (0.89-1.00) |
| bm25 | 0.40 (0.25-0.58) | 0.50 (0.33-0.67) | 0.57 (0.39-0.73) | 0.57 (0.39-0.73) |
| hybrid | 0.73 (0.56-0.86) | 0.90 (0.74-0.97) | 0.97 (0.83-0.99) | 1.00 (0.89-1.00) |

What the numbers say:

- **Dense retrieval is the best mode on this set; the hybrid does not beat it.** At k=1 dense finds 6 questions that hybrid misses and hybrid finds none (exact sign test, p about 0.03; multiple comparisons not corrected).
- **BM25 fails on Italian questions** (hit@1 0.07, n=15): the corpus is English and the tokenizer has no Italian handling, so BM25 matches only accidental words such as `da`, `i`, `e`, `per`. In hybrid, such a chunk can outrank the right one.
- The hybrid loses a few places for a second reason: a chunk present in both lists gets a bonus even if mediocre, and ties at rank 1 are broken by the chunk position in the text.
- Only one question (q27, Article 113) is not found by hybrid within k=5.

Full per-language and per-difficulty tables are produced by `eval` and saved in `eval/results.json`.
The paired comparisons are recomputed in `notebooks/eval_report.ipynb` of [ai-lab](https://github.com/MMaglians/ai-lab): dense against hybrid gives p = 0.031 at k=1 and p = 0.250 at k=3 (exact test, not corrected for multiple comparisons).

## Limitations

- **Small, easy set.** n=30, written by the author with the article titles in mind, and the document embedding includes the title. Dense reaches the ceiling (30/30 at k=3), so the set cannot separate good systems from very good ones.
- **Coarse gold.** The expected answer is an article or annex, not a passage. One question (q10, deployers' logs) is ambiguous: Article 19 (providers) is a legitimate competitor of the expected Article 26.
- **Not covered**: questions with identifiers or numbers, out-of-scope questions, other documents or versions, answer correctness. The citation check verifies that a cited source exists, not that it supports the sentence.
- **Generation is not evaluated**, only retrieval.
- **Not implemented**: PDF/OCR and tables, query rewriting, a cross-encoder reranker.
- **Possible fixes, to be tested on a separate question set** (not on these 30): break ties by dense rank, lower the BM25 weight, use BM25 only for English queries.

## Costs

One question with `-k 5` used `1378` input and `493` output tokens. At 0.30 / 2.50 USD per million input / output tokens (the price I use in my other projects; check the current [Gemini API pricing page](https://ai.google.dev/gemini-api/docs/pricing)) that is about 0.0016 USD per question, or about 1.65 USD per 1,000 questions. Embeddings are computed once and cached in `.cache/`; their cost is not included.

## Tests

```powershell
uv run pytest -q
```

97 tests, none of them calls the network.

## License

MIT, see `LICENSE`.

## Source and attribution

Contains text of Regulation (EU) 2024/1689, consolidated version of 27 July 2026, © European Union, 1998-2026, source EUR-Lex (eur-lex.europa.eu), licence CC BY 4.0. The text was processed: split into passages by article and cleaned of amendment markers. Only the version published in the Official Journal is authentic. This project is not legal advice.
