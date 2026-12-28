# Corporate Document Intelligence

**What should a document assistant cite when nothing matches?** This Python project ingests documents, ranks text chunks and returns excerpts with their source. The retrieval path shown here uses token frequency.

[Retrieval code](src/retrieval/engine.py) · [Evaluation set](tests/test_retrieval_contract.py) · [Spanish setup and API guide](README.es.md)

## Run the retrieval benchmark

From a clean checkout with Python 3.12, run the following command. No third-party packages, private documents or API keys are needed for this test.

```sh
python -B -m unittest discover -s tests -v
```

| Synthetic queries | Cases | Assertion |
| --- | ---: | --- |
| Single source | 12 | Expected source appears in the first three |
| Two sources | 6 | Both appear in the first three |
| No matching tokens | 6 | Empty selection and an insufficient-evidence message |
| Explicit version identifier | 6 | The requested version ranks first |

## What changed

Previously the ranker filled every available slot, even when all scores were zero. A question about hotel discounts could return a launch brief as evidence. The updated implementation excludes zero-score chunks and handles empty input and nonpositive limits. The six no-overlap cases failed on the original implementation and pass after this change.

## What remains open

Common words can still create weak matches. These 30 hand-authored cases check retrieval behavior, not semantic equivalence, factual accuracy or production readiness. The version cases include an explicit version token. The two-source checks measure retrieval, not reasoning over the pair. An independent holdout set with distractors and paraphrases is the next evaluation.
