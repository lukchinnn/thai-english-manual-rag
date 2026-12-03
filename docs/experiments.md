# Experiments

Details behind the results in the [README](../README.md): how the evaluation works, the full numbers, and what each experiment found.

## Setup

- **Test set:** [`eval/testset.jsonl`](../eval/testset.jsonl), 37 questions. 31 have a known answer (19 Thai, 12 English; 14 from the Intel datasheet, 17 from the SKUBA guide). 6 should be refused: 3 off-topic, plus 3 near misses that sound answerable but aren't in the documents (camera price, battery capacity, flashing JetPack). Each answerable question lists the page with the answer and a reference answer; a script checked that the reference text appears on that page.
- **Question types:** specs, commands, procedures, and 7 "confusable" questions whose answer sits next to a similar value for another model (D415/D435/D455 on the same datasheet page).
- **Hardware:** RTX 5070 Laptop GPU (8 GB), `qwen2.5:3b` (Q4_K_M) on Ollama, temperature 0. During benchmarks the embedding model and reranker run in fp16 so that everything fits in 8 GB.
- **Runs:** one run per configuration with [`eval/benchmark.py`](../eval/benchmark.py). Even at temperature 0, Ollama's answers vary slightly between runs.

### Metrics

| Metric | How it is measured |
|---|---|
| Answer page retrieved | The page with the answer is among the chunks sent to the LLM (top 5). Automatic. |
| Correct / wrongly refused / wrong | Checked by hand against the reference answer. **Correct** = the key value or command matches; wording, language and citations are not graded. **Wrongly refused** = the model said the answer was not in the documents (in Thai or English). **Wrong** = any other answer. Per-question grades: [`eval/hand_grades.csv`](../eval/hand_grades.csv). |
| Out-of-scope refused | The reply contains "ไม่พบ" ("not found"). Automatic. |
| Median time | Retrieval + generation per answerable question, excluding model loading. |

Every answer is in [`eval/results/`](../eval/results/).

## Main results

| Configuration | Chunks | Answer page retrieved | Correct | Wrongly refused | Wrong | Retrieval | Generation | Total (median) |
|---|---|---|---|---|---|---|---|---|
| Chroma, 800 characters | 401 | 25 / 31 | 20 | 5 | 6 | 0.01 s | 0.57 s | 0.58 s |
| Chroma, 400 characters | 861 | 26 / 31 | 19 | 4 | 8 | 0.01 s | 0.45 s | 0.47 s |
| Chroma, 800 + reranker | 401 | 28 / 31 | 20 | 1 | 10 | 0.20 s | 0.53 s | 0.72 s |

All configurations refused 6 of 6 out-of-scope questions. Chunk overlap is 150 characters in every run.

**Choice:** Chroma with 800-character chunks and no reranker. It ties for the most correct answers and gives the fewest wrong ones, and a wrong spec is the most harmful outcome for a robot manual.

## Reranker

A cross-encoder ([bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)) reads each question–chunk pair together. Embedding search hands it 20 candidates and it keeps the best 5.

- **Retrieval improved:** the answer page was retrieved for 28 of 31 questions instead of 25.
- **Answers did not:** correct answers stayed at 20 and wrong answers rose from 6 to 10. Of the 4 questions the model no longer refused, 2 were answered correctly and 2 wrongly; 5 questions went from correct to wrong and 3 from wrong to correct. A likely cause: the reranked context holds more similar-looking values (neighbouring models, neighbouring table rows), and the 3B model picks the wrong one.
- **Document descriptions matter.** The SKUBA page that names the robot's camera (RealSense D415) never contains the word "robot", so for "หุ่นยนต์ใช้กล้องรุ่นอะไร" ("which camera does the robot use?") the reranker preferred a datasheet page about robots in general. Embedding search ranked that page 5th, and the reranker alone moved it only to 2nd (score 0.007). Putting a one-line description of each PDF ([`data/titles.json`](../data/titles.json)) in front of each chunk raised its score to 0.725 and moved it to 1st.
- **Speed:** 0.20 s on the GPU. On a CPU it took about 10 s with 20 candidates and about 6 s with 10.

`scripts/rerank_compare.py` shows where the answer page ranks with and without the reranker, without calling the LLM. `scripts/ask_test.py` is a six-question check that was used while tuning the reranker, so it is not used to compare configurations.

| Setting | Default | Effect |
|---|---|---|
| `RERANK_CANDIDATES` | 20 | Chunks handed to the reranker. More = less likely to miss the right chunk, but time grows linearly. |
| `RERANK_WITH_TITLE` | 1 | Prefix each chunk with its document description. |
| `RERANK_MAX_LENGTH` | 512 | Tokens per question + chunk. Lower is faster but cuts off long chunks. |
| `RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | Any cross-encoder that supports Thai. |

## Chroma vs. MongoDB Atlas

Measured on the same day with 800-character chunks (before the chunking fix below, so 431 chunks):

| | Answer page retrieved | Correct | Wrongly refused | Wrong | Retrieval (median) |
|---|---|---|---|---|---|
| Chroma | 25 / 31 | 20* | 5* | 6* | 0.01 s |
| MongoDB Atlas | 25 / 31 | 20 | 5 | 6 | 0.15 s |

\* From a run of the same configuration on another day; the Chroma run on this day was not graded by hand.

Both stores returned identical top 5 pages for 36 of 37 questions; the remaining question got the same pages in a different order. The only difference is about 0.14 s of network time per question. Atlas reports cosine similarity as (1 + cos) / 2; `MongoStore` converts it back so both stores return the same scores.

## Chunking fix

`split_text` used to produce an extra final chunk whenever a page ended within 150 characters (the overlap) of the previous chunk's end. That chunk was a copy of the previous chunk's tail and could take a top 5 slot without adding information: 30 of 431 chunks at 800 characters and 89 of 950 at 400. After the fix there are 401 and 861 chunks.

| Configuration | Before (correct / wrongly refused / wrong) | After |
|---|---|---|
| Chroma, 800 | 20 / 5 / 6 | 20 / 5 / 6 |
| Chroma, 400 | 18 / 3 / 10 | 19 / 4 / 8 |
| Chroma, 800 + reranker | 20 / 1 / 10 | 20 / 1 / 10 |

Answer-page retrieval was unchanged (25, 26 and 28 of 31). The fix removes wasted context without changing the conclusions.

## LLM-as-judge groundedness: not used

The benchmark also asks `qwen2.5:3b` to score, from 1 to 5, how well each answer is supported by its context. These scores are recorded in the logs but not used to compare configurations: the model gives 1 to many answers that are correct and supported, and the same configuration scored 1.58 in one run and 2.07 in the next. Hand grading replaced it.

## Typical failures

| Failure | Example |
|---|---|
| Value from a neighbouring row | Asked for the D455's depth range, the reranker configuration answered "7 cm to 1 m", the D405's range from the same page. |
| Unit error | "0.4 mm to over 6 mm" instead of 0.4 m to over 6 m. |
| Wrong language | An English question about the D405 answered in Chinese. |
| Refused although the page was retrieved | "LiDAR ของหุ่นยนต์วัดระยะไกลสุดกี่เมตร" ("the robot's LiDAR maximum range?"): the page with "25 m" was in the context, but the model said "not found". |
| Answer only in a figure | Diagram-only pages have no extractable text. |
