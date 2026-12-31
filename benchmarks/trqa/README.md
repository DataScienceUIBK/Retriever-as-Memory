# Total Recall QA

[Total Recall QA](https://github.com/mahta-r/total-recall-qa) ([paper](https://arxiv.org/abs/2603.18516)) asks for one number that
aggregates over *all* relevant entities of a Wikipedia collection. We use the 169 test questions of Wiki1 and the collection of
2.09M articles that holds all their relevant passages.

| File | What it does |
|---|---|
| `prepare.py` | turns the passages of the collection into one document per article, and writes the question file and the answers |
| `score.py` | the benchmark's exact and soft match, and the recall of relevant entities, for the run files of the agent |
| `closed_book.py` | the same LLM without tools |

The test questions are published in encrypted form. Decrypt them as the benchmark describes, keep them out of version control, and do
not train on them. All steps, from the download to the scores, are in [docs/reproduce.md](../../docs/reproduce.md#total-recall-qa).
