# Results

Every run of the paper, with the decision of the judge for every question. The files hold ids and decisions only: BrowseComp-Plus and
Total Recall QA keep their questions encrypted, and so do we.

| File | Content |
|:---|:---|
| `browsecomp_plus.csv` | one line per run: LLM, window, policy, the configuration that repeats it, accuracy with both judges, evidence recall, tool calls per question |
| `browsecomp_plus_per_question_qwen3-32b.csv` | 830 questions x 20 runs, 1 = correct; Qwen3-32B is the judge of the leaderboard |
| `browsecomp_plus_per_question_qwen3.5-27b.csv` | the same with Qwen3.5-27B, the judge of CLM, for the 16 runs of Qwen3.6-27B |
| `total_recall_qa.csv`, `total_recall_qa_per_question.csv` | 169 questions x 3 runs, exact match |

```bash
python results/compare.py                                            # the accuracy of every run
python results/compare.py qwen-32k_ram_pair2 qwen-32k_plain_pair2    # two runs, question by question
```

`config` and `set` are the arguments of [`harness.launch`](../docs/reproduce.md#browsecomp-plus). Two runs with the same pair number, or in
the same setting, were made side by side.
