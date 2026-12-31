# Contributing

Bug reports, questions and pull requests are welcome.

```bash
git clone https://github.com/DataScienceUIBK/Retriever-as-Memory && cd Retriever-as-Memory
pip install -e ".[dev]"
ruff check . && ruff format --check . && python -m pytest       # what the CI runs, about 10 seconds on a CPU
```

- **Keep the agent's requests stable.** `tests/test_agent.py` compares every request to the LLM with recorded ones, for all settings of
  the paper. If a change is meant to alter them, make it an option that is off by default.
- **A new context policy** is a few lines in `_Conversation.reset` (`harness/agent.py`) and a name in `POLICIES`.
- **A new ranker** is a class with `encode` and `score`, see `ram/rankers.py`.
- **Never commit** decrypted benchmark questions, answers or run files. They belong into `work/`, which git ignores.
