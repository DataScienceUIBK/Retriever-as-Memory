"""Total Recall QA for the search agent: one document per Wikipedia article, the question file and the answers.

The benchmark's collection is a list of passages "<article>-<number>". The agent searches documents, so the passages
of an article become one document: a front matter with the title, then the passages in order, with a "## section"
line where the section changes. The document id is the article id, so a retrieved document is a retrieved entity.

    python benchmarks/trqa/prepare.py --passages corpus.jsonl --queries test_queries.jsonl --qrels test_qrels.json \
        --out work/data/trqa

--queries: JSON lines with "id", "question" and "answer"; --qrels: {"<question id>": ["<passage id>", ...]}. Both are
published encrypted: decrypt them first, and keep them private.
Writes OUT/articles.parquet (docid, text), OUT/questions.tsv and OUT/answers.json.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

# The answers are single numbers, compared after rounding to 3 decimals. The agent has to know that.
NOTE = (
    "(The answer is a single number. In Exact Answer give only the number, without units, and do not round "
    "it to fewer than 3 decimal places.)"
)


def article(passage_id: str) -> str:
    return passage_id.rsplit("-", 1)[0]


def articles(passages: Path) -> Iterator[tuple[str, str]]:
    """(article id, text) in the order of the collection."""
    title, parts = {}, defaultdict(list)
    with passages.open() as f:
        for line in f:
            row = json.loads(line)
            docid, number = row["id"].rsplit("-", 1)
            title.setdefault(docid, " ".join(str(row.get("title", "")).split()))
            parts[docid].append((int(number), " > ".join(row.get("section") or []), row["contents"].strip()))
    for docid, name in title.items():
        lines, last = [], ""
        for _, section, text in sorted(parts.pop(docid)):
            if section and section != last:
                lines.append(f"## {section}")
            last = section or last
            lines.append(text)
        yield docid, f"---\ntitle: {name}\n---\n" + "\n\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--passages", type=Path, required=True)
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--qrels", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)  # test questions: readable for you only
    args.out.mkdir(parents=True, exist_ok=True)

    target = args.out / "articles.parquet"
    if not target.exists():
        import pyarrow as pa
        import pyarrow.parquet as pq

        ids, texts = zip(*articles(args.passages))
        # large_string: the texts are too long for the 32-bit offsets of string
        table = pa.table({"docid": pa.array(ids, pa.string()), "text": pa.array(texts, pa.large_string())})
        pq.write_table(table, target.with_suffix(".part"))
        target.with_suffix(".part").rename(target)
        print(f"[trqa] {len(ids):,} articles -> {target}")

    queries = [json.loads(line) for line in args.queries.open()]
    qrels = json.loads(args.qrels.read_text())
    lines = [f"{q['id']}\t{' '.join(q['question'].split())} {NOTE}\n" for q in queries]
    (args.out / "questions.tsv").write_text("".join(lines))
    answers = {
        q["id"]: {"answer": q["answer"], "entities": sorted({article(i) for i in qrels[q["id"]]})} for q in queries
    }
    (args.out / "answers.json").write_text(json.dumps(answers))
    print(f"[trqa] {len(queries)} questions -> {args.out / 'questions.tsv'}")


if __name__ == "__main__":
    main()
