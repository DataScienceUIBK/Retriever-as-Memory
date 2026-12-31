"""What comes back after a reset? One real reset of the paper (Figure "One reset with its text"), with three policies.

    python examples/03_reset.py                # BM25 and recency, a second
    python examples/03_reset.py --ram_bert     # also RaM-BERT: a second on a GPU, about two minutes on a laptop CPU

After 25 tool calls on a question about a Greek vase, the context of MiniMax-M2.5 is full. The agent named the right
answer in its reasoning at step 3, doubted it, and went on. Its memory holds 291 items; a reset puts 12 of them back.
"""

import argparse
import json
from pathlib import Path

from ram import BM25, Item, LateInteraction, Memory

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--ram_bert", action="store_true", help="rank with DataScience-UIBK/RaM-BERT too")
p.add_argument("--model", default="DataScience-UIBK/RaM-BERT")
args = p.parse_args()

data = json.loads((Path(__file__).parent / "data" / "reset.json").read_text())
question, answer, reasoning = data["question"], data["answer"], data["latest_reasoning"]
items = [Item(**i) for i in data["memory"]]
print(f"Question: {question}\nAnswer:   {answer}\nMemory:   {len(items)} items from {items[-1].step} tool calls\n")


def show(name: str, restored: list[Item]) -> None:
    found = [i.step for i in restored if answer in i.text]
    print(f"{name}: {len(found)} of {len(restored)} restored items name the answer")
    for item in restored:
        text = " ".join(item.text.split())
        at = text.find(answer)
        view = text[:90] if at < 0 else f"... {text[max(0, at - 40) : at + 50]}"
        print(f"  {'*' if at >= 0 else ' '} step {item.step:>2}  {item.kind:<13}  {view}")
    print()


memory = Memory(BM25())
memory.add(items)
show("Recency (the 12 latest items)", memory.recent(12))
show("BM25", memory.restore(reasoning, question, k=12))
if args.ram_bert:
    memory = Memory(LateInteraction(args.model, batch_size=8, dtype="bfloat16"))  # the precision of the paper's runs
    memory.add(items)
    show("RaM-BERT", memory.restore(reasoning, question, k=12))
