"""RaM in 30 lines, without a model: store what an agent saw and thought, then restore what its latest reasoning needs.

python examples/01_memory.py
"""

from ram import Memory

memory = Memory()  # BM25; with the paper's retriever: Memory("DataScience-UIBK/RaM-BERT")

# What the agent did so far. Nothing is summarized, every text is stored word for word.
memory.add_reasoning("I need the lighthouse with the oldest lamp. Candidates: Cape Dorn and Sula Point.", step=1)
memory.add_search_results(
    [
        {"docid": "12", "snippet": "Cape Dorn lighthouse, built in 1851 by Tom Reed, kept its first lamp until 1923."},
        {"docid": "31", "snippet": "Opening hours of the Sula Point visitor centre."},
    ],
    step=1,
)
memory.add_reasoning("Cape Dorn fits: built in 1851, first lamp until 1923. Next: who was Tom Reed's teacher?", step=2)
memory.add_document("48", "Tom Reed learned his trade in Hull. " + "The town had many shipyards. " * 200, step=2)

# The context is full and gets reset. These items go back into it, next to the question:
question = "In which town did the builder of the lighthouse with the oldest lamp learn his trade?"
for item in memory.restore(reasoning="Which lighthouse was it, and where did Tom Reed learn?", question=question, k=3):
    print(f"{item.score:6.2f}  {str(item)[:110]}")
