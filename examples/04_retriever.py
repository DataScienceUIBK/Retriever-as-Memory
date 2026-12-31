"""RaM-BERT as a retriever: rank documents for a search that carries the agent's reasoning.

python examples/04_retriever.py        (pip install "retriever-as-memory[retriever]"; CPU or GPU)
"""

from pylate import models, rank

model = models.ColBERT("DataScience-UIBK/RaM-BERT", trust_remote_code=True)

query = (
    "Reasoning: The vase shows the death of Ismene. Her killer Tydeus was an exile, so I need his home city, "
    "which must lie near the river Evenus.\n\nQuery: Tydeus home city exile"
)
documents = [
    "Tydeus, son of king Oeneus of Calydon in Aetolia, was banished and fled to Argos.",
    "Corinthian black-figure vases were exported across the Mediterranean until about 550 BC.",
    "The Evenus is a river in western Greece that flows into the Gulf of Patras.",
]

query_vectors = model.encode([query], is_query=True, prompt_name="query")
document_vectors = model.encode([documents], is_query=False, prompt_name="document")
for hit in rank.rerank(
    documents_ids=[[0, 1, 2]], queries_embeddings=query_vectors, documents_embeddings=document_vectors
)[0]:
    print(f"{hit['score']:7.3f}  {documents[hit['id']]}")
