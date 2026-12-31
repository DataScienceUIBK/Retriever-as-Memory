"""The agent on simulated conversations, for every setting of the paper.

golden.json holds the fingerprints of all requests that the original code of the paper's runs sent to the LLM in these
conversations (tests/simulation.py, 12 per setting). The agent of this repository has to send exactly the same requests.
"""

import json
import threading
from pathlib import Path

import pytest

pytest.importorskip("openai")
pytest.importorskip("yaml")

from harness.agent import AgentConfig, SearchAgent
from harness.run import load_config, record
from harness.server import RetrievalServer
from harness.tools import LocalBackend, RemoteBackend, Tools
from settings import MAX_TOKENS, MAX_TURNS, SEEDS, SETTINGS, SMALL
from simulation import QUESTION, SimulatedLLM, SimulatedServer, fingerprint

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = json.loads((ROOT / "tests" / "golden.json").read_text())


def simulate(setting: str, seed: int):
    name, changes = SETTINGS[setting]
    agent, tools = load_config(ROOT / "configs" / f"{name}.yaml", changes)
    llm, server = SimulatedLLM(seed, "tags" if "minimax" in name else "field"), SimulatedServer(seed)
    backend = RemoteBackend("http://server")
    backend.post = server.post
    config = AgentConfig(**{**agent, **SMALL.get(name, {}), "max_turns": MAX_TURNS, "max_tokens": MAX_TOKENS})
    run = SearchAgent(llm, Tools(backend, snippet=lambda text: text, **tools), config).run(QUESTION)
    return run, llm, server, config


@pytest.mark.parametrize("setting", SETTINGS)
def test_same_requests_as_the_original_code(setting):
    resets = 0
    for seed in SEEDS:
        run, llm, server, _ = simulate(setting, seed)
        golden = GOLDEN[setting][seed]
        assert [fingerprint(r) for r in llm.requests] == golden["requests"].split(), f"seed {seed}"
        assert fingerprint(server.queries) == golden["queries"], f"seed {seed}"
        assert (run.status, fingerprint(run.answer)) == (golden["status"], golden["answer"]), f"seed {seed}"
        resets += sum(e["event"] == "reset" for e in run.events)
    assert resets > 5  # otherwise the simulation would not test the policies


@pytest.mark.parametrize("setting", ["qwen-32k_ram", "minimax_full-agent"])
def test_new_context_after_a_reset(setting):
    run, llm, _, config = simulate(setting, 1)
    reset = next(e for e in run.events if e["event"] == "reset")
    first = next(
        r["messages"][0]["content"] for r in llm.requests if "[Memory: to free context" in r["messages"][0]["content"]
    )
    assert QUESTION in first and len(reset["restored"]) == config.restore
    assert all(f"(step {i['step']}, {i['kind']}" in first and i["text"][:200] in first for i in reset["restored"])
    assert ("Use recall(query)" in first) == config.recall


def test_run_file_has_the_benchmark_format():
    run, *_, config = simulate("qwen-32k_ram", 3)
    data = json.loads(json.dumps(record(run, "7", config)))
    assert {"metadata", "query_id", "tool_call_counts", "usage", "status", "retrieved_docids", "result"} <= set(data)
    assert data["metadata"]["model"] == config.model and data["query_id"] == "7"
    assert {s["type"] for s in data["result"]} <= {"reasoning", "tool_call", "output_text"}
    assert sum(data["tool_call_counts"].values()) == len(run.tool_calls)


def test_wrong_settings_are_refused():
    with pytest.raises(ValueError):
        AgentConfig(model="m", policy="forget")
    with pytest.raises(ValueError):
        AgentConfig(model="m", policy="plain", recall=True)


DOCUMENTS = {
    "1": "The lighthouse was built in 1851 by Tom Reed.",
    "2": "Tom Reed was born in Hull.",
    "3": "A recipe for bread with rye flour.",
}


class Engine:
    """A search engine for the retrieval server over three documents, ranked with BM25."""

    def __init__(self):
        self.local = LocalBackend(DOCUMENTS)
        self.ranker, self.search = self.local.collection.ranker, self.local.search

    def document(self, docid, query=None):
        return DOCUMENTS.get(docid)


def test_server_and_client():
    http = RetrievalServer(Engine()).http(port=0)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        tools = Tools(RemoteBackend(f"http://127.0.0.1:{http.server_port}"), k=2)
        hits = json.loads(tools.run("search", {"query": "who built the lighthouse"}, "I need the builder."))
        assert hits[0]["docid"] == "1" and len(hits) == 2
        assert json.loads(tools.run("get_document", {"docid": "2"}, ""))["text"] == DOCUMENTS["2"]
        assert "not found" in tools.run("get_document", {"docid": "99"}, "")
        from ram import Item

        memory, other = tools.backend.memory(), tools.backend.memory()
        memory.add([Item("The builder is Tom Reed.", step=1), Item("Rye bread.", "search result", 2, "3")])
        assert memory.search("Tom Reed builder", 1)[0].text == "The builder is Tom Reed."
        assert memory.search("Tom Reed builder", 5, skip_steps={1})[0].docid == "3"
        assert other.search("Tom Reed", 5) == []  # one memory per question
        memory.clear()
        assert memory.search("Tom Reed", 5) == []
    finally:
        http.shutdown()
