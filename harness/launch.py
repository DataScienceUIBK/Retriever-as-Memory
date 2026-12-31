"""A whole run on one GPU node: start the retrieval servers and vLLM, answer all questions, stop the servers.

    python -m harness.launch --config configs/qwen3.6-27b_32k.yaml --index work/indexes/browsecomp-plus \
        --questions work/data/browsecomp_plus/queries.tsv --out work/runs/qwen-32k-ram
    python -m harness.launch ... --out work/runs/qwen-32k-plain --set policy=plain      # the baseline
    python -m harness.launch ... --dry_run                                              # only print the commands

The `serve` section of the configuration says how many servers run on the node. Logs go to OUT/logs, one file per
server. A run that was interrupted goes on with the same command. vLLM may live in its own environment: set VLLM to
its executable (VLLM=/envs/vllm/bin/vllm). Judge the answers afterwards with scripts/judge.sh.
"""

from __future__ import annotations

import argparse
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

from harness.run import build_agents, load_config, read_questions, run_file


class Server:
    """A server process with its own log file. `stop` ends its whole process group, so vLLM's workers end too."""

    def __init__(self, name: str, command: list[str], url: str, gpus: list[str], log: Path) -> None:
        self.name, self.command, self.url, self.gpus, self.log = name, command, url, gpus, log
        self.process: subprocess.Popen | None = None

    def __str__(self) -> str:
        return f"CUDA_VISIBLE_DEVICES={','.join(self.gpus)} {shlex.join(self.command)}"

    def start(self) -> None:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("a") as f:
            f.write(f"$ {self}\n")
            f.flush()
            self.process = subprocess.Popen(
                self.command,
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(self.gpus)},
            )

    def wait(self, minutes: float) -> bool:
        """True once the server answers; False when it ended or the time is up."""
        end = time.time() + 60 * minutes
        while time.time() < end and self.process.poll() is None:
            try:
                with urllib.request.urlopen(self.url, timeout=5):
                    print(f"[launch] {self.name} is ready", flush=True)
                    return True
            except (urllib.error.URLError, OSError):
                time.sleep(2)
        return False

    def stop(self) -> None:
        if self.process is None:
            return
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(self.process.pid, sig)
                self.process.wait(30)
                break
            except (ProcessLookupError, subprocess.TimeoutExpired):
                continue
        self.process = None


def plan(config: dict, args: argparse.Namespace) -> tuple[list[Server], list[Server]]:
    """The retrieval servers and the vLLM servers of a run."""
    serve, agent, gpus, logs = config["serve"], config["agent"], args.gpus.split(","), Path(args.out) / "logs"
    search, llm = [], []
    for i in range(args.search_servers or serve.get("search_servers", 1)):
        gpu, port = gpus[-1 - i % len(gpus)], args.search_port + i
        command = [
            sys.executable,
            "-m",
            "harness.server",
            "--port",
            str(port),
            "--log",
            str(logs / f"searches_{i}.jsonl"),
        ]
        command += ["--index", args.index] if args.index else []
        command += ["--corpus", args.corpus] if args.corpus else []
        command += shlex.split(serve.get("search_args", "")) + shlex.split(args.search_args)
        search.append(
            Server(f"search server {i}", command, f"http://127.0.0.1:{port}/health", [gpu], logs / f"search_{i}.log")
        )
    n = min(serve.get("llm_servers", 1), len(gpus))
    per_server = len(gpus) // n
    for i in range(n):
        port = args.llm_port + i
        command = [
            os.environ.get("VLLM", "vllm"),
            "serve",
            args.llm_weights or agent["model"],
            "--served-model-name",
            agent["model"],
            "--port",
            str(port),
            "--tensor-parallel-size",
            str(per_server),
            "--max-model-len",
            str(agent["window"]),
            *shlex.split(serve.get("vllm", "")),
        ]
        llm.append(
            Server(
                f"vLLM server {i}",
                command,
                f"http://127.0.0.1:{port}/v1/models",
                gpus[i * per_server : (i + 1) * per_server],
                logs / f"vllm_{i}.log",
            )
        )
    return search, llm


def start(search: list[Server], llm: list[Server], minutes: float) -> None:
    """The search servers together, then the vLLM servers one after the other; a vLLM server that hangs gets a
    second try.
    """
    for server in search:
        server.start()
    for server in search:
        if not server.wait(30):
            raise SystemExit(f"[launch] {server.name} did not start, see {server.log}")
    for server in llm:
        for _ in range(2):
            server.start()
            if server.wait(minutes):
                break
            server.stop()
        else:
            raise SystemExit(f"[launch] {server.name} did not start, see {server.log}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE", help="changes to the configuration")
    p.add_argument("--questions", required=True, help="a file with `id <TAB> question` lines")
    p.add_argument("--out", required=True, help="folder of the run; the answers go to OUT/runs")
    p.add_argument("--index", default="", help="the index to search (harness/index.py)")
    p.add_argument("--corpus", default="", help="the indexed collection; default: BrowseComp-Plus")
    p.add_argument("--search_args", default="", help="more options for harness/server.py")
    p.add_argument(
        "--search_servers", type=int, default=0, help="number of retrieval servers; default: the configuration"
    )
    p.add_argument("--llm_weights", default="", help="a local copy of the LLM; default: its Hub id")
    p.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES") or "0,1,2,3")
    p.add_argument("--llm_port", type=int, default=8000)
    p.add_argument("--search_port", type=int, default=8100)
    p.add_argument("--dry_run", action="store_true", help="print the commands and stop")
    args = p.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    config["agent"], config["tools"] = load_config(args.config, args.set)
    search, llm = plan(config, args)
    if args.dry_run:
        print("\n".join(map(str, search + llm)))
        return
    questions = read_questions(args.questions)
    signal.signal(
        signal.SIGTERM, lambda *_: sys.exit(143)
    )  # e.g. the time limit of a cluster job: stop the servers first
    try:
        start(search, llm, config["serve"].get("startup_minutes", 12))
        urls = [s.url.removesuffix("/models") for s in llm]
        agents = build_agents(
            config["agent"], config["tools"], urls, ",".join(s.url.removesuffix("/health") for s in search)
        )
        failed = run_file(agents, questions, Path(args.out) / "runs", config["serve"].get("threads", 16))
    finally:
        for server in llm + search:
            server.stop()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
