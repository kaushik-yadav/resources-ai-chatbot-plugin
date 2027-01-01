"""
Answer every question with the search result before and after the change, using a local Ollama model.

python run.py <shard> <number of shards> <output file>
"""
import json
import sys
import time
from pathlib import Path
from urllib import request

URL = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen3:4b-instruct"
NUM_CTX = 8192
SEEDS = (42, 43)


def ask(system, question, found, seed):
    """Ask the model once, with the messages the assistant's last step gets."""
    call = {"function": {"name": "fetch_from_vectordb", "arguments": {"query": question}}}
    body = {
        "model": MODEL, "stream": False, "keep_alive": "60m",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "content": found, "tool_name": "fetch_from_vectordb"},
        ],
        "options": {"num_predict": 400, "num_ctx": NUM_CTX, "temperature": 0.2, "seed": seed},
    }
    data = json.dumps(body).encode("utf-8")
    req = request.Request(URL, data=data, headers={"Content-Type": "application/json"})
    with request.urlopen(req, timeout=1200) as response:
        return json.loads(response.read())


def main():
    """Run one shard, and save after every answer."""
    shard, shards, output = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    data = json.loads(Path(__file__).with_name("prompts.json").read_text(encoding="utf-8"))
    todo = [(record, version, seed) for record in data["questions"][shard::shards]
            for seed in SEEDS for version in ("before", "after")]
    answers, start = [], time.time()
    for done, (record, version, seed) in enumerate(todo, 1):
        result = ask(data["system"], record["question"], record[version], seed)
        used = result.get("prompt_eval_count", 0) + result.get("eval_count", 0)
        answers.append({
            "id": record["id"], "version": version, "seed": seed,
            "answer": result["message"]["content"].strip(), "stopped": result.get("done_reason"),
            "read": result.get("prompt_eval_count", 0), "fits": used < NUM_CTX,
        })
        output.write_text(json.dumps(answers, ensure_ascii=False, indent=1), encoding="utf-8")
        minutes = (time.time() - start) / 60
        print(f"{time.strftime('%H:%M:%S')} {100 * done // len(todo)}% {done}/{len(todo)} "
              f"{record['id']} {version} {seed}, {minutes:.1f} min, "
              f"about {minutes / done * (len(todo) - done):.0f} min left", flush=True)


if __name__ == "__main__":
    main()
