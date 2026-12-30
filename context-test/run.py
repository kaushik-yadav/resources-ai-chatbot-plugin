"""
Answer every question with both versions of the context, using a local Ollama model.

python run.py <shard> <number of shards> <output file>
"""
import json
import sys
import time
from pathlib import Path
from urllib import request

URL = "http://127.0.0.1:11434/api/generate"
MODEL = "qwen3:4b-instruct"
NUM_CTX = 16384
SEEDS = (42, 43, 44)


def ask(prompt, seed, max_tokens):
    """Ask the model once, with the settings of tests/eval/config.json."""
    body = {
        "model": MODEL, "prompt": prompt, "stream": False, "keep_alive": "60m",
        "options": {"num_predict": max_tokens, "num_ctx": NUM_CTX,
                    "temperature": 0.1, "seed": seed},
    }
    data = json.dumps(body).encode("utf-8")
    req = request.Request(URL, data=data, headers={"Content-Type": "application/json"})
    with request.urlopen(req, timeout=1800) as response:
        return json.loads(response.read())


def main():
    """Run one shard, and save after every answer."""
    shard, shards, output = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    records = json.loads(Path(__file__).with_name("prompts.json").read_text(encoding="utf-8"))
    todo = [(record, version, seed) for record in records[shard::shards]
            for version in ("today", "named") for seed in SEEDS]
    answers, start = [], time.time()
    for done, (record, version, seed) in enumerate(todo, 1):
        result = ask(record[version], seed, record["max_tokens"])
        used = result.get("prompt_eval_count", 0) + result.get("eval_count", 0)
        answers.append({
            "id": record["id"], "version": version, "seed": seed,
            "answer": result["response"].strip(), "stopped": result.get("done_reason"),
            "tokens": used, "fits": used < NUM_CTX,
        })
        output.write_text(json.dumps(answers, ensure_ascii=False, indent=1), encoding="utf-8")
        minutes = (time.time() - start) / 60
        print(f"{time.strftime('%H:%M:%S')} {100 * done // len(todo)}% {done}/{len(todo)} "
              f"{record['id']} {version} {seed}, {minutes:.1f} min, "
              f"about {minutes / done * (len(todo) - done):.0f} min left", flush=True)


if __name__ == "__main__":
    main()
