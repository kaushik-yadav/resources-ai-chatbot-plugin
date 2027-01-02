"""
Answer every question with the prompt as it is today, with passage numbers, and for half of them
with a request to name the passages. Uses the default model with its default settings.

python run.py <shard> <number of shards> <output file>
"""
import json
import sys
import time
from pathlib import Path
from urllib import request

URL = "http://127.0.0.1:11434/api/generate"
MODEL = "mistral:7b-instruct-v0.2-q4_K_M"
NUM_CTX = 6144


def ask(prompt):
    """Ask the model once, without a chat template, like the backend does."""
    body = {
        "model": MODEL, "prompt": prompt, "raw": True, "stream": False, "keep_alive": "60m",
        "options": {"num_predict": 512, "num_ctx": NUM_CTX, "temperature": 0.8, "top_k": 40,
                    "top_p": 0.95, "min_p": 0.05, "repeat_penalty": 1.0, "seed": 42},
    }
    data = json.dumps(body).encode("utf-8")
    req = request.Request(URL, data=data, headers={"Content-Type": "application/json"})
    with request.urlopen(req, timeout=1800) as response:
        return json.loads(response.read())


def main():
    """Run one shard, and save after every answer."""
    shard, shards, output = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    records = json.loads(Path(__file__).with_name("prompts.json").read_text(encoding="utf-8"))
    todo = [(record["id"], version, prompt) for record in records[shard::shards]
            for version, prompt in record["prompts"].items()]
    answers, start = [], time.time()
    for done, (question, version, prompt) in enumerate(todo, 1):
        result = ask(prompt)
        answers.append({
            "id": question, "version": version, "answer": result["response"].strip(),
            "stopped": result.get("done_reason"), "read": result.get("prompt_eval_count", 0),
        })
        output.write_text(json.dumps(answers, ensure_ascii=False, indent=1), encoding="utf-8")
        minutes = (time.time() - start) / 60
        print(f"{time.strftime('%H:%M:%S')} {100 * done // len(todo)}% {done}/{len(todo)} "
              f"{question} {version}, {minutes:.1f} min, "
              f"about {minutes / done * (len(todo) - done):.0f} min left", flush=True)


if __name__ == "__main__":
    main()
