"""
Write prompts.json: every question with today's context, and with the plugin's name added.

Run from chatbot-core: python ../context-test/build_prompts.py <folder with the search data>
"""
import json
import os
import random
import re
import sys
from pathlib import Path

os.environ["PYTEST_VERSION"] = "context-test"
sys.path.insert(0, os.getcwd())
# pylint: disable=wrong-import-position
from sentence_transformers import SentenceTransformer
from api.prompts.prompt_builder import build_prompt
from api.services import chat_service
from api.tools import tools, utils
from rag.retriever import retriever_utils
from tests.eval.runners import generate_responses as project

DATA = Path(sys.argv[1])
MARK = "\u241f"  # Wraps the plugin name, so both versions come from one search.
retriever_utils.VECTOR_STORE_DIR = str(DATA)
MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
chat_service.EMBEDDING_MODEL = tools.EMBEDDING_MODEL = MODEL
FOUND = []


def mark(chunks):
    """Put the plugin's name in front of every plugin passage."""
    marked = []
    for chunk in chunks:
        title = chunk["metadata"]["title"]
        FOUND.append((chunk["metadata"]["data_source"], title))
        if chunk["metadata"]["data_source"] == "jenkins_plugins_documentation":
            chunk = {**chunk, "chunk_text": f"{MARK}{title}{MARK}{chunk['chunk_text']}"}
        marked.append(chunk)
    return marked


extract = utils.extract_chunks_content
utils.extract_chunks_content = lambda chunks, logger: extract(mark(chunks), logger)
search = chat_service.get_relevant_documents


def marked_search(*args, **kwargs):
    """Search as usual, then mark the plugin passages."""
    chunks, scores = search(*args, **kwargs)
    return mark(chunks), scores


chat_service.get_relevant_documents = marked_search
MARKED = re.compile(f"{MARK}(.*?){MARK}")


def add(records, question_id, question, target, prompt, max_tokens):
    """Store both versions of one question."""
    records.append({
        "id": question_id, "question": question, "target": target, "max_tokens": max_tokens,
        "plugins": [title for source, title in FOUND if "plugins" in source],
        "today": MARKED.sub("", prompt),
        "named": MARKED.sub(lambda match: f"[Plugin: {match[1]}]\n", prompt),
    })
    FOUND.clear()


def pick_plugins():
    """Pick 30 plugins that document prerequisites and 10 others, at random."""
    chunks = json.loads((DATA / "plugins_metadata.json").read_text(encoding="utf-8"))
    names = sorted({chunk["metadata"]["title"] for chunk in chunks})
    heading = re.compile(r"(?im)^\W*(pre-?requisites?|requirements)\b")
    documented = sorted({
        chunk["metadata"]["title"] for chunk in chunks if heading.search(chunk["chunk_text"])
    })
    rng = random.Random(2027)
    first = rng.sample(documented, 30)
    return first, rng.sample([name for name in names if name not in first], 10)


def main():
    """Build the project's 50 questions and 40 plugin questions."""
    records = []
    for seed in project.load_seed_records(project.DEFAULT_GOLDEN_DATASET):
        context = project.retrieve_context_from_tools(seed["input"], seed.get("plugin_name"))
        prompt = project.build_response_prompt(seed["input"], context, "concise")
        add(records, seed["id"], seed["input"], None, prompt, 256)

    prerequisites, others = pick_plugins()
    questions = [(name, "What are the prerequisites to start using the {} plugin?")
                 for name in prerequisites]
    questions += [(name, "How do I configure the {} plugin?") for name in others]
    for number, (name, template) in enumerate(questions, 1):
        question = template.format(name.replace("-", " "))
        prompt = build_prompt(question, chat_service.retrieve_context(question), None)
        add(records, f"p-{number:03}", question, name, prompt, 512)

    path = Path(__file__).with_name("prompts.json")
    path.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
