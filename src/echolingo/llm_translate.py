"""Context-aware translation into English with a local LLM (Qwen2.5-7B-Instruct, GGUF, llama.cpp).

The whole dialogue is translated in one request so the model can use context
(who is speaking, what was said before). Output is constrained to a JSON
schema so every line comes back exactly once, in order, with its id.
"""

from __future__ import annotations

import json

from .languages import language_name
from .paths import load_manifest, model_dir

SYSTEM_PROMPT = """You are a professional dubbing translator. Translate each line of a spoken \
{lang} recording into natural, spoken English that a voice actor could read aloud.

Rules:
- Translate every line separately. Never merge, split, drop or reorder lines.
- Translate EVERY clause and sentence inside a line; nothing may be left out.
- Keep the exact meaning. Preserve names, numbers, prices, quantities and negations.
- Use the conversation context (speakers, earlier lines) to choose the right words.
- Keep a similar length to the original line; do not add explanations or notes.
- Output only the JSON object requested.

Some lines include a "draft": a rough English translation made directly from the audio by a speech \
model. The "text" transcript can contain speech-recognition errors (misheard words); the draft can \
contain translation errors. Use both: trust the transcript's wording, but when it looks misheard or \
makes no sense, use the draft to work out what was actually said. Never copy the draft blindly."""


class QwenTranslator:
    name = "qwen2.5-7b-instruct"

    def __init__(self, threads: int = 8, n_ctx: int = 4096) -> None:
        from llama_cpp import Llama

        spec = load_manifest()["qwen2.5-7b-instruct"]
        first_part = next(p for p in spec["allow_patterns"] if p.endswith(".gguf"))
        self.llm = Llama(model_path=str(model_dir("qwen2.5-7b-instruct") / first_part), n_ctx=n_ctx,
                         n_threads=threads, n_threads_batch=threads, verbose=False, seed=0)

    def translate_lines(self, lines: list[dict], source_lang: str | None) -> list[str]:
        """``lines``: [{"id", "speaker", "text", optional "draft"}]. Returns English strings in order."""
        if not lines:
            return []
        payload = [{"id": ln["id"], "speaker": f"S{ln['speaker']}", "text": ln["text"],
                    **({"draft": ln["draft"]} if ln.get("draft") else {})} for ln in lines]
        schema = {
            "type": "object",
            "properties": {"translations": {
                "type": "array", "minItems": len(lines), "maxItems": len(lines),
                "items": {"type": "object", "properties": {"id": {"type": "integer"}, "en": {"type": "string"}},
                          "required": ["id", "en"]},
            }},
            "required": ["translations"],
        }
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT.format(lang=language_name(source_lang))},
            {"role": "user", "content": "Translate these lines into English. Return "
             '{"translations": [{"id": <id>, "en": "<English>"}, ...]} with one entry per line.\n\n'
             + json.dumps(payload, ensure_ascii=False, indent=1)},
        ]
        out = self.llm.create_chat_completion(
            messages=messages, temperature=0.0, max_tokens=64 + 80 * len(lines),
            response_format={"type": "json_object", "schema": schema},
        )
        data = json.loads(out["choices"][0]["message"]["content"])
        by_id = {int(t["id"]): t["en"].strip() for t in data["translations"]}
        missing = [ln["id"] for ln in lines if ln["id"] not in by_id or not by_id[ln["id"]]]
        if missing:
            raise ValueError(f"LLM translation is missing lines {missing}")
        return [by_id[ln["id"]] for ln in lines]
