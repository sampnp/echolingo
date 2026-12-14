"""Japanese -> English text translation with MarianMT (Helsinki-NLP opus-mt-ja-en)."""

from __future__ import annotations

from .paths import model_dir


class MarianTranslator:
    def __init__(self) -> None:
        from transformers import MarianMTModel, MarianTokenizer

        d = str(model_dir("opus-mt-ja-en"))
        self.tokenizer = MarianTokenizer.from_pretrained(d)
        self.model = MarianMTModel.from_pretrained(d).eval()

    def translate(self, texts: list[str], num_beams: int = 5) -> list[str]:
        import torch

        if not texts:
            return []
        batch = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.inference_mode():
            out = self.model.generate(**batch, num_beams=num_beams, max_new_tokens=256)
        return [self.tokenizer.decode(o, skip_special_tokens=True).strip() for o in out]
