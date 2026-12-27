from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path


class KnowledgeRetriever:
    """Small deterministic retriever over first-party markdown knowledge files.

    It is intentionally lexical so tests and offline demos require no embedding API.
    A vector/hybrid retriever remains an extension point, not a claimed feature.
    """

    def __init__(self, knowledge_dir: Path):
        self.chunks: list[dict] = []
        for path in sorted(knowledge_dir.glob("*.md")):
            title = path.stem
            for paragraph in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")):
                text = " ".join(paragraph.split())
                if text.startswith("# "):
                    title = text[2:].strip()
                    continue
                if len(text) < 20:
                    continue
                grams = self._grams(title + " " + text)
                self.chunks.append({
                    "doc_id": path.stem.split("_", 1)[0],
                    "title": title,
                    "text": text,
                    "grams": grams,
                })
        if not self.chunks:
            raise RuntimeError("Knowledge base is empty")
        self.df = Counter()
        for chunk in self.chunks:
            self.df.update(set(chunk["grams"]))
        self.n = len(self.chunks)

    @staticmethod
    def _grams(text: str) -> Counter:
        clean = re.sub(r"\s+", "", text.lower())
        tokens = [c for c in clean if "\u4e00" <= c <= "\u9fff" or c.isalnum()]
        grams = tokens[:]
        grams += [tokens[i] + tokens[i + 1] for i in range(len(tokens) - 1)]
        return Counter(grams)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        q = self._grams(query)
        if not q:
            return []
        ranked = []
        for chunk in self.chunks:
            score = 0.0
            for gram, q_count in q.items():
                tf = chunk["grams"].get(gram, 0)
                if not tf:
                    continue
                idf = math.log((self.n + 1) / (self.df[gram] + 1)) + 1
                weight = 1.6 if len(gram) > 1 else 0.45
                score += weight * idf * (1 + math.log(tf)) * (1 + math.log(q_count))
            if score > 0:
                score /= math.sqrt(sum(chunk["grams"].values()) or 1)
                ranked.append((score, chunk))
        ranked.sort(key=lambda item: (-item[0], item[1]["doc_id"]))
        return [
            {
                "doc_id": chunk["doc_id"],
                "title": chunk["title"],
                "text": chunk["text"],
                "score": round(score, 4),
            }
            for score, chunk in ranked[: max(1, min(top_k, 5))]
        ]
