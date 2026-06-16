"""
chatbot.py
----------
The matching engine: loads the FAQ dataset, vectorizes every question with
TF-IDF (using the preprocessing pipeline from nlp_utils), and matches a new
user query against it using cosine similarity.
"""

import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from nlp_utils import preprocess

DATA_PATH = Path(__file__).parent / "faqs.json"

# Confidence bands used to decide how to phrase the response.
HIGH_CONFIDENCE = 0.45
LOW_CONFIDENCE = 0.18


class FAQChatbot:
    def __init__(self, data_path: Path = DATA_PATH):
        self.faqs = self._load_faqs(data_path)
        self.questions = [f["question"] for f in self.faqs]

        # Vectorize the question PLUS any alternate-phrasing keywords (e.g.
        # the "Can I get a refund?" FAQ also lists "money back" as a
        # keyword). This is what lets the bot catch paraphrases that don't
        # share literal words with the canonical question -- a lightweight
        # stand-in for full intent classification.
        self.search_text = [
            f["question"] + " " + " ".join(f.get("keywords", []))
            for f in self.faqs
        ]

        # token_pattern=None tells sklearn "trust my custom tokenizer,
        # don't try to re-tokenize with your own regex".
        self.vectorizer = TfidfVectorizer(
            tokenizer=preprocess,
            token_pattern=None,
            ngram_range=(1, 2),
            min_df=1,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.search_text)

    @staticmethod
    def _load_faqs(path: Path):
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def top_matches(self, query: str, k: int = 3):
        """Return the top-k FAQ entries for a query, each with a score."""
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.tfidf_matrix)[0]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [
            {**self.faqs[i], "score": round(float(scores[i]), 4)}
            for i in ranked[:k]
        ]

    def respond(self, query: str) -> dict:
        """Return a chatbot-style response dict for a user query."""
        query = query.strip()
        if not query:
            return {
                "answer": "Ask me anything about Driftloom -- accounts, syncing, "
                          "storage, sharing, security, or billing.",
                "matched_question": None,
                "score": 0.0,
                "confidence": "none",
                "suggestions": [],
            }

        matches = self.top_matches(query, k=3)
        best = matches[0]

        if best["score"] >= HIGH_CONFIDENCE:
            return {
                "answer": best["answer"],
                "matched_question": best["question"],
                "score": best["score"],
                "confidence": "high",
                "suggestions": [],
            }

        if best["score"] >= LOW_CONFIDENCE:
            return {
                "answer": best["answer"],
                "matched_question": best["question"],
                "score": best["score"],
                "confidence": "medium",
                "suggestions": [m["question"] for m in matches[1:]],
            }

        return {
            "answer": "I couldn't find a confident match for that. Try "
                       "rephrasing, or pick one of these related questions:",
            "matched_question": None,
            "score": best["score"],
            "confidence": "low",
            "suggestions": [m["question"] for m in matches],
        }

    def all_questions(self):
        return [{"id": f["id"], "category": f["category"], "question": f["question"]}
                 for f in self.faqs]


if __name__ == "__main__":
    bot = FAQChatbot()
    print("Driftloom FAQ bot -- loaded", len(bot.faqs), "FAQs.")
    for q in ["how do i get my money back", "is my stuff safe",
              "phone backup pictures", "what's the weather today"]:
        r = bot.respond(q)
        print(f"\nQ: {q}\n-> [{r['confidence']}, score={r['score']}] {r['answer'][:90]}")
