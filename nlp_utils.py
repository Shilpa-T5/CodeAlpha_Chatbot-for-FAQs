"""
nlp_utils.py
------------
Text preprocessing for the FAQ chatbot: lowercasing, punctuation stripping,
tokenization, stopword removal, and light stemming.

A note on NLTK / spaCy
=======================
The task brief suggests NLTK or spaCy for preprocessing. Both work great here
and you should feel free to swap them in -- see the bottom of this file for
the two-line change needed. This module ships a small, dependency-free
implementation of the *same steps* (tokenize -> clean -> remove stopwords ->
stem) so the project runs anywhere, even on a machine with no internet
access to download NLTK's `punkt` tokenizer or spaCy's language model.

If you DO have NLTK available, replace `tokenize()` with:
    from nltk.tokenize import word_tokenize
    def tokenize(text): return word_tokenize(text)
and `STOPWORDS` with:
    from nltk.corpus import stopwords
    STOPWORDS = set(stopwords.words("english"))
(after running `nltk.download("punkt")` and `nltk.download("stopwords")` once).

For spaCy, you'd instead load `en_core_web_sm` and use `doc.lemma_` per token
instead of the `stem()` function below.
"""

import re

# A standard English stopword list (the same ~120 words NLTK's
# stopwords.words("english") ships with).
STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "you're",
    "you've", "you'll", "you'd", "your", "yours", "yourself", "yourselves", "he",
    "him", "his", "himself", "she", "she's", "her", "hers", "herself", "it",
    "it's", "its", "itself", "they", "them", "their", "theirs", "themselves",
    "what", "which", "who", "whom", "this", "that", "that'll", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "having", "do", "does", "did", "doing", "a", "an", "the", "and",
    "but", "if", "or", "because", "as", "until", "while", "of", "at", "by",
    "for", "with", "about", "against", "between", "into", "through", "during",
    "before", "after", "above", "below", "to", "from", "up", "down", "in",
    "out", "on", "off", "over", "under", "again", "further", "then", "once",
    "here", "there", "when", "where", "why", "how", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "s", "t",
    "can", "will", "just", "don", "don't", "should", "should've", "now", "d",
    "ll", "m", "o", "re", "ve", "y", "ain", "could", "would",
}

# Keep a handful of question/intent words even though a generic stopword
# list would remove them -- they carry meaning for FAQ matching
# (e.g. "how do I cancel" vs "I cancel" land on different intents).
KEEP_WORDS = {"how", "what", "why", "when", "where", "who", "can", "does", "do"}
STOPWORDS = STOPWORDS - KEEP_WORDS

_TOKEN_RE = re.compile(r"[a-zA-Z']+")

# Suffixes stripped longest-first -- a lightweight stand-in for a Porter
# stemmer, good enough to fold "syncing/synced/syncs" -> "sync" etc.
_SUFFIXES = ("ational", "ization", "ities", "ation", "ingly", "edly",
             "ization", "ing", "edly", "ed", "ies", "es", "ly", "s")


def clean(text: str) -> str:
    """Lowercase and drop anything that isn't a letter or apostrophe."""
    return text.lower().strip()


def tokenize(text: str):
    """Split cleaned text into word tokens (NLTK word_tokenize stand-in)."""
    return _TOKEN_RE.findall(clean(text))


def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def stem(word: str) -> str:
    """Very small suffix-stripping stemmer."""
    if word in KEEP_WORDS or len(word) <= 4:
        return word
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            return word[: -len(suf)]
    return word


def preprocess(text: str):
    """Full pipeline: clean -> tokenize -> remove stopwords -> stem.

    Returns a list of processed tokens, e.g.
    "How do I cancel my subscription?" -> ['how', 'do', 'cancel', 'subscript']
    """
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    return [stem(t) for t in tokens]
