import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# (resource path, download id)
NLTK_RESOURCES = [
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ("taggers/universal_tagset", "universal_tagset"),
]


def ensure_nltk_data():
    """Download any NLTK data that isn't already installed."""
    for path, package in NLTK_RESOURCES:
        try:
            nltk.data.find(path)
            continue
        except LookupError:
            pass
        try:
            nltk.data.find(path + ".zip")
            continue
        except LookupError:
            pass
        if not nltk.download(package, quiet=True):
            raise RuntimeError(
                f"Couldn't download NLTK resource '{package}'. "
                f"Try running: python -m nltk.downloader {package}"
            )


ensure_nltk_data()

# universal tagset -> wordnet POS, anything else is lemmatised as a noun
WORDNET_POS = {'ADJ': 'a', 'ADV': 'r', 'NOUN': 'n', 'VERB': 'v'}
KEEP_CONTRACTIONS = {"n't", "'s", "'m", "'re"}


class TextPreprocessor:
    def __init__(self, use_stopwords=False, use_lemmatisation=True):
        # stopword removal is off by default: it throws away words like "not" and "which"
        # that matter a lot for intent classification
        self.use_stopwords = use_stopwords
        self.use_lemmatisation = use_lemmatisation
        self.lemmatiser = WordNetLemmatizer() if use_lemmatisation else None
        self.stop_words = set(stopwords.words('english')) if use_stopwords else set()

    def preprocess(self, text):
        """Tokenise, clean and (optionally) lemmatise `text`.

        Returns a dict with the intermediate stages so callers can pick
        whichever representation they need.
        """
        tokens = word_tokenize(text.lower())
        cleaned = [t for t in tokens if t.isalnum() or t in KEEP_CONTRACTIONS]
        if self.use_stopwords:
            cleaned = [t for t in cleaned if t not in self.stop_words]

        if self.use_lemmatisation:
            tagged = nltk.pos_tag(cleaned, tagset='universal')
            lemmatised = [self.lemmatiser.lemmatize(word, WORDNET_POS.get(pos, 'n'))
                          for word, pos in tagged]
        else:
            lemmatised = cleaned

        return {
            'raw': text,
            'tokens': tokens,
            'cleaned': cleaned,
            'lemmatized': lemmatised,
        }
