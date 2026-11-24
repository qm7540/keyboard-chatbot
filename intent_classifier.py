"""TF-IDF + logistic regression intent classifier."""

import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from data_augmentation import DataAugmenter

# Hand-written seed examples. data_augmentation.py adds template-generated
# variations on top of these at training time.
TRAINING_DATA = {
    'greeting': [
        'hello', 'hi', 'hey', 'good morning', 'good afternoon', 'hi there', 'hello there',
        'greetings', 'hey there', 'good evening', 'howdy', 'hola', "what's up", 'yo', 'sup',
        'heya', 'hi friend', 'hello friend', 'good day', 'salutations', 'hi bot', 'hello bot',
        'greetings friend', 'good to see you', 'nice to meet you',
    ],
    'affirmative': [
        'yes', 'yeah', 'yep', 'sure', 'okay', 'ok', 'alright', 'sounds good', "let's do it",
        'absolutely', 'definitely', 'for sure', 'of course', 'yes please', 'yeah sure',
        'that works', 'perfect', 'great', 'yup', 'indeed', 'certainly', 'agreed', 'right',
        'correct', 'affirmative',
    ],
    'negative': [
        'no', 'nope', 'nah', 'not really', 'not interested', 'no thanks', 'no thank you',
        "i don't want", "i don't think so", "that's not what i want", 'not that', 'no way',
        'absolutely not', 'definitely not', 'i decline', 'i refuse', 'pass', 'skip',
    ],
    'identity_query': [
        'what is my name', 'who am i', 'do you remember me', "what's my name",
        'tell me my name', 'do you know my name', 'remind me of my name', 'what do you call me',
        'do you know who i am', 'what name do i have', 'can you tell me my name',
        'who do you think i am',
    ],
    'identity_set': [
        'my name is john', 'call me alice', 'i am bob', 'my name is', "i'm called",
        'you can call me', 'the name is', 'people call me', 'i go by', "i'm john",
        'this is alice', "my name's bob", 'call me by the name', 'you may call me',
        "i'm known as", "the name's bond", 'i am called', 'they call me', "i'm alice",
        "i'm mike", 'i am sarah', 'i am alex', 'my name is sarah', 'my name is alex',
        'call me mike', 'my name is sam', 'my name is ahmed', 'my name is wei',
        'my name is yuki', "i'm called sarah", 'i am peter', "i'm thomas", "my name's kate",
        "my name's david", 'call me john', 'call me sarah', 'i am james', 'my name is mohammed',
    ],
    'build_start': [
        'i want to build a keyboard', 'help me build a keyboard', 'start building',
        "let's build a keyboard", 'create a keyboard', 'i need a custom keyboard',
        'make a keyboard', 'build keyboard', 'start customisation', 'begin building',
        'new keyboard', "i'd like to create a keyboard", 'can you help me build',
        'let me build a new keyboard', 'i want to customise a keyboard',
        'help me create a custom keyboard', 'start a new build', 'begin keyboard customisation',
        'i need help building', 'i think i wanna build a custom keyboard',
        'help me make a keyboard', 'i wanna make a keyboard can you help?',
        'can you help make a keyboard?', 'i wanna start creating a keyboard',
    ],
    'product_query_switches': [
        'show me switches', 'what switches do you have', 'tell me about switches',
        'switches available', 'i need switches', 'looking for switches', 'switch options',
        'what are the switch types', 'linear switches', 'tactile switches',
        'show me the switches', 'what kind of switches', 'switch types available',
        'tell me more about switches', 'i want to see switches', 'display switches',
        'list switches', 'clicky switches', 'what switches are there',
        'what switches are available', 'do you have switches', 'what switches', 'show switches',
        'what switches do you offer', 'any switches', 'do you have any switches',
        'show me all switches', 'list all switches', 'all switch options', 'browse switches',
        'see all switches', 'view switches', 'what switches can i choose',
        'what switches can i get', 'lemme see what switches',
    ],
    'product_query_cases': [
        'show me cases', 'what cases', 'keyboard cases', 'tell me about cases', 'case options',
        'available cases', 'i need a case', 'looking for cases', 'what size cases',
        'show me the cases', 'what cases do you have', 'cases available',
        'tell me more about cases', 'i want to see cases', 'display cases', 'list cases',
        'what are the case options', 'case sizes', 'show me what cases you have',
        'what cases are available', 'do you have cases', 'what cases do you offer',
        'show cases', 'what cases are there', 'any cases', 'do you have any cases',
        'show me all cases', 'list all cases', 'all case options', 'browse cases',
        'see all cases', 'view cases', 'what cases can i choose', 'what cases can i get',
    ],
    'product_query_keycaps': [
        'show me keycaps', 'what keycaps', 'keycap options', 'tell me about keycaps',
        'i need keycaps', 'looking for keycaps', 'keycap sets', 'what are the keycap profiles',
        'cherry profile', 'show me the keycaps', 'what keycaps do you have',
        'keycaps available', 'tell me more about keycaps', 'i want to see keycaps',
        'display keycaps', 'list keycaps', 'keycap profiles', 'what keycaps are there',
        'what keycaps are available', 'do you have keycaps', 'what keycaps do you offer',
        'any keycaps',
    ],
    'product_search': [
        'find blue switches', 'search for gateron', 'look for cherry mx', 'search', 'find me',
        'looking for specific', 'i want cherry mx red', 'show me gateron yellows',
        'search for specific switches', 'find gateron brown', 'do you have cherry mx blue',
        'looking for specific keycaps', 'search products', 'find a specific case',
        'look for tofu60', 'do you have tactile switches', 'do you have linear switches',
        'do you have clicky switches', 'do you have any red switches',
        'do you have any aluminium cases', 'do you have any oem keycaps',
        'do you have the tofu60', 'do you have tofu65', 'i want the tofu60', 'i want the nk65',
        'i want that case', 'i want those switches', 'i want those keycaps',
        'do you have gateron red', 'do you have cherry switches', 'do you have aluminium cases',
        'do you have pbt keycaps', "i'll go with gateron red", "i'll go with the tofu60",
        "i'll take gateron yellow", "i'll take holy panda", 'give me cherry mx brown',
        'i want gateron red', 'i want an aluminium case',
    ],
    'add_to_build': [
        'add this', 'i want this', 'add to my build', 'select this one', "i'll take this",
        'this one', 'add it', 'choose this', 'pick this', 'yes this one', 'that one',
        'add this to my keyboard', 'select this', 'i choose this', 'add that',
        "i'll go with this", 'this is the one', "i'll take the", "i'll take them", 'add them',
        "i'll go with", 'i want that one', "i'll choose this", "i'll pick this",
        'add these to my build', "i'd like the", 'can i have', 'sure add the', 'yeah add the',
        'ok add the',
    ],
    'view_build': [
        'show my build', 'what do i have', 'current build', 'what have i selected',
        'my configuration', 'show configuration', "what's in my build", 'view my keyboard',
        'my selections', 'display my build', 'show me my configuration', "what's in my cart",
        'view my selections', 'show what i have so far', 'check my build',
        'show me the final build', 'show the final build', 'show me the current build please',
        'show me the current build', 'whats the current build looking like',
        'show me the build',
    ],
    'complete_order': [
        'finish', 'complete my order', "i'm done", "that's all", 'finalise', 'complete',
        'checkout', 'place order', 'done building', 'finished', 'ready to order',
        'finalise my build', 'complete the build', "i'm ready to checkout", 'finish my order',
        'done with customisation', 'complete order', 'complete the order', 'finalise order',
        'finalise my order', 'place my order', 'checkout please', 'i want to checkout',
        'i want to complete my order',
    ],
    'help': [
        'help', 'what can you do', 'how does this work', 'i need help', 'help me',
        'what are my options', 'guide me', 'instructions', 'how to use this', 'what can i do',
        'show me how', 'explain this', "i'm lost", "i don't understand", 'tutorial',
        'what do you recommend', "i'm not sure", "i don't know", 'what should i choose',
        "what's good", "what's best", 'can you recommend', 'give me advice', 'suggestions',
        'what would you suggest', 'i need recommendations', 'which one would you recommend',
        'which one should i get', 'which one is best', 'which should i choose', 'which one',
        'what would you pick', 'recommend one', 'pick one for me',
    ],
    'smalltalk_weather': [
        "how's the weather", "what's the weather like", 'is it raining', 'nice day',
        'weather today', 'how is the weather', 'what about the weather', 'is it sunny',
        'nice weather', 'bad weather today', 'weather forecast', "how's the weather today",
    ],
    'smalltalk_howareyou': [
        'how are you', 'how are you doing', "what's up", 'how have you been', 'how do you feel',
        'how are things', "how's it going", 'you doing okay', 'how are you today',
        'how have you been doing',
    ],
    'goodbye': [
        'bye', 'goodbye', 'see you', 'see you later', 'farewell', 'talk to you later',
        'catch you later', 'have a good day', 'take care', 'see ya', 'later', 'bye bye',
        'gotta go', 'i have to go', 'thanks bye', 'goodbye for now',
    ],
    'cancel': [
        'cancel', 'stop', 'nevermind', 'forget it', 'start over', 'reset', 'clear my build',
        'cancel order', 'go back', 'cancel everything', 'clear all', 'restart',
        'i want to start over', 'remove everything', 'cancel this',
    ],
}


def base_training_data():
    """The hand-written examples as parallel (texts, labels) lists."""
    X, y = [], []
    for intent, examples in TRAINING_DATA.items():
        X.extend(examples)
        y.extend([intent] * len(examples))
    return X, y


def augment(X, y, n_per_intent=50, seed=42, exclude=()):
    """Add template-generated examples for every intent in `y`.

    Anything in `exclude` is dropped from the generated examples, which is how
    the evaluation script keeps held-out test sentences out of the training set.
    """
    augmenter = DataAugmenter(seed=seed)
    exclude = set(exclude)
    X_aug, y_aug = list(X), list(y)
    for intent in dict.fromkeys(y):
        examples = [x for x, label in zip(X, y) if label == intent]
        generated = augmenter.augment_intent_data(examples, intent, n_augmented=n_per_intent)
        generated = [g for g in generated if g not in exclude]
        X_aug.extend(generated)
        y_aug.extend([intent] * len(generated))
    return X_aug, y_aug


class IntentClassifier:
    def __init__(self, preprocessor=None):
        # the same preprocessing is applied at train and predict time
        self.preprocessor = preprocessor
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=1000, sublinear_tf=True)
        self.classifier = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        self.intents = list(TRAINING_DATA)
        self.is_trained = False

    def _prepare(self, texts):
        if self.preprocessor is None:
            return list(texts)
        return [' '.join(self.preprocessor.preprocess(t)['lemmatized']) for t in texts]

    def train(self, X=None, y=None, augment_data=True, n_augmented_per_intent=50, seed=42):
        if X is None or y is None:
            X, y = base_training_data()
            if augment_data:
                X, y = augment(X, y, n_augmented_per_intent, seed)

        X_tfidf = self.vectorizer.fit_transform(self._prepare(X))
        self.classifier.fit(X_tfidf, y)
        self.is_trained = True

    def predict(self, text, threshold=0.15):
        if not self.is_trained:
            raise RuntimeError("call train() or load_model() first")

        probabilities = self.classifier.predict_proba(self.vectorizer.transform(self._prepare([text])))[0]
        best = probabilities.argmax()
        confidence = float(probabilities[best])
        intent = self.classifier.classes_[best] if confidence >= threshold else 'unknown'

        return {
            'intent': intent,
            'confidence': confidence,
            'all_probabilities': dict(zip(self.classifier.classes_, probabilities)),
        }

    def save_model(self, filepath='intent_classifier.pkl'):
        with open(filepath, 'wb') as f:
            pickle.dump({'vectorizer': self.vectorizer, 'classifier': self.classifier,
                         'intents': self.intents}, f)

    def load_model(self, filepath='intent_classifier.pkl'):
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        self.vectorizer = model['vectorizer']
        self.classifier = model['classifier']
        self.intents = model['intents']
        self.is_trained = True
