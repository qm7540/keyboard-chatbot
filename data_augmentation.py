"""Template-based training data augmentation for the intent classifier.

Most intents just resample from a list of phrasings. The two intents that
carry slot values (identity_set and product_search) fill templates with
random names / product attributes so the classifier sees lots of different
entity values in the same sentence frames.
"""

import random

PHRASES = {
    'greeting': [
        "hello", "hi", "hey", "good morning", "good afternoon", "good evening",
        "hi there", "hello there", "hey there", "greetings", "howdy", "yo",
        "what's up", "sup", "heya", "good day", "salutations",
    ],
    'affirmative': [
        "yes", "yeah", "yep", "sure", "okay", "ok", "alright",
        "sounds good", "let's do it", "absolutely", "definitely",
        "for sure", "of course", "yes please", "yeah sure",
        "that works", "perfect", "great", "yup", "indeed",
        "certainly", "agreed", "right", "correct", "affirmative",
    ],
    'identity_query': [
        "what is my name", "who am i", "do you remember me", "what's my name",
        "tell me my name", "do you know my name", "what do you call me",
        "do you know who i am", "what name do i have", "can you tell me my name",
        "who do you think i am", "remind me of my name",
    ],
    'build_start': [
        "i want to build a keyboard", "help me build a keyboard", "start building",
        "let's build a keyboard", "create a keyboard", "i need a custom keyboard",
        "make a keyboard", "build keyboard", "start customisation", "begin building",
        "new keyboard", "i'd like to create a keyboard", "can you help me build",
        "let me build a new keyboard", "i want to customise a keyboard",
        "help me create a custom keyboard", "start a new build",
        "begin keyboard customisation", "i need help building",
    ],
    'product_query_switches': [
        "show me switches", "what switches do you have", "tell me about switches",
        "switches available", "i need switches", "looking for switches", "switch options",
        "what are the switch types", "show me the switches", "what kind of switches",
        "switch types available", "tell me more about switches", "i want to see switches",
        "display switches", "list switches", "what switches", "show switches",
        "do you have switches",
    ],
    'product_query_cases': [
        "show me cases", "what cases do you have", "tell me about cases", "case options",
        "i need a case", "looking for cases", "what size cases", "show me the cases",
        "cases available", "tell me more about cases", "i want to see cases",
        "display cases", "list cases", "what are the case options", "case sizes",
        "what cases", "show cases", "do you have cases", "keyboard cases",
    ],
    'product_query_keycaps': [
        "show me keycaps", "what keycaps do you have", "tell me about keycaps",
        "i need keycaps", "looking for keycaps", "keycap sets", "what are the keycap profiles",
        "show me the keycaps", "keycaps available", "tell me more about keycaps",
        "i want to see keycaps", "display keycaps", "list keycaps", "what keycaps",
        "show keycaps", "do you have keycaps", "keycap options",
    ],
    'add_to_build': [
        "add this", "i want this", "add to my build", "select this one", "i'll take this",
        "this one", "add it", "choose this", "pick this", "yes this one", "that one",
        "add this to my keyboard", "select this", "i choose this", "add that",
        "i'll go with this", "this is the one", "i'll take it", "add these",
    ],
    'view_build': [
        "show my build", "what do i have", "current build", "what have i selected",
        "my configuration", "show configuration", "what's in my build", "view my keyboard",
        "my selections", "display my build", "show me my configuration", "what's in my cart",
        "view my selections", "show what i have so far", "my build", "show build",
        "what did i pick",
    ],
    'complete_order': [
        "finish", "complete my order", "i'm done", "that's all", "finalise", "complete",
        "checkout", "place order", "done building", "finished", "ready to order",
        "finalise my build", "complete the build", "i'm ready to checkout",
        "finish my order", "done with customisation", "all done", "that's everything",
    ],
    'help': [
        "help", "what can you do", "how does this work", "i need help", "help me",
        "what are my options", "guide me", "instructions", "how to use this",
        "what can i do", "show me how", "explain this", "i'm lost", "i don't understand",
        "tutorial", "how do i start", "what should i do",
    ],
    'smalltalk_weather': [
        "how's the weather", "what's the weather like", "is it raining", "nice day",
        "weather today", "how is the weather", "what about the weather", "is it sunny",
        "nice weather", "bad weather today", "weather forecast", "how's the weather today",
        "is it cold", "is it hot",
    ],
    'smalltalk_howareyou': [
        "how are you", "how are you doing", "what's up", "how have you been",
        "how do you feel", "how are things", "how's it going", "you doing okay",
        "how are you today", "how have you been doing", "you good", "you ok",
        "how's everything",
    ],
    'goodbye': [
        "bye", "goodbye", "see you", "see you later", "farewell", "talk to you later",
        "catch you later", "have a good day", "take care", "see ya", "later", "bye bye",
        "gotta go", "i have to go", "thanks bye", "goodbye for now", "see you soon",
    ],
    'cancel': [
        "cancel", "stop", "nevermind", "forget it", "start over", "reset", "clear my build",
        "cancel order", "go back", "cancel everything", "clear all", "restart",
        "i want to start over", "remove everything", "cancel this", "undo", "forget that",
    ],
}

IDENTITY_TEMPLATES = [
    "my name is {name}", "call me {name}", "i am {name}", "i'm {name}",
    "my name's {name}", "you can call me {name}", "i'm called {name}",
    "the name is {name}", "people call me {name}", "i go by {name}",
    "i am called {name}", "they call me {name}",
]

SEARCH_TEMPLATES = [
    "i want {brand} {type} switches", "show me {brand} {type}",
    "do you have {brand} {type} switches", "looking for {brand} {type}",
    "i need {brand} switches", "find {type} switches", "search for {brand}",
    "i want {type} switches", "do you have {type} switches",
    "show me {size} cases", "i need a {size} case", "do you have {size} keyboards",
    "looking for {material} case", "i want {material} {size} case",
    "show me {profile} keycaps", "i need {mat} keycaps", "do you have {profile} profile",
    "i want the {case_name}", "do you have the {case_name}", "show me {color} switches",
]

SLOT_VALUES = {
    'brand': ['cherry', 'gateron', 'kailh', 'zealios', 'holy panda', 'boba'],
    'type': ['red', 'blue', 'brown', 'black', 'yellow', 'green', 'clear',
             'linear', 'tactile', 'clicky', 'silent'],
    'size': ['60%', '65%', '75%', 'tkl', 'tenkeyless', 'full-size', '40%'],
    'material': ['aluminium', 'plastic', 'acrylic', 'polycarbonate', 'wood'],
    'case_name': ['tofu60', 'tofu65', 'kbd67', 'kbd75', 'nk65', 'gk61'],
    'profile': ['cherry', 'oem', 'sa', 'dsa', 'xda', 'mt3', 'kat'],
    'mat': ['pbt', 'abs'],
    'color': ['black', 'white', 'blue', 'red', 'purple', 'grey', 'pink'],
}

PERSON_NAMES = ['alice', 'bob', 'charlie', 'david', 'emma', 'frank', 'grace',
                'henry', 'iris', 'jack', 'kate', 'leo', 'maria', 'noah',
                'olivia', 'paul', 'quinn', 'rachel', 'sam', 'tina']


class DataAugmenter:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def augment_intent_data(self, base_examples, intent, n_augmented=50):
        if intent == 'identity_set':
            return [self.rng.choice(IDENTITY_TEMPLATES).format(name=self.rng.choice(PERSON_NAMES))
                    for _ in range(n_augmented)]
        if intent == 'product_search':
            return [self._fill_search_template() for _ in range(n_augmented)]
        if intent in PHRASES:
            return [self.rng.choice(PHRASES[intent]) for _ in range(n_augmented)]
        return list(base_examples)

    def _fill_search_template(self):
        template = self.rng.choice(SEARCH_TEMPLATES)
        # only sample the slots this template actually uses
        values = {slot: self.rng.choice(options) for slot, options in SLOT_VALUES.items()
                  if '{' + slot + '}' in template}
        return template.format(**values)
