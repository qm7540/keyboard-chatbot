# Keyboard build assistant

A command-line chatbot that helps you put together a custom mechanical keyboard. You pick switches, a case and keycaps (plus optional mods and accessories) through a normal conversation, and it keeps track of your build, prices it and remembers what you liked next time.

It's built from separate NLP components rather than an LLM: an intent classifier, rule-based slot filling, a finite-state dialogue manager, TF-IDF product search and template-based responses.

```
Bot: Hi! I can help you put together a custom mechanical keyboard. What's your name?
You: Tom
Bot: Perfect, Tom! Got it. Now, let's build your keyboard. What component should we start with?
You: do you have tactile switches?
Bot: Understood - switches tactile. Check out these options:
  1. Gateron Brown - £0.35 (Gateron | tactile | 55g)
  2. Holy Panda - £0.75 (Drop | tactile | 67g)
  3. Boba U4T - £0.60 (Tokey | tactile | 62g)
  4. Cherry MX Brown - £0.45 (Cherry | tactile | 55g)
You: the first one
Bot: Nice pick! That's in your build now. ...
You: what do you recommend for keycaps?
Bot: Happy to help! The Drop MT3 Susuwatari would be a great option. Interested in adding it?
```

## Running it

```bash
pip install -r requirements.txt
python chatbot.py
```

The first run downloads the NLTK data it needs (tokeniser, tagger, WordNet). Type `status` to see the current state and build, `reset` to start over, `quit` to exit.

```bash
pytest                       # tests
python evaluate_intents.py   # intent classifier evaluation, writes to figures/
```

## How it works

Each user message goes through:

1. **Undo/remove commands** (`undo`, `remove the case`) are handled first, before anything else.
2. **Intent classification** (`intent_classifier.py`). The text is tokenised and lemmatised with NLTK, then classified with TF-IDF (unigrams + bigrams) and logistic regression into one of 18 intents. The seed data is ~430 hand-written examples, padded out at train time with template-generated variations (`data_augmentation.py`).
3. **Rule-based corrections** (`apply_pattern_corrections` in `chatbot.py`). Regex rules override the classifier for things it's unreliable on: bare yes/no answers, "the second one", "what do you recommend", checkout phrases and so on. With this little training data, combining the two worked a lot better than either on its own.
4. **Slot extraction** (`slot_extraction.py`). Regex and keyword matching for names, switch brand/type, case size/material, keycap profile, colours and references back to earlier results ("the red one", "number 3", "that one"). Name detection falls back to POS tags when the regex doesn't match.
5. **Dialogue management** (`dialogue_manager.py`). A finite-state machine tracks where the conversation is (browsing switches, reviewing the build, checking out...). Context such as the last list shown, pending yes/no questions and the undo history is kept alongside it.
6. **Product search** (`product_ir.py`). TF-IDF cosine similarity over product names and keywords from the CSVs in `data/`, filtered by whatever attributes were extracted as slots.
7. **Response generation** (`nlg.py`). Several templates per response type, picked at random so it doesn't repeat itself word for word.

Other things it handles:

- Asks before doing anything destructive or unclear: replacing a component you already picked, checking out with parts missing, cancelling the whole build, or acting on a low-confidence guess.
- Personalisation. Each pick is saved to `user_data/<name>.json`, so a returning user gets greeted with what they chose before ("I remember you like tactile switches").
- "Did you mean...?" suggestions for common misspellings when a search comes back empty.

## Evaluation

**Intent classifier.** Evaluated on held-out hand-written examples. The split happens before augmentation, and generated sentences that match a test example are removed, so no test sentence appears in training.

| | accuracy |
|---|---|
| 80/20 held-out split | 73.6% |
| 10-fold cross-validation | 77.4% ± 5.6% |

That's the classifier on its own. In the running bot, the rule layer catches many of the cases it gets wrong. The confusion matrix (`figures/evaluation_confusion_matrix.png`) shows that most errors come from `product_search` acting as a catch-all. Short or vague inputs ("i'm not sure", "nah", "sounds good") get pulled towards it because its augmented examples are the most varied. The bare yes/no rules exist largely because of this.

**Usability.** 15 people used the bot and filled in the Chatbot Usability Questionnaire (CUQ):

![CUQ results](figures/evaluation_usability_heatmap.png)

At least 9 of 15 people agreed or strongly agreed on every question. Handling complex tasks scored best (12 of 15 agreed), followed by overall experience, navigation and willingness to use it again (11 each). The most disagreement (4 of 15) was on "the chatbot understood me", recommendations and response speed. The first two line up with the classifier's weak spots. The classifier is retrained every time the bot starts, which may account for some of the speed complaints.

## Project layout

```
chatbot.py             main loop and turn-handling pipeline
intent_classifier.py   TF-IDF + logistic regression, training examples
data_augmentation.py   template-based training data generation
preprocessing.py       tokenising / lemmatising (NLTK)
slot_extraction.py     entity and reference extraction
dialogue_manager.py    state machine and conversation context
product_ir.py          product search
nlg.py                 response templates
evaluate_intents.py    classifier evaluation and plots
data/                  product catalogue (CSV)
figures/               evaluation plots
tests/
```
