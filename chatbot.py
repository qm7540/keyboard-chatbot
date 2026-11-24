"""Command-line keyboard building assistant.

Pipeline for each user turn:
    intent classification -> rule-based corrections -> slot extraction
    -> dialogue state update -> product search / build update -> NLG
"""

import json
import os
import random
import re
from collections import Counter

import dialogue_manager
import intent_classifier
import nlg
import preprocessing
import product_ir
import slot_extraction

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
USER_DATA_DIR = os.path.join(BASE_DIR, 'user_data')

# offered as "did you mean ...?" when a search finds nothing. The catalogue
# uses British spelling, so US spellings get mapped across.
SPELLING_CORRECTIONS = {
    'aluminum': 'aluminium', 'gray': 'grey', 'color': 'colour',
    'switchs': 'switches', 'swtiches': 'switches', 'keycasp': 'keycaps', 'kecaps': 'keycaps',
}

# capitalised single words that shouldn't be mistaken for someone's name
NOT_A_NAME = {'sa', 'dsa', 'oem', 'cherry', 'tkl', 'pbt', 'abs', 'yes', 'no', 'ok', 'okay', 'hi', 'hello'}

COMPONENT_WORDS = {'switches': 'switch', 'cases': 'case', 'keycaps': 'keycap'}

# a 60-65% board needs roughly this many switches; switch prices in the catalogue are per switch
SWITCHES_PER_BOARD = 70

NAME_INTRO = re.compile(r"\b(my\s+name\s+is|call\s+me|name'?s)\b")
IM_NAME = re.compile(r"\b(?i:i'?m)\s+[A-Z]")  # "I'm Sarah", but not "I'm looking for..."
YES = re.compile(r'^(yes|yeah|yep|sure|ok|okay|yup|absolutely|definitely|correct|right)\s*$')
NO_PATTERNS = [
    r'^(no|nope|nah)\s*$',
    r'\bno\s+(thanks|thank you|way)\b',
    r'\bnot\s+(really|interested|that)\b',
]
# "actually let me look at switches again"
DEFERRAL_PATTERNS = [
    r'\b(let\s+me|i\s+want\s+to|actually)\s+(look\s+at|see|choose|check|browse|view)',
    r'\blook\s+at\s+\w+\s+(again|first)',
    r'\b(maybe|hmm)\b.*\b(want\s+to|let\s+me)\s+(look|see|check)',
]
SELECTION_PATTERNS = [
    r"\b(i'?ll\s+take|i\s+choose|i\s+want|i\s+would\s+like|can\s+i\s+have|give\s+me|i'?ll\s+go\s+with)\b",
    r'\bselect\b', r'\bchoose\b', r'\bplease\b', r'\btake\b',
]
AVAILABILITY_PATTERNS = [
    r'\b(what|which)\b.*(are\s+available|do\s+you\s+have|can\s+i\s+get|have\s+you\s+got|have\s+you|you\s+got)',
    r'\bdo\s+you\s+have\b',
    r'\bhave\s+you\s+got\b',
    r'\bshow\s+me\b',
    r'\bwhat\s+.*\s+have\s+you\b',
    r'\bare\s+there\s+(any|some)\b',
    r'\bwhat\s+.*\s+are\s+there\b',
]
# e.g. "red switches", "pbt keycaps"
SHORT_SEARCH_PATTERNS = [
    r'^(red|blue|brown|black|yellow|green)\s+(switch(es)?|keycaps?)$',
    r'^(tactile|linear|clicky)\s+switch(es)?$',
    r'^(pbt|abs)\s+keycaps?$',
    r'^(aluminium|aluminum|plastic|wood)\s+case$',
]
ACCESSORY_WORDS = re.compile(r'\b(accessor(y|ies)|cables?|desk\s?mats?|wrist\s?rests?|tools?)\b')
MOD_WORDS = re.compile(r'\bmod(s|ifications?)?\b')
BRAND_NAMES = re.compile(r'\b(cherry|gateron|akko|tofu|gmk|epbt|pbtfans|tai-hao)\b')
VIEW_BUILD_PATTERNS = [
    r'\bshow\s+(me\s+)?(the\s+|my\s+)?(current\s+)?build\b',
    r'\b(display|view)\s+(the\s+)?build\b',
    r'\bwhat\s+(is|s)\s+my\s+build\b',
]
RECOMMEND_PATTERNS = [
    r'\bwhat\s+(do|would)\s+you\s+(recommend|suggest)',
    r'\brecommend\s+(me\s+)?(something|anything)',
    r'\bany\s+(recommendations|suggestions)',
    r'\bwhat\s+(should|would)\s+i\s+(get|choose|pick)',
]
CHECKOUT_PATTERNS = [
    r'\bcheckout\b',
    r'\b(complete|finish|finali[sz]e|place)\s+(my\s+|the\s+)?order\b',
    r'\b(finish|finali[sz]e)\s+(my\s+)?build\b',
]
DONE_PATTERNS = [
    r"\b(i'?m|im)?\s*ready\s+to\s+order\b",
    r'\b(finish|complete)\s+(my\s+)?(order|build)\b',
    r'\b(done|finished)\b',
]


class KeyboardChatbot:
    def __init__(self, data_dir=product_ir.DATA_DIR, user_data_dir=USER_DATA_DIR):
        self.preprocessor = preprocessing.TextPreprocessor(use_stopwords=False, use_lemmatisation=True)
        self.intent_classifier = intent_classifier.IntentClassifier(self.preprocessor)
        self.intent_classifier.train(augment_data=True, n_augmented_per_intent=50)
        self.slot_extractor = slot_extraction.SlotExtractor()
        self.dialogue_manager = dialogue_manager.DialogueManager()
        self.product_ir = product_ir.ProductIR(data_dir=data_dir)
        self.nlg = nlg.ResponseGenerator()
        self.user_data_dir = user_data_dir
        os.makedirs(self.user_data_dir, exist_ok=True)

    @staticmethod
    def _bare_name(text):
        """A single capitalised word on its own, e.g. "Sarah" in reply to "what's your name?"."""
        words = text.strip().split()
        if len(words) != 1:
            return None
        word = words[0]
        if word[0].isupper() and word.isalpha() and 2 <= len(word) <= 20 and word.lower() not in NOT_A_NAME:
            return word
        return None

    @staticmethod
    def _mentioned_component(text_lower):
        """Which product category the text talks about, if any."""
        for component, word in COMPONENT_WORDS.items():
            if word in text_lower:
                return component
        return None

    def _clear_pending_recommendation(self):
        self.dialogue_manager.user_context['pending_recommendation'] = None
        self.dialogue_manager.user_context['pending_recommendation_turn'] = None

    def _recommend(self, candidates):
        recommended = random.choice(candidates)
        ctx = self.dialogue_manager.user_context
        ctx['pending_recommendation'] = recommended
        ctx['pending_recommendation_turn'] = ctx.get('turn_count', 0)
        ctx['features_used']['used_recommendation'] = True
        return recommended

    def process_input(self, user_input):
        if not user_input or not user_input.strip():
            return self.nlg.generate_response('error_empty_search')

        undo_remove_result = self.handle_undo_remove(user_input)
        if undo_remove_result:
            return undo_remove_result

        prediction = self.intent_classifier.predict(user_input)
        intent, confidence = self.apply_pattern_corrections(
            user_input, prediction['intent'], prediction['confidence'])

        # at the start of a conversation, a lone capitalised word is almost always a name
        bare_name = self._bare_name(user_input)
        if bare_name and self.dialogue_manager.state in ('init', 'greeting'):
            intent, confidence = 'identity_set', 0.9

        slots = self.slot_extractor.extract_slots(user_input)
        if intent == 'identity_set' and 'person_name' not in slots and bare_name:
            slots['person_name'] = bare_name

        # handle optional components prompt (mods/accessories)
        pending_optional = self.dialogue_manager.user_context.get('pending_optional_components')
        if pending_optional:
            if intent == 'affirmative':
                self.dialogue_manager.user_context['pending_optional_components'] = None
                self.dialogue_manager.user_context['pending_optional_choice'] = True
                return "Great! Would you like to add accessories or mods?"
            elif intent == 'negative' or intent == 'complete_order':
                self.dialogue_manager.user_context['pending_optional_components'] = None
                build_status = self.dialogue_manager.get_build_status()
                total = self.calculate_total(build_status['build'])
                context = {'total': total}
                return self.nlg.generate_response('process_checkout', context)
            else:
                # they've moved on to something else, so drop the question
                self.dialogue_manager.user_context['pending_optional_components'] = None

        # user is choosing between accessories or mods
        if self.dialogue_manager.user_context.get('pending_optional_choice'):
            self.dialogue_manager.user_context['pending_optional_choice'] = None
            text = user_input.lower()
            topic = 'accessories' if ACCESSORY_WORDS.search(text) else 'mods' if MOD_WORDS.search(text) else None
            if topic:
                intent, confidence, slots = 'product_search', 0.95, {}
                self.dialogue_manager.user_context['conversation_topic'] = topic
                self.dialogue_manager.user_context['last_product_type'] = topic

        if intent == 'unknown' or confidence < 0.3:
            return self.nlg.generate_response('error_cant_understand_suggest_rephrase')

        # for actions that change the build, check before acting on a shaky guess
        if confidence < 0.6 and intent in ('add_to_build', 'complete_order', 'cancel'):
            self.dialogue_manager.user_context['pending_confirmation'] = {
                'action': 'low_confidence_intent',
                'data': {
                    'intent': intent,
                    'user_input': user_input,
                    'confidence': confidence
                }
            }
            intent_friendly = intent.replace('_', ' ')
            context = {'guess': intent_friendly}
            return self.nlg.generate_response('error_low_confidence', context)

        pending_conf = self.dialogue_manager.user_context.get('pending_confirmation')
        if pending_conf:
            if intent == 'affirmative':
                response = self.execute_confirmed_action(pending_conf)
                self.dialogue_manager.user_context['pending_confirmation'] = None
                return response
            elif intent == 'negative':
                action_type = pending_conf.get('action')
                self.dialogue_manager.user_context['pending_confirmation'] = None

                if action_type == 'checkout_incomplete':
                    missing = pending_conf.get('data', {}).get('missing', '')
                    if isinstance(missing, str):
                        missing_list = [m.strip() for m in missing.split(',')]
                    else:
                        missing_list = missing if isinstance(missing, list) else []

                    if missing_list:
                        first_missing = missing_list[0].lower()
                        if first_missing == 'switches':
                            return "Okay, no problem. Would you like to see switches?"
                        elif first_missing == 'case':
                            return "Okay, no problem. Would you like to see cases?"
                        elif first_missing == 'keycaps':
                            return "Okay, no problem. Would you like to see keycaps?"

                    return "Okay, no problem. What would you like to add next?"
                else:
                    return self.nlg.generate_response('confirmed_action_cancel')
            else:
                # not a yes/no answer, treat it as a new request and forget the question
                self.dialogue_manager.user_context['pending_confirmation'] = None

        pending_spelling = self.dialogue_manager.user_context.get('pending_spelling_correction')
        if pending_spelling:
            if intent == 'affirmative':
                corrected_query = pending_spelling['corrected']
                self.dialogue_manager.user_context['pending_spelling_correction'] = None
                return self.process_input(corrected_query)
            elif intent == 'negative':
                self.dialogue_manager.user_context['pending_spelling_correction'] = None
                return "Okay, no problem. Try rephrasing your search or ask to see all products."
            else:
                self.dialogue_manager.user_context['pending_spelling_correction'] = None

        action = self.dialogue_manager.update_state(intent, slots)['action']

        if 'person_name' in slots:
            name = slots['person_name']
            if name and name != self.dialogue_manager.user_context.get('name'):
                self.load_user_preferences(name)

        products = None
        auto_added = False

        if not self.dialogue_manager.user_context.get('pending_confirmation'):
            pending = self.dialogue_manager.user_context.get('pending_recommendation')
            turn_count = self.dialogue_manager.user_context.get('turn_count', 0)
            pending_turn = self.dialogue_manager.user_context.get('pending_recommendation_turn', 0)

            if intent == 'affirmative':
                if pending and (turn_count - pending_turn) <= 2:
                    self.auto_add_product(pending)
                    action = 'confirm_addition'
                    products = [(pending, 1.0)]
                    auto_added = True
                    self._clear_pending_recommendation()
                elif pending and (turn_count - pending_turn) > 2:
                    self._clear_pending_recommendation()
                else:
                    build_status = self.dialogue_manager.get_build_status()
                    if len(build_status['missing']) > 0:
                        next_component = build_status['missing'][0]
                        if next_component == 'switches':
                            intent = 'product_query_switches'
                            action = 'show_switches'
                        elif next_component == 'case':
                            intent = 'product_query_cases'
                            action = 'show_cases'
                        elif next_component == 'keycaps':
                            intent = 'product_query_keycaps'
                            action = 'show_keycaps'

            elif intent == 'negative' and pending and (turn_count - pending_turn) <= 2:
                self._clear_pending_recommendation()
                return "Ok, no problem. What would you like instead?"

        if intent == 'add_to_build' and any(key.startswith('anaphora') for key in slots):
            resolved_product = self.resolve_anaphora(slots)
            if resolved_product:
                self.auto_add_product(resolved_product)
                action = 'confirm_addition'
                products = [(resolved_product, 1.0)]
                auto_added = True

        if intent == 'add_to_build' and not auto_added:
            last_shown = self.dialogue_manager.user_context.get('last_shown_products', [])
            has_specific_product = any(key in slots for key in [
                'switch_brand', 'switch_type', 'case_name', 'keycap_profile',
                'product_name'
            ])

            # prefer an actual catalogue product from the list just shown, even if the
            # slots already describe it, so the build stores the real product name
            if last_shown:
                matched_product = self.match_product_from_text(user_input, last_shown)
                if matched_product:
                    self.auto_add_product(matched_product)
                    action = 'confirm_addition'
                    products = [(matched_product, 1.0)]
                    auto_added = True

            if not auto_added and not has_specific_product:
                vague_patterns = [r'\bthat\s+one\b', r'\bthis\s+one\b', r'\bit\b', r'\bthat\b', r'\bthis\b']
                has_vague_reference = any(re.search(pattern, user_input.lower()) for pattern in vague_patterns)

                if has_vague_reference and len(last_shown) > 1:
                    action = 'clarify_selection'
                    products = [(p, 1.0) for p in last_shown]
                elif len(last_shown) == 1:
                    self.auto_add_product(last_shown[0])
                    action = 'confirm_addition'
                    products = [(last_shown[0], 1.0)]
                    auto_added = True
                elif not has_vague_reference and len(last_shown) > 0:
                    matched_product = self.match_product_from_text(user_input, last_shown)
                    if matched_product:
                        self.auto_add_product(matched_product)
                        action = 'confirm_addition'
                        products = [(matched_product, 1.0)]
                        auto_added = True
                    else:
                        action = 'clarify_selection'
                        products = [(p, 1.0) for p in last_shown]

        if action in ['show_switches', 'show_cases', 'show_keycaps', 'search_products']:
            products = self.search_products(user_input, intent, slots, action)

            # check if user wants price sorting
            should_sort_by_price = self.should_sort_by_price(user_input)
            if should_sort_by_price and products:
                products = self.sort_products_by_price(products)
                products = products[:5]  # limit results when sorting

            if products is None or len(products) == 0:
                corrected_query = self.check_spelling_correction(user_input)
                if corrected_query:
                    self.dialogue_manager.user_context['pending_spelling_correction'] = {
                        'original': user_input,
                        'corrected': corrected_query,
                        'intent': intent,
                        'slots': slots,
                        'action': action
                    }
                    context = {
                        'original': user_input,
                        'suggestion': corrected_query
                    }
                    return self.nlg.generate_response('spelling_correction_suggestion', context)

                category = 'products'
                if action == 'show_switches' or 'switch' in user_input.lower():
                    category = 'switches'
                elif action == 'show_cases' or 'case' in user_input.lower():
                    category = 'cases'
                elif action == 'show_keycaps' or 'keycap' in user_input.lower():
                    category = 'keycaps'

                context = {
                    'query': user_input,
                    'category': category
                }
                return self.nlg.generate_response('error_no_products_found_suggest_browse', context)

            # if only one result and user seems to want it, auto-add
            if products and len(products) == 1 and intent == 'product_search':
                selection_phrases = ['i want', 'i\'ll take', 'i\'ll go with', 'give me', 'can i have', 'i choose']
                browse_phrases = ['show me', 'what', 'do you have', 'are there', 'tell me about']
                has_selection_phrase = any(phrase in user_input.lower() for phrase in selection_phrases)
                has_browse_phrase = any(phrase in user_input.lower() for phrase in browse_phrases)

                if has_selection_phrase and not has_browse_phrase:
                    product = products[0][0]
                    self.auto_add_product(product)
                    action = 'confirm_addition'
                    auto_added = True

            if products and not auto_added:
                self.dialogue_manager.user_context['last_shown_products'] = [p[0] for p in products]

        # "what do you recommend?" -> suggest something from the last list shown,
        # or failing that, something for the next missing component
        if action == 'provide_help' and not auto_added:
            asked_about = self._mentioned_component(user_input.lower())
            if asked_about:
                candidates = self.product_ir.get_all_by_type(asked_about)
            else:
                candidates = self.dialogue_manager.user_context.get('last_shown_products', [])
            if not candidates:
                missing = self.dialogue_manager.get_build_status()['missing']
                if missing:
                    product_type = 'cases' if missing[0] == 'case' else missing[0]
                    candidates = self.product_ir.get_all_by_type(product_type)
            if candidates:
                action = 'recommend_from_list'
                products = [(self._recommend(candidates), 1.0)]

        if action == 'clarify':
            action = 'error_generic_with_help'

        confirmation_check = self.check_confirmation_needed(action, intent, slots, products, auto_added)
        if confirmation_check:
            return confirmation_check

        implicit_confirmation = None
        if action in ['show_switches', 'show_cases', 'show_keycaps', 'search_products']:
            implicit_confirmation = self.generate_implicit_confirmation(user_input, action, slots)

        response = self.generate_response(action, products)

        if implicit_confirmation:
            response = implicit_confirmation + "\n\n" + response

        contextual_addition = self.generate_contextual_suggestions(action, auto_added)
        if contextual_addition:
            response += "\n\n" + contextual_addition

        if auto_added and products:
            product = products[0][0] if products else None
            if product:
                product_type = product.get('product_type')
                if product_type in ['mods', 'accessories']:
                    build_status = self.dialogue_manager.get_build_status()
                    if build_status['is_complete']:
                        response += "\n\nReady to complete your order? Say 'checkout' or 'complete order' when you're done!"

        return response

    def calculate_total(self, build):
        """Sum catalogue prices for everything in the build."""
        lookups = [(build.get('switches'), 'switches', SWITCHES_PER_BOARD),
                   (build.get('case'), 'cases', 1),
                   (build.get('keycaps'), 'keycaps', 1)]
        lookups += [(name, 'mods', 1) for name in build.get('mods', [])]
        lookups += [(name, 'accessories', 1) for name in build.get('accessories', [])]
        total = 0.0
        for name, product_type, quantity in lookups:
            product = self.product_ir.get_product_by_name(name, product_type) if name else None
            if product:
                total += product['price'] * quantity
        return total

    def search_products(self, user_input, intent, slots, action):
        # map actions to product types
        product_type_map = {
            'show_switches': 'switches',
            'show_cases': 'cases',
            'show_keycaps': 'keycaps',
        }

        if action in product_type_map:
            product_type = product_type_map[action]
            all_products = self.product_ir.get_all_by_type(product_type)
            return [(p, 1.0) for p in all_products]

        elif action == 'search_products' or intent == 'product_search':
            # return more results if sorting by price (user might want to see range)
            top_k = 20 if self.should_sort_by_price(user_input) else 5
            return self.product_ir.search_with_slots(user_input, slots, top_k=top_k)

        return None

    def resolve_anaphora(self, slots):
        # resolve references like "that one", "the first one", etc.
        last_shown = self.dialogue_manager.user_context.get('last_shown_products', [])

        if not last_shown:
            return None

        anaphora_type = slots.get('anaphora_type')

        if anaphora_type in ['pronoun', 'demonstrative']:
            # "it" / "that one" is only unambiguous if a single product was shown

            if len(last_shown) == 1:
                return last_shown[0]
            return None

        elif anaphora_type in ['ordinal', 'number']:
            index = slots.get('anaphora_index')
            if index and 1 <= index <= len(last_shown):
                return last_shown[index - 1]  # "the first one" is index 1
            return None

        elif anaphora_type == 'attribute':
            # "the red one", "the tactile one"
            attribute = slots.get('anaphora_attribute')
            if attribute:
                for product in last_shown:
                    # deliberately loose: check every text field for the attribute
                    if (attribute in str(product.get('type', '')).lower() or
                        attribute in str(product.get('material', '')).lower() or
                        attribute in str(product.get('keywords', '')).lower() or
                        attribute in str(product.get('name', '')).lower() or
                        attribute in str(product.get('brand', '')).lower()):
                        return product
            return None

        return None

    def auto_add_product(self, product):
        # automatically add product to build
        product_type = product.get('product_type')
        product_name = product.get('name', 'Unknown')
        build = self.dialogue_manager.user_context['build']
        old_value = None
        component_key = None

        if product_type == 'switches':
            component_key = 'switches'
            old_value = build['switches']
            build['switches'] = product_name
        elif product_type == 'cases':
            component_key = 'case'
            old_value = build['case']
            build['case'] = product_name
        elif product_type == 'keycaps':
            component_key = 'keycaps'
            old_value = build['keycaps']
            build['keycaps'] = product_name
        elif product_type == 'mods':
            # mods can have multiple items
            if product_name not in build['mods']:
                build['mods'].append(product_name)
        elif product_type == 'accessories':
            # accessories can have multiple items
            if product_name not in build['accessories']:
                build['accessories'].append(product_name)

        if component_key:
            self.dialogue_manager.user_context['action_history'].append({
                'action': 'add',
                'component': component_key,
                'old_value': old_value,
                'new_value': product_name
            })

        user_name = self.dialogue_manager.user_context.get('name')
        if user_name:
            self.track_user_preference(user_name, product)

    def generate_response(self, action, products=None):
        context = {}
        user_context = self.dialogue_manager.get_context()
        if user_context.get('name'):
            context['name'] = user_context['name']

            # returning users get greeted with what they liked last time
            if action == 'greet_user':
                user_name = context['name']
                preferences = self.get_user_preferences(user_name)
                if preferences and preferences.get('most_common_preference'):
                    action = 'greet_user_personalized'
                    context['preference'] = preferences['most_common_preference']
                else:
                    action = 'greet_user_with_name'

        if products:
            context['products'] = products
            if action == 'recommend_from_list' and products:
                product_name = products[0][0].get('name', 'this option')
                context['name'] = product_name

        if action == 'display_build':
            build_status = self.dialogue_manager.get_build_status()
            context['build'] = build_status['build']
            context['build_status'] = build_status

        if action == 'process_checkout':
            build_status = self.dialogue_manager.get_build_status()
            if build_status['is_complete']:
                build = build_status['build']
                has_mods = build.get('mods') and len(build.get('mods', [])) > 0
                has_accessories = build.get('accessories') and len(build.get('accessories', [])) > 0
                pending_optional = self.dialogue_manager.user_context.get('pending_optional_components')
                optional_asked = self.dialogue_manager.user_context.get('optional_components_asked', False)

                # prompt for optional components if not already asked
                if not has_mods and not has_accessories and not pending_optional and not optional_asked:
                    self.dialogue_manager.user_context['pending_optional_components'] = True
                    self.dialogue_manager.user_context['optional_components_asked'] = True
                    return "Your build is complete! Before checking out, do you want to add any accessories or mods? (they're optional)"

                total = self.calculate_total(build_status['build'])
                context['total'] = total
            else:
                action = 'error_checkout_too_early'
                context['missing'] = ', '.join(build_status['missing'])

        return self.nlg.generate_response(action, context)

    def match_product_from_text(self, user_input, product_list):
        # match free text against a list of products, strictest strategy first
        user_input_lower = user_input.lower()

        # 1. full product name appears in the text
        for product in product_list:
            product_name = product.get('name', '').lower()
            if product_name in user_input_lower:
                return product

        # 2. every significant word of the name appears
        for product in product_list:
            product_name = product.get('name', '').lower()
            name_words = product_name.split()
            significant_words = [w for w in name_words if len(w) > 2]
            if significant_words and all(word in user_input_lower for word in significant_words):
                return product

        # 3. at least 60% of the name's words appear
        for product in product_list:
            product_name = product.get('name', '').lower()
            name_words = product_name.split()
            significant_words = [w for w in name_words if len(w) > 2]

            if len(significant_words) >= 2:
                matched_words = sum(1 for word in significant_words if word in user_input_lower)
                if matched_words >= len(significant_words) * 0.6:
                    return product

        # 4. brand + product type, e.g. "the gateron switch"
        for product in product_list:
            brand = product.get('brand', '').lower()
            if brand and len(brand) > 3 and brand in user_input_lower:
                product_type = product.get('product_type', '')
                if product_type in user_input_lower:
                    return product

        return None

    def generate_contextual_suggestions(self, action, auto_added):
        build_status = self.dialogue_manager.get_build_status()
        features_used = self.dialogue_manager.user_context['features_used']
        turn_count = self.dialogue_manager.user_context['turn_count']
        suggestions = []

        # after adding something, nudge towards the next missing component
        if auto_added or action == 'confirm_addition':
            missing = build_status['missing']
            completed = build_status['completed']
            if missing and completed:
                context = {
                    'completed': ', '.join(completed),
                    'next_component': 'a case' if missing[0] == 'case' else missing[0],
                }
                suggestions.append(self.nlg.generate_response('suggest_next_component', context))

        #  progress indicator
        if action in ['display_build', 'confirm_addition'] and len(build_status['completed']) > 0:
            completed_count = len(build_status['completed'])
            percentage = int((completed_count / 3) * 100)
            context = {
                'completed_count': completed_count,
                'percentage': percentage
            }
            suggestions.append(self.nlg.generate_response('progress_indicator', context))

        # feature discovery tips (every 4 turns after turn 3)
        if turn_count >= 3 and turn_count % 4 == 0:
            if not features_used['used_recommendation'] and action in ['show_switches', 'show_cases', 'show_keycaps']:
                suggestions.append(self.nlg.generate_response('feature_tip_recommendation'))
            elif not features_used['used_search'] and turn_count >= 5:
                suggestions.append(self.nlg.generate_response('feature_tip_search'))
            elif not features_used['viewed_build'] and len(build_status['completed']) >= 1:
                suggestions.append(self.nlg.generate_response('feature_tip_build_status'))

        return suggestions[0] if suggestions else None

    def check_confirmation_needed(self, action, intent, slots, products, auto_added):
        if action == 'process_checkout':
            build_status = self.dialogue_manager.get_build_status()
            if not build_status['is_complete']:
                missing = ', '.join(build_status['missing'])
                self.dialogue_manager.user_context['pending_confirmation'] = {
                    'action': 'checkout_incomplete',
                    'data': {'missing': missing}
                }
                context = {'missing': missing}
                return self.nlg.generate_response('confirm_checkout_incomplete', context)

        if intent == 'cancel':
            build = self.dialogue_manager.user_context['build']
            components = []
            if build['switches']:
                components.append('switches')
            if build['case']:
                components.append('case')
            if build['keycaps']:
                components.append('keycaps')

            if components:
                components_str = ', '.join(components)
                self.dialogue_manager.user_context['pending_confirmation'] = {
                    'action': 'cancel_build',
                    'data': {'components': components_str}
                }
                context = {'components': components_str}
                return self.nlg.generate_response('confirm_cancel_build', context)

        if action == 'confirm_addition' and auto_added and products:
            product = products[0][0]
            product_type = product.get('product_type')
            new_item = product.get('name')
            build = self.dialogue_manager.user_context['build']
            old_item = None
            component_type_friendly = None

            if product_type == 'switches' and build['switches']:
                old_item = build['switches']
                component_type_friendly = 'switches'
            elif product_type == 'cases' and build['case']:
                old_item = build['case']
                component_type_friendly = 'case'
            elif product_type == 'keycaps' and build['keycaps']:
                old_item = build['keycaps']
                component_type_friendly = 'keycaps'

            if old_item and old_item != new_item:
                self.dialogue_manager.user_context['pending_confirmation'] = {
                    'action': 'replace_component',
                    'data': {
                        'product': product,
                        'old_item': old_item,
                        'new_item': new_item,
                        'component_type': component_type_friendly
                    }
                }
                context = {
                    'old_item': old_item,
                    'new_item': new_item,
                    'component_type': component_type_friendly
                }
                return self.nlg.generate_response('confirm_replace_component', context)

        return None

    def apply_pattern_corrections(self, user_input, intent, confidence):
        """Override the classifier for phrasings that simple rules catch more reliably.

        The classifier is trained on a few hundred examples, so it's shaky on
        longer or unusual sentences. These rules are checked in priority order
        and the first match wins.
        """
        text = user_input.lower()
        component = self._mentioned_component(text)
        ctx = self.dialogue_manager.user_context
        last_shown = ctx.get('last_shown_products', [])

        if NAME_INTRO.search(text) or IM_NAME.search(user_input):
            return 'identity_set', 0.9
        if YES.match(text):
            return 'affirmative', 0.98 if ctx.get('pending_confirmation') else 0.95
        if any(re.search(p, text) for p in NO_PATTERNS):
            return 'negative', 0.95
        if last_shown:
            # "the second one", "the red one", "that one" right after a list was shown
            slots = self.slot_extractor.extract_slots(user_input)
            ref = slots.get('anaphora_type')
            if ref in ('ordinal', 'attribute', 'demonstrative') or (
                    ref == 'number' and re.fullmatch(r'(number\s+)?#?\d+', text.strip())):
                return 'add_to_build', 0.9
        if ACCESSORY_WORDS.search(text) or MOD_WORDS.search(text):
            return 'product_search', 0.85
        if any(re.search(p, text) for p in DEFERRAL_PATTERNS):
            return 'product_search', 0.9 if component else 0.75
        if re.search(r'\b(add|include|put)\b.*\b(to|in)\b.*\bbuild\b', text):
            return 'add_to_build', 0.9

        if last_shown and any(re.search(p, text) for p in SELECTION_PATTERNS):
            names_product = any(
                p.get('name', '').lower() in text
                or (len(p.get('brand', '')) > 3 and p['brand'].lower() in text)
                for p in last_shown
            )
            return 'add_to_build', 0.9 if names_product else 0.75

        if any(re.search(p, text) for p in RECOMMEND_PATTERNS):
            return 'help', 0.9
        if any(re.search(p, text) for p in AVAILABILITY_PATTERNS):
            return 'product_search', 0.9
        if any(re.match(p, text) for p in SHORT_SEARCH_PATTERNS):
            return 'product_search', 0.9
        if component and re.search(r"\b(i\s+like|i\s+prefer|i\s+want|i'?d\s+like)\b", text):
            return 'product_search', 0.85
        if re.search(r'\b(can\s+you|could\s+you|please)\s+add\b', text):
            return 'add_to_build', 0.85
        if BRAND_NAMES.search(text) and ('build' in text or 'add' in text):
            return 'add_to_build', 0.85

        # classifier got the category right but wasn't confident
        if confidence < 0.6 and component and intent == f'product_query_{component}':
            return intent, 0.85

        if any(re.search(p, text) for p in VIEW_BUILD_PATTERNS):
            return 'view_build', 0.9
        if any(re.search(p, text) for p in CHECKOUT_PATTERNS):
            return 'complete_order', 0.95
        if any(re.search(p, text) for p in DONE_PATTERNS):
            return 'complete_order', 0.9

        if confidence < 0.7:
            slots = self.slot_extractor.extract_slots(user_input)
            if any(key in slots for key in dialogue_manager.PRODUCT_SLOTS):
                return 'product_search', 0.75
            first_word = text.split()[0] if text.split() else ''
            if component and first_word in ('what', 'which', 'do', 'can', 'show', 'have', 'got', 'tell'):
                return f'product_query_{component}', 0.75

        return intent, confidence

    def execute_confirmed_action(self, pending_conf):
        action = pending_conf['action']
        data = pending_conf['data']

        if action == 'checkout_incomplete':
            build_status = self.dialogue_manager.get_build_status()
            total = self.calculate_total(build_status['build'])
            context = {'total': total}
            response = self.nlg.generate_response('confirmed_action_proceed') + "\n"
            response += self.nlg.generate_response('process_checkout', context)
            return response
        elif action == 'cancel_build':
            self.dialogue_manager.user_context['build'] = dialogue_manager.empty_build()
            response = self.nlg.generate_response('confirmed_action_proceed') + "\n"
            response += self.nlg.generate_response('confirm_cancel')
            return response
        elif action == 'replace_component':
            product = data['product']
            self.auto_add_product(product)
            response = self.nlg.generate_response('confirmed_action_proceed') + "\n"
            context = {'product_name': data['new_item']}
            response += self.nlg.generate_response('context_resolved_reference', context)
            return response
        elif action == 'low_confidence_intent':
            original_input = data['user_input']
            return self.process_with_forced_intent(original_input, data['intent'])

        return self.nlg.generate_response('confirmed_action_proceed')

    def process_with_forced_intent(self, user_input, forced_intent):
        slots = self.slot_extractor.extract_slots(user_input)
        state_info = self.dialogue_manager.update_state(forced_intent, slots)
        action = state_info['action']
        products = None
        auto_added = False

        if action in ['show_switches', 'show_cases', 'show_keycaps', 'search_products']:
            products = self.search_products(user_input, forced_intent, slots, action)
        elif action == 'confirm_addition':
            last_shown = self.dialogue_manager.user_context.get('last_shown_products', [])
            product = (self.resolve_anaphora(slots)
                       or self.match_product_from_text(user_input, last_shown)
                       or (last_shown[0] if len(last_shown) == 1 else None))
            if product:
                self.auto_add_product(product)
                products = [(product, 1.0)]
                auto_added = True
            elif last_shown:
                # still don't know which one they meant, so list the options again
                action = 'clarify_selection'
                products = [(p, 1.0) for p in last_shown]

        response = self.generate_response(action, products)
        contextual_addition = self.generate_contextual_suggestions(action, auto_added)
        if contextual_addition:
            response += "\n\n" + contextual_addition

        return response

    def handle_undo_remove(self, user_input):
        """'undo', 'remove the case' etc. are handled before intent classification."""
        user_input_lower = user_input.lower()

        if 'undo' in user_input_lower:
            return self.undo_last_action()

        remove_patterns = [
            r'remove\s+(?:the\s+)?(\w+)',
            r'delete\s+(?:the\s+)?(\w+)',
            r'take\s+out\s+(?:the\s+)?(\w+)',
        ]

        for pattern in remove_patterns:
            match = re.search(pattern, user_input_lower)
            if match:
                component_name = match.group(1)
                return self.remove_component(component_name)

        return None

    def undo_last_action(self):
        action_history = self.dialogue_manager.user_context.get('action_history', [])

        if not action_history:
            return self.nlg.generate_response('error_nothing_to_undo')

        last_action = action_history.pop()
        component = last_action['component']
        old_value = last_action['old_value']
        build = self.dialogue_manager.user_context['build']

        if component in ['switches', 'case', 'keycaps']:
            build[component] = old_value
        # only the three core components are tracked in action_history, so mods and
        # accessories can't be undone yet
        context = {
            'component': component,
            'old_value': old_value if old_value else 'nothing'
        }
        return self.nlg.generate_response('confirm_undo', context)

    def remove_component(self, component_name):
        build = self.dialogue_manager.user_context['build']

        # accept singular or plural
        component_map = {
            'switch': 'switches',
            'switches': 'switches',
            'case': 'case',
            'cases': 'case',
            'keycap': 'keycaps',
            'keycaps': 'keycaps',
        }
        normalised_component = component_map.get(component_name, component_name)

        if normalised_component not in build:
            context = {'component': component_name}
            return self.nlg.generate_response('error_component_not_found', context)

        current_value = build.get(normalised_component)

        if not current_value:
            context = {'component': component_name}
            return self.nlg.generate_response('error_component_not_found', context)

        # track for undo
        self.dialogue_manager.user_context['action_history'].append({
            'action': 'remove',
            'component': normalised_component,
            'old_value': current_value,
            'new_value': None
        })
        build[normalised_component] = None
        context = {'component': component_name}
        return self.nlg.generate_response('confirm_removal', context)

    def check_spelling_correction(self, user_input):
        user_input_lower = user_input.lower()
        corrected = user_input

        for misspelling, correction in SPELLING_CORRECTIONS.items():
            if misspelling in user_input_lower:
                corrected = re.sub(r'\b' + misspelling + r'\b', correction, corrected, flags=re.IGNORECASE)

        if corrected.lower() != user_input_lower:
            return corrected

        return None

    def generate_implicit_confirmation(self, user_input, action, slots):
        query_parts = []
        user_input_lower = user_input.lower()

        # figure out product type
        product_type = None
        if action == 'show_switches' or 'switch' in user_input_lower:
            product_type = 'switches'
        elif action == 'show_cases' or 'case' in user_input_lower:
            product_type = 'cases'
        elif action == 'show_keycaps' or 'keycap' in user_input_lower:
            product_type = 'keycaps'

        if product_type:
            query_parts.append(product_type)

        # add slot values if available
        if 'switch_brand' in slots:
            query_parts.append(slots['switch_brand'])
        if 'switch_type' in slots:
            query_parts.append(slots['switch_type'])
        if 'case_name' in slots:
            query_parts.append(slots['case_name'])
        if 'case_size' in slots:
            query_parts.append(slots['case_size'])
        if 'keycap_profile' in slots:
            query_parts.append(slots['keycap_profile'])
        if 'keycap_material' in slots:
            query_parts.append(slots['keycap_material'])

        # fallback: extract meaningful words if no slots
        if not query_parts:
            words = user_input.split()
            stopwords = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'do', 'you', 'have', 'are', 'is', 'what', 'which', 'show', 'me', 'some', 'any', 'all'}
            meaningful_words = [w for w in words if w.lower() not in stopwords and len(w) > 2]
            if meaningful_words:
                query_parts = meaningful_words[:3]

        if query_parts:
            query = ' '.join(query_parts)
            context = {'query': query}
            return self.nlg.generate_response('implicit_confirm_search', context)

        return None

    def should_sort_by_price(self, user_input):
        user_input_lower = user_input.lower()
        price_sort_keywords = [
            'cheapest', 'least expensive', 'lowest price', 'most affordable',
            'cheap', 'affordable', 'budget', 'low price', 'lowest cost',
            'inexpensive', 'best price', 'price low to high'
        ]
        return any(keyword in user_input_lower for keyword in price_sort_keywords)

    def sort_products_by_price(self, products):
        return sorted(products, key=lambda x: x[0].get('price', float('inf')))

    def get_user_file_path(self, user_name):
        # names come from user input, so strip anything that could escape the folder
        safe_name = re.sub(r'[^a-z0-9_-]', '', user_name.lower().replace(' ', '_')) or 'user'
        return os.path.join(self.user_data_dir, f'{safe_name}.json')

    def load_user_preferences(self, user_name):
        file_path = self.get_user_file_path(user_name)
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    user_data = json.load(f)
                self.dialogue_manager.user_context['user_preferences'] = user_data.get('preferences', {})
                return user_data
            except (json.JSONDecodeError, IOError):
                # unreadable profile, just start fresh
                self.dialogue_manager.user_context['user_preferences'] = {}
        else:
            self.dialogue_manager.user_context['user_preferences'] = {}
        return None

    def get_user_preferences(self, user_name):
        if 'user_preferences' in self.dialogue_manager.user_context:
            preferences = self.dialogue_manager.user_context['user_preferences']
        else:
            user_data = self.load_user_preferences(user_name)
            if user_data:
                preferences = user_data.get('preferences', {})
            else:
                preferences = {}

        # calculate most common preference for personalisation
        if preferences:
            switch_types = []
            switch_brands = []

            for pref_type, pref_data in preferences.items():
                if pref_type == 'switches':
                    for item in pref_data:
                        if 'type' in item:
                            switch_types.append(item['type'])
                        if 'brand' in item:
                            switch_brands.append(item['brand'])

            # find most common switch type/brand
            if switch_types:
                type_counter = Counter(switch_types)
                most_common_type = type_counter.most_common(1)[0][0]
                most_common_preference = f"{most_common_type} switches"
                preferences['most_common_preference'] = most_common_preference
            elif switch_brands:
                brand_counter = Counter(switch_brands)
                most_common_brand = brand_counter.most_common(1)[0][0]
                preferences['most_common_preference'] = f"{most_common_brand} switches"

        return preferences

    def track_user_preference(self, user_name, product):
        # remember what the user picks so the greeting can be personalised next time
        product_type = product.get('product_type')
        if not product_type:
            return

        if 'user_preferences' not in self.dialogue_manager.user_context:
            self.dialogue_manager.user_context['user_preferences'] = {}

        preferences = self.dialogue_manager.user_context['user_preferences']

        if product_type == 'switches':
            if 'switches' not in preferences:
                preferences['switches'] = []

            switch_pref = {}
            if product.get('type'):
                switch_pref['type'] = product.get('type')
            if product.get('brand'):
                switch_pref['brand'] = product.get('brand')
            if switch_pref:
                preferences['switches'].append(switch_pref)
        elif product_type == 'cases':
            if 'cases' not in preferences:
                preferences['cases'] = []

            case_pref = {}
            if product.get('material'):
                case_pref['material'] = product.get('material')
            if product.get('size'):
                case_pref['size'] = product.get('size')
            if case_pref:
                preferences['cases'].append(case_pref)
        elif product_type == 'keycaps':
            if 'keycaps' not in preferences:
                preferences['keycaps'] = []

            keycap_pref = {}
            if product.get('profile'):
                keycap_pref['profile'] = product.get('profile')
            if product.get('material'):
                keycap_pref['material'] = product.get('material')
            if keycap_pref:
                preferences['keycaps'].append(keycap_pref)

        self.save_user_preferences(user_name)

    def save_user_preferences(self, user_name):
        file_path = self.get_user_file_path(user_name)
        preferences = self.dialogue_manager.user_context.get('user_preferences', {})
        user_data = {
            'name': user_name,
            'preferences': preferences
        }

        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(user_data, f, indent=2)
        except IOError:
            # not fatal, the preferences are still in memory for this session
            pass

    def reset(self):
        self.dialogue_manager.reset()
        return "Conversation reset. How can I help you build a keyboard?"

    def get_status(self):
        return {
            'state': self.dialogue_manager.state,
            'user_context': self.dialogue_manager.get_context(),
            'build_status': self.dialogue_manager.get_build_status(),
        }


def main():
    print("Loading...")
    bot = KeyboardChatbot()
    print("Commands: 'quit' to exit, 'reset' to start over, 'status' to see your build.\n")
    print("Bot: Hi! I can help you put together a custom mechanical keyboard. What's your name?")

    while True:
        user_input = input("You: ").strip()

        if not user_input:
            continue

        if user_input.lower() in ['quit', 'exit', 'bye']:
            print("\nBot: " + bot.nlg.generate_response('goodbye'))
            break

        if user_input.lower() == 'reset':
            print("\nBot: " + bot.reset())
            continue

        if user_input.lower() == 'status':
            status = bot.get_status()
            print(f"\nCurrent State: {status['state']}")
            print(f"Build Status: {status['build_status']}")
            continue

        response = bot.process_input(user_input)
        print(f"\nBot: {response}\n")


if __name__ == '__main__':
    main()
