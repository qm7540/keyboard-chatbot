"""Finite-state dialogue manager: tracks conversation state and the user's build."""

PRODUCT_SLOTS = ('switch_brand', 'switch_type', 'case_name', 'case_size',
                 'keycap_profile', 'keycap_material')


class DialogueState:
    INIT = "init"
    GREETING = "greeting"
    IDENTIFIED = "identified"
    BUILDING = "building"
    SELECTING_SWITCHES = "selecting_switches"
    SELECTING_CASE = "selecting_case"
    SELECTING_KEYCAPS = "selecting_keycaps"
    REVIEWING = "reviewing"
    CHECKOUT = "checkout"
    HELP = "help"
    SMALLTALK = "smalltalk"
    GOODBYE = "goodbye"

S = DialogueState

# state -> {intent: next state}. Intents not listed for a state fall through to
# the "didn't understand" response. help, smalltalk, goodbye and cancel are
# handled globally in update_state so they work from any state, and the
# STATELESS_INTENTS below are answered anywhere without changing state.
TRANSITIONS = {
    S.INIT: {
        'greeting': S.GREETING,
        'affirmative': S.BUILDING,
        'build_start': S.BUILDING,
        'identity_set': S.IDENTIFIED,
        'product_query_switches': S.SELECTING_SWITCHES,
        'product_query_cases': S.SELECTING_CASE,
        'product_query_keycaps': S.SELECTING_KEYCAPS,
        'product_search': S.BUILDING,
    },
    S.GREETING: {
        'affirmative': S.BUILDING,
        'identity_set': S.IDENTIFIED,
        'identity_query': S.GREETING,
        'build_start': S.BUILDING,
        'product_query_switches': S.SELECTING_SWITCHES,
        'product_query_cases': S.SELECTING_CASE,
        'product_query_keycaps': S.SELECTING_KEYCAPS,
        'product_search': S.BUILDING,
    },
    S.IDENTIFIED: {
        'build_start': S.BUILDING,
        'product_query_switches': S.SELECTING_SWITCHES,
        'product_query_cases': S.SELECTING_CASE,
        'product_query_keycaps': S.SELECTING_KEYCAPS,
        'product_search': S.BUILDING,
    },
    S.BUILDING: {
        'product_query_switches': S.SELECTING_SWITCHES,
        'product_query_cases': S.SELECTING_CASE,
        'product_query_keycaps': S.SELECTING_KEYCAPS,
        'product_search': S.BUILDING,
        'add_to_build': S.BUILDING,
        'view_build': S.REVIEWING,
        'complete_order': S.CHECKOUT,
    },
    S.SELECTING_SWITCHES: {
        'affirmative': S.SELECTING_CASE,
        'add_to_build': S.BUILDING,
        'product_search': S.BUILDING,
        'product_query_cases': S.SELECTING_CASE,
        'product_query_keycaps': S.SELECTING_KEYCAPS,
        'view_build': S.REVIEWING,
    },
    S.SELECTING_CASE: {
        'add_to_build': S.BUILDING,
        'product_search': S.BUILDING,
        'product_query_switches': S.SELECTING_SWITCHES,
        'product_query_keycaps': S.SELECTING_KEYCAPS,
        'view_build': S.REVIEWING,
    },
    S.SELECTING_KEYCAPS: {
        'add_to_build': S.BUILDING,
        'product_search': S.BUILDING,
        'product_query_switches': S.SELECTING_SWITCHES,
        'product_query_cases': S.SELECTING_CASE,
        'view_build': S.REVIEWING,
    },
    S.REVIEWING: {
        'complete_order': S.CHECKOUT,
        'product_query_switches': S.SELECTING_SWITCHES,
        'product_query_cases': S.SELECTING_CASE,
        'product_query_keycaps': S.SELECTING_KEYCAPS,
        'product_search': S.BUILDING,
        'build_start': S.BUILDING,
        'identity_set': S.REVIEWING,
    },
    # an incomplete checkout leaves you here, so allow carrying on shopping
    S.CHECKOUT: {
        'build_start': S.BUILDING,
        'complete_order': S.CHECKOUT,
        'product_query_switches': S.SELECTING_SWITCHES,
        'product_query_cases': S.SELECTING_CASE,
        'product_query_keycaps': S.SELECTING_KEYCAPS,
        'product_search': S.BUILDING,
        'add_to_build': S.BUILDING,
        'view_build': S.REVIEWING,
    },
}

STATELESS_INTENTS = {'greeting', 'identity_set', 'identity_query'}

INTENT_ACTIONS = {
    'greeting': 'greet_user',
    'affirmative': 'confirm_affirmative',
    'identity_set': 'acknowledge_name',
    'identity_query': 'provide_name',
    'build_start': 'start_build',
    'product_query_switches': 'show_switches',
    'product_query_cases': 'show_cases',
    'product_query_keycaps': 'show_keycaps',
    'product_search': 'search_products',
    'add_to_build': 'confirm_addition',
    'view_build': 'display_build',
    'complete_order': 'process_checkout',
}

# which build component a set of slots refers to
TOPIC_SLOTS = {
    'switches': ('switch_brand', 'switch_type'),
    'cases': ('case_name', 'case_size'),
    'keycaps': ('keycap_profile', 'keycap_material'),
}


def empty_build():
    return {'switches': None, 'case': None, 'keycaps': None, 'mods': [], 'accessories': []}


def new_context():
    return {
        'name': None,
        'build': empty_build(),
        'last_intent': None,
        'last_slots': {},
        'conversation_history': [],
        'last_shown_products': [],  # used to resolve "the first one", "that one" etc.
        'pending_recommendation': None,
        'pending_confirmation': None,  # {'action': str, 'data': dict}
        'action_history': [],  # for undo: {'action', 'component', 'old_value', 'new_value'}
        'features_used': {
            'viewed_switches': False,
            'viewed_cases': False,
            'viewed_keycaps': False,
            'used_search': False,
            'used_recommendation': False,
            'viewed_build': False,
            'completed_checkout': False,
        },
        'turn_count': 0,
        'last_product_type': None,
        'conversation_topic': None,
    }


class DialogueManager:
    def __init__(self):
        self.state = DialogueState.INIT
        self.previous_state = None
        self.user_context = new_context()

    def _result(self, action):
        return {'state': self.state, 'previous_state': self.previous_state, 'action': action}

    def update_state(self, intent, slots):
        self.previous_state = self.state
        self.user_context['turn_count'] += 1

        # these work from any state and don't change it (except goodbye/cancel)
        if intent == 'help':
            return self._result('provide_help')
        if intent in ('smalltalk_weather', 'smalltalk_howareyou'):
            return self._result(f'respond_{intent}')
        if intent == 'goodbye':
            self.state = DialogueState.GOODBYE
            return self._result('end_conversation')
        if intent == 'cancel':
            return self.handle_cancel()

        next_state = TRANSITIONS.get(self.state, {}).get(intent)
        if next_state is None and intent in STATELESS_INTENTS:
            next_state = self.state
        if next_state is None:
            return self._result('error_cant_understand_suggest_rephrase')

        self.state = next_state
        self.update_context(intent, slots)
        return self._result(INTENT_ACTIONS.get(intent, 'default_response'))

    def update_context(self, intent, slots):
        ctx = self.user_context
        ctx['last_intent'] = intent
        ctx['last_slots'] = slots

        if 'person_name' in slots:
            ctx['name'] = slots['person_name']

        topic = None
        if intent.startswith('product_query_'):
            topic = intent.removeprefix('product_query_')
            ctx['features_used'][f'viewed_{topic}'] = True
        elif intent == 'product_search':
            ctx['features_used']['used_search'] = True
            topic = next((t for t, keys in TOPIC_SLOTS.items() if any(k in slots for k in keys)), None)
        elif intent == 'view_build':
            ctx['features_used']['viewed_build'] = True
        elif intent == 'complete_order':
            ctx['features_used']['completed_checkout'] = True
        elif intent == 'add_to_build':
            self.add_to_build(slots)

        if topic:
            ctx['conversation_topic'] = topic
            ctx['last_product_type'] = topic

        ctx['conversation_history'].append({'intent': intent, 'slots': slots, 'state': self.state})

    def add_to_build(self, slots):
        """Fill build components from slot values.

        For "add it" style turns with no product in them, use the previous turn's
        slots (e.g. "show me gateron yellows" -> "add them"). Only the previous
        turn though, otherwise an old mention can overwrite a later choice.
        The chatbot replaces these descriptions with the exact catalogue product
        when it can match one from the list it just showed.
        """
        history = self.user_context['conversation_history']
        if not any(key in slots for key in PRODUCT_SLOTS) and history:
            slots = history[-1]['slots']

        def describe(*keys):
            return ' '.join(slots[k] for k in keys if slots.get(k))

        build = self.user_context['build']
        if 'switch_brand' in slots or 'switch_type' in slots:
            build['switches'] = describe('switch_brand', 'switch_variant', 'switch_type')
        if 'case_name' in slots or 'case_size' in slots:
            build['case'] = describe('case_name', 'case_size', 'case_material')
        if 'keycap_profile' in slots or 'keycap_material' in slots:
            build['keycaps'] = describe('keycap_profile', 'keycap_material')

    def handle_cancel(self):
        self.user_context['build'] = empty_build()
        self.state = DialogueState.IDENTIFIED if self.user_context['name'] else DialogueState.INIT
        return self._result('confirm_cancel')

    def get_context(self):
        return self.user_context

    def get_build_status(self):
        build = self.user_context['build']
        required = ['switches', 'case', 'keycaps']
        completed = [c for c in required if build[c]]
        missing = [c for c in required if not build[c]]
        return {
            'completed': completed,
            'missing': missing,
            'is_complete': not missing,
            'build': build,
        }

    def reset(self):
        self.state = DialogueState.INIT
        self.previous_state = None
        self.user_context = new_context()
