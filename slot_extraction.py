import re

from nltk import pos_tag
from nltk.tokenize import word_tokenize

# words that look like names when capitalised but are product terms ("Cherry", "OEM")
NOT_NAMES = {'sa', 'dsa', 'oem', 'cherry', 'tkl', 'pbt', 'abs'}

# the lead-in is case-insensitive, the name itself has to be capitalised
NAME_PATTERN = re.compile(
    r"(?i:my name is|my name's|name is|i'm called|call me|i am|i'm)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)"
)


class SlotExtractor:
    """Rule-based slot filling: names, product attributes and references like "the second one"."""

    def __init__(self):
        self.switch_brands = ['cherry', 'gateron', 'kailh', 'zealios', 'holy panda']
        self.switch_types = ['red', 'blue', 'brown', 'black', 'clear', 'green',
                            'yellow', 'silent', 'linear', 'tactile', 'clicky']

        self.case_sizes = ['60%', '65%', '75%', 'tkl', 'tenkeyless', 'full-size',
                          'full size', '100%', '40%']
        self.case_names = ['tofu60', 'tofu65', 'kbd67', 'kbd75', 'gk61', 'gk64',
                          'dz60', 'dz65', 'nk65', 'think6.5']

        self.keycap_profiles = ['cherry', 'oem', 'sa', 'dsa', 'xda', 'mt3', 'kat']
        self.colors = ['black', 'white', 'red', 'blue', 'green', 'yellow', 'purple',
                      'pink', 'orange', 'grey', 'cyan', 'teal']
        self.materials = ['aluminium', 'plastic', 'acrylic', 'wood',
                         'polycarbonate', 'abs', 'pbt']

    def extract_slots(self, text):
        text_lower = text.lower()
        slots = {}
        name = self._extract_name(text)
        if name:
            slots['person_name'] = name

        slots.update(self._extract_switches(text_lower))
        slots.update(self._extract_case(text_lower))
        slots.update(self._extract_keycaps(text_lower))
        slots.update(self._extract_accessories(text_lower))
        color = self._extract_color(text_lower)
        if color:
            slots['color'] = color

        numbers = self._extract_numbers(text)
        if numbers:
            slots['numbers'] = numbers

        slots.update(self._extract_anaphora(text_lower))
        return slots

    def _extract_name(self, text):
        match = NAME_PATTERN.search(text)
        if match and match.group(1).lower() not in NOT_NAMES:
            return match.group(1).strip()

        # fallback: a proper noun straight after "name is" / "I am" / "I'm called"
        tagged = pos_tag(word_tokenize(text))
        for i in range(1, len(tagged) - 1):
            word, prev_word = tagged[i][0].lower(), tagged[i - 1][0].lower()
            next_word, next_tag = tagged[i + 1]
            if (word in ('is', 'am', 'called', 'me') and prev_word in ('name', 'i', "i'm")
                    and next_tag == 'NNP' and next_word.lower() not in NOT_NAMES):
                return next_word
        return None

    def _extract_switches(self, text_lower):
        slots = {}

        # brand first, since it narrows down what a colour word means
        for brand in self.switch_brands:
            if brand in text_lower:
                slots['switch_brand'] = brand

                if 'mx' in text_lower and brand in ['cherry', 'gateron', 'kailh']:
                    slots['switch_variant'] = 'mx'

                # colour / feel straight after the brand, e.g. "cherry mx red"
                for switch_type in self.switch_types:
                    pattern = f"{brand}\\s+(mx\\s+)?{switch_type}"
                    if re.search(pattern, text_lower):
                        slots['switch_type'] = switch_type
                        break
                break

        if 'switch_type' not in slots:
            for switch_type in self.switch_types:
                pattern = f"{switch_type}\\s+switch"
                if re.search(pattern, text_lower):
                    slots['switch_type'] = switch_type
                    break

        return slots

    def _extract_case(self, text_lower):
        slots = {}

        # specific case names
        for case_name in self.case_names:
            if case_name in text_lower:
                slots['case_name'] = case_name
                break

        # sizes like 60%, tkl
        for size in self.case_sizes:
            if size in text_lower:
                slots['case_size'] = size
                break

        # material
        for material in self.materials:
            pattern = f"{material}\\s+(case|keyboard)"
            if re.search(pattern, text_lower):
                slots['case_material'] = material
                break

        return slots

    def _extract_keycaps(self, text_lower):
        slots = {}

        for profile in self.keycap_profiles:
            pattern1 = f"{profile}\\s+(profile|keycap)"
            pattern2 = f"keycaps?\\s+(with|in)?\\s*{profile}(\\s+profile)?"
            pattern3 = f"\\b{profile}\\b"

            if re.search(pattern1, text_lower):
                slots['keycap_profile'] = profile
                break
            elif re.search(pattern2, text_lower):
                slots['keycap_profile'] = profile
                break
            elif 'keycap' in text_lower and re.search(pattern3, text_lower):
                slots['keycap_profile'] = profile
                break

        # keycap material
        if 'keycap' in text_lower:
            if re.search(r'\b(pbt|doubleshot pbt)\b', text_lower):
                slots['keycap_material'] = 'pbt'
            elif re.search(r'\b(abs|doubleshot abs)\b', text_lower):
                slots['keycap_material'] = 'abs'

        return slots

    def _extract_accessories(self, text_lower):
        slots = {}
        accessory_types = {
            'cable': ['cable', 'cables', 'cord', 'cords', 'usb', 'usb-c'],
            'deskmat': ['deskmat', 'deskmats', 'desk mat', 'desk mats', 'mousepad', 'mousepads', 'mat', 'mats'],
            'wrist_rest': ['wrist rest', 'wrist rests', 'wristrest', 'wristrests', 'palm rest', 'palm rests'],
            'tool': ['tool', 'tools', 'kit', 'kits', 'keycap puller', 'switch puller', 'screwdriver'],
        }

        for accessory_type, variations in accessory_types.items():
            for variation in variations:
                # multi-word terms
                if ' ' in variation:
                    if variation in text_lower:
                        slots['accessory_type'] = accessory_type
                        return slots
                else:
                    # single word use word boundaries
                    if re.search(rf'\b{re.escape(variation)}\b', text_lower):
                        slots['accessory_type'] = accessory_type
                        return slots

        return slots

    def _extract_color(self, text_lower):
        for color in self.colors:
            if color in text_lower:
                return color
        return None

    def _extract_numbers(self, text):
        numbers = []

        # prices: £XX.XX or £XX
        price_pattern = r'£\d+(?:\.\d{2})?'
        prices = re.findall(price_pattern, text)
        if prices:
            numbers.extend(prices)

        # general numbers
        number_pattern = r'\b\d+(?:\.\d+)?\b'
        nums = re.findall(number_pattern, text)
        numbers.extend(nums)

        return numbers if numbers else None

    def _extract_anaphora(self, text_lower):
        """References back to previously shown products: "it", "that one", "the second one", "the red one"."""
        slots = {}

        # simple pronouns - but avoid false positives like "it is"
        if (re.search(r'\b(it|that|this)\b', text_lower)
                and not re.search(r'\b(it|that|this)\s+(is|was|has|will)\b', text_lower)):
            slots['anaphora_type'] = 'pronoun'
            slots['anaphora_reference'] = 'previous'

        # "that one", "this one", "the one"
        if re.search(r'\b(that|this|the)\s+one\b', text_lower):
            slots['anaphora_type'] = 'demonstrative'
            slots['anaphora_reference'] = 'previous'

        # ordinal references like "first", "second", "1st", "2nd", etc.
        ordinal_pattern = r'\b(the\s+)?(first|second|third|1st|2nd|3rd|\d+th)\s*(one|choice|option)?\b'
        ordinal_match = re.search(ordinal_pattern, text_lower)
        if ordinal_match:
            ordinal_text = ordinal_match.group(2)
            ordinal_map = {
                'first': 1, '1st': 1,
                'second': 2, '2nd': 2,
                'third': 3, '3rd': 3,
            }
            ordinal_num = ordinal_map.get(ordinal_text)
            if ordinal_num is None:
                # extract from "4th", "5th" etc
                num_match = re.search(r'(\d+)', ordinal_text)
                if num_match:
                    ordinal_num = int(num_match.group(1))

            if ordinal_num:
                slots['anaphora_type'] = 'ordinal'
                slots['anaphora_index'] = ordinal_num

        # direct number refs - "1", "2", "#3", "number 2"
        number_ref_pattern = r'\b(?:number\s+)?#?(\d+)\b'
        number_match = re.search(number_ref_pattern, text_lower)
        if number_match and not slots.get('anaphora_index'):
            # only if standalone (not "60%" etc)
            if '%' not in text_lower:
                num = int(number_match.group(1))
                if 1 <= num <= 10:  # reasonable list size
                    slots['anaphora_type'] = 'number'
                    slots['anaphora_index'] = num

        # attribute refs - "the red one", "the tactile one"
        attribute_pattern = r'\bthe\s+(\w+)\s+one\b'
        attribute_match = re.search(attribute_pattern, text_lower)
        if attribute_match:
            attribute = attribute_match.group(1)
            # only counts if it's a real product attribute, not "the next one"
            if (attribute in self.switch_types or
                attribute in self.colors or
                attribute in self.materials or
                attribute in self.case_sizes):
                slots['anaphora_type'] = 'attribute'
                slots['anaphora_attribute'] = attribute

        return slots
