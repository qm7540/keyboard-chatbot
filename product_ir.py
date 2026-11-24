import csv
import os

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
PRODUCT_TYPES = ['switches', 'cases', 'keycaps', 'mods', 'accessories']


class ProductIR:
    """TF-IDF search over the product catalogue, with attribute filters from extracted slots."""

    def __init__(self, data_dir=DATA_DIR):
        self.data_dir = data_dir
        self.products = []
        self.vectorizer = None
        self.tfidf_matrix = None
        self.load_products()
        self.build_index()

    def search(self, query, product_type=None, filters=None, top_k=5):
        if not self.products or self.tfidf_matrix is None:
            return []

        filtered_indices = self.filter_products(product_type, filters)

        if not filtered_indices:
            return []

        query_vector = self.vectorizer.transform([query.lower()])
        filtered_matrix = self.tfidf_matrix[filtered_indices]
        similarities = cosine_similarity(query_vector, filtered_matrix).flatten()
        top_indices = np.argsort(similarities)[::-1][:top_k]
        results = []
        for idx in top_indices:
            actual_idx = filtered_indices[idx]
            score = similarities[idx]
            if score > 0:
                results.append((self.products[actual_idx], score))

        return results

    def search_with_slots(self, query, slots, top_k=5):
        product_type = None

        if any(key in slots for key in ['case_name', 'case_size', 'case_material']):
            product_type = 'cases'
        elif any(key in slots for key in ['keycap_profile', 'keycap_material']):
            product_type = 'keycaps'
        elif any(key in slots for key in ['switch_brand', 'switch_type', 'switch_variant']):
            product_type = 'switches'
        elif 'accessory_type' in slots:
            product_type = 'accessories'

        if product_type is None:
            query_lower = query.lower()
            if 'case' in query_lower or 'keyboard case' in query_lower:
                product_type = 'cases'
            elif 'keycap' in query_lower or 'keyset' in query_lower:
                product_type = 'keycaps'
            elif 'switch' in query_lower:
                product_type = 'switches'
            elif 'mod' in query_lower or 'modification' in query_lower:
                product_type = 'mods'
            elif 'accessor' in query_lower or 'cable' in query_lower or 'tool' in query_lower:
                product_type = 'accessories'

        filters = {}

        if 'case_name' in slots:
            exact_match = self.get_product_by_name(slots['case_name'], 'cases')
            if exact_match:
                return [(exact_match, 1.0)]

        # slot extraction also picks up colours as switch_type, only the feel is a real column
        switch_types_actual = ['linear', 'tactile', 'clicky']

        if product_type == 'switches':
            if 'switch_brand' in slots:
                filters['brand'] = slots['switch_brand']
            if 'switch_type' in slots:
                switch_type_value = slots['switch_type'].lower()
                if switch_type_value in switch_types_actual:
                    filters['type'] = switch_type_value

        if product_type == 'cases':
            if 'case_material' in slots:
                filters['material'] = slots['case_material']
            if 'case_size' in slots:
                filters['size'] = slots['case_size']

        if product_type == 'keycaps':
            if 'keycap_profile' in slots:
                filters['profile'] = slots['keycap_profile']
            if 'keycap_material' in slots:
                filters['material'] = slots['keycap_material']

        if product_type == 'accessories' and 'accessory_type' in slots:
            accessory_type = slots['accessory_type']
            type_mapping = {
                'cable': 'cable', 'deskmat': 'deskmat',
                'wrist_rest': 'wristrest', 'tool': 'tool',
            }
            if accessory_type in type_mapping:
                filters['type'] = type_mapping[accessory_type]

        enhanced_query = query
        for key, value in slots.items():
            if key not in ['person_name', 'numbers'] and isinstance(value, str):
                enhanced_query += f" {value}"
                if key == 'accessory_type' and value == 'deskmat':
                    enhanced_query += " desk mat"

        has_product_slots = any(key in slots for key in [
            'switch_brand', 'switch_type', 'switch_variant',
            'case_name', 'case_size', 'case_material',
            'keycap_profile', 'keycap_material', 'color',
            'accessory_type'
        ])

        if not has_product_slots and not filters and product_type:
            all_products = self.get_all_by_type(product_type)
            return [(p, 1.0) for p in all_products[:top_k]]

        return self.search(enhanced_query, product_type, filters, top_k)

    def load_products(self):
        for product_type in PRODUCT_TYPES:
            filepath = os.path.join(self.data_dir, f'{product_type}.csv')
            if not os.path.exists(filepath):
                continue

            with open(filepath, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    row['product_type'] = product_type
                    if 'price' in row:
                        row['price'] = float(row['price'])
                    self.products.append(row)

    def build_index(self):
        if not self.products:
            raise FileNotFoundError(f"no product csvs found in {self.data_dir}")

        documents = []
        for product in self.products:
            doc = product.get('name', '') + ' ' + product.get('keywords', '')
            documents.append(doc.lower())

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            max_features=500,
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(documents)

    def get_all_by_type(self, product_type):
        return [p for p in self.products if p.get('product_type') == product_type]

    def filter_products(self, product_type=None, filters=None):
        matching_indices = []

        for idx, product in enumerate(self.products):
            if product_type and product.get('product_type') != product_type:
                continue

            if filters:
                match = True
                for key, value in filters.items():
                    product_value = str(product.get(key, '')).lower()
                    filter_value = str(value).lower()

                    if filter_value not in product_value and product_value != filter_value:
                        match = False
                        break

                if not match:
                    continue

            matching_indices.append(idx)

        return matching_indices

    def get_product_by_name(self, name, product_type=None):
        name_lower = name.lower()
        for product in self.products:
            if product_type and product.get('product_type') != product_type:
                continue
            if product.get('name', '').lower() == name_lower:
                return product
        return None
