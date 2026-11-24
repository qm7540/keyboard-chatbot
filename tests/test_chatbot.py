import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chatbot import KeyboardChatbot  # noqa: E402
from dialogue_manager import DialogueManager, DialogueState  # noqa: E402
from product_ir import ProductIR  # noqa: E402
from slot_extraction import SlotExtractor  # noqa: E402


@pytest.fixture(scope="module")
def slots():
    return SlotExtractor()


@pytest.mark.parametrize("text, name", [
    ("my name is Alice", "Alice"),
    ("I'm Bob", "Bob"),
    ("call me Sarah Jones", "Sarah Jones"),
])
def test_extracts_names(slots, text, name):
    assert slots.extract_slots(text)["person_name"] == name


def test_product_words_are_not_names(slots):
    assert "person_name" not in slots.extract_slots("call me Cherry")


def test_extracts_product_attributes(slots):
    s = slots.extract_slots("show me cherry mx red switches")
    assert (s["switch_brand"], s["switch_variant"], s["switch_type"]) == ("cherry", "mx", "red")

    s = slots.extract_slots("add the tofu60 65% aluminium case")
    assert (s["case_name"], s["case_size"], s["case_material"]) == ("tofu60", "65%", "aluminium")


@pytest.mark.parametrize("text, expected", [
    ("the second one", {"anaphora_type": "ordinal", "anaphora_index": 2}),
    ("I want the tactile one", {"anaphora_type": "attribute", "anaphora_attribute": "tactile"}),
    ("it is fine", {}),
])
def test_references(slots, text, expected):
    found = {k: v for k, v in slots.extract_slots(text).items() if k.startswith("anaphora")}
    assert {k: v for k, v in found.items() if k != "anaphora_reference"} == expected


def test_product_search_filters_by_slots():
    ir = ProductIR()
    results = ir.search_with_slots("tactile switches", {"switch_type": "tactile"})
    assert results
    assert all(p["product_type"] == "switches" and p["type"] == "tactile" for p, _ in results)


def test_dialogue_transitions():
    dm = DialogueManager()
    dm.update_state("greeting", {})
    assert dm.state == DialogueState.GREETING
    dm.update_state("product_query_switches", {})
    assert dm.state == DialogueState.SELECTING_SWITCHES
    # help works from anywhere and doesn't move the state
    assert dm.update_state("help", {})["action"] == "provide_help"
    assert dm.state == DialogueState.SELECTING_SWITCHES


def test_cancel_clears_build():
    dm = DialogueManager()
    dm.user_context["build"]["case"] = "Tofu65"
    dm.update_state("cancel", {})
    assert dm.get_build_status()["missing"] == ["switches", "case", "keycaps"]


@pytest.fixture(scope="module")
def bot(tmp_path_factory):
    return KeyboardChatbot(user_data_dir=str(tmp_path_factory.mktemp("users")))


def test_full_build_and_checkout(bot):
    bot.reset()
    bot.process_input("Sam")
    bot.process_input("show me cases")
    bot.process_input("I'll take the Tofu65")
    bot.process_input("what switches do you have?")
    bot.process_input("the first one")
    bot.process_input("show me keycaps")
    bot.process_input("add the Akko Neon to my build")

    build = bot.dialogue_manager.get_build_status()
    assert build["is_complete"], build
    assert build["build"]["case"] == "Tofu65"

    reply = bot.process_input("checkout")
    assert "accessories or mods" in reply
    reply = bot.process_input("no")
    assert "£" in reply


def test_total_uses_catalogue_prices(bot):
    build = {"switches": "Gateron Red", "case": "Tofu65", "keycaps": "Akko Neon",
             "mods": ["Tape Mod"], "accessories": ["Black Desk Mat"]}
    assert bot.calculate_total(build) == pytest.approx(0.35 * 70 + 95 + 55 + 0 + 18)


def test_user_file_path_is_sanitised(bot):
    path = bot.get_user_file_path("../../etc/passwd")
    assert os.path.dirname(path) == bot.user_data_dir
