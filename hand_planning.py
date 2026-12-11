"""Estimate which hands the current deck can make and develop over a run."""

from collections import Counter
from functools import lru_cache
from math import log1p
from random import Random

from jackdaw.engine.data import load

from imitation import RANK

HANDS = load("hands")
CENTERS = load("centers")
SUIT_INDEX = {name: index for index, name in enumerate(("Spades", "Clubs", "Hearts", "Diamonds"))}
SCORING_CARDS = {"High Card": 1, "Pair": 2, "Two Pair": 4, "Three of a Kind": 3,
                 "Four of a Kind": 4}
CONTAINS = {
    "Pair": ("Pair", "Two Pair", "Three of a Kind", "Full House", "Four of a Kind",
             "Five of a Kind", "Flush House", "Flush Five"),
    "Two Pair": ("Two Pair", "Full House", "Flush House"),
    "Three of a Kind": ("Three of a Kind", "Full House", "Four of a Kind",
                        "Five of a Kind", "Flush House", "Flush Five"),
    "Four of a Kind": ("Four of a Kind", "Five of a Kind", "Flush Five"),
    "Straight": ("Straight", "Straight Flush"),
    "Flush": ("Flush", "Straight Flush", "Flush House", "Flush Five"),
}


@lru_cache(maxsize=256)
def joker_config(key):
    config = CENTERS.get(key, {}).get("config")
    return config if isinstance(config, dict) else {}


@lru_cache(maxsize=256)
def supported_hands(key):
    condition = joker_config(key).get("type")
    if isinstance(condition, str) and condition in HANDS:
        return CONTAINS.get(condition, (condition,))
    if key == "j_half":
        return ("High Card", "Pair", "Three of a Kind")
    if key == "j_trousers":
        return CONTAINS["Two Pair"]
    if key == "j_runner":
        return CONTAINS["Straight"]
    return ()


def has_run(ranks, size, max_gap):
    ordered = sorted(ranks)
    if ordered and ordered[-1] == 14:
        ordered.insert(0, 1)
    length = 1
    for left, right in zip(ordered, ordered[1:]):
        length = length + 1 if right - left <= max_gap else 1
        if length >= size:
            return True
    return False


def multiplicities(ranks):
    return sorted(Counter(ranks).values(), reverse=True)


def shape_options(cards, size, gap, smeared):
    """Estimate availability from an unordered sample of cards."""
    ranks = [rank for rank, _ in cards if rank]
    counts = multiplicities(ranks)
    best = counts[0] if counts else 0
    second = counts[1] if len(counts) > 1 else 0
    shapes = {"High Card"} if ranks else set()
    for count, name in enumerate(("Pair", "Three of a Kind", "Four of a Kind", "Five of a Kind"), 2):
        if best >= count:
            shapes.add(name)
    if second >= 2:
        shapes.add("Two Pair")
        if best >= 3:
            shapes.add("Full House")
    if has_run(set(ranks), size, gap):
        shapes.add("Straight")
    suits = range(2 if smeared else 4)
    for suit in suits:
        matching = [rank for rank, card_suit in cards if rank and
                    (card_suit == 4 or card_suit >= 0 and (card_suit // 2 if smeared else card_suit) == suit)]
        if len(matching) < size:
            continue
        shapes.add("Flush")
        if has_run(set(matching), size, gap):
            shapes.add("Straight Flush")
        suited_counts = multiplicities(matching)
        if suited_counts[0] >= 5:
            shapes.add("Flush Five")
        if suited_counts[0] >= 3 and len(suited_counts) > 1 and suited_counts[1] >= 2:
            shapes.add("Flush House")
    return shapes


@lru_cache(maxsize=2_048)
def draw_chances(deck, hand_size, four_fingers, shortcut, smeared, extra_draw):
    """Sample openings and approximate the extra opportunity from one redraw."""
    sample_count = 64
    total = Counter()
    rng = Random(7219)
    draw_size = min(len(deck), hand_size + extra_draw)
    for _ in range(sample_count):
        draw = rng.sample(deck, draw_size)
        size, gap = (4 if four_fingers else 5), (2 if shortcut else 1)
        opening = shape_options(draw[:hand_size], size, gap, smeared)
        total.update(opening)
        for kind in shape_options(draw, size, gap, smeared) - opening:
            total[kind] += 0.37
    return {kind: total[kind] / sample_count for kind in HANDS}


def deck_profile(view):
    return tuple(sorted(
        (RANK.get(card["rank"], 0), 4 if card["key"] == "m_wild" else SUIT_INDEX.get(card["suit"], -1))
        for card in view["deck"]
    ))


def number(value, default=0):
    return value if isinstance(value, (int, float)) else default


def hand_joker_effects(jokers, kind):
    chips, mult, product = 0, 0, 1
    for joker in jokers:
        config = joker_config(joker.key)
        ability = joker.ability
        favorable = kind in supported_hands(joker.key)
        conditional = config.get("type")
        if conditional and favorable:
            chips += number(ability.get("t_chips"))
            mult += number(ability.get("t_mult"))
        mult += number(ability.get("mult"))
        if (not conditional or favorable) and joker.key != "j_half":
            product *= max(1, number(ability.get("x_mult"), 1))
        if joker.key == "j_half" and favorable:
            mult += number(config.get("extra", {}).get("mult"))
        chips += 50 * (joker.edition == "foil")
        mult += 10 * (joker.edition == "holo")
        product *= 1.5 if joker.edition == "polychrome" else 1
    return chips, mult, product


def contextual_preferences(game, view):
    jokers = tuple(card for card in game.jokers if not card.face_down)
    names = {j.key for j in jokers}
    deck = deck_profile(view)
    chances = draw_chances(
        deck, min(len(deck), max(0, int(view["game"]["hand_size"]))),
        "j_four_fingers" in names, "j_shortcut" in names, "j_smeared" in names,
        0 if "j_burglar" in names else 5,
    )
    values = {}
    for kind, level in game.hand_levels.items():
        extra_chips, extra_mult, product = hand_joker_effects(jokers, kind)
        n_cards = SCORING_CARDS.get(kind, 5)
        # A preview values the current deal. This estimate favors hands that
        # score and improve across ordinary draws, including after a planet.
        shape = HANDS[kind]
        chips = level.chips + 7.5 * n_cards + extra_chips
        mult = max(1, level.mult + extra_mult)
        now = chips * mult * product
        upgraded = (chips + shape["l_chips"]) * (mult + shape["l_mult"]) * product
        strength = log1p(now / 42) + 0.43 * log1p((upgraded - now) / (42 + now))
        values[kind] = 0.17 + 0.83 * chances[kind] ** 0.57 * strength
    return values
