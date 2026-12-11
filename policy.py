"""A search policy that receives only Jackdaw's public player view."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
import json
from math import log1p

from hand_planning import contextual_preferences, supported_hands
from imitation import RANK, card_priors
from jackdaw.core import ViewTracker
from jackdaw.engine.actions import (
    BuyAndUse, BuyCard, CashOut, Discard, GamePhase, NextRound, OpenBooster,
    PickPackCard, PlayHand, RedeemVoucher, Reroll, SelectBlind, SellCard,
    SkipBlind, SkipPack, SwapJokersLeft, UseConsumable, encode_action,
)
from jackdaw.engine.data import load


@dataclass(frozen=True)
class Weights:
    reserve: float = 21
    reroll: float = 1.25
    packs: float = 1.0
    economy: float = 1.0
    scaling: float = 1.0
    planet: float = 1.0
    discard: float = 0.76
    replace: float = 2.8
    pair_bias: float | None = None  # Kept for replaying earlier checkpoints.
    skip: float = 1.0
    imitation_strength: float = 0.5
    balance: float = 0.0
    lookahead: float = 0.0


CENTERS = load("centers")
PLANETS = dict(zip(
    "pluto mercury uranus venus saturn jupiter earth mars neptune planet_x ceres eris".split(),
    ("High Card", "Pair", "Two Pair", "Three of a Kind", "Straight", "Flush",
     "Full House", "Four of a Kind", "Straight Flush", "Five of a Kind",
     "Flush House", "Flush Five"),
))
# Values are in the same units as an action's maximum acceptable price.
JOKER_VALUE = {
    "abstract": 9, "acrobat": 7, "ancient": 4, "arrowhead": 8, "astronomer": 9,
    "banner": 10, "baron": 3, "baseball": 9, "blackboard": 11, "bloodstone": 5,
    "blue_joker": 11, "blueprint": 19, "bootstraps": 8, "brainstorm": 18, "bull": 12,
    "burglar": 15, "burnt": 16, "campfire": 7, "card_sharp": 14, "cartomancer": 10,
    "castle": 12, "cavendish": 16, "ceremonial": 5, "certificate": 13, "chaos": 8,
    "chicot": 13, "clever": 6, "cloud_9": 6, "constellation": 14, "crafty": 5,
    "credit_card": 2, "delayed_grat": 9, "devious": 7, "droll": 7, "drunkard": 7,
    "duo": 13, "egg": 5, "erosion": 3, "even_steven": 7, "faceless": 7,
    "family": 3, "fibonacci": 11, "flash": 8, "fortune_teller": 11, "four_fingers": 7,
    "gift": 8, "golden": 12, "green_joker": 13, "gros_michel": 11, "hack": 6,
    "half": 12, "hallucination": 8, "hanging_chad": 12, "hiker": 7, "hologram": 15,
    "ice_cream": 12, "invisible": 14, "jolly": 8, "juggler": 7, "joker": 5,
    "loyalty_card": 7, "luchador": 8, "lucky_cat": 8, "mad": 6, "madness": 3,
    "mail": 16, "marble": 5, "merry_andy": 10, "midas_mask": 10, "mime": 7,
    "misprint": 9, "mr_bones": 8, "mystic_summit": 9, "odd_todd": 8, "onyx_agate": 8,
    "order": 11, "perkeo": 17, "photograph": 9, "popcorn": 10, "raised_fist": 10,
    "ramen": 14, "red_card": 15, "reserved_parking": 9, "ride_the_bus": 13,
    "riff_raff": 14, "rocket": 14, "runner": 13, "satellite": 7, "scary_face": 8,
    "scholar": 8, "selzer": 7, "shortcut": 13, "smiley": 7, "sock_and_buskin": 8,
    "space": 11, "splash": 5, "square": 12, "steel_joker": 9, "stencil": 9,
    "stuntman": 17, "supernova": 12, "swashbuckler": 8, "ticket": 7, "to_the_moon": 12,
    "todo_list": 6, "trading": 12, "tribe": 10, "triboulet": 17, "trio": 9,
    "troubadour": 7, "trousers": 16, "turtle_bean": 8, "vagabond": 14, "vampire": 8,
    "walkie_talkie": 8, "wee": 12, "yorick": 15, "zany": 7,
}
ECONOMY = set("astronomer cartomancer chaos cloud_9 delayed_grat egg faceless gift golden "
              "hallucination mail midas_mask reserved_parking rocket satellite to_the_moon "
              "todo_list trading vagabond".split())
SCALING = set("bull burnt castle constellation flash fortune_teller green_joker hologram "
              "lucky_cat red_card ride_the_bus runner space square steel_joker supernova "
              "trousers wee yorick".split())
MULTIPLIERS = set("acrobat ancient baron baseball blackboard bloodstone caino campfire "
                  "card_sharp cavendish constellation drivers_license duo family flower_pot "
                  "glass hologram idol loyalty_card lucky_cat madness obelisk order ramen "
                  "seeing_double steel_joker stencil throwback tribe trio vampire yorick".split())
CHIPS = set("arrowhead banner blue_joker bull castle crafty devious hiker ice_cream "
            "odd_todd runner sly square stone stuntman wee wily".split())
FLAT_MULT = set("abstract bootstraps ceremonial clever crazy droll even_steven fibonacci "
                "flash fortune_teller gluttenous_joker green_joker greedy_joker gros_michel half "
                "joker jolly lusty_joker mad misprint mystic_summit onyx_agate popcorn raised_fist "
                "red_card ride_the_bus shoot_the_moon smiley supernova swashbuckler trousers "
                "walkie_talkie wrathful_joker zany".split())
RETRIGGERS = set("dusk hack hanging_chad mime selzer sock_and_buskin".split())
PLANET_ORDER = {
    "High Card": 1.20, "Pair": 1.65, "Two Pair": 0.9, "Three of a Kind": 0.9,
    "Straight": 1.45, "Flush": 1.20, "Full House": 0.65, "Four of a Kind": 0.4,
}
JOKER_HANDS = {
    "half": ("Pair", "High Card"), "duo": ("Pair", "Two Pair"), "jolly": ("Pair",),
    "trousers": ("Two Pair", "Full House"), "square": ("Pair", "Two Pair"),
    "runner": ("Straight",), "order": ("Straight",), "shortcut": ("Straight",),
    "crazy": ("Straight",), "tribe": ("Flush",), "droll": ("Flush",),
    "four_fingers": ("Straight", "Flush"), "burnt": ("High Card", "Pair"),
}
VOUCHERS = {
    "v_antimatter": 19, "v_blank": 7, "v_clearance_sale": 15, "v_grabber": 17,
    "v_liquidation": 17, "v_money_tree": 15, "v_nacho_tong": 16, "v_overstock_norm": 15,
    "v_overstock_plus": 13, "v_paint_brush": 16, "v_palette": 15, "v_recyclomancy": 8,
    "v_reroll_glut": 11, "v_reroll_surplus": 13, "v_seed_money": 13, "v_telescope": 16,
    "v_wasteful": 9, "v_directors_cut": 11, "v_hone": 10, "v_retcon": 11,
}


def card_set(card):
    return CENTERS.get(card.key, {}).get("set") if card.front is None else None


@lru_cache(maxsize=22)
def selections(size, max_cards):
    return tuple(combo for n in range(1, min(size, max_cards) + 1)
                 for combo in combinations(range(size), n))


def hand_preferences(game, view, weights):
    if weights.pair_bias is None:
        return contextual_preferences(game, view)
    values = {
        hand: PLANET_ORDER.get(hand, 0.30) * (1 + 0.22 * min(level.level - 1, 8))
        + 0.13 * log1p(level.played)
        for hand, level in game.hand_levels.items()
    }
    values["Pair"] *= weights.pair_bias
    values["High Card"] *= weights.pair_bias
    for joker in game.jokers:
        for hand in JOKER_HANDS.get(short(joker), ()):
            values[hand] += 0.8
    return values


def short(card):
    return card.key[2:] if card.key else ""


def number(value, default=0.0):
    return float(value) if isinstance(value, (int, float)) else default


def complementary_value(card, game, roster, prefs):
    key = short(card)
    others = [j for j in roster if j != card]
    names = {short(j) for j in others}
    chips = sum(short(j) in CHIPS or j.edition == "foil" for j in others)
    flat = sum(short(j) in FLAT_MULT or j.edition == "holo" for j in others)
    product = len(names & MULTIPLIERS)
    economy = len(names & ECONOMY)
    best_hand = max(prefs, key=prefs.get)
    level = game.hand_levels[best_hand]
    ante = game.ante
    extra = 0.0
    if key in CHIPS:
        extra += 2.7 if chips == 0 and level.chips < 80 else -1.9 * chips
        extra -= max(0, (level.chips - 95) / 38)
    if key in FLAT_MULT:
        extra += 3.8 if flat == 0 and level.mult < 12 else -1.8 * flat
        extra -= max(0, (level.mult - 14) / 6)
    if key in MULTIPLIERS:
        extra += (min(4, ante - 1) + flat * 0.7 + chips * 0.6) - (2.8 if ante == 1 and not flat else 0)
    if key in ECONOMY:
        extra += (2.5 if ante <= 4 and flat + chips > 0 else -1) - 2.2 * economy
        if ante >= 7:
            extra -= 2.2
    if key == "card_sharp" and best_hand in {"Pair", "High Card", "Two Pair"}:
        extra += 2.8
    if key == "card_sharp" and best_hand in {"Straight", "Flush"}:
        extra -= 2.0
    if key == "blackboard":
        extra += 1.2 if best_hand == "High Card" else -1.6
    if key in RETRIGGERS and not names & {"photograph", "scholar", "fibonacci", "smiley", "sock_and_buskin", "baron"}:
        extra -= 2.2
    if key in {"blueprint", "brainstorm"}:
        extra += 2.0 * (product > 0) + 3.5 * ({"photograph", "hanging_chad"} <= names)
    return max(-8.0, min(9.0, extra))


def joker_value(card, game, weights, prefs, roster):
    key = short(card)
    value = JOKER_VALUE.get(key, 2.0)
    if key in ECONOMY:
        value *= weights.economy * (1.08 if game.ante <= 4 else 0.62)
    if key in SCALING:
        value *= weights.scaling * (1.1 if game.ante <= 4 else 0.83)
    if key in MULTIPLIERS:
        value += 1.25 * (game.ante >= 3)
    relevant = supported_hands(card.key) if weights.pair_bias is None else JOKER_HANDS.get(key, ())
    if relevant:
        favorite = max(prefs[hand] for hand in relevant)
        value += min(6.0, (favorite - 1.75) * 1.55)
    existing = {short(j) for j in roster}
    if key == "photograph" and existing & {"hanging_chad", "sock_and_buskin"}:
        value += 12
    if key == "hanging_chad" and "photograph" in existing:
        value += 11
    if key in {"blueprint", "brainstorm"} and len(existing) < 2:
        value -= 6
    if key == "riff_raff":
        value -= max(0, len(existing) - 2) * 4
    if key == "stencil":
        value -= max(0, len(existing) - 2) * 1.7
    if key in {"bull", "bootstraps"}:
        value += min(3, max(-5, (game.dollars - 18) / 5))
    if key in {"popcorn", "ice_cream"}:
        extra = card.ability.get("extra")
        if isinstance(extra, dict):
            extra = extra.get("mult" if key == "popcorn" else "chips")
        value = min(value, 1.0 + number(extra, 20 if key == "popcorn" else 100)
                    / (2 if key == "popcorn" else 8))
    if key == "ramen":
        value *= max(0.2, number(card.ability.get("x_mult"), 2) - 1)
    if key in SCALING and card in roster:
        value += min(6.0, 0.14 * number(card.ability.get("mult"))
                     + 2.2 * max(0, number(card.ability.get("x_mult"), 1) - 1))
    if weights.balance:
        value += weights.balance * complementary_value(card, game, roster, prefs)
    value += {"foil": 6.5, "holo": 8, "polychrome": 9, "negative": 13}.get(card.edition, 0)
    return value


def consumable_value(card, game, prefs):
    key = short(card)
    if card_set(card) == "Planet":
        hand = PLANETS[key]
        relative = prefs[hand] / max(prefs.values())
        return (0.8 + 6.4 * relative ** 1.4) * (1.2 if hand == "Straight" else 1)
    values = {
        "hermit": min(20, game.dollars), "temperance": min(50, sum(j.sell_cost for j in game.jokers)),
        "soul": 24, "black_hole": 11, "immolate": 23, "trance": 10, "deja_vu": 8,
        "medium": 7, "aura": 10, "empress": 6, "heirophant": 6, "magician": 7,
        "chariot": 6, "justice": 5, "devil": 6, "lovers": 4, "tower": 4,
        "death": 7, "hanged_man": 6, "strength": 5, "world": 3, "sun": 3,
        "moon": 3, "star": 3, "wheel_of_fortune": 4, "emperor": 6,
        "high_priestess": 5, "judgement": 8, "fool": 7, "ankh": 12,
        "hex": 8, "wraith": 6, "cryptid": 6, "familiar": 2, "grim": 2, "incantation": 2,
    }
    if key in {"ankh", "hex"} and len(game.jokers) != 1:
        return -5
    if key == "wraith" and game.dollars > 6:
        return -5
    if key in {"judgement", "soul"} and len(game.jokers) >= 5:
        return 0
    return values.get(key, -1)


def key_allows_target(consumable, card):
    return short(consumable) != "aura" or card.edition is None


def consumable_targets(game, card, area, index):
    minimum, maximum, needs = game._g.consumable_target_info(area, index)
    if not needs:
        return None
    hand = game.hand
    available = [i for i, item in enumerate(hand) if key_allows_target(card, item)]
    if len(available) < minimum:
        return None
    key = short(card)
    forced = next((i for i, item in enumerate(hand) if item.ability.get("forced_selection")), None)

    def quality(i):
        item = hand[i]
        rank = RANK.get(item.rank, 0)
        enhanced = (item.key != "c_base") + bool(item.edition) + bool(item.seal)
        return (not item.face_down) * (rank + 12 * enhanced)

    ranked = sorted(available, key=quality, reverse=True)
    if key == "death" and len(ranked) >= 2:
        pairs = [(quality(b) - quality(a), (a, b)) for a, b in combinations(available, 2)
                 if forced is None or forced in (a, b)]
        return max(pairs)[1] if pairs else None
    if key in {"hanged_man", "tower", "devil", "chariot"}:
        ranked.reverse()
    elif key == "trance":
        ranked.sort(key=lambda i: (hand[i].seal is not None, quality(i)))
    elif key in {"sun", "moon", "star", "world"}:
        suit = {"sun": "Hearts", "moon": "Clubs", "star": "Diamonds", "world": "Spades"}[key]
        ranked = [i for i in ranked if hand[i].suit != suit or i == forced]
    count = min(maximum, len(ranked))
    if count < minimum:
        return None
    if forced in ranked:
        ranked.remove(forced)
        return tuple(sorted([forced, *ranked[:count - 1]]))
    return tuple(sorted(ranked[:count]))


def use_owned(game, actions, prefs):
    for action in actions:
        if not isinstance(action, UseConsumable):
            continue
        key = short(game.consumables[action.card_index])
        card = game.consumables[action.card_index]
        value = consumable_value(card, game, prefs)
        if value < 3 or (key == "hermit" and game.dollars < 15 and game.ante < 8):
            continue
        targets = consumable_targets(game, card, "consumables", action.card_index)
        proposed = UseConsumable(action.card_index, targets)
        if game.check(proposed) is None:
            return proposed
    return None


def joker_order(jokers):
    names = [short(j) for j in jokers]
    if len(jokers) < 2 or "ceremonial" in names:
        return None
    strongest = next((k for k in ("photograph", "card_sharp", "cavendish", "hologram",
                                  "constellation", "hanging_chad", "stuntman", "half",
                                  "trousers", "runner") if k in names), None)
    if "photograph" in names and "hanging_chad" in names:
        strongest = "hanging_chad"

    def priority(j):
        name = short(j)
        if name == "brainstorm":
            return 4
        if name == "blueprint":
            return (3 if strongest in MULTIPLIERS else 1) - 0.1
        if name == strongest and name in MULTIPLIERS:
            return 3
        if name == strongest:
            return 1
        return 3.5 if name in MULTIPLIERS else 2

    if "brainstorm" in names and strongest is not None:
        desired = lambda j: -2 if short(j) == strongest else priority(j)
    else:
        desired = priority
    for i in range(1, len(jokers)):
        if desired(jokers[i - 1]) > desired(jokers[i]):
            return SwapJokersLeft(i)
    return None


def holding_probability(card):
    if card.face_down:
        return 0.4
    return (0.05 * RANK.get(card.rank, 0) + (card.key != "c_base") * 1.2
            + (card.seal == "Blue") * 3.5 + (card.key in {"m_steel", "m_gold"}) * 1.4)


def play_options(game, hand):
    native = getattr(game._g, "policy_play_options", None)
    if native is not None:
        return [(low, high, money, kind, tuple(indices)) for low, high, money, kind, indices in native(9)]
    jokers = game.jokers
    names = {short(j) for j in jokers}
    forced = next((i for i, card in enumerate(hand) if card.ability.get("forced_selection")), None)
    minimum = 5 if len(hand) >= 5 and game.blind.key == "bl_psychic" and not game.blind.disabled else 1
    held_values = [holding_probability(card) for card in hand]
    red = {i for i, card in enumerate(hand)
           if card.suit in {"Hearts", "Diamonds"} and card.key != "m_stone"}
    shortlist = {}
    # Large hands can have thousands of subsets. Their engine scoring group is
    # usually identical after dropping non-scoring cards, so rank representatives.
    for indices in selections(len(hand), 5):
        if len(indices) < minimum or (forced is not None and forced not in indices):
            continue
        hand_type, scoring = game.scoring_cards(indices)
        scoring = tuple(scoring)
        if "half" in names or "square" in names or "flower_pot" in names:
            size_class = len(indices)
        else:
            size_class = 0
        preference = len(indices) * 0.17 - sum(held_values[i] for i in indices if i not in scoring)
        if "blackboard" in names and red.issubset(indices):
            preference += 30
        key = hand_type, scoring, size_class
        candidate = preference, indices
        if key not in shortlist or candidate > shortlist[key]:
            shortlist[key] = candidate

    ordered = defaultdict(list)
    for (hand_type, scoring, _), (preference, indices) in shortlist.items():
        estimate = sum(held_values[i] - (6 if hand[i].debuff else 0) for i in scoring)
        if names & {"hanging_chad", "photograph", "sock_and_buskin"} and scoring:
            first = hand[scoring[0]]
            estimate += 2 * (RANK.get(first.rank, 0) in {11, 12, 13})
        ordered[hand_type].append((estimate + preference * 0.1, indices))
    options = []
    stochastic = bool(names & {"bloodstone", "misprint", "wheel_of_fortune"})
    for choices in ordered.values():
        for _, indices in sorted(choices, reverse=True)[:9]:
            score = game.preview_play(indices, "low")
            other = score
            if stochastic or any(hand[i].face_down or hand[i].key == "m_lucky" for i in indices):
                other = game.preview_play(indices, "high")
            options.append((score.total, other.total, score.dollars,
                            score.hand_type, indices))
    return options


def discard_choice(game, hand, prefs, needed, priors, strength, legacy_burnt):
    names = {short(j) for j in game.jokers}
    forced = next((i for i, card in enumerate(hand) if card.ability.get("forced_selection")), None)
    ranks, suits = defaultdict(list), defaultdict(list)
    for i, card in enumerate(hand):
        if i == forced or card.face_down or card.debuff or card.rank not in RANK:
            continue
        ranks[RANK[card.rank]].append(i)
        suits[card.suit].append(i)
    groups = [(0.0, ())]
    # These probabilities approximate completing a draw from five unseen
    # cards. They describe an unordered deck, with no access to its next cards.
    required = 4 if "four_fingers" in names else 5
    flush_prob = (.001, .01, .062, .255, .74, 1.0)
    straight_prob = (.001, .003, .019, .083, .38, 1.0)
    levels = game.hand_levels

    def incentive(kind):
        level = levels[kind]
        strength = (level.chips + 8 * {"Pair": 2, "Three of a Kind": 3,
                    "Two Pair": 4, "High Card": 1}.get(kind, 5)) * level.mult
        strength = min(needed * 1.1, strength + len(names) * 60)
        return strength * (0.72 + 0.28 * prefs[kind])

    for indices in suits.values():
        keep = tuple(sorted(indices, key=lambda i: holding_probability(hand[i]), reverse=True)[:required])
        groups.append((flush_prob[min(5, len(keep) + 5 - required)] * incentive("Flush"), keep))
    for start in range(1, 11):
        possible = [14 if rank == 1 else rank for rank in range(start, start + 5)]
        keep = tuple(ranks[r][0] for r in possible if ranks.get(r))
        probability = straight_prob[min(5, len(keep) + 5 - required)]
        if "shortcut" in names and len(keep) >= 3:
            probability = min(1, probability * 1.7)
        groups.append((probability * incentive("Straight"), keep))
    for indices in ranks.values():
        n = len(indices)
        groups.append(((0.29 if n == 1 else 0.95) * incentive("Pair"), tuple(indices[:2])))
        groups.append(((0.045 if n == 1 else 0.35 if n == 2 else 0.92)
                       * incentive("Three of a Kind"), tuple(indices[:3])))
    pairs = [tuple(indices[:2]) for indices in ranks.values() if len(indices) >= 2]
    for a, b in combinations(pairs, 2):
        groups.append((0.74 * incentive("Two Pair"), a + b))
        groups.append((0.50 * incentive("Full House"), a + b))
    if pairs and len(pairs) == 1:
        groups.append((0.34 * incentive("Two Pair"), pairs[0]))
    if legacy_burnt and "burnt" in names and game.discards_left > 0:
        choices = sorted(((prefs["High Card"], (i,)) for ids in ranks.values() for i in ids),
                         key=lambda item: (item[0], -holding_probability(hand[item[1][0]])))
        choices.extend((prefs["Pair"], ids) for ids in pairs)
        if choices and (game.hands_left > 1 or needed < 100):
            preferred, selection = max(choices, key=lambda item: item[0])
            if preferred >= 0.8 * max(prefs.values()) and forced is None:
                return selection
    def choose(group):
        group_value, keep = group
        pool = sorted((i for i in range(len(hand)) if i not in keep and i != forced),
                      key=lambda i: holding_probability(hand[i]) - strength * priors[i])
        if forced is not None:
            pool.insert(0, forced)
        selection = tuple(sorted(pool[:5]))
        value = group_value + 1.5 * sum(holding_probability(hand[i]) for i in keep)
        value += min(20, needed * 0.035) * strength * sum(priors[i] for i in selection)
        return value, selection

    return max(map(choose, groups))[1]


def burnt_discard(game, eligible, prefs):
    best = None
    for positions in selections(len(eligible), 5):
        indices = tuple(eligible[i] for i in positions)
        scoring = game.scoring_cards(indices)
        if scoring:
            kind, _ = scoring
            utility = prefs[kind] - 0.025 * sum(holding_probability(game.hand[i]) for i in indices)
            if best is None or utility > best[0]:
                best = utility, indices
    return best[1] if best is not None else None


class Policy:
    def __init__(self, weights, imitation=None, tracker=None):
        self.weights = weights
        self.imitation = imitation or {}
        self.tracker = tracker if tracker is not None else ViewTracker(seed="BOTMODEL")

    def act(self, view, legality="vanilla", allowed=None):
        game = self.tracker.update(view)
        actions = game.legal_actions(legality)
        if allowed is not None:
            actions = [action for action in actions if action in allowed]
        prefs = hand_preferences(game, view, self.weights)
        game_info = view["game"]
        current = view["current_round"]
        action = self.choose(game, actions, prefs, game_info, current, view)
        self.tracker.step(action)
        return action

    def choose(self, game, actions, prefs, info, current, view):
        used = use_owned(game, actions, prefs)
        if used is not None:
            return used

        phase = game.phase
        if phase == GamePhase.SELECTING_HAND:
            order = joker_order(game.jokers)
            if order in actions and not any(j.face_down for j in game.jokers):
                return order
            return self.play(game, prefs, actions, current)
        if phase == GamePhase.BLIND_SELECT:
            tag = view["blinds"][info["blind_on_deck"]]["tag"]
            skip_value = {"tag_investment": 20, "tag_coupon": 10, "tag_orbital": 10,
                          "tag_economy": min(40, game.dollars), "tag_negative": 11,
                          "tag_foil": 8, "tag_holo": 10, "tag_polychrome": 12}.get(tag, 0)
            if tag == "tag_orbital" and view["blinds"][info["blind_on_deck"]]["orbital_hand"] != max(prefs, key=prefs.get):
                skip_value = 0
            if SkipBlind() in actions and skip_value * self.weights.skip >= (9 if game.ante == 1 else 16):
                return SkipBlind()
            return SelectBlind()
        if phase == GamePhase.ROUND_EVAL:
            return CashOut()
        if phase == GamePhase.SHOP:
            return self.shop(game, actions, prefs, info, current)
        if phase == GamePhase.PACK_OPENING:
            return self.pack(game, actions, prefs, info)
        raise ValueError(f"Unexpected phase {phase}")

    def play(self, game, prefs, actions, current):
        hand = game.hand
        needed = max(1, game.blind.chips - game.chips)
        hands = max(1, game.hands_left)
        options = play_options(game, hand)
        if not options:
            raise RuntimeError("No legal hand selection candidates")
        finishing = [option for option in options if option[0] >= needed]
        blue = [i for i, card in enumerate(hand) if card.seal == "Blue" and not card.debuff]
        names = {short(j) for j in game.jokers}
        strength = self.weights.imitation_strength
        priors = card_priors(self.imitation, "PlayHand", game, hand) if strength else [0.0] * len(hand)

        def value(option):
            low, high, money, kind, indices = option
            score = low + (high - low) * (0.45 if hands == 1 else 0.26)
            if low >= needed:
                score = needed * (1.14 + 0.028 * (len(blue) - sum(i in indices for i in blue)))
            score += needed * (0.026 * money + 0.009 * prefs[kind])
            score += needed * 0.004 * strength * sum(priors[i] for i in indices)
            if low < needed and hands > 1:
                removed = sum(holding_probability(hand[i]) for i in indices)
                score += needed * (0.012 * len(indices) - 0.005 * removed)
            if "ride_the_bus" in names and any(RANK.get(hand[i].rank, 0) in (11, 12, 13) for i in indices):
                score -= needed * 0.016
            if "square" in names and len(indices) == 4:
                score += needed * 0.022
            if "trousers" in names and kind in {"Two Pair", "Full House"}:
                score += needed * 0.027
            return score

        selected = max(finishing or options, key=value)
        first_burnt = ("burnt" in names and Discard(()) in actions
                       and current["discards_used"] == 0
                       and not any(card.ability.get("forced_selection") for card in hand))
        if finishing:
            if first_burnt and (self.weights.balance or self.weights.pair_bias is None):
                # Level a hand without destroying the cards already known to clear.
                keep = set(selected[4])
                spare = [i for i, card in enumerate(hand) if i not in keep and not card.face_down
                         and not card.ability.get("forced_selection")]
                if spare and self.weights.pair_bias is None:
                    discard = burnt_discard(game, spare, prefs)
                    if discard:
                        return Discard(discard)
                elif spare:
                    if prefs["Pair"] >= prefs["High Card"]:
                        pairs = [pair for pair in combinations(spare, 2)
                                 if hand[pair[0]].rank and hand[pair[0]].rank == hand[pair[1]].rank]
                        if pairs:
                            return Discard(min(pairs, key=lambda pair: sum(holding_probability(hand[i]) for i in pair)))
                    if prefs["High Card"] >= 0.66 * max(prefs.values()):
                        return Discard((min(spare, key=lambda i: holding_probability(hand[i])),))
            return PlayHand(selected[4])
        low, high, _, _, indices = selected
        pressure = needed / hands
        if game.ante == 1 and not game.jokers and hands >= 3:
            pressure = max(pressure, needed * 0.52)
        if names & {"green_joker", "ramen", "delayed_grat"}:
            pressure *= 0.80
        if Discard(()) in actions and low < pressure * self.weights.discard:
            priors = card_priors(self.imitation, "DiscardHand", game, hand) if strength else [0.0] * len(hand)
            discard = discard_choice(game, hand, prefs, needed, priors, strength,
                                     legacy_burnt=self.weights.pair_bias is not None)
            if discard:
                return Discard(discard)
        return PlayHand(indices)

    def shop(self, game, actions, prefs, info, current):
        weights = self.weights
        dollars, ante = game.dollars, game.ante
        jokers = game.jokers
        names = {short(j) for j in jokers}
        room = len(jokers) < info["joker_slots"]
        roster_value = sum(joker_value(j, game, weights, prefs, jokers) for j in jokers)
        reserve = min(info["interest_cap"], weights.reserve) * min(1.0, roster_value / 27)
        if ante >= 7:
            reserve *= (9 - ante) / 4
        if any(short(j) == "vagabond" for j in jokers):
            reserve = min(reserve, 4)
        left = NextRound()
        offers = [(0.0, left, ())]

        def price(cost):
            return cost + max(0, min(cost, reserve - (dollars - cost))) * 0.60

        def offer(action, utility, forecast=None):
            if action in actions:
                offers.append((utility, action, forecast))

        for i, card in enumerate(game.shop_jokers):
            kind = card_set(card)
            cost = card.cost
            if kind == "Joker":
                val = joker_value(card, game, weights, prefs, jokers)
                if room or card.edition == "negative":
                    urgency = 3.0 if len(jokers) == 0 and short(card) not in ECONOMY else 0.0
                    offer(BuyCard(i), val - price(cost) + urgency - 1.2, (BuyCard(i),))
                else:
                    for sell in (a for a in actions if isinstance(a, SellCard) and a.area == "jokers"):
                        old = jokers[sell.card_index]
                        if old.edition != "negative" and dollars + old.sell_cost >= cost:
                            old_val = joker_value(old, game, weights, prefs, jokers)
                            gain = val - old_val - weights.replace - 0.35 * price(cost - old.sell_cost)
                            offer(sell, gain, (sell, BuyCard(i)))
            elif kind in {"Planet", "Tarot", "Spectral"}:
                val = consumable_value(card, game, prefs)
                if kind == "Planet":
                    val *= weights.planet
                    if "constellation" in names:
                        val += 3.0 * weights.balance
                buy = BuyAndUse(i) if BuyAndUse(i) in actions else BuyCard(i)
                forecast = (buy,) if kind == "Planet" and isinstance(buy, BuyAndUse) else None
                offer(buy, val - price(cost) - (0.6 if kind == "Planet" else 1.6), forecast)

        for i, card in enumerate(game.shop_vouchers):
            val = VOUCHERS.get(card.key, 3)
            if card.key == "v_telescope":
                val *= weights.planet
            if card.key == "v_seed_money" and dollars < 22:
                val -= 5
            if ante >= 7 and card.key not in {"v_antimatter", "v_grabber", "v_nacho_tong", "v_paint_brush", "v_palette"}:
                val -= 5
            voucher = RedeemVoucher(i)
            forecast = (voucher,) if card.key in {"v_grabber", "v_nacho_tong", "v_paint_brush", "v_palette"} else None
            offer(voucher, val - price(card.cost), forecast)

        for i, card in enumerate(game.shop_boosters):
            category = card.key.split("_")[1]
            val = {
                "buffoon": 12.0 if room else 0.0,
                "celestial": (6.3 + min(4, max(prefs.values()) / 1.7)) * weights.planet,
                "arcana": 8.4 if len(jokers) >= 1 else 5.5,
                "standard": 5.0 + 5.5 * ("hologram" in names),
                "spectral": 8.5,
            }.get(category, 0)
            val += 1.4 * ("mega" in card.key) + 2.0 * ("red_card" in names)
            if "astronomer" in names and category == "celestial":
                val += 2.5
            if ante >= 3 and category != "buffoon" and dollars < 9 and roster_value < 25:
                val -= 3
            offer(OpenBooster(i), val * weights.packs - price(card.cost) - 0.5)

        cost = current["reroll_cost"]
        if current["free_rerolls"]:
            offer(Reroll(), 1.1)
        else:
            val = (7.5 if room else 5.5) * weights.reroll
            val += 2.0 * (len(jokers) == 0) + 2.5 * (dollars - cost >= reserve + 10)
            val += 1.3 * (ante == 8) + 1.5 * ("flash" in names)
            offer(Reroll(), val - price(cost) - 1.5)
        forecast = getattr(game._g, "policy_shop_outcomes", None)
        if weights.lookahead and forecast is not None:
            ranked = sorted((i for i, item in enumerate(offers) if i and item[2] and item[0] >= -6),
                            key=lambda i: offers[i][0], reverse=True)[:3]
            if ranked:
                outcomes = forecast([json.dumps([encode_action(a) for a in offers[i][2]])
                                     for i in (0, *ranked)])
                for i, outcome in zip(ranked, outcomes[1:], strict=True):
                    utility, action, path = offers[i]
                    offers[i] = (utility + 8 * weights.lookahead * (outcome - outcomes[0]), action, path)
        return max(offers, key=lambda item: item[0])[1]

    def pack(self, game, actions, prefs, info):
        choices = [(2.5 if any(short(j) == "red_card" for j in game.jokers) else 0.0, SkipPack())]
        for action in actions:
            if not isinstance(action, PickPackCard):
                continue
            card = game.pack_cards[action.card_index]
            kind = card_set(card)
            if kind == "Joker":
                val = joker_value(card, game, self.weights, prefs, game.jokers)
            elif kind:
                val = consumable_value(card, game, prefs)
            else:
                val = 0.5 + 7 * (card.seal == "Blue") + 3 * (card.seal == "Purple")
                val += 4 * (card.edition is not None) + 1.5 * (card.key != "c_base")
                val += 6 * any(short(j) == "hologram" for j in game.jokers)
            targets = consumable_targets(game, card, "pack_cards", action.card_index)
            proposed = PickPackCard(action.card_index, targets)
            if val > choices[0][0] and game.check(proposed) is None:
                choices.append((val, proposed))
        return max(choices, key=lambda item: item[0])[1]
