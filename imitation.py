"""Fit a card-selection prior from the public expert-decision training split."""

import argparse
from collections import Counter
import json
from math import exp, log1p
from pathlib import Path

REVISION = "8f858b01a35c2099d18f9f8ff4d00788e965de45"
RANK = {**{str(n): n for n in range(2, 11)}, "Jack": 11, "Queen": 12, "King": 13, "Ace": 14}
ALIASES = {key.lower(): value for key, value in RANK.items()} | {"t": 10}
STRAIGHTS = tuple(frozenset(14 if rank == 1 else rank for rank in range(start, start + 5))
                  for start in range(1, 11))
WINDOWS_BY_RANK = {rank: tuple(window for window in STRAIGHTS if rank in window)
                   for rank in range(15)}


def features(cards, levels, jokers, hands, discards, ante):
    """Cards are (numeric rank, suit, modifier, edition, seal, face down, debuffed)."""
    ranks = Counter(card[0] for card in cards if card[0] and not card[5])
    suits = Counter(card[1] for card in cards if card[1] and not card[5])
    max_suit = max(suits.values(), default=0)
    pair_level = log1p(max(levels.get("Pair", 1), levels.get("Two Pair", 1)) - 1)
    flush_level = log1p(levels.get("Flush", 1) - 1)
    straight_level = log1p(levels.get("Straight", 1) - 1)
    result = []
    for rank, suit, modifier, edition, seal, face_down, debuffed in cards:
        straight = max((len(window.intersection(ranks)) for window in WINDOWS_BY_RANK[rank]), default=0)
        members = ranks[rank]
        suited = suits[suit]
        is_blue = bool(seal and "blue" in seal.lower())
        is_gold = bool(modifier and "gold" in modifier.lower())
        is_steel = bool(modifier and "steel" in modifier.lower())
        enhanced = bool(modifier and modifier not in {"base", "c_base"})
        is_face = 11 <= rank <= 13
        result.append([
            1.0, rank / 14, rank == 14, is_face, min(4, members) / 4,
            members >= 2, members >= 3, suited / 8, suited == max_suit and suited > 0,
            straight / 5, straight >= 4, enhanced, bool(edition), is_blue,
            bool(seal) and not is_blue, is_gold, is_steel, face_down, debuffed,
            pair_level * (members >= 2), flush_level * suited / 8,
            straight_level * straight / 5, ("j_photograph" in jokers or "j_hanging_chad" in jokers) and is_face,
            "j_trousers" in jokers and members >= 2, "j_runner" in jokers and straight >= 4,
            "j_ride_the_bus" in jokers and is_face, is_blue * (hands <= 2),
            enhanced * min(8, ante) / 8, (hands <= 1) * (members >= 2),
            (discards <= 1) * (straight >= 4), (hands <= 1) * is_face,
        ])
    return result


def card_priors(model, kind, game, hand):
    weights = model.get("coefficients", {}).get(kind)
    if not weights:
        return [0.0] * len(hand)
    cards = [(RANK.get(c.rank, 0), c.suit, c.key, c.edition, c.seal, c.face_down, c.debuff)
             if not c.face_down else (0, None, None, None, None, True, False) for c in hand]
    matrix = features(cards, {name: level.level for name, level in game.hand_levels.items()},
                      {j.key for j in game.jokers if not j.face_down}, game.hands_left,
                      game.discards_left, game.ante)
    logits = [sum(w * x for w, x in zip(weights, row, strict=True)) for row in matrix]
    avg = sum(logits) / max(1, len(logits))
    return [max(-2.0, min(2.0, value - avg)) for value in logits]


def records(paths):
    import pyarrow.parquet as pq

    columns = ["deck_name", "stake_name", "action", "ante", "hands_left", "discards_left",
               "hand", "selected_positions", "hand_levels", "jokers"]
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(columns=columns):
            for row in batch.to_pylist():
                hand = row["hand"] or []
                chosen = set(row["selected_positions"] or [])
                if (row["action"] not in {"PlayHand", "DiscardHand"} or len(hand) < 4
                        or not 1 <= len(chosen) <= 5 or len(chosen) >= len(hand)
                        or not chosen <= {c["position"] for c in hand}):
                    continue
                cards = [(ALIASES.get(c["rank"], 0), c["suit"], c["modifier"], c["edition"], c["seal"],
                          bool(c["is_facedown"]), bool(c["is_debuffed"]))
                         if not c["is_facedown"] else (0, None, None, None, None, True, False)
                         for c in hand]
                levels = {h["hand"]: max(1, h["level"] or 1) for h in row["hand_levels"] or []}
                jokers = {j["name"] for j in row["jokers"] or []}
                weight = 3.0 if row["deck_name"] == "b_red" else 1.0
                if row["deck_name"] in {"b_plasma", "b_checkered", "b_erratic", "b_painted", "b_abandoned"}:
                    weight = 0.35
                if row["stake_name"] == "stake_white":
                    weight *= 2
                yield row["action"], features(cards, levels, jokers, row["hands_left"] or 0,
                                              row["discards_left"] or 0, row["ante"] or 1), [
                    c["position"] in chosen for c in hand
                ], weight


def fit(paths, validation):
    import numpy as np

    results = {"dataset": "marco-costa-ml/balatro-imitation-learning", "revision": REVISION,
               "coefficients": {}, "fit": {}, "validation": {}}
    examples = {"PlayHand": [], "DiscardHand": []}
    for kind, matrix, labels, sample_weight in records(paths):
        examples[kind].append((matrix, labels, sample_weight))
    for kind, rows in examples.items():
        if not rows:
            raise ValueError(f"No usable {kind} demonstrations")
        x = np.concatenate([np.asarray(matrix, dtype=np.float64) for matrix, _, _ in rows])
        y = np.concatenate([labels for _, labels, _ in rows])
        weights = np.repeat([weight for _, _, weight in rows], [len(labels) for _, labels, _ in rows])
        model = np.zeros(x.shape[1])
        ridge = 0.001 * weights.sum()
        for _ in range(12):
            p = 1 / (1 + np.exp(-np.clip(x @ model, -30, 30)))
            hessian = x.T @ (x * (weights * p * (1 - p))[:, None])
            hessian += ridge * np.eye(x.shape[1])
            update = np.linalg.solve(hessian, x.T @ (weights * (p - y)) + ridge * model)
            model -= update
            if np.linalg.norm(update) < 1e-6:
                break
        results["coefficients"][kind] = model.round(8).tolist()
        results["fit"][kind] = len(rows)

    hits, constant, counts = Counter(), Counter(), Counter()
    for kind, matrix, labels, _ in records(validation):
        chosen = sum(labels)
        model = results["coefficients"][kind]
        scores = [sum(w * x for w, x in zip(model, row, strict=True)) for row in matrix]
        indices = sorted(range(len(labels)), key=scores.__getitem__, reverse=True)[:chosen]
        hits[kind] += sum(labels[i] for i in indices)
        constant[kind] += chosen * chosen / len(labels)
        counts[kind] += chosen
    results["validation"] = {
        kind: {"selected_cards": count, "top_k_recall": hits[kind] / count,
               "random_top_k_recall": constant[kind] / count} for kind, count in counts.items()
    }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = fit(sorted(args.dataset.glob("train-*.parquet")), sorted(args.dataset.glob("validation-*.parquet")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: results[key] for key in ("fit", "validation")}, indent=2))


if __name__ == "__main__":
    main()
