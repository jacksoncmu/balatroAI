"""Train or benchmark a Red Deck, White Stake policy."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
import json
from math import log1p, sqrt
from pathlib import Path
from random import Random, SystemRandom
from time import monotonic

from jackdaw.cli.smart_agent import smart_agent
from jackdaw.core import Game
from jackdaw.core.game import random_seed
from jackdaw.engine.actions import CashOut, GamePhase, PlayHand, encode_action

from policy import Policy, Weights

MAX_ACTIONS = 900
ROOT = Path(__file__).resolve().parent


def generate_seeds(count, rng):
    result = {}
    while len(result) < count:
        result[random_seed(rng)] = None
    return list(result)


def play_one(seed, weights, imitation, record=False, legality="vanilla", stake=1):
    game = Game.new(back="b_red", stake=stake, seed=seed)
    baseline = weights is None
    policy = None if baseline else Policy(weights, imitation)
    key = SystemRandom().getrandbits(64)
    actions = []
    blinds = 0
    peak_hand = peak_round = 0
    deepest_ante = 1
    hand_types = Counter()
    for step in range(MAX_ACTIONS):
        if game.phase == GamePhase.GAME_OVER or game.won:
            break
        action = (smart_agent(game, game.legal_actions(legality)) if baseline
                  else policy.act(game.player_view(key), legality))
        if record:
            actions.append(encode_action(action))
        try:
            game.step(action)
        except ValueError as error:
            raise RuntimeError(f"{seed} ante {game.ante} step {step}: {action}") from error
        blinds += isinstance(action, CashOut)
        deepest_ante = max(deepest_ante, game.ante)
        if isinstance(action, PlayHand):
            score = game.last_score
            if score is not None:
                peak_hand = max(peak_hand, score.total)
                hand_types[score.hand_type] += 1
            peak_round = max(peak_round, game.chips)
    else:
        step = MAX_ACTIONS
    won = game.won
    if won and game.phase == GamePhase.ROUND_EVAL:
        blinds += 1
    result = {"seed": seed, "won": won, "ante": min(8, deepest_ante), "blinds": blinds, "steps": step,
              "truncated": step == MAX_ACTIONS, "dollars": game.dollars,
              "peak_hand": peak_hand, "peak_round": peak_round, "hand_types": dict(hand_types)}
    if record:
        result["actions"] = actions
    return result


def summarize(rows):
    n = len(rows)
    wins = sum(row["won"] for row in rows)
    rate = wins / n
    z = 1.959963984540054
    center = (rate + z * z / (2 * n)) / (1 + z * z / n)
    margin = z * sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    winners = [row for row in rows if row["won"]]
    hand_types = Counter()
    for row in rows:
        hand_types.update(row.get("hand_types", {}))
    hand_count = max(1, hand_types.total())

    def scaled(score, unit, cap):
        return log1p(min(cap, max(0, score)) / unit) / log1p(cap / unit)

    quality = sum(
        scaled(row.get("peak_hand", 0), 100, 1_000_000)
        + scaled(row.get("peak_round", 0), 100, 2_000_000)
        + scaled(row.get("dollars", 0), 5, 200)
        for row in winners
    ) / (3 * max(1, wins))
    return {
        "runs": n, "wins": wins, "win_rate": rate,
        "wilson_95": [max(0.0, center - margin), min(1.0, center + margin)],
        "mean_ante": sum(row["ante"] for row in rows) / n,
        "mean_blinds": sum(row["blinds"] for row in rows) / n,
        "mean_win_cash": sum(row.get("dollars", 0) for row in winners) / max(1, wins),
        "mean_win_peak_hand": sum(row.get("peak_hand", 0) for row in winners) / max(1, wins),
        "mean_win_peak_round": sum(row.get("peak_round", 0) for row in winners) / max(1, wins),
        "win_quality": quality,
        "hand_share": {kind: count / hand_count for kind, count in hand_types.most_common()},
        "truncated": sum(row["truncated"] for row in rows),
    }


def batch(pool, seeds, weights, imitation, legality, stake=1):
    worker = partial(play_one, weights=weights, imitation=imitation, legality=legality, stake=stake)
    return list(pool.map(worker, seeds, chunksize=4))


def read_model(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Weights(**data["weights"]), data.get("imitation", {})


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


MUTATION = {
    "reserve": (4, 4, 36), "reroll": (0.35, 0.45, 3), "packs": (0.24, 0.45, 1.8),
    "economy": (0.26, 0.45, 1.9), "scaling": (0.24, 0.6, 1.9), "planet": (0.24, 0.5, 1.9),
    "discard": (0.25, 0.18, 1.65), "replace": (0.75, 0.5, 8),
    "skip": (0.3, 0.3, 1.6), "imitation_strength": (0.25, 0.08, 1.5),
    "balance": (0.63, 0, 2),
    "lookahead": (0.36, 0, 2.5),
}


def mutate(weights, rng):
    values = {}
    for name, (delta, low, high) in MUTATION.items():
        original = getattr(weights, name)
        change = rng.gauss(0, delta) if rng.random() < 0.7 else 0
        values[name] = round(min(high, max(low, original + change)), 5)
    return replace(weights, **values)


def objective(metrics):
    return (metrics["wins"], metrics["mean_ante"], metrics["mean_blinds"],
            metrics["win_quality"], -metrics["truncated"])


def train(args, pool):
    champion, imitation = read_model(args.resume) if args.resume else (Weights(), {})
    if args.imitation:
        imitation = json.loads(args.imitation.read_text(encoding="utf-8"))
    rng = Random(args.rng)
    validation_rng = args.validation_rng if args.validation_rng is not None else args.rng + 1
    validation = generate_seeds(args.validation_runs, Random(validation_rng))
    default = champion
    history = []
    best = summarize(batch(pool, validation, champion, imitation, args.legality))

    def checkpoint():
        write_json(args.output, {
            "deck": "b_red", "stake": 1, "legality": args.legality, "engine": "jackdaw==0.3.2",
            "weights": asdict(champion), "starting_weights": asdict(default), "imitation": imitation,
            "training_rng": args.rng, "validation_rng": validation_rng, "validation": best, "history": history,
        })

    print(f"initial validation {best}", flush=True)
    checkpoint()
    parents = [champion]
    for generation in range(1, args.generations + 1):
        seeds = generate_seeds(args.train_runs, rng)
        while set(seeds) & set(validation):
            seeds = generate_seeds(args.train_runs, rng)
        exploration = []
        if generation == 1:
            exploration = [
                replace(champion, balance=0.9),
                replace(champion, balance=1.5, planet=1.25, packs=0.9),
                replace(champion, pair_bias=None, balance=1.1, reroll=1.85, reserve=23),
                replace(champion, pair_bias=None, balance=1.5, planet=1.43, packs=0.78, skip=0.55),
                replace(champion, balance=0.8, reroll=2.15, packs=0.81, replace=1.5, scaling=1.26),
            ]
        candidates = list(dict.fromkeys([champion, *parents, *exploration,
                          *(mutate(parents[i % len(parents)], rng) for i in range(args.population))]))
        ranked = []
        for weights in candidates:
            metrics = summarize(batch(pool, seeds, weights, imitation, args.legality))
            ranked.append((metrics, weights))
        ranked.sort(key=lambda item: objective(item[0]), reverse=True)
        parents = [weights for _, weights in ranked[:2]]
        selected = []
        for training_result, weights in ranked[: min(3, len(ranked))]:
            if weights == champion:
                continue
            validation_result = summarize(batch(pool, validation, weights, imitation, args.legality))
            selected.append({"weights": asdict(weights), "training": training_result,
                             "validation": validation_result})
            if objective(validation_result) > objective(best):
                best, champion = validation_result, weights
        history.append({"generation": generation, "screened": len(candidates), "seeds_per_candidate": len(seeds),
                        "best_training": ranked[0][0], "candidates": selected, "champion_validation": best})
        checkpoint()
        print(f"generation {generation}: training {ranked[0][0]['win_rate']:.1%}, "
              f"champion validation {best['wins']}/{best['runs']}", flush=True)


def evaluate(args, pool):
    weights, imitation = read_model(args.model)
    seeds = (json.loads(args.seeds.read_text(encoding="utf-8")) if args.seeds
             else generate_seeds(args.runs, SystemRandom()))
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Evaluation requires a nonempty list of unique seeds")
    write_json(args.output.with_name(f"{args.output.stem}-seeds.json"), seeds)
    agents = {"trained": (weights, imitation)}
    if args.compare_model:
        agents["challenger"] = read_model(args.compare_model)
    if args.baselines:
        agents["starting_policy"] = (Weights(pair_bias=1.0), imitation)
        agents["without_demonstrations"] = (weights, {})
        agents["jackdaw_smart"] = (None, {})
    results = {}
    for name, (parameters, examples) in agents.items():
        start = monotonic()
        rows = batch(pool, seeds, parameters, examples, args.legality)
        summary = summarize(rows)
        results[name] = {"summary": summary, "episodes": rows}
        print(f"{name}: {summary['wins']}/{summary['runs']} ({summary['win_rate']:.1%}), "
              f"mean ante {summary['mean_ante']:.2f}, {monotonic() - start:.1f}s", flush=True)
        write_json(args.output, {"deck": "b_red", "stake": 1, "engine": "jackdaw==0.3.2",
                                 "legality": args.legality, "action_limit": MAX_ACTIONS,
                                 "results": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    train_args = sub.add_parser("train")
    train_args.add_argument("--generations", type=int, default=4)
    train_args.add_argument("--population", type=int, default=5)
    train_args.add_argument("--train-runs", type=int, default=96)
    train_args.add_argument("--validation-runs", type=int, default=128)
    train_args.add_argument("--rng", type=int, default=421912)
    train_args.add_argument("--validation-rng", type=int)
    train_args.add_argument("--imitation", type=Path)
    train_args.add_argument("--resume", type=Path)
    test_args = sub.add_parser("evaluate")
    test_args.add_argument("--model", type=Path, required=True)
    test_args.add_argument("--compare-model", type=Path, help="Compare a second checkpoint on the same seeds")
    test_args.add_argument("--seeds", type=Path)
    test_args.add_argument("--runs", type=int, default=500)
    test_args.add_argument("--baselines", action="store_true")
    for subparser in (train_args, test_args):
        subparser.add_argument("--output", type=Path, required=True)
        subparser.add_argument("--workers", type=int, default=6)
        subparser.add_argument("--legality", choices=("vanilla", "balatrobot"), default="vanilla")
    args = parser.parse_args()
    sizes = (args.workers, args.population, args.train_runs, args.validation_runs) if args.mode == "train" else (args.workers, args.runs)
    if min(sizes) < 1:
        parser.error("worker, population and run counts must be positive")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.mode == "train":
            train(args, pool)
        else:
            evaluate(args, pool)


if __name__ == "__main__":
    main()
