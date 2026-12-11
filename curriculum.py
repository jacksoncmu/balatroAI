"""Continuously tune the agent and promote it only after two independent win-rate checks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from hashlib import blake2b
import json
from pathlib import Path
from random import Random, SystemRandom
from time import monotonic

from jackdaw import _core

from policy import Weights
from run import MUTATION, batch, generate_seeds, objective, read_model, summarize, write_json


def rng_for(root_seed, generation, label):
    key = blake2b(f"{root_seed}/{generation}/{label}".encode(), digest_size=16).digest()
    return Random(int.from_bytes(key))


def selection_seeds(root_seed, generation, counts):
    seen = set()
    for label, count in counts.items():
        rng = rng_for(root_seed, generation, label)
        seeds = generate_seeds(count, rng)
        while seen.intersection(seeds):
            seeds = generate_seeds(count, rng)
        seen.update(seeds)
        yield seeds


def mutants(weights, rng, count, stalled):
    radius = min(3.5, 0.95 + 0.22 * stalled)
    names = list(MUTATION)
    for i in range(count):
        active = rng.sample(names, 1 if i % 2 == 0 else rng.randint(2, 5))
        changed = {}
        for name in active:
            sigma, low, high = MUTATION[name]
            before = getattr(weights, name)
            delta = rng.gauss(0, sigma * radius)
            changed[name] = round(min(high, max(low, before + delta)), 5)
        yield replace(weights, **changed)


def report(args, status):
    write_json(args.directory / "status.json", status)


def new_run(args):
    weights, imitation = read_model(args.resume)
    return {
        "engine": "Jackdaw 0.3.2 native hand search", "deck": "b_red", "stake": 1,
        "threshold": args.threshold, "max_stake": args.max_stake,
        "gate_runs": args.gate_runs, "root_seed": SystemRandom().getrandbits(128),
        "generation": 0, "stalled": 0, "episodes": 0, "status": "training",
        "weights": asdict(weights), "imitation": imitation, "promotions": [],
        "recent": [],
    }


def run(args, status, pool):
    for _ in range(args.max_generations or 2**63):
        if (args.directory / "STOP").exists():
            status["status"] = "stopped"
            report(args, status)
            return
        stake = status["stake"]
        generation = status["generation"] + 1
        rng_key = status["root_seed"]
        train_seeds, validation, gate_one, gate_two = selection_seeds(
            rng_key, generation, {"train": args.train_runs, "selection": args.validation_runs,
                                  "gate-one": args.gate_runs, "gate-two": args.gate_runs},
        )
        started = monotonic()
        incumbent = Weights(**status["weights"])
        rng = rng_for(rng_key, generation, "mutation")
        candidates = [incumbent, *mutants(incumbent, rng, args.population, status["stalled"])]
        if incumbent.pair_bias is not None:
            candidates.append(replace(incumbent, pair_bias=None))
        if generation == 1:
            candidates.extend((replace(incumbent, lookahead=0.7), replace(incumbent, lookahead=1.65)))
        if status["stalled"] >= 2:
            default = Weights(balance=1.0)
            candidates.extend(mutants(default, rng, 2, status["stalled"]))
        candidates = list(dict.fromkeys(candidates))

        def evaluate(weights, seeds):
            values = summarize(batch(pool, seeds, weights, status["imitation"], "vanilla", stake))
            status["episodes"] += len(seeds)
            return values

        ranking = [(evaluate(weights, train_seeds), weights) for weights in candidates]
        ranking.sort(key=lambda item: objective(item[0]), reverse=True)
        shortlist = list(dict.fromkeys([incumbent, *(weights for _, weights in ranking[:3])]))
        validated = [(evaluate(weights, validation), weights) for weights in shortlist]
        validated.sort(key=lambda item: objective(item[0]), reverse=True)
        champion_metrics, champion = validated[0]
        incumbent_metrics = next(metrics for metrics, weights in validated if weights == incumbent)
        status["weights"] = asdict(champion)
        status["stalled"] = (0 if champion != incumbent else status["stalled"] + 1)
        status["generation"] = generation
        entry = {"generation": generation, "stake": stake,
                 "validation": champion_metrics, "incumbent": incumbent_metrics,
                 "training": ranking[0][0], "candidates": len(candidates),
                 "seconds": round(monotonic() - started, 1)}
        status["recent"] = [*status["recent"][-19:], entry]
        print(f"stake {stake}, generation {generation}: {champion_metrics['wins']}/"
              f"{champion_metrics['runs']} selection wins; {status['episodes']:,} games run", flush=True)
        report(args, status)

        if champion_metrics["win_rate"] < args.threshold - 0.03:
            continue
        result_one = evaluate(champion, gate_one)
        entry["gate_one"] = result_one
        if result_one["win_rate"] < args.threshold:
            report(args, status)
            continue
        result_two = evaluate(champion, gate_two)
        entry["gate_two"] = result_two
        if result_two["win_rate"] < args.threshold:
            report(args, status)
            continue
        promotion = {"stake": stake, "generation": generation, "weights": asdict(champion),
                     "gate_one": result_one, "gate_two": result_two,
                     "seeds_one": gate_one, "seeds_two": gate_two}
        write_json(args.directory / f"stake-{stake}-qualified.json", {**promotion, "deck": "b_red",
                                                                     "imitation": status["imitation"]})
        status["promotions"].append({k: v for k, v in promotion.items() if not k.startswith("seeds")})
        print(f"stake {stake} qualified: {result_one['win_rate']:.1%} and "
              f"{result_two['win_rate']:.1%} on independent test batches", flush=True)
        if stake == args.max_stake:
            status["status"] = "qualified"
            report(args, status)
            return
        status["stake"] = stake + 1
        status["stalled"] = 0
        report(args, status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("runs/curriculum"))
    parser.add_argument("--resume", type=Path, default=Path("runs/model.json"))
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--max-stake", type=int, default=8)
    parser.add_argument("--train-runs", type=int, default=96)
    parser.add_argument("--validation-runs", type=int, default=192)
    parser.add_argument("--gate-runs", type=int, default=600)
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-generations", type=int, default=0)
    args = parser.parse_args()
    if not 0 < args.threshold <= 1 or not 1 <= args.max_stake <= 8:
        parser.error("Win threshold must be in (0, 1] and maximum stake in [1, 8]")
    if min(args.gate_runs, args.train_runs, args.validation_runs, args.population, args.workers) < 1:
        parser.error("Run counts, population and workers must be positive")
    if not hasattr(_core.Game, "policy_shop_outcomes"):
        parser.error("Build and activate the Jackdaw native hand-search extension first")
    status_path = args.directory / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else new_run(args)
    if any(status[k] != getattr(args, k) for k in ("threshold", "max_stake", "gate_runs")):
        parser.error("Use the checkpoint's threshold and stake settings when resuming a curriculum")
    if status["status"] == "qualified":
        print(f"Already qualified through stake {status['stake']}", flush=True)
        return
    status["status"] = "training"
    report(args, status)
    print(f"native Rust search ready; starting stake {status['stake']} at "
          f"generation {status['generation'] + 1}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        run(args, status, pool)


if __name__ == "__main__":
    main()
