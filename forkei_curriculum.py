"""Warm-start Forkei's model, train on its Rust vector env, and verify stake promotions."""

import argparse
import json
from pathlib import Path
from random import SystemRandom
from shutil import copy2
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / ".deps/forkei/source/engine-py/python"
ARCH = {"d_model": 256, "d_ff": 1024, "d_trunk": 1024, "n_heads": 8, "n_layers": 4}
DECK = "b_red"
STAKE_LIMIT = 8
RATE = 0.95
GATE_SIZE = 600
ACTION_FIELDS = ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")
RUN_REWARDS = {
    "reward_win_bonus": 2.0,
    "reward_win_quality_bonus": 0.06,
    "reward_loss_depth_bonus": 0.22,
    "reward_loss_frac_scale": 0.08,
}


def fresh_seeds(n):
    rng = SystemRandom()
    seeds = set()
    ordered = []
    while len(ordered) < n:
        seed = "".join(rng.choice("123456789" if rng.random() > 0.7 else "ABCDEFGHIJKLMNPQRSTUVWXYZ")
                       for _ in range(8))
        if seed not in seeds:
            seeds.add(seed)
            ordered.append(seed)
    return ordered


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def bootstrap(path, args):
    import balatro_env as engine
    import packed
    from policy import BalatroPolicy, pick_ext, pick_k, needy_count_np, token_counts_np
    import torch

    torch.set_num_threads(3)
    device = torch.device(args.device)
    torch.manual_seed(901213)
    model = BalatroPolicy(**ARCH, obs_v4=True, obs_r5=True, pv_prior=3.5).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-4, fused=device.type == "cuda")
    env = engine.BalatroVecEnv(args.envs, {"stake": 1, "deck": DECK, "auto_order": True,
                              "unlock_mode": "full", "obs_version": 5}, threads=args.threads)
    buffers = env.buffers()
    env.reset_arrays(fresh_seeds(args.envs))
    batches = 0
    started = monotonic()
    for step in range(1, args.expert_steps + 1):
        labels = env.expert_actions()
        observations, _ = packed.unpack(buffers)
        tokens = pick_k(int(token_counts_np(observations).max()), model.k_buckets)
        extended = pick_ext(needy_count_np(observations), args.envs)
        tensors = {key: torch.from_numpy(buffers[key]).to(device)
                   for key in ("obs_i", "obs_f", "mask_b", "mask_i")}
        actions = {key: torch.from_numpy(labels[key]).to(device) for key in ACTION_FIELDS}
        valid = torch.from_numpy(labels["answered"].astype(bool)).to(device)
        obs, masks = packed.unpack(tensors)
        if valid.any():
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"), model.with_ext(extended):
                result = model.evaluate(obs, masks, actions, k_tokens=tokens)
            loss = -result["logp"][valid].mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Expert warm-start loss became nonfinite")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            batches += 1
            if step % 64 == 0 or step == args.expert_steps:
                print(f"Expert imitation: {step * args.envs:,} examples, loss {loss.item():.3f}, "
                      f"{monotonic() - started:.1f}s", flush=True)
        env.step_arrays(*(labels[key] for key in ACTION_FIELDS))
    if not batches:
        raise RuntimeError("No native expert labels were returned")
    checkpoint = {"model": model.state_dict(), "config": ARCH, "global_step": 0,
                  "expert_decisions": batches * args.envs}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


def replay_wins(path, args):
    """Learn legal actions from complete native expert wins."""
    import balatro_env as engine
    import evalkit
    import numpy as np
    import packed
    from policy import needy_count_np, pick_ext, pick_k, token_counts_np
    import torch

    seeds = json.loads(args.seed_file.read_text(encoding="utf-8"))
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Winning expert training seeds must be nonempty and unique")
    device = torch.device(args.device)
    torch.set_num_threads(min(4, args.threads))
    model = evalkit.load_policy(str(path), device, obs_version=5)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-5, fused=device.type == "cuda")
    config = {"stake": args.stake, "deck": DECK, "auto_order": True,
              "unlock_mode": "full", "obs_version": 5}
    chunk = min(args.envs, 32)
    samples = 0
    for start in range(0, len(seeds), chunk):
        panel = seeds[start:start + chunk]
        size = len(panel)
        vec = engine.BalatroVecEnv(size, config, threads=args.threads)
        vec.reset_arrays(panel)
        vec.set_hold(list(range(size)), True)
        buffers = vec.buffers()
        active = np.ones(size, dtype=np.uint8)
        for _ in range(900):
            labels = vec.expert_actions(None, None, active)
            indices = np.flatnonzero(active & labels["answered"])
            if labels["illegal"].any():
                raise RuntimeError("An expert action was outside the policy's legal mask")
            if len(indices):
                host = {key: np.ascontiguousarray(buffers[key][indices]) for key in
                        ("obs_i", "obs_f", "mask_b", "mask_i")}
                obs_np, _ = packed.unpack(host)
                bucket = pick_k(int(token_counts_np(obs_np).max()), model.k_buckets)
                ext = pick_ext(needy_count_np(obs_np), len(indices))
                tensors = {key: torch.from_numpy(array).to(device) for key, array in host.items()}
                actions = {key: torch.from_numpy(labels[key][indices]).to(device) for key in ACTION_FIELDS}
                obs, masks = packed.unpack(tensors)
                optimizer.zero_grad(set_to_none=True)
                with (torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
                      model.with_ext(ext)):
                    predicted = model.evaluate(obs, masks, actions, k_tokens=bucket)
                loss = -predicted["logp"].mean()
                if not torch.isfinite(loss):
                    raise RuntimeError("Win replay loss became nonfinite")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
                samples += len(indices)
            vec.step_arrays(*(labels[key] for key in ACTION_FIELDS))
            active &= ~((buffers["terminated"] > 0) | (buffers["truncated"] > 0))
            if not active.any():
                break
        if active.any() or not buffers["final_won"].all():
            raise RuntimeError("A recorded expert win did not reproduce")
        print(f"Replayed {start + size}/{len(seeds)} expert wins, {samples:,} decisions", flush=True)
    original = torch.load(path, map_location="cpu", weights_only=True)
    checkpoint = {"model": model.state_dict(), "config": original.get("config", ARCH),
                  "global_step": original.get("global_step", 0), "optim": {"state": {}},
                  "best_score": -1.0, "expert_win_decisions": samples}
    tmp = args.report.with_suffix(".tmp")
    torch.save(checkpoint, tmp)
    tmp.replace(args.report)


def measure(path, n, stake, args):
    import evalkit
    import torch

    device = torch.device(args.device)
    torch.set_num_threads(min(4, args.threads))
    model = evalkit.load_policy(str(path), device, obs_version=5)
    model.eval()
    seeds = (json.loads(args.seed_file.read_text(encoding="utf-8"))
             if args.seed_file else fresh_seeds(n))
    shop = None
    if args.expert_shop:
        from shop_strategies import ShopStrategy
        shop = ShopStrategy("expert")
    rows, _ = evalkit.run_panel(model, seeds, device=device, stake=stake, deck=DECK,
                              unlock="full", threads=args.threads, chunk=min(args.envs, 128),
                              amp_dtype=torch.bfloat16 if device.type == "cuda" else None,
                              env_extra={"auto_order": True}, shop_strategy=shop)
    print(f"Stake {stake}, without tactical search: "
          f"{sum(row['won'] for row in rows)}/{len(rows)} fresh-seed wins", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"stats": evalkit.summarize(rows), "rows": rows, "tactical_search": False,
            "expert_shop": args.expert_shop}


def isolated(operation, path, args, extra=()):
    subprocess.run(
        [sys.executable, "-u", __file__, "--operation", operation, "--checkpoint", str(path),
         "--device", args.device, "--envs", str(args.envs), "--threads", str(args.threads),
         "--expert-steps", str(args.expert_steps), *extra],
        cwd=ROOT, check=True,
    )


def evaluate(path, output, count, stake, args, seed_file=None):
    flags = ["--stake", str(stake), "--screen", str(count), "--report", str(output)]
    if seed_file:
        flags += ["--seed-file", str(seed_file)]
    isolated("evaluate", path, args, flags)
    return json.loads(output.read_text(encoding="utf-8"))["stats"]


def test_win_replay(stage, candidate, stake, args, status):
    seeds = stage / "expert-winning-seeds.json"
    if status.get("expert_replay") or not seeds.exists():
        return
    trial = stage / "checkpoints/expert-replay.pt"
    if not trial.exists():
        isolated("replay", candidate, args, ["--stake", str(stake), "--seed-file", str(seeds),
                                            "--report", str(trial)])
    panel = stage / "expert-replay-comparison-seeds.json"
    if not panel.exists():
        save_json(panel, fresh_seeds(args.screen))
    baseline = evaluate(candidate, stage / "expert-replay-original.json", args.screen,
                        stake, args, seed_file=panel)
    challenger = evaluate(trial, stage / "expert-replay-challenger.json", args.screen,
                          stake, args, seed_file=panel)
    accepted = (challenger["win"] - baseline["win"]) * challenger["n"] >= 3 - 1e-9
    status["expert_replay"] = {"stake": stake, "baseline": baseline, "challenger": challenger,
                               "accepted_for_training": accepted}
    if accepted:
        # Continue from the revised weights with fresh Adam moments. Save a
        # separate copy of the first continuation point before replacing it.
        save = stage / "checkpoints/latest.pt"
        backup = stage / "checkpoints/before-expert-replay.pt"
        if save.exists() and not backup.exists():
            copy2(save, backup)
        pending = save.with_suffix(".tmp")
        copy2(trial, pending)
        pending.replace(save)
        print("Accepted expert win replay as the next PPO starting checkpoint", flush=True)


def train_chunk(stage_dir, init, stake, args):
    ckpts = stage_dir / "checkpoints"
    saved = [ckpt for name in ("final.pt", "latest.pt") if (ckpt := ckpts / name).exists()]
    resume = max(saved, key=lambda ckpt: ckpt.stat().st_mtime_ns) if saved else None
    start = 0
    if resume:
        start = int(subprocess.check_output([
            sys.executable, "-c",
            "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', weights_only=True)['global_step'])",
            str(resume),
        ], text=True))
    roll = args.envs * args.rollout
    target = start + max(roll, args.chunk_steps)
    config = stage_dir / "config.json"
    final = ckpts / "final.pt"
    # Keep the evaluation milestone when resuming an unfinished chunk.
    if resume and config.exists() and (
        not final.exists() or config.stat().st_mtime_ns > final.stat().st_mtime_ns
    ):
        try:
            pending_target = json.loads(config.read_text(encoding="utf-8"))["total_steps"]
        except (ValueError, KeyError):
            pending_target = None
        if isinstance(pending_target, int) and start < pending_target:
            target = pending_target
    arguments = [
        str(UPSTREAM / "train_v3.py"), "--run-dir", str(stage_dir),
        "--device", args.device, "--stake", str(stake), "--deck", DECK, "--unlock-mode", "full",
        "--obs-version", "5", "--n-envs", str(args.envs), "--rollout-len", str(args.rollout),
        "--threads", str(args.threads), "--batch", str(args.batch), "--micro-batch", str(args.micro_batch),
        "--total-steps", str(target), "--seed", str(SystemRandom().randrange(2**31)),
        "--need-commit-gb", "2.3", "--min-commit-gb", "1.1", "--yield-commit-gb", "0.65",
        "--min-ram-gb", "0.85",
        "--eval-every", str(max(roll, args.chunk_steps // 4)), "--eval-n", "64",
        "--ema-decay", "0.999", "--lr-final-frac", "1", "--lr-warmup-steps", "50000",
        "--pv-prior", "3.5", "--snap-every", "1000000000",
        "--ckpt-minutes", "2", "--priority", "normal",
        "--amp", "bf16" if args.device == "cuda" else "off",
    ]
    if args.no_graph or args.device == "cpu":
        arguments.append("--no-graph")
    if args.device == "cuda":
        arguments += ["--supervise", "--supervise-poll-s", "20"]
        if not args.no_graph:
            arguments += ["--graph-update", "--graph-rungs", "2"]
    if resume:
        arguments += ["--resume", str(resume)]
    elif init:
        arguments += ["--init-model", str(init)]
    rewards = {**RUN_REWARDS, "reward_blind_base": 0.095, "reward_boss_extra": 0.055}
    if stake >= 4:
        rewards.update(reward_blind_base=0.035, reward_boss_extra=0.025)
    if stake == 7:
        rewards.update({
            "build_goal_mix": {"none": 0.72, "two_pair": 0.08, "straight": 0.07,
                               "flush": 0.055, "three_of_a_kind": 0.045, "full_house": 0.03},
            "build_goal_switch": 0.1,
        })
    elif stake >= 4:
        arguments += ["--same-luck", "--sl-min-stake", str(stake), "--sl-share", "0.3"]
    elif start >= 4_000_000:
        # Full games still supply the decisions used for promotion. The
        # remaining lanes spend training time on underrepresented late antes.
        rewards.update(reward_blind_base=0.055, reward_boss_extra=0.035)
        rewards["wall_starts"] = {"prob": 0.3, "stakes": [stake], "antes": [5, 8],
                                  "take": 0.35, "cap": 768, "resample": True}
        arguments += ["--curr-prob", "0"]
    arguments += ["--env-json", json.dumps(rewards)]
    subprocess.run([sys.executable, *arguments], cwd=ROOT, check=True)
    return ckpts / "final_model.pt"


def go(args):
    directory = args.directory.resolve()
    status_file = directory / "status.json"
    warm_start = directory / "expert-init.pt"
    if status_file.exists():
        status = json.loads(status_file.read_text(encoding="utf-8"))
    else:
        status = {"stake": 1, "deck": DECK, "target": RATE, "status": "bootstrap",
                  "cycles": 0, "gates": [], "engine": "Forkei/BalatroAI Rust BalatroVecEnv"}
        save_json(status_file, status)
    if status["status"] == "qualified":
        return
    status["run_rewards"] = RUN_REWARDS
    if not warm_start.exists() and args.expert_steps:
        isolated("bootstrap", warm_start, args)
    init = Path(status["initial_model"]) if status.get("initial_model") else warm_start if warm_start.exists() else None
    laps = 0
    while not args.max_cycles or laps < args.max_cycles:
        if (directory / "STOP").exists():
            status["status"] = "stopped"
            save_json(status_file, status)
            return
        stake = status["stake"]
        status["status"] = "training"
        save_json(status_file, status)
        stage = directory / f"stake-{stake}"
        print(f"Training Red Deck, stake {stake} of {STAKE_LIMIT}", flush=True)
        candidate = train_chunk(stage, init, stake, args)
        status["cycles"] += 1
        laps += 1
        screen = evaluate(candidate, stage / f"screen-{status['cycles']}.json", args.screen,
                          stake, args)
        status["screen"] = screen
        status["screen_tactical_search"] = False
        if screen["win"] < 0.88:
            try:
                test_win_replay(stage, candidate, stake, args, status)
            except subprocess.CalledProcessError as error:
                status["expert_replay"] = {"stake": stake, "failed": True,
                                           "return_code": error.returncode}
                print(f"Expert replay experiment exited with code {error.returncode}; continuing PPO",
                      flush=True)
            save_json(status_file, status)
            continue
        first = evaluate(candidate, stage / f"gate-{status['cycles']}-1.json", GATE_SIZE, stake, args)
        if first["win"] < RATE:
            save_json(status_file, status)
            continue
        second = evaluate(candidate, stage / f"gate-{status['cycles']}-2.json", GATE_SIZE, stake, args)
        if second["win"] < RATE:
            save_json(status_file, status)
            continue
        qualified = stage / "qualified.pt"
        copy2(candidate, qualified)
        status["gates"].append({"stake": stake, "checkpoint": str(qualified),
                                "wins": [first["win"], second["win"]],
                                "games_per_batch": GATE_SIZE, "tactical_search": False})
        if stake == STAKE_LIMIT:
            status["status"] = "qualified"
            save_json(status_file, status)
            return
        status["stake"] += 1
        status["initial_model"] = str(qualified)
        init = qualified
        save_json(status_file, status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "runs/forkei")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--envs", type=int, default=160)
    parser.add_argument("--rollout", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--micro-batch", type=int, default=384)
    parser.add_argument("--expert-steps", type=int, default=384)
    parser.add_argument("--chunk-steps", type=int, default=1_500_000)
    parser.add_argument("--screen", type=int, default=160)
    parser.add_argument("--max-cycles", type=int, default=0)
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--operation", choices=("train", "bootstrap", "evaluate", "replay"), default="train",
                        help=argparse.SUPPRESS)
    parser.add_argument("--checkpoint", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--report", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--stake", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--expert-shop", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--seed-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    sys.path.insert(0, str(UPSTREAM))
    if args.operation == "bootstrap":
        bootstrap(args.checkpoint, args)
    elif args.operation == "replay":
        replay_wins(args.checkpoint, args)
    elif args.operation == "evaluate":
        save_json(args.report, measure(args.checkpoint, args.screen, args.stake, args))
    else:
        go(args)


if __name__ == "__main__":
    main()
