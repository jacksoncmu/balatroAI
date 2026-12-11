"""Play an unseen Red Deck run against the simulator, local Lua, or BalatroBot."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from queue import Empty, Queue
from random import SystemRandom
import subprocess
import sys
from threading import Thread

from jackdaw.bridge.backend import LiveBackend, RPCError
from jackdaw.bridge.live import LiveAdapter
from jackdaw.engine.actions import encode_action

from policy import Policy
from run import MAX_ACTIONS, ROOT, generate_seeds, play_one, read_model, write_json


class LuaBackend:
    """Drive the existing RealMyth21 harness over its JSON-lines interface."""

    def __init__(self, game_dll, game_src, exact, balatrobot):
        self.queue = Queue()
        self.rpc_id = 0
        lua = (exact / "engine/lua").resolve()
        settings = (ROOT / "runs/work/lua-sandbox").resolve()
        settings.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "BALATRO_SRC": str(game_src.resolve()), "ENGINE_SAVE": str(settings),
               "ENGINE_UNLOCK_ALL": "1", "BB_DIR": str(balatrobot.resolve()),
               "ENGINE_LUA": str(lua), "BOT_PROFILE": "2",
               "ENGINE_ALLOW_ANY_LUAJIT": "1"}
        self.process = subprocess.Popen(
            [sys.executable, str(ROOT / "lua_host.py"), str(game_dll.resolve()), str(lua / "boot.lua")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, encoding="utf-8",
        )
        Thread(target=self.read_lines, daemon=True).start()
        try:
            header = self.receive(20)
            if not header.get("ready") or not str(header.get("version", "")).startswith("1.0.1o"):
                raise RuntimeError(f"Unexpected Lua engine header: {header}")
        except BaseException:
            self.close()
            raise

    def read_lines(self):
        for line in self.process.stdout:
            self.queue.put(line)
        self.queue.put(None)

    def receive(self, timeout):
        try:
            line = self.queue.get(timeout=timeout)
        except Empty as exc:
            raise TimeoutError("The Lua engine did not respond") from exc
        if line is None:
            raise RuntimeError(f"The Lua engine stopped (exit code {self.process.poll()})")
        return json.loads(line)

    def handle(self, method, params=None):
        self.rpc_id += 1
        request = {"jsonrpc": "2.0", "id": self.rpc_id, "method": method, "params": params or {}}
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        reply = self.receive(30)
        if reply.get("id") != self.rpc_id:
            raise RuntimeError(f"Unexpected Lua response ID: {reply}")
        if "error" in reply:
            error = reply["error"]
            raise RPCError(error["code"], error["message"], error.get("data"))
        return reply["result"]

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()


def play_backend(backend, seed, weights, examples, attach=False):
    adapter = LiveAdapter(backend, bundle_dir=ROOT / "runs/work/divergences", recheck=0 if not attach else 2)
    if attach:
        adapter.attach()
        if adapter.start_params["deck"] != "RED" or adapter.start_params["stake"] != "WHITE":
            raise ValueError("The attached game must use Red Deck and White Stake")
    else:
        adapter.start("RED", "WHITE", seed=seed)
    policy = Policy(weights, examples)
    view_key = SystemRandom().getrandbits(64)
    tape = []
    while not (adapter.done or adapter.won) and len(tape) < MAX_ACTIONS:
        action = policy.act(adapter.game.player_view(view_key), "balatrobot", adapter.get_legal_actions())
        adapter.step(action)
        tape.append(encode_action(action))
    if bool(adapter.view.get("won")) != adapter.won:
        raise RuntimeError("The game and its shadow disagree on the run outcome")
    return {"seed": adapter.start_params.get("seed"), "won": adapter.won, "ante": min(8, adapter.game.ante),
            "steps": len(tape), "truncated": not (adapter.done or adapter.won), "actions": tape,
            "reconciled": dict(adapter.reconciled)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "runs/model.json")
    parser.add_argument("--backend", choices=("sim", "lua", "live"), default="sim")
    parser.add_argument("--legality", choices=("vanilla", "balatrobot"), default="vanilla",
                        help="Legal action set for the simulator")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--seed")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/work/play.json")
    parser.add_argument("--url", default="http://127.0.0.1:12346")
    parser.add_argument("--attach", action="store_true", help="Take over the existing BalatroBot run")
    parser.add_argument("--game-src", type=Path, default=ROOT / "Balatro")
    parser.add_argument("--game-dll", type=Path, default=Path("D:/Steam/steamapps/common/Balatro/lua51.dll"))
    parser.add_argument("--exact", type=Path)
    parser.add_argument("--balatrobot", type=Path)
    args = parser.parse_args()
    if args.runs < 1 or ((args.seed or args.attach) and args.runs != 1):
        parser.error("Specify one run with --seed or --attach, or a positive --runs")
    if args.attach and args.backend != "live":
        parser.error("--attach requires --backend live")
    weights, examples = read_model(args.model)
    seeds = [args.seed] if args.seed else generate_seeds(args.runs, SystemRandom())
    results = []
    with ExitStack() as stack:
        backend = None
        if args.backend == "live":
            backend = LiveBackend(url=args.url)
        elif args.backend == "lua":
            exact = args.exact or next((ROOT / ".deps/exact").glob("RealMyth21-balatro-bot-*"), None)
            bot = args.balatrobot or next((ROOT / ".deps/balatrobot").glob("coder-balatrobot-*"), None)
            if exact is None or bot is None:
                parser.error("--backend lua requires --exact and --balatrobot source folders")
            backend = LuaBackend(args.game_dll, args.game_src, exact, bot)
        if backend is not None:
            stack.callback(backend.close)
        for seed in seeds:
            row = (play_backend(backend, seed, weights, examples, args.attach) if backend is not None
                   else play_one(seed, weights, examples, record=True, legality=args.legality))
            results.append(row)
            print(f"{row['seed']}: {'WIN' if row['won'] else 'LOSS'}, ante {row['ante']}, "
                  f"{row['steps']} actions", flush=True)
            write_json(args.output, {"backend": args.backend, "deck": "b_red", "stake": 1, "episodes": results})


if __name__ == "__main__":
    main()
