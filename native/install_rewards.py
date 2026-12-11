"""Install the run-quality reward patch into the pinned Forkei checkout."""

from pathlib import Path
import shutil
import subprocess
import sys

CORE = (
    ("    pub win_bonus: f64,",
     "    pub win_bonus: f64,\n    pub win_quality_bonus: f64,\n    pub loss_depth_bonus: f64,"),
    ("            win_bonus: 2.0,",
     "            win_bonus: 2.0,\n            win_quality_bonus: 0.0,\n            loss_depth_bonus: 0.0,"),
    ("    pub goal_reached: bool,",
     "    pub goal_reached: bool,\n    pub run_quality: crate::run_quality::RunQuality,"),
    ("            goal_reached: false,",
     "            goal_reached: false,\n            run_quality: Default::default(),"),
    ("        self.goal_reached = false;",
     "        self.goal_reached = false;\n        self.run_quality = Default::default();"),
    ("        let r = &self.config.reward;",
     "        let r = &self.config.reward;\n"
     "        if r.win_quality_bonus != 0.0 || r.loss_depth_bonus != 0.0 {\n"
     "            self.run_quality.observe(g.ante.max(pre_ante), g.chips, out.last_play.as_ref().map(|p| p.score), g.dollars as f64);\n"
     "        }"),
    ("            out.reward += r.win_bonus;",
     "            out.reward += r.win_bonus + r.win_quality_bonus * self.run_quality.win_quality();"),
    ("        if g.state == State::GameOver {\n            out.terminated = true;",
     "        if g.state == State::GameOver {\n"
     "            out.terminated = true;\n"
     "            if !self.goal_reached {\n"
     "                out.reward += r.loss_depth_bonus * self.run_quality.loss_depth(goal);\n"
     "            }"),
)
LIB = (
    ("pub mod expert_py;", "pub mod expert_py;\npub mod run_quality;"),
    ('            "reward_win_bonus" => cfg.reward.win_bonus = v.extract()?,',
     '            "reward_win_bonus" => cfg.reward.win_bonus = v.extract()?,\n'
     '            "reward_win_quality_bonus" => cfg.reward.win_quality_bonus = v.extract()?,\n'
     '            "reward_loss_depth_bonus" => cfg.reward.loss_depth_bonus = v.extract()?,'),
    ("    post_goal_paid: i32,", "    post_goal_paid: i32,\n    run_quality: crate::run_quality::RunQuality,"),
    ("            post_goal_paid: self.core.post_goal_paid,",
     "            post_goal_paid: self.core.post_goal_paid,\n            run_quality: self.core.run_quality,"),
    ("        self.core.post_goal_paid = state.post_goal_paid;",
     "        self.core.post_goal_paid = state.post_goal_paid;\n"
     "        self.core.run_quality = state.run_quality;"),
)


def modify(path, substitutions):
    code = path.read_text(encoding="utf-8")
    for original, updated in substitutions:
        if updated in code:
            continue
        if code.count(original) != 1:
            raise RuntimeError(f"Expected one exact source anchor in {path}: {original!r}")
        code = code.replace(original, updated, 1)
    path.write_text(code, encoding="utf-8")


def main():
    checkout = Path(sys.argv[1])
    commit = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if commit != "227a83b75a53a277c4aeac2636b6c3f3a01fe823":
        raise RuntimeError(f"Unexpected Forkei revision {commit}")
    source = checkout / "engine-py/src"
    modify(source / "core.rs", CORE)
    modify(source / "lib.rs", LIB)
    shutil.copyfile(Path(__file__).with_name("run_quality.rs"), source / "run_quality.rs")


if __name__ == "__main__":
    main()
