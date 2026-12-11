"""Prepare a pinned Jackdaw checkout to build the native hand-search extension."""

import argparse
from pathlib import Path
import shutil
import subprocess


REVISION = "0d81301"
ANCHOR = "    fn scoring_cards(&self, positions: Vec<usize>) -> Option<(String, Vec<usize>)> {"
METHOD = """    fn policy_play_options(&self, limit: usize) -> Vec<hand_search::OptionRow> {
        hand_search::options(&self.inner, limit)
    }

    fn policy_shop_outcomes(&self, actions: Vec<String>) -> PyResult<Vec<f64>> {
        use jackdaw_core::action::Action;
        let mut candidates = Vec::with_capacity(actions.len());
        for tape in actions {
            let tape: Vec<serde_json::Value> = serde_json::from_str(&tape).map_err(value_error)?;
            let path = tape.iter().map(Action::from_json).collect::<Result<Vec<_>, _>>().map_err(value_error)?;
            candidates.push(path);
        }
        Ok(hand_search::shop_outcomes(&self.inner, &candidates))
    }

"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    revision = subprocess.check_output(
        ["git", "-C", str(args.checkout), "rev-parse", "HEAD"], text=True,
    ).strip()
    if not revision.startswith(REVISION):
        raise ValueError(f"Expected Jackdaw v0.3.2 ({REVISION}), found {revision}")
    src = args.checkout / "crates/jackdaw-py/src"
    binding = src / "lib.rs"
    code = binding.read_text(encoding="utf-8")
    if code.count(ANCHOR) != 1 or code.count("mod gym;") != 1:
        raise ValueError("Unexpected upstream binding layout")
    doc_start = code.index("    /// The poker hand the hand cards")
    start = code.find("    fn policy_play_options(")
    code = code[:doc_start if start == -1 else start] + METHOD + code[doc_start:]
    if "mod hand_search;" not in code:
        code = code.replace("mod gym;", "mod gym;\nmod hand_search;", 1)
    binding.write_text(code, encoding="utf-8")
    shutil.copyfile(Path(__file__).with_name("hand_search.rs"), src / "hand_search.rs")


if __name__ == "__main__":
    main()
