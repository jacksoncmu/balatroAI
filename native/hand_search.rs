//! Batched hand search for the player-view reconstruction used by the policy.

use std::collections::HashMap;

use jackdaw_core::action::Action;
use jackdaw_core::card::{Card, Facing, Seal, Suit};
use jackdaw_core::game::Game;
use jackdaw_core::hand_eval::{HandType, get_poker_hand_info};
use jackdaw_core::rng::{Rng, RollBound};
use jackdaw_core::state::{LastScore, Phase};

pub type OptionRow = (f64, f64, f64, String, Vec<usize>);

fn rank(card: &Card) -> usize {
    card.base.map_or(0, |base| base.value.id() as usize)
}

fn holding_value(card: &Card) -> f64 {
    if card.facing == Facing::Back {
        return 0.4;
    }
    let key = card.center().key;
    0.05 * rank(card) as f64
        + 1.2 * f64::from(key != "c_base")
        + 3.5 * f64::from(card.seal == Some(Seal::Blue))
        + 1.4 * f64::from(matches!(key, "m_steel" | "m_gold"))
}

fn enumerate<F: FnMut(&[usize])>(n: usize, size: usize, mut visit: F) {
    let mut chosen = [0usize; 5];
    for (i, position) in chosen.iter_mut().take(size).enumerate() {
        *position = i;
    }
    loop {
        visit(&chosen[..size]);
        let Some(i) = (0..size).rfind(|&i| chosen[i] < n - size + i) else {
            return;
        };
        chosen[i] += 1;
        for j in i + 1..size {
            chosen[j] = chosen[j - 1] + 1;
        }
    }
}

fn score(game: &Game, chosen: &[usize], bound: RollBound) -> Option<LastScore> {
    let mut trial = game.clone();
    trial.set_roll_bound(Some(bound));
    trial.step_in_place(&Action::PlayHand(chosen.to_vec())).ok()?;
    trial.gs.sim.last_score
}

pub fn options(game: &Game, limit: usize) -> Vec<OptionRow> {
    let hand = game.gs.areas.hand();
    let jokers = game.gs.areas.jokers();
    let mut names = jokers.iter().map(|card| card.center().key);
    let size_sensitive = names.clone().any(|key| matches!(key, "j_half" | "j_square" | "j_flower_pot"));
    let first_face = names.clone().any(|key| matches!(key, "j_hanging_chad" | "j_photograph" | "j_sock_and_buskin"));
    let stochastic = names.clone().any(|key| matches!(key, "j_bloodstone" | "j_misprint"));
    let blackboard = names.any(|key| key == "j_blackboard");
    let splash = game.has_joker("Splash");
    let forced = hand.iter().position(|card| card.ability.forced_selection);
    let min = if hand.len() >= 5 && game.gs.blind.as_ref().is_some_and(|blind| {
        !blind.disabled && blind.key.is_some_and(|key| key.key() == "bl_psychic")
    }) { 5 } else { 1 };
    let flags = game.eval_flags();
    let held: Vec<f64> = hand.iter().map(holding_value).collect();
    let red: Vec<usize> = hand.iter().enumerate()
        .filter(|(_, card)| !card.is_stone() && card.base.is_some_and(|b| matches!(b.suit, Suit::Hearts | Suit::Diamonds)))
        .map(|(i, _)| i).collect();
    let mut entries: HashMap<(HandType, Vec<usize>, usize), (f64, Vec<usize>)> = HashMap::new();
    for size in min..=hand.len().min(5) {
        enumerate(hand.len(), size, |positions| {
            if forced.is_some_and(|i| !positions.contains(&i)) {
                return;
            }
            let evaluated = game.eval_cards(positions.iter().map(|&i| hand.at(i)));
            let info = get_poker_hand_info(&evaluated, flags);
            let Some(kind) = info.hand else { return };
            let mut scoring = Vec::with_capacity(size);
            for (local, &global) in positions.iter().enumerate() {
                if splash || info.scoring.contains(local) || hand.at(global).is_stone() {
                    scoring.push(global);
                }
            }
            let mut preference = size as f64 * 0.17
                - positions.iter().filter(|i| !scoring.contains(i)).map(|&i| held[i]).sum::<f64>();
            if blackboard && red.iter().all(|i| positions.contains(i)) {
                preference += 30.0;
            }
            let key = (kind, scoring, if size_sensitive { size } else { 0 });
            entries.entry(key).and_modify(|prior| {
                if preference > prior.0 || (preference == prior.0 && positions > prior.1.as_slice()) {
                    *prior = (preference, positions.to_vec());
                }
            }).or_insert_with(|| (preference, positions.to_vec()));
        });
    }
    let mut ordered: [Vec<(f64, Vec<usize>)>; 12] = std::array::from_fn(|_| Vec::new());
    for ((kind, scoring, _), (preference, positions)) in entries {
        let mut estimate: f64 = scoring.iter().map(|&i| held[i] - 6.0 * f64::from(hand.at(i).debuff)).sum();
        if first_face && scoring.first().is_some_and(|&i| matches!(rank(hand.at(i)), 11..=13)) {
            estimate += 2.0;
        }
        ordered[kind.index()].push((estimate + 0.1 * preference, positions));
    }
    let mut out = Vec::new();
    for mut candidates in ordered {
        candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        for (_, positions) in candidates.into_iter().take(limit) {
            if let Some(low) = score(game, &positions, RollBound::Low) {
                let needs_high = stochastic || positions.iter().any(|&i| {
                    let card = hand.at(i);
                    card.facing == Facing::Back || card.center().key == "m_lucky"
                });
                let high = if needs_high { score(game, &positions, RollBound::High).unwrap_or(low) } else { low };
                out.push((low.total, high.total, low.dollars, low.hand_type.name().to_owned(), positions));
            }
        }
    }
    out
}

/// Estimate the next blind's pressure with independent stand-in deals. The
/// caller supplies a game reconstructed from the player's public view.
pub fn shop_outcomes(game: &Game, candidates: &[Vec<Action>]) -> Vec<f64> {
    const SCENARIOS: [&str; 4] = ["PLAN3B21", "PLAN5K49", "PLAN8J23", "PLAN7R66"];
    candidates.iter().map(|purchases| {
        let mut sum = 0.0;
        for seed in SCENARIOS {
            let mut scenario = game.clone();
            scenario.gs.rng = Rng::new(seed);
            if purchases.iter().any(|action| scenario.step_in_place(action).is_err())
                || scenario.step_in_place(&Action::NextRound).is_err()
                || scenario.step_in_place(&Action::SelectBlind).is_err()
            {
                continue;
            }
            let Some(target) = scenario.gs.blind.as_ref().map(|b| b.chips) else {
                continue;
            };
            if target <= 0.0 {
                continue;
            }
            let mut progress: f64 = 0.0;
            for _ in 0..2 {
                if scenario.gs.phase != Phase::SelectingHand {
                    break;
                }
                let selected = options(&scenario, 2).into_iter().max_by(|a, b| {
                    let effective = |r: &OptionRow| r.0 + 0.3 * (r.1 - r.0);
                    effective(a).total_cmp(&effective(b))
                });
                let Some((low, high, _, _, positions)) = selected else { break };
                progress += low + 0.3 * (high - low);
                if progress >= 1.6 * target
                    || scenario.step_in_place(&Action::PlayHand(positions)).is_err()
                {
                    break;
                }
            }
            sum += (progress.min(3.0 * target) / target).ln_1p();
        }
        sum / SCENARIOS.len() as f64
    }).collect()
}
