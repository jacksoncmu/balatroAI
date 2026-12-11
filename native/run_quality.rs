//! Win-quality and loss-depth signals computed from actual environment transitions.

#[derive(Clone, Copy, Debug, Default)]
pub struct RunQuality {
    pub peak_hand: f64,
    pub peak_round: f64,
    pub deepest_ante: i32,
    /// Sum of every increase in dollars over the run. Spending never lowers it.
    pub earned: f64,
    last_dollars: Option<f64>,
}

impl RunQuality {
    pub fn observe(&mut self, ante: i32, round: f64, hand: Option<f64>, dollars: f64) {
        self.deepest_ante = self.deepest_ante.max(ante);
        self.peak_round = self.peak_round.max(round);
        if let Some(score) = hand {
            self.peak_hand = self.peak_hand.max(score);
        }
        if let Some(last) = self.last_dollars {
            if dollars.is_finite() && dollars > last {
                self.earned += dollars - last;
            }
        }
        self.last_dollars = Some(dollars);
    }

    pub fn win_quality(&self) -> f64 {
        let hand = scaled(self.peak_hand, 100.0, 1_000_000.0);
        let round = scaled(self.peak_round, 100.0, 2_000_000.0);
        let money = scaled(self.earned, 10.0, 1_000.0);
        (hand + round + money) / 3.0
    }

    pub fn loss_depth(&self, goal: i32) -> f64 {
        f64::from((self.deepest_ante - 1).max(0).min((goal - 1).max(0)))
            / f64::from((goal - 1).max(1))
    }
}

fn scaled(value: f64, unit: f64, cap: f64) -> f64 {
    (value.max(0.0).min(cap) / unit).ln_1p() / (cap / unit).ln_1p()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remembers_peaks_and_depth_when_later_values_fall() {
        let mut run = RunQuality::default();
        run.observe(1, 300.0, Some(300.0), 4.0);
        assert_eq!(run.loss_depth(8), 0.0);
        run.observe(7, 80_000.0, Some(60_000.0), 4.0);
        run.observe(6, 90_000.0, Some(1_000.0), 4.0);
        assert_eq!(run.peak_hand, 60_000.0);
        assert_eq!(run.peak_round, 90_000.0);
        assert_eq!(run.loss_depth(8), 6.0 / 7.0);
    }

    #[test]
    fn counts_money_earned_not_money_kept() {
        let mut spender = RunQuality::default();
        let mut saver = RunQuality::default();
        spender.observe(1, 0.0, None, 4.0);
        saver.observe(1, 0.0, None, 4.0);
        for _ in 0..10 {
            spender.observe(1, 0.0, None, 104.0); // earn 100
            spender.observe(1, 0.0, None, 4.0); // spend it all
        }
        saver.observe(1, 0.0, None, 504.0); // earn 500, keep it
        assert_eq!(spender.earned, 1_000.0);
        assert_eq!(saver.earned, 500.0);
        assert!(spender.win_quality() > saver.win_quality());
    }
}
