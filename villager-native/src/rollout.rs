use crate::{
    model::{Decision, Observation},
    neural::{Experience, INPUTS},
};
use serde::Serialize;
use std::{
    collections::HashMap,
    fs::{self, OpenOptions},
    io::Write,
    path::PathBuf,
    time::{Duration, Instant},
};
use tracing::warn;

struct Pending {
    state: [f32; INPUTS],
    action: usize,
    log_probability: f32,
    value: f32,
    health: f64,
    hunger: Option<f32>,
    energy: Option<f32>,
    social: Option<f32>,
    wealth: Option<f32>,
    comfort: Option<f32>,
    hostiles: usize,
    food: bool,
    at: Instant,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Transition<'a> {
    id: &'a str,
    state: &'a [f32],
    action: usize,
    log_probability: f32,
    value: f32,
    reward: f32,
    next_state: &'a [f32],
}

pub struct RolloutBuffer {
    pending: HashMap<String, Pending>,
    path: PathBuf,
}

impl Default for RolloutBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl RolloutBuffer {
    pub fn new() -> Self {
        Self {
            pending: HashMap::new(),
            path: std::env::var_os("AV_ROLLOUT_PATH")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("data/rollout.jsonl")),
        }
    }

    pub fn record(
        &mut self,
        observations: &[Observation],
        inputs: &[[f32; INPUTS]],
        decisions: &[Decision],
    ) -> Vec<Experience> {
        let now = Instant::now();
        self.pending
            .retain(|_, p| now.duration_since(p.at) < Duration::from_secs(60));
        let mut lines = Vec::new();
        let mut updates = Vec::new();
        for ((obs, state), decision) in observations.iter().zip(inputs).zip(decisions) {
            if let Some(previous) = self.pending.remove(&obs.id) {
                let reward = reward(&previous, obs);
                updates.push(Experience {
                    state: previous.state,
                    action: previous.action,
                    reward,
                    next_state: *state,
                });
                let transition = Transition {
                    id: &obs.id,
                    state: &previous.state,
                    action: previous.action,
                    log_probability: previous.log_probability,
                    value: previous.value,
                    reward,
                    next_state: state,
                };
                if let Ok(mut line) = serde_json::to_vec(&transition) {
                    line.push(b'\n');
                    lines.extend(line);
                }
            }
            self.pending.insert(
                obs.id.clone(),
                Pending {
                    state: *state,
                    action: decision.action_index,
                    log_probability: decision.log_probability,
                    value: decision.value_estimate,
                    health: obs.health,
                    hunger: obs.needs.hunger,
                    energy: obs.needs.energy,
                    social: obs.needs.social,
                    wealth: obs.needs.wealth,
                    comfort: obs.needs.comfort,
                    hostiles: obs.nearby_hostiles,
                    food: obs.food_available,
                    at: now,
                },
            );
        }
        if lines.is_empty() {
            return updates;
        }
        let result = (|| -> std::io::Result<()> {
            if let Some(parent) = self.path.parent().filter(|p| !p.as_os_str().is_empty()) {
                fs::create_dir_all(parent)?;
            }
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.path)?
                .write_all(&lines)
        })();
        if let Err(error) = result {
            warn!(%error, path = %self.path.display(), "failed to save rollout");
        }
        updates
    }
}

fn reward(previous: &Pending, current: &Observation) -> f32 {
    let health = ((current.health - previous.health) / 20.0).clamp(-1.0, 1.0) as f32;
    let hunger = relief(previous.hunger, current.needs.hunger);
    let energy = relief(previous.energy, current.needs.energy);
    let social = relief(previous.social, current.needs.social);
    let wealth = relief(previous.wealth, current.needs.wealth);
    let comfort = relief(previous.comfort, current.needs.comfort);
    let threat = (previous.hostiles as f32 - current.nearby_hostiles as f32).clamp(-1.0, 1.0);
    let light = light_reward(current.current_light);
    let food = if !previous.food && current.food_available {
        0.5
    } else {
        0.0
    };
    let survival = health * 3.0 + hunger * 2.0 + energy * 2.0 + threat * 0.5 + light + food;
    let wellbeing = social * 0.5 + wealth * 0.5 + comfort * 0.5;
    (survival + wellbeing).clamp(-5.0, 5.0)
}

fn relief(before: Option<f32>, after: Option<f32>) -> f32 {
    before
        .zip(after)
        .map_or(0.0, |(before, after)| before - after)
}

fn light_reward(light: u8) -> f32 {
    if light >= 10 { 0.25 } else { -0.25 }
}

#[cfg(test)]
mod tests {
    use super::light_reward;

    #[test]
    fn light_reward_uses_threshold() {
        for light in 0..=9 {
            assert!(light_reward(light) < 0.0);
        }
        for light in 10..=15 {
            assert!(light_reward(light) > 0.0);
        }
    }
}
