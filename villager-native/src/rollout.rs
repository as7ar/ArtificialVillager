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

const DEATH_REWARD: f32 = -5.0;
const FAILURE_PENALTY: f32 = 0.25;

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
    light: u8,
    failed: bool,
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
    done: bool,
}

pub struct RolloutBuffer {
    pending: HashMap<String, Pending>,
    path: PathBuf,
    light_delta: bool,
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
            light_delta: std::env::var("AV_LIGHT_REWARD").is_ok_and(|mode| mode == "delta"),
        }
    }

    pub fn record(
        &mut self,
        observations: &[Observation],
        inputs: &[[f32; INPUTS]],
        decisions: &[Decision],
        deaths: &[String],
        failures: &[String],
    ) -> Vec<Experience> {
        let now = Instant::now();
        self.pending
            .retain(|_, p| now.duration_since(p.at) < Duration::from_secs(60));
        let mut lines = Vec::new();
        let mut updates = Vec::new();
        for id in failures {
            if let Some(previous) = self.pending.get_mut(id) {
                previous.failed = true;
            }
        }
        for id in deaths {
            let Some(previous) = self.pending.remove(id) else {
                continue;
            };
            let next_state = [0.0; INPUTS];
            updates.push(Experience {
                state: previous.state,
                action: previous.action,
                reward: DEATH_REWARD,
                next_state,
                done: true,
                failed: previous.failed,
            });
            let transition = Transition {
                id,
                state: &previous.state,
                action: previous.action,
                log_probability: previous.log_probability,
                value: previous.value,
                reward: DEATH_REWARD,
                next_state: &next_state,
                done: true,
            };
            if let Ok(mut line) = serde_json::to_vec(&transition) {
                line.push(b'\n');
                lines.extend(line);
            }
        }
        for ((obs, state), decision) in observations.iter().zip(inputs).zip(decisions) {
            if let Some(previous) = self.pending.remove(&obs.id) {
                let penalty = if previous.failed {
                    FAILURE_PENALTY
                } else {
                    0.0
                };
                let reward = reward(&previous, obs, self.light_delta) - penalty;
                updates.push(Experience {
                    state: previous.state,
                    action: previous.action,
                    reward,
                    next_state: *state,
                    done: false,
                    failed: previous.failed,
                });
                let transition = Transition {
                    id: &obs.id,
                    state: &previous.state,
                    action: previous.action,
                    log_probability: previous.log_probability,
                    value: previous.value,
                    reward,
                    next_state: state,
                    done: false,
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
                    light: obs.current_light,
                    failed: false,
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

fn reward(previous: &Pending, current: &Observation, light_delta: bool) -> f32 {
    let health = ((current.health - previous.health) / 20.0).clamp(-1.0, 1.0) as f32;
    let hunger = relief(previous.hunger, current.needs.hunger);
    let energy = relief(previous.energy, current.needs.energy);
    let social = relief(previous.social, current.needs.social);
    let wealth = relief(previous.wealth, current.needs.wealth);
    let comfort = relief(previous.comfort, current.needs.comfort);
    let threat = (previous.hostiles as f32 - current.nearby_hostiles as f32).clamp(-1.0, 1.0);
    let light = if light_delta {
        light_change_reward(previous.light, current.current_light)
    } else {
        light_reward(current.current_light)
    };
    let food = if !previous.food && current.food_available {
        0.5
    } else {
        0.0
    };
    let survival = health * 3.0 + hunger * 2.0 + energy * 2.0 + threat * 0.5 + light + food;
    let wellbeing = social * 0.5 + wealth * 0.5 + comfort * 0.5;
    (survival + wellbeing).clamp(-5.0, 5.0)
}

fn light_change_reward(before: u8, after: u8) -> f32 {
    (after as f32 - before as f32) / 15.0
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
    use super::{DEATH_REWARD, FAILURE_PENALTY, RolloutBuffer, light_change_reward, light_reward};
    use crate::{
        model::{Decision, Observation},
        neural::INPUTS,
    };

    #[test]
    fn failed_execution_is_penalized() {
        let observation: Observation = serde_json::from_value(serde_json::json!({
            "id": "villager", "world": "world", "x": 0.0, "y": 64.0, "z": 0.0,
            "health": 20.0, "currentLight": 8, "northLight": 8, "eastLight": 8,
            "southLight": 8, "westLight": 8, "nearbyHostiles": 0,
            "threatDx": 0.0, "threatDz": 0.0, "isNight": false
        }))
        .unwrap();
        let decision = Decision {
            id: "villager".into(),
            action: "observe".into(),
            confidence: 1.0,
            action_index: 0,
            log_probability: 0.0,
            value_estimate: 0.0,
            dx: 0.0,
            dz: 0.0,
            reason: String::new(),
            shelter_target: false,
            target_distance: 0.0,
            home_target: false,
            food_target: false,
        };
        let mut buffer = RolloutBuffer {
            pending: Default::default(),
            path: std::env::temp_dir()
                .join(format!("rollout-failure-{}.jsonl", std::process::id())),
            light_delta: false,
        };
        let failures = ["villager".to_string()];
        let inputs = [[0.0; INPUTS]];
        let observations = [observation];
        let decisions = [decision];
        buffer.record(&observations, &inputs, &decisions, &[], &[]);
        let succeeded = buffer.record(&observations, &inputs, &decisions, &[], &[]);
        let failed = buffer.record(&observations, &inputs, &decisions, &[], &failures);

        assert!(!succeeded[0].failed);
        assert!(failed[0].failed);
        assert_eq!(failed[0].reward, succeeded[0].reward - FAILURE_PENALTY);
        std::fs::remove_file(buffer.path).unwrap();
    }

    #[test]
    fn death_produces_one_terminal_experience() {
        let observation: Observation = serde_json::from_value(serde_json::json!({
            "id": "villager", "world": "world", "x": 0.0, "y": 64.0, "z": 0.0,
            "health": 20.0, "currentLight": 8, "northLight": 8, "eastLight": 8,
            "southLight": 8, "westLight": 8, "nearbyHostiles": 0,
            "threatDx": 0.0, "threatDz": 0.0, "isNight": false
        }))
        .unwrap();
        let decision = Decision {
            id: "villager".into(),
            action: "observe".into(),
            confidence: 1.0,
            action_index: 0,
            log_probability: 0.0,
            value_estimate: 0.0,
            dx: 0.0,
            dz: 0.0,
            reason: String::new(),
            shelter_target: false,
            target_distance: 0.0,
            home_target: false,
            food_target: false,
        };
        let mut buffer = RolloutBuffer {
            pending: Default::default(),
            path: std::env::temp_dir().join(format!("rollout-{}.jsonl", std::process::id())),
            light_delta: false,
        };
        let deaths = ["villager".to_string()];
        buffer.record(&[observation], &[[0.0; INPUTS]], &[decision], &[], &[]);

        let experiences = buffer.record(&[], &[], &[], &deaths, &[]);
        assert_eq!(experiences.len(), 1);
        assert!(experiences[0].done);
        assert_eq!(experiences[0].reward, DEATH_REWARD);
        assert!(buffer.record(&[], &[], &[], &deaths, &[]).is_empty());
        std::fs::remove_file(buffer.path).unwrap();
    }

    #[test]
    fn light_change_reward_follows_direction() {
        assert!(light_change_reward(2, 12) > 0.0);
        assert!(light_change_reward(12, 2) < 0.0);
        assert_eq!(light_change_reward(7, 7), 0.0);
    }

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
