use serde::{Deserialize, Serialize};
use std::collections::HashMap;

const INPUTS: usize = 10;
const HIDDEN: usize = 12;
const ACTIONS: usize = 4;
const DARK_LIGHT_THRESHOLD: u8 = 3;
const MINIMUM_LIGHT_GAIN: u8 = 2;

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Observation {
    pub id: String,
    pub world: String,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub health: f64,
    pub current_light: u8,
    pub north_light: u8,
    pub east_light: u8,
    pub south_light: u8,
    pub west_light: u8,
    pub nearby_hostiles: usize,
    pub threat_dx: f64,
    pub threat_dz: f64,
    pub is_night: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Decision {
    pub id: String,
    pub action: String,
    pub confidence: f64,
    pub dx: f64,
    pub dz: f64,
    pub reason: String,
}

#[derive(Debug, Deserialize)]
pub struct EngineRequest {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub villagers: Vec<Observation>,
}

#[derive(Debug, Serialize)]
pub struct EngineResponse {
    #[serde(rename = "type")]
    pub kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decisions: Option<Vec<Decision>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl EngineResponse {
    pub fn decisions(decisions: Vec<Decision>) -> Self {
        Self {
            kind: "decisions",
            decisions: Some(decisions),
            error: None,
        }
    }

    pub fn error(error: String) -> Self {
        Self {
            kind: "error",
            decisions: None,
            error: Some(error),
        }
    }
}

struct Mlp {
    input_hidden: [[f32; INPUTS]; HIDDEN],
    hidden_bias: [f32; HIDDEN],
    hidden_output: [[f32; HIDDEN]; ACTIONS],
    output_bias: [f32; ACTIONS],
}

impl Mlp {
    fn new(seed: u64) -> Self {
        let mut state = seed.max(1);
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state as i64 as f64 / i64::MAX as f64) * 0.18) as f32
        };

        let mut input_hidden = [[0.0; INPUTS]; HIDDEN];
        let mut hidden_output = [[0.0; HIDDEN]; ACTIONS];
        let mut hidden_bias = [0.0; HIDDEN];
        let mut output_bias = [0.0; ACTIONS];

        for row in &mut input_hidden {
            for weight in row {
                *weight = next();
            }
        }
        for row in &mut hidden_output {
            for weight in row {
                *weight = next();
            }
        }
        for bias in &mut hidden_bias {
            *bias = next();
        }
        for bias in &mut output_bias {
            *bias = next();
        }

        Self {
            input_hidden,
            hidden_bias,
            hidden_output,
            output_bias,
        }
    }

    fn forward(&self, input: &[f32; INPUTS]) -> [f32; ACTIONS] {
        let mut hidden = [0.0; HIDDEN];
        for (index, value) in hidden.iter_mut().enumerate() {
            let sum = self.input_hidden[index]
                .iter()
                .zip(input)
                .fold(self.hidden_bias[index], |acc, (weight, input)| {
                    acc + weight * input
                });
            *value = sum.tanh();
        }

        let mut output = [0.0; ACTIONS];
        for (index, value) in output.iter_mut().enumerate() {
            *value = self.hidden_output[index]
                .iter()
                .zip(hidden)
                .fold(self.output_bias[index], |acc, (weight, hidden)| {
                    acc + weight * hidden
                });
        }

        let max = output.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = output
            .iter_mut()
            .map(|value| {
                *value = (*value - max).exp();
                *value
            })
            .sum();
        for value in &mut output {
            *value /= sum.max(f32::EPSILON);
        }
        output
    }
}

#[derive(Default)]
struct VillagerState {
    decisions: u64,
}

pub struct SharedPolicy {
    network: Mlp,
    villagers: HashMap<String, VillagerState>,
}

impl Default for SharedPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedPolicy {
    pub fn new() -> Self {
        Self {
            network: Mlp::new(0xA71F_1C1A_2026),
            villagers: HashMap::new(),
        }
    }

    pub fn decide(&mut self, observation: &Observation) -> Decision {
        let probabilities = self.network.forward(&encode(observation));
        let confidence = probabilities
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max) as f64;
        let state = self.villagers.entry(observation.id.clone()).or_default();
        state.decisions += 1;

        let (action, dx, dz, reason) = if observation.nearby_hostiles > 0 {
            let (dx, dz) = away_from_threat(observation);
            ("retreat", dx, dz, "hostile detected nearby".to_string())
        } else if observation.current_light <= DARK_LIGHT_THRESHOLD {
            let (dx, dz, target_light) = brightest_direction(observation);
            if target_light >= observation.current_light.saturating_add(MINIMUM_LIGHT_GAIN) {
                ("seek_light", dx, dz, format!(
                    "moving toward brighter area (light {} -> {})",
                    observation.current_light, target_light
                ))
            } else {
                ("observe", 0.0, 0.0, "dark area detected, but no meaningfully brighter adjacent direction".to_string())
            }
        } else {
            ("observe", 0.0, 0.0, "area is sufficiently lit and no hostile is nearby".to_string())
        };

        Decision {
            id: observation.id.clone(),
            action: action.into(),
            confidence,
            dx,
            dz,
            reason,
        }
    }
}

fn encode(observation: &Observation) -> [f32; INPUTS] {
    [
        observation.current_light as f32 / 15.0,
        observation.north_light as f32 / 15.0,
        observation.east_light as f32 / 15.0,
        observation.south_light as f32 / 15.0,
        observation.west_light as f32 / 15.0,
        (observation.nearby_hostiles.min(8) as f32) / 8.0,
        observation.threat_dx.clamp(-1.0, 1.0) as f32,
        observation.threat_dz.clamp(-1.0, 1.0) as f32,
        if observation.is_night { 1.0 } else { 0.0 },
        (observation.health.clamp(0.0, 20.0) as f32) / 20.0,
    ]
}

fn brightest_direction(observation: &Observation) -> (f64, f64, u8) {
    let options = [
        (0.0, -1.0, observation.north_light),
        (1.0, 0.0, observation.east_light),
        (0.0, 1.0, observation.south_light),
        (-1.0, 0.0, observation.west_light),
    ];
    options
        .into_iter()
        .max_by_key(|entry| entry.2)
        .map(|(x, z, light)| (x, z, light))
        .unwrap_or((0.0, 0.0, observation.current_light))
}

fn away_from_threat(observation: &Observation) -> (f64, f64) {
    let dx = observation.threat_dx;
    let dz = observation.threat_dz;
    let length = (dx * dx + dz * dz).sqrt();

    if length > 0.001 {
        (dx / length, dz / length)
    } else {
        let (dx, dz, _) = brightest_direction(observation);
        (dx, dz)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observation() -> Observation {
        Observation {
            id: "villager-test".into(),
            world: "world".into(),
            x: 0.0,
            y: 64.0,
            z: 0.0,
            health: 20.0,
            current_light: 2,
            north_light: 4,
            east_light: 12,
            south_light: 7,
            west_light: 3,
            nearby_hostiles: 0,
            threat_dx: 0.0,
            threat_dz: 0.0,
            is_night: true,
        }
    }

    #[test]
    fn darkest_villager_moves_toward_a_meaningfully_brighter_direction() {
        let mut policy = SharedPolicy::new();
        let decision = policy.decide(&observation());
        assert_eq!(decision.action, "seek_light");
        assert_eq!((decision.dx, decision.dz), (1.0, 0.0));
    }

    #[test]
    fn sufficiently_lit_villager_does_not_randomly_leave_its_area() {
        let mut policy = SharedPolicy::new();
        let mut sample = observation();
        sample.current_light = 12;
        let decision = policy.decide(&sample);
        assert_eq!(decision.action, "observe");
        assert_eq!((decision.dx, decision.dz), (0.0, 0.0));
    }

    #[test]
    fn dark_villager_stays_put_when_no_direction_is_brighter_enough() {
        let mut policy = SharedPolicy::new();
        let mut sample = observation();
        sample.north_light = 2;
        sample.east_light = 3;
        sample.south_light = 1;
        sample.west_light = 2;
        let decision = policy.decide(&sample);
        assert_eq!(decision.action, "observe");
        assert_eq!((decision.dx, decision.dz), (0.0, 0.0));
    }

    #[test]
    fn nearby_hostile_forces_retreat_away_from_its_position() {
        let mut policy = SharedPolicy::new();
        let mut sample = observation();
        sample.current_light = 12;
        sample.nearby_hostiles = 1;
        sample.threat_dx = -1.0;
        sample.threat_dz = 0.0;
        let decision = policy.decide(&sample);
        assert_eq!(decision.action, "retreat");
        assert_eq!((decision.dx, decision.dz), (-1.0, 0.0));
    }
}
