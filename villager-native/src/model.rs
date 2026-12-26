use crate::neural::{
    ACTION_EAT, ACTION_GATHER_FOOD, ACTION_REST, ACTION_RETREAT, ACTION_SEEK_LIGHT,
    ACTION_SOCIALIZE, ACTIONS, DARK_LIGHT_THRESHOLD, INPUTS, MINIMUM_LIGHT_GAIN, NeuralNetwork,
    SOCIAL_DISTANCE,
};
use crate::rollout::RolloutBuffer;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use tracing::warn;

pub const PROTOCOL_VERSION: u32 = 6;

const MINIMUM_SHELTER_SCORE: f64 = 8.0;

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
    #[serde(default)]
    pub shelter_dx: f64,
    #[serde(default)]
    pub shelter_dz: f64,
    #[serde(default)]
    pub shelter_distance: f64,
    #[serde(default)]
    pub shelter_score: f64,
    #[serde(default)]
    pub shelter_is_home: bool,
    #[serde(default)]
    pub food_available: bool,
    #[serde(default)]
    pub food_source_available: bool,
    #[serde(default)]
    pub food_source_dx: f64,
    #[serde(default)]
    pub food_source_dz: f64,
    #[serde(default)]
    pub food_source_distance: f64,
    #[serde(default)]
    pub villager_available: bool,
    #[serde(default)]
    pub villager_dx: f64,
    #[serde(default)]
    pub villager_dz: f64,
    #[serde(default)]
    pub villager_distance: f64,
    #[serde(default)]
    pub needs: Needs,
    #[serde(default)]
    pub personality: Personality,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Needs {
    pub hunger: Option<f32>,
    pub energy: Option<f32>,
    pub safety: Option<f32>,
    pub social: Option<f32>,
    pub wealth: Option<f32>,
    pub comfort: Option<f32>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Personality {
    pub brave: f32,
    pub cowardly: f32,
    pub social: f32,
    pub introverted: f32,
    pub industrious: f32,
    pub curious: f32,
    pub generous: f32,
    pub greedy: f32,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Decision {
    pub id: String,
    pub action: String,
    pub confidence: f64,
    pub action_index: usize,
    pub log_probability: f32,
    pub value_estimate: f32,
    pub dx: f64,
    pub dz: f64,
    pub reason: String,
    pub shelter_target: bool,
    pub target_distance: f64,
    pub home_target: bool,
    pub food_target: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineRequest {
    pub protocol_version: u32,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub villagers: Vec<Observation>,
    #[serde(default)]
    pub deaths: Vec<String>,
    #[serde(default)]
    pub failures: Vec<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineResponse {
    pub protocol_version: u32,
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
            protocol_version: PROTOCOL_VERSION,
            kind: "decisions",
            decisions: Some(decisions),
            error: None,
        }
    }

    pub fn error(error: String) -> Self {
        Self {
            protocol_version: PROTOCOL_VERSION,
            kind: "error",
            decisions: None,
            error: Some(error),
        }
    }
}

pub struct SharedPolicy {
    network: NeuralNetwork,
    rollout: RolloutBuffer,
}

impl SharedPolicy {
    pub fn new(network: NeuralNetwork) -> Self {
        Self {
            network,
            rollout: RolloutBuffer::new(),
        }
    }

    pub fn decide_batch(
        &mut self,
        observations: &[Observation],
        deaths: &[String],
        failures: &[String],
    ) -> Result<Vec<Decision>> {
        ensure!(
            observations.len() <= 256,
            "decision batch exceeds maximum size of 256 villagers"
        );

        let inputs = observations.iter().map(encode).collect::<Vec<_>>();
        let predictions = self.network.predict_batch(&inputs)?;

        let decisions: Vec<Decision> = observations
            .iter()
            .zip(predictions)
            .map(|(observation, prediction)| {
                let selected = sample_action(&prediction.probabilities, rand::random::<f32>());
                let mut decision = self.resolve(observation, prediction.probabilities, selected);
                decision.value_estimate = prediction.value;
                decision
            })
            .collect();
        let experiences = self
            .rollout
            .record(observations, &inputs, &decisions, deaths, failures);
        if let Err(error) = self.network.learn(experiences) {
            warn!(%error, "failed to train policy");
        }
        Ok(decisions)
    }

    fn resolve(
        &self,
        observation: &Observation,
        probabilities: [f32; ACTIONS],
        selected_action: usize,
    ) -> Decision {
        let confidence = probabilities[selected_action];

        let (action, dx, dz, reason, shelter_target, target_distance, home_target) =
            match selected_action {
                ACTION_SEEK_LIGHT => {
                    let (dx, dz, target_light) = brightest_direction(observation);
                    if observation.current_light <= DARK_LIGHT_THRESHOLD
                        && target_light
                            >= observation.current_light.saturating_add(MINIMUM_LIGHT_GAIN)
                    {
                        (
                            "seek_light",
                            dx,
                            dz,
                            format!(
                                "neural policy selected seek_light ({} -> {})",
                                observation.current_light, target_light
                            ),
                            false,
                            0.0,
                            false,
                        )
                    } else {
                        (
                            "observe",
                            0.0,
                            0.0,
                            "neural seek_light proposal rejected: no useful brighter direction"
                                .to_string(),
                            false,
                            0.0,
                            false,
                        )
                    }
                }
                ACTION_RETREAT => {
                    if observation.nearby_hostiles == 0 {
                        (
                            "observe",
                            0.0,
                            0.0,
                            "neural retreat proposal rejected: no immediate threat".to_string(),
                            false,
                            0.0,
                            false,
                        )
                    } else if observation.shelter_score >= MINIMUM_SHELTER_SCORE
                        && observation.shelter_distance > 1.5
                    {
                        let length = (observation.shelter_dx.powi(2)
                            + observation.shelter_dz.powi(2))
                        .sqrt()
                        .max(0.001);
                        (
                            "retreat",
                            observation.shelter_dx / length,
                            observation.shelter_dz / length,
                            "neural policy selected retreat toward the safest known shelter"
                                .to_string(),
                            true,
                            observation.shelter_distance,
                            observation.shelter_is_home,
                        )
                    } else {
                        let (dx, dz) = away_from_threat(observation);
                        (
                            "retreat",
                            dx,
                            dz,
                            "neural policy selected retreat away from an immediate threat"
                                .to_string(),
                            false,
                            0.0,
                            false,
                        )
                    }
                }
                ACTION_EAT if observation.food_available => (
                    "eat",
                    0.0,
                    0.0,
                    "neural policy selected eat".to_string(),
                    false,
                    0.0,
                    false,
                ),
                ACTION_REST => (
                    "rest",
                    0.0,
                    0.0,
                    "neural policy selected rest".to_string(),
                    false,
                    0.0,
                    false,
                ),
                ACTION_GATHER_FOOD if observation.food_source_available => {
                    let length = (observation.food_source_dx.powi(2)
                        + observation.food_source_dz.powi(2))
                    .sqrt()
                    .max(0.001);
                    (
                        "gather_food",
                        observation.food_source_dx / length,
                        observation.food_source_dz / length,
                        "neural policy selected gather_food".to_string(),
                        false,
                        observation.food_source_distance,
                        false,
                    )
                }
                ACTION_SOCIALIZE
                    if observation.villager_available
                        && observation.villager_distance > f64::from(SOCIAL_DISTANCE) =>
                {
                    let length = (observation.villager_dx.powi(2)
                        + observation.villager_dz.powi(2))
                    .sqrt()
                    .max(0.001);
                    (
                        "socialize",
                        observation.villager_dx / length,
                        observation.villager_dz / length,
                        "neural policy selected socialize".to_string(),
                        false,
                        observation.villager_distance - f64::from(SOCIAL_DISTANCE) + 1.0,
                        false,
                    )
                }
                ACTION_SOCIALIZE => (
                    "observe",
                    0.0,
                    0.0,
                    "neural socialize proposal rejected: no distant villager".to_string(),
                    false,
                    0.0,
                    false,
                ),
                ACTION_EAT => (
                    "observe",
                    0.0,
                    0.0,
                    "neural eat proposal rejected: no food available".to_string(),
                    false,
                    0.0,
                    false,
                ),
                ACTION_GATHER_FOOD => (
                    "observe",
                    0.0,
                    0.0,
                    "neural gather_food proposal rejected: no mature crop available".to_string(),
                    false,
                    0.0,
                    false,
                ),
                _ => (
                    "observe",
                    0.0,
                    0.0,
                    "neural policy selected observe".to_string(),
                    false,
                    0.0,
                    false,
                ),
            };

        Decision {
            id: observation.id.clone(),
            action: action.into(),
            confidence: confidence as f64,
            action_index: selected_action,
            log_probability: confidence.max(f32::MIN_POSITIVE).ln(),
            value_estimate: 0.0,
            dx,
            dz,
            reason,
            shelter_target,
            target_distance,
            home_target,
            food_target: action == "gather_food",
        }
    }
}

fn sample_action(probabilities: &[f32; ACTIONS], draw: f32) -> usize {
    let mut cumulative = 0.0;
    for (index, probability) in probabilities.iter().enumerate() {
        cumulative += probability;
        if draw < cumulative {
            return index;
        }
    }
    probabilities
        .iter()
        .rposition(|probability| *probability > 0.0)
        .unwrap_or(0)
}

fn encode(observation: &Observation) -> [f32; INPUTS] {
    [
        observation.current_light as f32 / 15.0,
        observation.north_light as f32 / 15.0,
        observation.east_light as f32 / 15.0,
        observation.south_light as f32 / 15.0,
        observation.west_light as f32 / 15.0,
        if observation.nearby_hostiles > 0 {
            1.0
        } else {
            0.0
        },
        observation.threat_dx.clamp(-1.0, 1.0) as f32,
        observation.threat_dz.clamp(-1.0, 1.0) as f32,
        if observation.is_night { 1.0 } else { 0.0 },
        (observation.health.clamp(0.0, 20.0) / 20.0) as f32,
        observation.shelter_dx.clamp(-16.0, 16.0) as f32 / 16.0,
        observation.shelter_dz.clamp(-16.0, 16.0) as f32 / 16.0,
        observation.shelter_distance.clamp(0.0, 32.0) as f32 / 32.0,
        observation.shelter_score.clamp(0.0, 32.0) as f32 / 32.0,
        if observation.shelter_is_home {
            1.0
        } else {
            0.0
        },
        observation.needs.hunger.unwrap_or(0.0).clamp(0.0, 1.0),
        observation.needs.energy.unwrap_or(0.0).clamp(0.0, 1.0),
        observation.needs.safety.unwrap_or(0.0).clamp(0.0, 1.0),
        observation.needs.social.unwrap_or(0.0).clamp(0.0, 1.0),
        observation.needs.wealth.unwrap_or(0.0).clamp(0.0, 1.0),
        observation.needs.comfort.unwrap_or(0.0).clamp(0.0, 1.0),
        if observation.needs.hunger.is_some() {
            1.0
        } else {
            0.0
        },
        if observation.needs.energy.is_some() {
            1.0
        } else {
            0.0
        },
        if observation.needs.safety.is_some() {
            1.0
        } else {
            0.0
        },
        if observation.needs.social.is_some() {
            1.0
        } else {
            0.0
        },
        if observation.needs.wealth.is_some() {
            1.0
        } else {
            0.0
        },
        if observation.needs.comfort.is_some() {
            1.0
        } else {
            0.0
        },
        observation.personality.brave.clamp(0.0, 1.0),
        observation.personality.cowardly.clamp(0.0, 1.0),
        observation.personality.social.clamp(0.0, 1.0),
        observation.personality.introverted.clamp(0.0, 1.0),
        observation.personality.industrious.clamp(0.0, 1.0),
        observation.personality.curious.clamp(0.0, 1.0),
        observation.personality.generous.clamp(0.0, 1.0),
        observation.personality.greedy.clamp(0.0, 1.0),
        if observation.food_source_available {
            1.0
        } else {
            0.0
        },
        observation.food_source_dx.clamp(-16.0, 16.0) as f32 / 16.0,
        observation.food_source_dz.clamp(-16.0, 16.0) as f32 / 16.0,
        if observation.villager_available {
            1.0
        } else {
            0.0
        },
        observation.villager_dx.clamp(-16.0, 16.0) as f32 / 16.0,
        observation.villager_dz.clamp(-16.0, 16.0) as f32 / 16.0,
        if observation.food_available { 1.0 } else { 0.0 },
    ]
}

fn brightest_direction(observation: &Observation) -> (f64, f64, u8) {
    [
        (0.0, -1.0, observation.north_light),
        (1.0, 0.0, observation.east_light),
        (0.0, 1.0, observation.south_light),
        (-1.0, 0.0, observation.west_light),
    ]
    .into_iter()
    .max_by_key(|entry| entry.2)
    .unwrap_or((0.0, 0.0, observation.current_light))
}

fn away_from_threat(observation: &Observation) -> (f64, f64) {
    let length = (observation.threat_dx.powi(2) + observation.threat_dz.powi(2)).sqrt();
    if length > 0.001 {
        (
            observation.threat_dx / length,
            observation.threat_dz / length,
        )
    } else {
        let (dx, dz, _) = brightest_direction(observation);
        (dx, dz)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neural::NeuralNetwork;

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
            shelter_dx: 0.0,
            shelter_dz: 0.0,
            shelter_distance: 0.0,
            shelter_score: 0.0,
            shelter_is_home: false,
            food_available: false,
            food_source_available: false,
            food_source_dx: 0.0,
            food_source_dz: 0.0,
            food_source_distance: 0.0,
            villager_available: false,
            villager_dx: 0.0,
            villager_dz: 0.0,
            villager_distance: 0.0,
            needs: Needs::default(),
            personality: Personality::default(),
        }
    }

    fn policy(name: &str) -> SharedPolicy {
        let path = std::env::temp_dir().join(format!(
            "artificial-villager-policy-{}-{name}.bpk",
            std::process::id()
        ));
        SharedPolicy::new(NeuralNetwork::load_or_create(path).unwrap())
    }

    #[test]
    fn sampling_uses_the_full_distribution() {
        let probabilities = [0.1, 0.2, 0.3, 0.1, 0.1, 0.1, 0.1];
        assert_eq!(sample_action(&probabilities, 0.05), 0);
        assert_eq!(sample_action(&probabilities, 0.25), 1);
        assert_eq!(sample_action(&probabilities, 0.55), 2);
        assert_eq!(sample_action(&probabilities, 0.95), 6);
    }

    #[test]
    fn batch_inference_returns_one_decision_per_villager() {
        let mut policy = policy("batch");
        let observations = vec![observation(), observation()];
        let decisions = policy.decide_batch(&observations, &[], &[]).unwrap();

        assert_eq!(decisions.len(), observations.len());
        assert_eq!(decisions[0].id, observations[0].id);
        assert_eq!(decisions[1].id, observations[1].id);
    }

    #[test]
    fn hostile_retreat_requires_the_network_to_select_retreat() {
        let policy = policy("hostile");
        let mut sample = observation();
        sample.nearby_hostiles = 1;
        sample.threat_dx = -1.0;

        let decision = policy.resolve(&sample, [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], 2);

        assert_eq!(decision.action, "retreat");
        assert_eq!((decision.dx, decision.dz), (-1.0, 0.0));
        assert!(!decision.shelter_target);
    }

    #[test]
    fn home_shelter_is_preferred_during_a_safety_retreat() {
        let policy = policy("home");
        let mut sample = observation();
        sample.nearby_hostiles = 1;
        sample.shelter_dx = 6.0;
        sample.shelter_distance = 6.0;
        sample.shelter_score = 14.0;
        sample.shelter_is_home = true;

        let decision = policy.resolve(&sample, [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], 2);

        assert!(decision.shelter_target);
        assert!(decision.home_target);
        assert_eq!((decision.dx, decision.dz), (1.0, 0.0));
        assert_eq!(decision.target_distance, 6.0);
    }

    #[test]
    fn high_hunger_with_food_selects_eat() {
        let policy = policy("eat");
        let mut sample = observation();
        sample.food_available = true;
        sample.needs.hunger = Some(0.9);
        assert_eq!(
            policy
                .resolve(&sample, [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], 3)
                .action,
            "eat"
        );
    }

    #[test]
    fn hungry_villager_moves_to_mature_crops() {
        let policy = policy("gather-food");
        let mut sample = observation();
        sample.needs.hunger = Some(0.9);
        sample.food_source_available = true;
        sample.food_source_dx = 3.0;
        sample.food_source_distance = 3.0;
        let decision = policy.resolve(&sample, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], 5);
        assert_eq!(decision.action, "gather_food");
        assert!(decision.food_target);
        assert_eq!((decision.dx, decision.dz), (1.0, 0.0));
    }

    #[test]
    fn observe_is_not_resolved_as_another_action() {
        let policy = policy("observe");
        let mut sample = observation();
        sample.food_available = true;
        let decision = policy.resolve(&sample, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0);
        assert_eq!(decision.action, "observe");
    }

    #[test]
    fn socialize_moves_toward_a_distant_villager() {
        let policy = policy("socialize");
        let mut sample = observation();
        sample.villager_available = true;
        sample.villager_dx = -8.0;
        sample.villager_distance = 8.0;
        let decision = policy.resolve(
            &sample,
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ACTION_SOCIALIZE,
        );
        assert_eq!(decision.action, "socialize");
        assert_eq!((decision.dx, decision.dz), (-1.0, 0.0));
    }

    #[test]
    fn death_ends_the_pending_decision() {
        let mut policy = policy("death");
        let sample = observation();
        policy
            .decide_batch(std::slice::from_ref(&sample), &[], &[])
            .unwrap();
        let decisions = policy
            .decide_batch(&[], std::slice::from_ref(&sample.id), &[])
            .unwrap();
        assert!(decisions.is_empty());
    }

    #[test]
    fn low_energy_selects_rest() {
        let policy = policy("rest");
        let mut sample = observation();
        sample.needs.energy = Some(0.9);
        assert_eq!(
            policy
                .resolve(&sample, [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], 4)
                .action,
            "rest"
        );
    }

    #[test]
    fn observation_encoding_includes_needs_and_personality_features() {
        let mut sample = observation();
        sample.needs.safety = Some(0.75);
        let encoded = encode(&sample);

        assert_eq!(encoded.len(), 42);
        assert_eq!(encoded[0], 2.0 / 15.0);
        assert_eq!(encoded[14], 0.0);
        assert_eq!(encoded[15], 0.0);
        assert_eq!(encoded[17], 0.75);
        assert_eq!(encoded[23], 1.0);
        assert_eq!(encoded[24], 0.0);
        assert_eq!(encoded[35], 0.0);
        assert_eq!(encoded[36], 0.0);
        assert_eq!(encoded[37], 0.0);
    }
}
