use anyhow::{Context, Result, ensure};
use burn::{
    module::Module,
    nn::{Linear, LinearConfig},
    tensor::{Device, Tensor, TensorData},
};
use std::path::{Path, PathBuf};
use serde::{Deserialize, Serialize};
use tracing::warn;

pub const INPUTS: usize = 38;
pub const HIDDEN: usize = 64;
pub const FEATURES: usize = 32;
pub const ACTIONS: usize = 6;

pub const ACTION_OBSERVE: usize = 0;
pub const ACTION_SEEK_LIGHT: usize = 1;
pub const ACTION_RETREAT: usize = 2;
pub const ACTION_EAT: usize = 3;
pub const ACTION_REST: usize = 4;
pub const ACTION_GATHER_FOOD: usize = 5;

#[derive(Module, Debug)]
pub struct VillagerMlp {
    input: Linear,
    hidden: Linear,
    output: Linear,
    value: Linear,
}

impl VillagerMlp {
    pub fn new(device: &Device) -> Self {
        Self {
            input: LinearConfig::new(INPUTS, HIDDEN).init(device),
            hidden: LinearConfig::new(HIDDEN, FEATURES).init(device),
            output: LinearConfig::new(FEATURES, ACTIONS).init(device),
            value: LinearConfig::new(FEATURES, 1).init(device),
        }
    }

    pub fn forward(&self, input: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        let hidden = self.input.forward(input).tanh();
        let features = self.hidden.forward(hidden).tanh();
        (
            self.output.forward(features.clone()),
            self.value.forward(features),
        )
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Prediction {
    pub probabilities: [f32; ACTIONS],
    pub value: f32,
}

pub struct NeuralNetwork {
    model: VillagerMlp,
    device: Device,
    policy: AdaptivePolicy,
    policy_path: PathBuf,
}

impl NeuralNetwork {
    pub fn load_or_create(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("failed to create model directory {}", parent.display())
            })?;
        }

        let device = Device::flex();
        let model = VillagerMlp::new(&device);
        let model = if path.exists() {
            model
                .try_load_file(path)
                .with_context(|| format!("failed to load Burn model {}", path.display()))?
        } else {
            model
                .save_file(path)
                .with_context(|| format!("failed to initialize Burn model {}", path.display()))?;
            VillagerMlp::new(&device).try_load_file(path)?
        };

        let policy_path = path.with_extension("policy.json");
        let policy = if policy_path.exists() {
            let bytes = std::fs::read(&policy_path)?;
            let policy: AdaptivePolicy = serde_json::from_slice(&bytes)?;
            ensure!(policy.valid(), "invalid adaptive policy");
            policy
        } else {
            AdaptivePolicy::default()
        };
        Ok(Self { model, device, policy, policy_path })
    }

    pub fn learn(&mut self, state: &[f32; INPUTS], action: usize, reward: f32) {
        let Ok(predictions) = self.predict_batch(&[*state]) else { return; };
        if !self.policy.update(state, action, reward, &predictions[0].probabilities) {
            return;
        }
        if let Err(error) = self.save_policy() {
            warn!(%error, "failed to save adaptive policy");
        }
    }

    fn save_policy(&self) -> Result<()> {
        let bytes = serde_json::to_vec(&self.policy)?;
        let temp = self.policy_path.with_extension("policy.tmp");
        std::fs::write(&temp, bytes)?;
        std::fs::rename(temp, &self.policy_path)?;
        Ok(())
    }

    pub fn predict_batch(&self, inputs: &[[f32; INPUTS]]) -> Result<Vec<Prediction>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }

        let values = inputs
            .iter()
            .flat_map(|input| input.iter().copied())
            .collect();
        let data = TensorData::new(values, [inputs.len(), INPUTS]);
        let input = Tensor::<2>::from_data(data, &self.device);
        let (logits, values) = self.model.forward(input);
        let values = values.into_data().try_into_vec::<f32>()?;
        ensure!(
            values.len() == inputs.len() && values.iter().all(|v| v.is_finite()),
            "invalid value estimates"
        );
        let output = logits.into_data().try_into_vec::<f32>()?;

        ensure!(
            output.len() == inputs.len() * ACTIONS,
            "Burn returned an unexpected output tensor shape"
        );

        let (chunks, remainder) = output.as_chunks::<ACTIONS>();
        ensure!(
            remainder.is_empty(),
            "Burn returned an incomplete action row"
        );
        chunks
            .iter()
            .zip(values)
            .enumerate()
            .map(|(index, (chunk, value))| {
                Ok(Prediction {
                    probabilities: self.policy.probabilities(chunk, &inputs[index])?,
                    value,
                })
            })
            .collect()
    }
}

// Trainable residual policy head over the shared Burn model's logits.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct AdaptivePolicy {
    weights: Vec<Vec<f32>>,
    bias: Vec<f32>,
    updates: u64,
}

impl Default for AdaptivePolicy {
    fn default() -> Self {
        Self {
            weights: vec![vec![0.0; INPUTS]; ACTIONS],
            bias: vec![0.0; ACTIONS],
            updates: 0,
        }
    }
}

impl AdaptivePolicy {
    fn valid(&self) -> bool {
        self.weights.len() == ACTIONS
            && self.bias.len() == ACTIONS
            && self.weights.iter().all(|row| row.len() == INPUTS && row.iter().all(|v| v.is_finite()))
            && self.bias.iter().all(|v| v.is_finite())
    }

    fn probabilities(&self, logits: &[f32], state: &[f32; INPUTS]) -> Result<[f32; ACTIONS]> {
        ensure!(logits.len() == ACTIONS, "invalid action logit count");
        let mut adjusted = [0.0; ACTIONS];
        for (i, value) in adjusted.iter_mut().enumerate() {
            *value = logits[i] + self.bias[i]
                + self.weights[i].iter().zip(state).map(|(w, x)| w * x).sum::<f32>();
        }
        softmax(&adjusted)
    }

    fn update(&mut self, state: &[f32; INPUTS], action: usize, reward: f32, probabilities: &[f32; ACTIONS]) -> bool {
        if action >= ACTIONS || !reward.is_finite() || !state.iter().all(|v| v.is_finite()) {
            return false;
        }
        let rate = 0.001 * reward.clamp(-5.0, 5.0);
        for (i, probability) in probabilities.iter().enumerate() {
            let gradient = (if i == action { 1.0 } else { 0.0 }) - probability;
            self.bias[i] += rate * gradient;
            for (weight, input) in self.weights[i].iter_mut().zip(state) {
                *weight += rate * gradient * input;
            }
        }
        self.updates += 1;
        self.updates % 32 == 0
    }
}

fn softmax(logits: &[f32]) -> Result<[f32; ACTIONS]> {
    ensure!(logits.len() == ACTIONS, "invalid action logit count");
    ensure!(
        logits.iter().all(|value| value.is_finite()),
        "model returned non-finite logits"
    );

    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probabilities = [0.0; ACTIONS];
    let mut total = 0.0;

    for (probability, logit) in probabilities.iter_mut().zip(logits) {
        *probability = (*logit - maximum).exp();
        total += *probability;
    }

    ensure!(
        total.is_finite() && total > 0.0,
        "model returned invalid action probabilities"
    );
    for probability in &mut probabilities {
        *probability /= total;
    }

    Ok(probabilities)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "artificial-villager-{name}-{}.bpk",
            std::process::id()
        ))
    }

    #[test]
    fn network_returns_valid_probabilities_for_each_input() {
        let path = model_path("probabilities");
        let network = NeuralNetwork::load_or_create(&path).unwrap();
        let predictions = network
            .predict_batch(&[[0.0; INPUTS], [0.5; INPUTS]])
            .unwrap();

        assert_eq!(predictions.len(), 2);
        for prediction in predictions {
            let probabilities = prediction.probabilities;
            assert!(prediction.value.is_finite());
            assert!((probabilities.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            assert!(
                probabilities
                    .iter()
                    .all(|value| value.is_finite() && *value >= 0.0)
            );
        }

        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn empty_batches_return_without_running_the_model() {
        let path = model_path("empty");
        let network = NeuralNetwork::load_or_create(&path).unwrap();
        assert!(network.predict_batch(&[]).unwrap().is_empty());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn saved_burn_model_can_be_loaded_again() {
        let path = model_path("reload");
        let network = NeuralNetwork::load_or_create(&path).unwrap();
        let input = [[0.25; INPUTS]];
        let expected = network.predict_batch(&input).unwrap();

        let loaded = NeuralNetwork::load_or_create(&path).unwrap();
        let actual = loaded.predict_batch(&input).unwrap();

        assert_eq!(expected, actual);
        std::fs::remove_file(path).unwrap();
    }
}
