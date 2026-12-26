use anyhow::{Context, Result, ensure};
use burn::{
    module::Module,
    nn::{Linear, LinearConfig},
    optim::{AdamConfig, GradientsParams, ModuleOptimizer},
    tensor::{Device, Int, Tensor, TensorData, activation::log_softmax},
};
use serde::Serialize;
use std::{
    fs::OpenOptions,
    io::Write,
    path::{Path, PathBuf},
};
use tracing::{debug, warn};

pub const INPUTS: usize = 42;
pub const HIDDEN: usize = 64;
pub const FEATURES: usize = 32;
pub const ACTIONS: usize = 7;

pub const ACTION_OBSERVE: usize = 0;
pub const ACTION_SEEK_LIGHT: usize = 1;
pub const ACTION_RETREAT: usize = 2;
pub const ACTION_EAT: usize = 3;
pub const ACTION_REST: usize = 4;
pub const ACTION_GATHER_FOOD: usize = 5;
pub const ACTION_SOCIALIZE: usize = 6;

pub const DARK_LIGHT_THRESHOLD: u8 = 3;
pub const MINIMUM_LIGHT_GAIN: u8 = 2;
pub const SOCIAL_DISTANCE: f32 = 2.5;

const MASKED_LOGIT: f32 = -1e9;
const TRAIN_BATCH: usize = 32;
const LEARNING_RATE: f64 = 3e-4;
const DISCOUNT: f32 = 0.99;
const VALUE_COEFFICIENT: f32 = 0.5;
const ENTROPY_COEFFICIENT: f32 = 0.01;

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

#[derive(Debug, Clone)]
pub struct Experience {
    pub state: [f32; INPUTS],
    pub action: usize,
    pub reward: f32,
    pub next_state: [f32; INPUTS],
    pub done: bool,
    pub failed: bool,
}

impl Experience {
    fn valid(&self) -> bool {
        self.action < ACTIONS
            && self.reward.is_finite()
            && self
                .state
                .iter()
                .chain(&self.next_state)
                .all(|v| v.is_finite())
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct Metrics {
    transitions: usize,
    deaths: usize,
    failures: usize,
    mean_reward: f32,
    mean_light: f32,
    action_counts: [usize; ACTIONS],
    action_mean_rewards: [f32; ACTIONS],
    actor_loss: f32,
    critic_loss: f32,
    entropy: f32,
}

pub struct NeuralNetwork {
    model: VillagerMlp,
    optimizer: ModuleOptimizer,
    device: Device,
    path: PathBuf,
    experiences: Vec<Experience>,
}

impl NeuralNetwork {
    pub fn load_or_create(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("failed to create model directory {}", parent.display())
            })?;
        }

        let device = Device::flex();
        let model = VillagerMlp::new(&device.clone().autodiff());
        let exists = path.exists();
        let model = if exists {
            model
                .try_load_file(&path)
                .with_context(|| format!("failed to load Burn model {}", path.display()))?
        } else {
            model
        };

        let optimizer = AdamConfig::new().init();
        let optimizer_path = path.with_extension("optim.bpk");
        let optimizer = if exists && optimizer_path.exists() {
            optimizer
                .load(&optimizer_path)
                .with_context(|| format!("failed to load optimizer {}", optimizer_path.display()))?
        } else {
            optimizer
        };

        let network = Self {
            model,
            optimizer,
            device,
            path,
            experiences: Vec::new(),
        };
        if !exists {
            network.save()?;
        }
        Ok(network)
    }

    pub fn learn(&mut self, experiences: impl IntoIterator<Item = Experience>) -> Result<()> {
        self.experiences
            .extend(experiences.into_iter().filter(Experience::valid));
        if self.experiences.len() < TRAIN_BATCH {
            return Ok(());
        }

        let batch = std::mem::take(&mut self.experiences);
        let metrics = self.train(&batch)?;
        if let Err(error) = self.append_metrics(&metrics) {
            warn!(%error, "failed to save training metrics");
        }
        if let Err(error) = self.save() {
            warn!(%error, "failed to save trained model");
        }
        Ok(())
    }

    fn train(&mut self, batch: &[Experience]) -> Result<Metrics> {
        let next_states = batch.iter().map(|e| e.next_state).collect::<Vec<_>>();
        let targets = self
            .predict_batch(&next_states)?
            .iter()
            .zip(batch)
            .map(|(next, e)| {
                if e.done {
                    return e.reward;
                }
                e.reward + DISCOUNT * next.value
            })
            .collect::<Vec<_>>();

        let device = self.device.clone().autodiff();
        let size = batch.len();
        let states = batch.iter().flat_map(|e| e.state).collect::<Vec<_>>();
        let actions = batch.iter().map(|e| e.action as i64).collect::<Vec<_>>();
        let biases = batch
            .iter()
            .flat_map(|e| action_bias(&e.state))
            .collect::<Vec<_>>();
        let biases = Tensor::<2>::from_data(TensorData::new(biases, [size, ACTIONS]), &device);
        let states = Tensor::<2>::from_data(TensorData::new(states, [size, INPUTS]), &device);
        let actions = Tensor::<2, Int>::from_data(TensorData::new(actions, [size, 1]), &device);
        let targets = Tensor::<2>::from_data(TensorData::new(targets, [size, 1]), &device);

        let (logits, values) = self.model.forward(states);
        let log_probabilities = log_softmax(logits + biases, 1);
        let advantages = targets - values;
        let actor_loss = (log_probabilities.clone().gather(1, actions)
            * advantages.clone().detach())
        .mean()
        .neg();
        let critic_loss = advantages.powf_scalar(2.0).mean();
        let entropy = (log_probabilities.clone().exp() * log_probabilities)
            .sum_dim(1)
            .mean()
            .neg();
        let mut action_counts = [0; ACTIONS];
        let mut action_mean_rewards = [0.0; ACTIONS];
        for experience in batch {
            action_counts[experience.action] += 1;
            action_mean_rewards[experience.action] += experience.reward;
        }
        for (reward, count) in action_mean_rewards.iter_mut().zip(action_counts) {
            *reward /= count.max(1) as f32;
        }
        let metrics = Metrics {
            transitions: size,
            deaths: batch.iter().filter(|e| e.done).count(),
            failures: batch.iter().filter(|e| e.failed).count(),
            mean_reward: batch.iter().map(|e| e.reward).sum::<f32>() / size as f32,
            mean_light: batch.iter().map(|e| e.state[0] * 15.0).sum::<f32>() / size as f32,
            action_counts,
            action_mean_rewards,
            actor_loss: scalar(actor_loss.clone())?,
            critic_loss: scalar(critic_loss.clone())?,
            entropy: scalar(entropy.clone())?,
        };
        let loss = actor_loss + critic_loss * VALUE_COEFFICIENT - entropy * ENTROPY_COEFFICIENT;

        let gradients = GradientsParams::from_grads(loss.backward(), &self.model);
        self.model = self
            .optimizer
            .step(LEARNING_RATE, self.model.clone(), gradients);
        debug!(size, "trained actor-critic batch");
        Ok(metrics)
    }

    fn append_metrics(&self, metrics: &Metrics) -> Result<()> {
        let mut line = serde_json::to_vec(metrics)?;
        line.push(b'\n');
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.path.with_extension("metrics.jsonl"))?
            .write_all(&line)?;
        Ok(())
    }

    fn save(&self) -> Result<()> {
        let temp = self.path.with_extension("tmp.bpk");
        if temp.exists() {
            std::fs::remove_file(&temp)?;
        }
        self.model
            .valid()
            .save_file(&temp)
            .with_context(|| format!("failed to save Burn model {}", temp.display()))?;
        std::fs::rename(&temp, &self.path)?;

        let temp = self.path.with_extension("optim.tmp.bpk");
        if temp.exists() {
            std::fs::remove_file(&temp)?;
        }
        self.optimizer
            .save(&temp)
            .context("failed to save optimizer")?;
        std::fs::rename(&temp, self.path.with_extension("optim.bpk"))?;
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
        let (logits, values) = self.model.valid().forward(input);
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
            .zip(inputs)
            .map(|((chunk, value), input)| {
                let masked = chunk
                    .iter()
                    .zip(action_bias(input))
                    .map(|(logit, bias)| logit + bias)
                    .collect::<Vec<_>>();
                Ok(Prediction {
                    probabilities: softmax(&masked)?,
                    value,
                })
            })
            .collect()
    }
}

fn scalar<const D: usize>(tensor: Tensor<D>) -> Result<f32> {
    let values = tensor.into_data().try_into_vec::<f32>()?;
    values.first().copied().context("empty loss tensor")
}

fn action_bias(state: &[f32; INPUTS]) -> [f32; ACTIONS] {
    let light = (state[0] * 15.0).round() as u8;
    let brightest = state[1..5].iter().copied().fold(0.0, f32::max);
    let brightest = (brightest * 15.0).round() as u8;
    let distance = (state[39].powi(2) + state[40].powi(2)).sqrt() * 16.0;
    let mut valid = [true; ACTIONS];
    valid[ACTION_SEEK_LIGHT] =
        light <= DARK_LIGHT_THRESHOLD && brightest >= light + MINIMUM_LIGHT_GAIN;
    valid[ACTION_RETREAT] = state[5] > 0.5;
    valid[ACTION_EAT] = state[41] > 0.5;
    valid[ACTION_GATHER_FOOD] = state[35] > 0.5;
    valid[ACTION_SOCIALIZE] = state[38] > 0.5 && distance > SOCIAL_DISTANCE;
    valid.map(|valid| if valid { 0.0 } else { MASKED_LOGIT })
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

    #[test]
    fn unavailable_actions_have_no_probability() {
        let path = model_path("mask");
        let network = NeuralNetwork::load_or_create(&path).unwrap();
        let probabilities = network
            .predict_batch(&[[0.0; INPUTS]])
            .unwrap()
            .remove(0)
            .probabilities;
        for (action, probability) in probabilities.iter().enumerate() {
            let available = action == ACTION_OBSERVE || action == ACTION_REST;
            assert_eq!(*probability > 0.0, available);
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn training_reinforces_rewarded_action_and_persists() {
        let path = model_path("training");
        let mut network = NeuralNetwork::load_or_create(&path).unwrap();
        let state = [0.5; INPUTS];
        let before = network.predict_batch(&[state]).unwrap().remove(0);
        let experience = Experience {
            state,
            action: ACTION_REST,
            reward: 5.0,
            next_state: [0.0; INPUTS],
            done: false,
            failed: false,
        };
        for _ in 0..10 {
            network
                .learn(vec![experience.clone(); TRAIN_BATCH])
                .unwrap();
        }
        let after = network.predict_batch(&[state]).unwrap().remove(0);
        assert!(after.probabilities[ACTION_REST] > before.probabilities[ACTION_REST]);
        assert!(after.value > before.value);

        let mut loaded = NeuralNetwork::load_or_create(&path).unwrap();
        assert_eq!(loaded.predict_batch(&[state]).unwrap().remove(0), after);

        let batch = vec![experience; TRAIN_BATCH];
        network.learn(batch.clone()).unwrap();
        loaded.learn(batch).unwrap();
        let expected = network.predict_batch(&[state]).unwrap().remove(0);
        let actual = loaded.predict_batch(&[state]).unwrap().remove(0);
        assert!((expected.value - actual.value).abs() < 1e-3);
        for (expected, actual) in expected.probabilities.iter().zip(actual.probabilities) {
            assert!((expected - actual).abs() < 1e-3);
        }
        let metrics = std::fs::read_to_string(path.with_extension("metrics.jsonl")).unwrap();
        let last: serde_json::Value =
            serde_json::from_str(metrics.lines().last().unwrap()).unwrap();
        assert_eq!(last["transitions"], TRAIN_BATCH);
        assert_eq!(last["actionCounts"][ACTION_REST], TRAIN_BATCH);
        std::fs::remove_file(path.with_extension("metrics.jsonl")).unwrap();
        std::fs::remove_file(path.with_extension("optim.bpk")).unwrap();
        std::fs::remove_file(path).unwrap();
    }
}
