use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};

pub const INPUTS: usize = 15;
pub const HIDDEN: usize = 16;
pub const ACTIONS: usize = 3;
const MODEL_VERSION: u32 = 1;

#[derive(Debug, Serialize, Deserialize)]
pub struct NeuralNetwork {
    version: u32,
    input_hidden: Vec<f32>,
    hidden_bias: Vec<f32>,
    hidden_output: Vec<f32>,
    output_bias: Vec<f32>,
}

impl NeuralNetwork {
    pub fn load_or_create(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if path.exists() {
            let model: Self = serde_json::from_slice(
                &fs::read(path)
                    .with_context(|| format!("failed to read model {}", path.display()))?,
            )
            .with_context(|| format!("failed to parse model {}", path.display()))?;
            model.validate()?;
            return Ok(model);
        }

        let model = Self::bootstrap();
        model.save(path)?;
        Ok(model)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        self.validate()?;
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create model directory {}", parent.display())
            })?;
        }

        let temporary = temporary_path(path);
        let encoded = serde_json::to_vec_pretty(self)?;
        fs::write(&temporary, encoded)
            .with_context(|| format!("failed to write model {}", temporary.display()))?;
        fs::rename(&temporary, path)
            .with_context(|| format!("failed to replace model {}", path.display()))?;
        Ok(())
    }

    pub fn predict(&self, input: &[f32; INPUTS]) -> [f32; ACTIONS] {
        let mut hidden = [0.0; HIDDEN];
        for (neuron, value) in hidden.iter_mut().enumerate() {
            let offset = neuron * INPUTS;
            let sum = self.input_hidden[offset..offset + INPUTS]
                .iter()
                .zip(input)
                .fold(self.hidden_bias[neuron], |sum, (weight, input)| {
                    sum + weight * input
                });
            *value = sum.tanh();
        }

        let mut logits = [0.0; ACTIONS];
        for (action, value) in logits.iter_mut().enumerate() {
            let offset = action * HIDDEN;
            *value = self.hidden_output[offset..offset + HIDDEN]
                .iter()
                .zip(hidden)
                .fold(self.output_bias[action], |sum, (weight, hidden)| {
                    sum + weight * hidden
                });
        }

        let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.0;
        for value in &mut logits {
            *value = (*value - maximum).exp();
            total += *value;
        }
        for value in &mut logits {
            *value /= total.max(f32::EPSILON);
        }
        logits
    }

    pub(crate) fn bootstrap_for_test() -> Self {
        Self::bootstrap()
    }

    fn bootstrap() -> Self {
        let mut input_hidden = vec![0.0; INPUTS * HIDDEN];
        let hidden_bias = vec![0.0; HIDDEN];
        for index in 0..INPUTS {
            input_hidden[index * INPUTS + index] = 2.0;
        }

        let mut hidden_output = vec![0.0; ACTIONS * HIDDEN];
        let mut output_bias = vec![0.0; ACTIONS];

        // Bootstrap weights provide a conservative starting policy, not trained weights.
        // Input order: current/N/E/S/W light, hostiles, threat X/Z, night, health,
        // shelter X/Z, shelter distance, shelter score, shelter-is-home.
        hidden_output[5] = -5.0;
        hidden_output[0] = 1.8;
        output_bias[0] = 0.35;

        hidden_output[HIDDEN] = -1.5;
        for direction in 1..=4 {
            hidden_output[HIDDEN + direction] = 1.2;
        }
        hidden_output[HIDDEN + 5] = -4.0;
        output_bias[1] = 0.2;

        hidden_output[2 * HIDDEN + 5] = 9.0;
        hidden_output[2 * HIDDEN + 9] = -0.6;
        hidden_output[2 * HIDDEN + 13] = 0.5;
        hidden_output[2 * HIDDEN + 14] = 0.8;
        output_bias[2] = -1.0;

        Self {
            version: MODEL_VERSION,
            input_hidden,
            hidden_bias,
            hidden_output,
            output_bias,
        }
    }

    fn validate(&self) -> Result<()> {
        if self.version != MODEL_VERSION {
            bail!("unsupported neural model version: {}", self.version);
        }
        if self.input_hidden.len() != INPUTS * HIDDEN
            || self.hidden_bias.len() != HIDDEN
            || self.hidden_output.len() != ACTIONS * HIDDEN
            || self.output_bias.len() != ACTIONS
        {
            bail!("neural model dimensions do not match schema v{MODEL_VERSION}");
        }
        if self
            .input_hidden
            .iter()
            .chain(&self.hidden_bias)
            .chain(&self.hidden_output)
            .chain(&self.output_bias)
            .any(|weight| !weight.is_finite())
        {
            bail!("neural model contains non-finite weights");
        }
        Ok(())
    }
}

fn temporary_path(path: &Path) -> PathBuf {
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(format!(".{}.tmp", std::process::id()));
    PathBuf::from(temporary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bootstrap_network_returns_valid_probabilities() {
        let model = NeuralNetwork::bootstrap();
        let probabilities = model.predict(&[0.0; INPUTS]);
        assert!((probabilities.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(
            probabilities
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0)
        );
    }

    #[test]
    fn model_is_saved_and_loaded_without_changing_predictions() {
        let path = std::env::temp_dir().join(format!(
            "artificial-villager-model-{}-{}.json",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        let model = NeuralNetwork::bootstrap();
        model.save(&path).unwrap();
        let loaded = NeuralNetwork::load_or_create(&path).unwrap();
        let input = [0.25; INPUTS];
        assert_eq!(model.predict(&input), loaded.predict(&input));
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn invalid_dimensions_are_rejected() {
        let mut model = NeuralNetwork::bootstrap();
        model.output_bias.pop();
        assert!(model.validate().is_err());
    }
}
