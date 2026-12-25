use anyhow::Result;
use std::{env, sync::Arc};
use tokio::sync::Mutex;
use tracing::info;
use villager_native::{model::SharedPolicy, neural::NeuralNetwork, server};

#[tokio::main]
async fn main() -> Result<()> {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));

    tracing_subscriber::fmt().with_env_filter(filter).init();

    let address = env::var("AV_ENGINE_ADDRESS").unwrap_or_else(|_| "127.0.0.1:47621".into());
    let model_path = env::var("AV_MODEL_PATH")
        .unwrap_or_else(|_| "models/villager-v1.bpk".into());
    let network = NeuralNetwork::load_or_create(&model_path)?;
    let policy = Arc::new(Mutex::new(SharedPolicy::new(network)));

    info!(%address, %model_path, "Artificial Villager Burn inference engine starting");
    server::run(&address, policy).await
}
