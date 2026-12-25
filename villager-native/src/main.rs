use anyhow::Result;
use std::{env, sync::Arc};
use tokio::sync::Mutex;
use tracing::info;
use villager_native::{model::SharedPolicy, server};

#[tokio::main]
async fn main() -> Result<()> {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));

    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .init();

    let address = env::var("AV_ENGINE_ADDRESS").unwrap_or_else(|_| "127.0.0.1:47621".into());
    let policy = Arc::new(Mutex::new(SharedPolicy::new()));
    info!(%address, "Artificial Villager native engine starting");

    server::run(&address, policy).await
}
