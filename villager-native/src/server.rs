use crate::model::{Decision, EngineRequest, EngineResponse, SharedPolicy};
use anyhow::{Result, bail};
use std::{sync::Arc, time::Duration};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    net::{TcpListener, TcpStream},
    sync::Mutex,
    time::timeout,
};
use tracing::{info, warn};

pub async fn run(address: &str, policy: Arc<Mutex<SharedPolicy>>) -> Result<()> {
    let listener = TcpListener::bind(address).await?;
    info!(%address, "AI engine listening");

    loop {
        let (stream, peer) = listener.accept().await?;
        let policy = Arc::clone(&policy);
        tokio::spawn(async move {
            info!(%peer, "plugin connected to AI engine");
            if let Err(error) = handle(stream, policy).await {
                warn!(%peer, %error, "client connection failed");
            }
            info!(%peer, "plugin disconnected from AI engine");
        });
    }
}

async fn handle(stream: TcpStream, policy: Arc<Mutex<SharedPolicy>>) -> Result<()> {
    let (read_half, mut write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut line = String::new();

    loop {
        line.clear();
        let read = timeout(Duration::from_secs(5), reader.read_line(&mut line)).await??;
        if read == 0 {
            return Ok(());
        }

        let request: EngineRequest = serde_json::from_str(&line)?;
        let response = match request.kind.as_str() {
            "decide" => {
                let mut policy = policy.lock().await;
                let decisions: Vec<Decision> = request
                    .villagers
                    .iter()
                    .map(|observation| policy.decide(observation))
                    .collect();
                info!(
                    villagers = request.villagers.len(),
                    decisions = decisions.len(),
                    "processed villager decision batch"
                );
                EngineResponse::decisions(decisions)
            }
            "reward" => {
                let id = request.id.as_deref().unwrap_or_default();
                let reward = request.reward.unwrap_or_default();
                if id.is_empty() || !reward.is_finite() {
                    bail!("reward request requires a villager id and finite reward");
                }
                let (total, events) = policy.lock().await.record_reward(id, reward);
                info!(
                    villager = %id,
                    reward,
                    total_reward = total,
                    reward_events = events,
                    reason = request.reason.as_deref().unwrap_or("unspecified"),
                    "recorded villager reward"
                );
                EngineResponse::reward_recorded()
            }
            other => EngineResponse::error(format!("unknown request type: {other}")),
        };

        let mut encoded = serde_json::to_vec(&response)?;
        encoded.push(b'\n');
        write_half.write_all(&encoded).await?;
        write_half.flush().await?;
    }
}
