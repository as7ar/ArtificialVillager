use crate::model::{EngineRequest, EngineResponse, PROTOCOL_VERSION, SharedPolicy};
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
        let response = if request.protocol_version != PROTOCOL_VERSION {
            EngineResponse::error(format!(
                "unsupported protocol version: {}; expected {}",
                request.protocol_version, PROTOCOL_VERSION
            ))
        } else {
            match request.kind.as_str() {
                "decide" => {
                    if request.villagers.len() > 256 {
                        bail!("decision batch exceeds maximum size of 256 villagers");
                    }
                    let policy = policy.lock().await;
                    let decisions = policy.decide_batch(&request.villagers)?;
                    info!(
                        villagers = request.villagers.len(),
                        decisions = decisions.len(),
                        "processed Burn inference batch"
                    );
                    EngineResponse::decisions(decisions)
                }
                other => EngineResponse::error(format!("unknown request type: {other}")),
            }
        };

        let mut encoded = serde_json::to_vec(&response)?;
        encoded.push(b'\n');
        write_half.write_all(&encoded).await?;
        write_half.flush().await?;
    }
}
