# Artificial Villagers

Autonomous Minecraft villagers powered by a native Rust decision engine.

The Paper plugin and Rust engine are separate processes:

- **Kotlin / Paper:** observes the world and villagers, validates decisions, and performs game actions.
- **Rust:** owns the shared Burn neural network and performs batched inference.
- **TCP + JSON Lines:** transfers bounded observation batches without blocking the Minecraft server thread.

## Current implementation

This repository is at the Phase 1 foundation stage.

- Paper plugin collects villager observations in bounded batches.
- Observations include local block light, four directional light samples, hostile count and direction, health, day/night state, a candidate shelter, a measured safety urgency, and eight persistent personality traits.
- A Tokio TCP service receives observations and returns action proposals.
- Burn evaluates observations with a shared 42-64-32 network, a seven-action actor head and a scalar critic head. Actions are sampled from the policy distribution.
- The model is persisted as a Burnpack checkpoint and loaded on engine startup.
- Bukkit world access and movement remain on the main thread.

The engine trains the whole shared network online with a one-step advantage actor-critic (Adam, batches of at least 32 transitions) and saves the checkpoint after every update. Each update appends one line of training metrics next to the checkpoint (`*.metrics.jsonl`). Set `AV_LIGHT_REWARD=delta` to reward changes in light instead of the default light threshold. Hunger, energy, safety, social, wealth, and comfort are deficit values where lower is better. Personality values are stable per-villager parameters, not learned traits.

## Requirements

- Java 25
- Gradle 9.9.4
- Rust stable
- Paper 26.4.1

## Build

Build the plugin:

```sh
gradle build
```

Build and run the Rust engine:

```sh
cd villager-native
cargo run --release
```

Copy the shaded JAR from build/libs/ into the Paper server's plugins directory. Start the Rust engine before enabling the plugin.

By default, the engine listens on 127.0.0.1:47621. Configure the connection in plugins/ArtificialVillager/config.yml.

The model checkpoint defaults to villager-native/models/villager-v7.bpk. Override it with the AV_MODEL_PATH environment variable.

## Architecture

```text
Paper server (Kotlin)
  ├─ Observation collector (main thread)
  ├─ TCP client (dedicated I/O executor)
  └─ Action validation / execution (main thread)
               │ JSON Lines over TCP
               ▼
Rust engine (Tokio)
  ├─ Shared Burn actor-critic network
  ├─ Batched inference
  └─ Safety-aware action proposals
```

See architecture and protocol documentation in docs/.

## Safety boundaries

The engine never accesses Bukkit or the Minecraft world directly. Its output is only a proposal. The plugin checks the villager, destination, light level, and confidence before applying movement. Brightness is a risk signal, not a universal definition of danger.
