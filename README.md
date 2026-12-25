# Artificial Villagers

Autonomous Minecraft villagers powered by a native Rust decision engine.

The Paper plugin and Rust engine are separate processes:

- **Kotlin / Paper:** observes the world and villagers, validates decisions, and performs game actions.
- **Rust:** owns neural policy inference and per-villager agent state.
- **TCP + JSON Lines:** transfers bounded observation batches without blocking the Minecraft server thread.

## Current implementation

This repository is at the Phase 1 foundation stage.

- Paper plugin collects villager observations in bounded batches.
- Observations include local block light, four directional light samples, hostile count and direction, health, and day/night state.
- A Tokio TCP service receives observations and returns action proposals.
- A shared multilayer perceptron evaluates observations.
- Per-villager state is retained independently by UUID.
- Nearby hostile mobs and very low light trigger safety overrides.
- Bukkit world access and movement remain on the main thread.

The current MLP is an inference baseline with deterministic initial weights. **It does not learn yet.** Reward collection, replay storage, model persistence, and Burn-based training are planned follow-up work. No claim of reinforcement learning is made at this stage.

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

Copy the shaded JAR from `build/libs/` into the Paper server's `plugins` directory. Start the Rust engine before enabling the plugin.

By default, the engine listens on `127.0.0.1:47621`. Configure the connection in `plugins/ArtificialVillager/config.yml`.

## Architecture

```text
Paper server (Kotlin)
  ├─ Observation collector (main thread)
  ├─ TCP client (dedicated I/O executor)
  └─ Action validation / execution (main thread)
               │ JSON Lines over TCP
               ▼
Rust engine (Tokio)
  ├─ Shared neural policy
  ├─ Per-villager state
  └─ Safety-aware action proposals
```

See [architecture](docs/architecture.md) and [protocol](docs/protocol.md).

## Safety boundaries

The engine never accesses Bukkit or the Minecraft world directly. Its output is only a proposal. The plugin checks the villager, destination, light level, and confidence before applying movement. Brightness is a risk signal, not a universal definition of danger.
