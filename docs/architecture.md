# Architecture

## Runtime boundaries

| Responsibility | Runtime |
| --- | --- |
| Read entities, blocks, light, and nearby mobs | Bukkit main thread |
| Build observation batches | Bukkit main thread |
| TCP request / response | Kotlin I/O executor |
| Neural inference and agent state | Rust Tokio runtime |
| Validate and execute movement | Bukkit main thread |
| Reward collection and model training | Later phase |

The Rust process must never call Bukkit APIs or receive mutable access to the Minecraft world.

## Decision cycle

1. The plugin collects a bounded batch of loaded villagers.
2. Each observation includes the villager UUID, location, health, current light, four directional light samples, nearby hostile count, and time of day.
3. The plugin sends the batch asynchronously to the Rust engine.
4. Rust evaluates each observation with one shared MLP. UUID-keyed agent state remains separate.
5. Rust returns action proposals and a confidence score.
6. The plugin schedules the response on the server thread and validates each proposal.
7. Valid movement is delegated to Paper's pathfinder.

## Shared model and individual identity

All villagers use the same model parameters. UUID-keyed state is stored separately and can later hold needs, memories, relationships, reward history, and individual learning metadata. Personality must be represented as agent input/state rather than by silently creating a different shared model for every villager.

## Learning roadmap

The current network only performs inference. It is deliberately not described as trained or learning.

Next steps:

1. Add explicit reward events from observed outcomes.
2. Store compact state/action/reward transitions.
3. Add a bounded replay buffer and persistence.
4. Introduce Burn for offline or scheduled model updates.
5. Version model files and support safe reloads.
6. Evaluate behavior against fixed scenarios before enabling updates on live servers.

Avoid updating shared weights on every villager tick. Batch and validate training updates to prevent unstable behavior.

## Safety model

- Brightness is a risk signal, not an absolute truth.
- Nearby hostile mobs trigger a retreat proposal.
- Very low light triggers a seek-light proposal.
- Candidate destinations are checked for passability and light.
- Unknown or malformed actions are ignored.
- All Bukkit API access stays on the main thread.
