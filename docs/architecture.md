# Architecture

## Runtime boundaries

| Responsibility | Runtime |
| --- | --- |
| Read entities, blocks, light, nearby mobs, and shelter candidates | Bukkit main thread |
| Build observation batches | Bukkit main thread |
| TCP request / response | Kotlin I/O executor |
| Neural inference and agent state | Rust Tokio runtime |
| Validate and execute movement | Bukkit main thread |
| Reward event collection | Kotlin plugin and Rust engine |

The Rust process must never call Bukkit APIs or receive mutable access to the Minecraft world.

## Decision cycle

1. The plugin collects a bounded batch of loaded villagers.
2. Each observation includes the villager UUID, location, health, current light, four directional light samples, nearby hostile count, time of day, and the best nearby shelter candidate.
3. The plugin sends the batch asynchronously to the Rust engine.
4. Rust evaluates each observation with one shared MLP. UUID-keyed agent state remains separate.
5. Rust returns action proposals and a confidence score.
6. The plugin schedules the response on the server thread and validates each proposal.
7. Valid movement is delegated to Paper's pathfinder.
8. When a villager reaches its pending shelter and the plugin verifies that it is still safe, a positive reward event is sent to Rust.

## Shared model and individual identity

All villagers use the same model parameters. UUID-keyed state is stored separately and can later hold needs, memories, relationships, reward history, and individual learning metadata. Personality must be represented as agent input/state rather than by silently creating a different shared model for every villager.

## Learning roadmap

The current network only performs inference. It is deliberately not described as trained or learning.

1. Collect state/action/reward transitions, including shelter-arrival rewards.
2. Persist a bounded replay buffer.
3. Introduce Burn for offline or scheduled model updates.
4. Version model files and support safe reloads.
5. Evaluate behavior against fixed scenarios before enabling updates on live servers.

Reward events are currently accumulated per villager in memory. They do not update neural-network weights yet. Avoid updating shared weights on every villager tick. Batch and validate training updates to prevent unstable behavior.

## Safety model

- Brightness is a risk signal, not an absolute truth.
- Nearby hostile mobs trigger a retreat proposal.
- When a suitable shelter is found, retreat prefers that shelter over a straight-line escape.
- A shelter candidate needs a solid floor and roof, at least two solid surrounding sides, sufficient light, and no nearby hostile mob.
- Candidate destinations are checked for passability and light.
- Unknown or malformed actions are ignored.
- All Bukkit API access stays on the main thread.
