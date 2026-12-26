# Architecture

## Runtime boundaries

| Responsibility | Runtime |
| --- | --- |
| Read entities, blocks, light, nearby mobs, and shelter candidates | Bukkit main thread |
| Remove vanilla villager GoalSelector goals | Bukkit main thread |
| Build observation batches | Bukkit main thread |
| TCP request / response | Kotlin I/O executor |
| Burn neural inference | Rust Tokio runtime |
| Validate and execute movement | Bukkit main thread |

The Rust process must never call Bukkit APIs or receive mutable access to the Minecraft world.

## Decision cycle

1. The plugin collects a bounded batch of loaded villagers.
2. Each observation includes the villager UUID, location, health, current light, four directional light samples, nearby hostile count and direction, time of day, and the best nearby shelter candidate. A valid HOME memory location is checked first.
3. The plugin sends the batch to the Rust engine over TCP with protocol version `6`; the engine rejects unsupported versions before inference.
4. Rust normalizes each observation into a fixed 42-feature vector.
5. Burn evaluates the entire batch with a shared multilayer perceptron.
6. The model returns probabilities for observe, seek-light, retreat, eat, rest, gather-food, and socialize.
7. The policy resolver translates the network's selected action into a direction or shelter target. It rejects proposals that cannot currently be executed, but it does not replace the network's action choice with hunger/energy thresholds or an unconditional hostile-mob override.
8. The plugin schedules the response on the server thread and validates each proposal.
9. Valid movement is delegated to Paper's pathfinder.

## Neural network

The inference model is a shared Burn 42-64-32 multilayer perceptron with a seven-action actor head and a scalar critic head:

- Input: the original 15 environment features, six nullable needs with six availability flags, and eight persistent personality traits.
- Hidden layers: 64 and 32 neurons, each using tanh activation.
- Output layer: 6 logits, converted to probabilities with numerically stable softmax.
- Backend: Burn Flex, a portable pure-Rust CPU backend. The model implementation is backend-generic so a training backend can reuse the same architecture.
- Model parameters are shared by all villagers. Each observation remains independent.
- Inference is batched, with one tensor forward pass per decision batch.

The model is stored as a Burnpack .bpk checkpoint. AV_MODEL_PATH selects its location; the default is models/villager-v7.bpk. If no checkpoint exists, the engine initializes and saves a new model. Existing checkpoints are loaded with shape validation by Burn.

The resolver only validates whether the selected action has the required context and calculates a target direction. Kotlin independently rejects unsafe or impossible movement destinations.

Needs are deficit values where lower is better. Wealth is derived from the number of inventory items and comfort from roof cover and light. Personality traits are initialized deterministically from the villager UUID and persisted in the entity data container.

## Learning

The reward for a decision is computed when the same villager is observed again within 60 seconds. Once at least 32 transitions are collected, the engine runs one advantage actor-critic update with a discount of 0.99 and an entropy bonus, then saves the checkpoint. Optimizer state is saved next to the checkpoint.

Each update appends a JSON line to `*.metrics.jsonl` with the transition and death counts, mean reward, mean light, per-action counts and mean rewards (in action index order), losses and entropy. Mean reward is not comparable between light reward modes; compare deaths and mean light instead.

The minimum destination light level does not apply to retreat. A villager that dies or transforms ends its episode with a reward of -5. When there are more villagers than the batch limit, they are processed in rotation.

Actions that cannot currently be executed are masked out of the policy distribution, both when sampling and when training. Food availability is part of the model input.

## Simulation

`cargo run --release --example simulate -- 3000` trains a fresh policy in a simplified headless world and prints deaths and needs for each tenth of the run. Add `--random` for a random-action baseline. It checks that learning works; its numbers do not predict behavior on a real server.

## Vanilla AI boundary

The plugin removes the villager's registered MobGoals through Paper's Mob Goal API. This removes the vanilla GoalSelector goals while leaving the entity AI tick and Paper Pathfinder available for plugin-directed movement.

This does not fully disable the villager Brain. Brain-driven activities such as schedules, profession behavior, sleeping, and breeding are not all exposed through the stable Bukkit API. Fully replacing those behaviors requires version-specific server internals and a compatible custom navigation implementation; setting the entity AI flag to false would also stop the current Pathfinder-based movement. The current setting is therefore explicitly limited to vanilla MobGoals.

Existing loaded villagers are processed on plugin enable. Newly spawned villagers and villagers in newly loaded chunks are processed by event listeners.

## Safety model

- Brightness is a risk signal, not an absolute truth.
- The neural network proposes an action; the safety resolver supplies movement direction and the best known shelter.
- When a suitable home is found through the villager's HOME memory, retreat prefers it over generic shelters and straight-line escape.
- Generic shelter candidates are searched around the villager's current elevation instead of assuming the highest block is a safe indoor position.
- A shelter candidate needs a solid floor and roof, at least two solid surrounding sides, sufficient light, and no nearby hostile mob.
- Candidate destinations are checked for passability and light.
- Unknown or malformed actions are ignored.
- All Bukkit API access stays on the main thread.
