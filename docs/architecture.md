# Architecture

## Runtime boundaries

| Responsibility | Runtime |
| --- | --- |
| Read entities, blocks, light, nearby mobs, and shelter candidates | Bukkit main thread |
| Remove vanilla villager GoalSelector goals | Bukkit main thread |
| Build observation batches | Bukkit main thread |
| TCP request / response | Kotlin I/O executor |
| Neural inference and model state | Rust Tokio runtime |
| Validate and execute movement | Bukkit main thread |

The Rust process must never call Bukkit APIs or receive mutable access to the Minecraft world.

## Decision cycle

1. The plugin collects a bounded batch of loaded villagers.
2. Each observation includes the villager UUID, location, health, current light, four directional light samples, nearby hostile count, time of day, and the best nearby shelter candidate. A valid `MemoryKey.HOME` location is checked first.
3. The plugin sends the batch asynchronously to the Rust engine.
4. Rust normalizes each observation into a fixed 15-feature vector.
5. A shared multilayer perceptron evaluates each observation and returns probabilities for observe, seek-light, and retreat.
6. The selected action is translated into a direction or shelter target using the same observation.
7. The plugin schedules the response on the server thread and validates each proposal.
8. Valid movement is delegated to Paper's pathfinder.

## Neural network

The initial model is a shared 15-16-3 multilayer perceptron:

- Input: normalized light samples, hostile count and direction, time of day, health, shelter direction/distance/score, and whether the shelter is the villager's home.
- Hidden layer: 16 neurons with tanh activation.
- Output layer: 3 action logits converted to probabilities with softmax.
- Model parameters are shared by all villagers. Individual identity and observations remain separate.
- The initial bootstrap weights encode a conservative starting policy. They are not trained weights and the engine does not update them at runtime.

The model is stored as versioned JSON. `AV_MODEL_PATH` selects its location; the default is `models/villager-v1.json`. Loading validates schema version, tensor dimensions, and finite values. Saving uses a temporary file followed by an atomic rename.

Needs, personality, memory embeddings, social context, and inventory are not yet part of the observation vector because their data collection and state systems have not been implemented. They should be added through a versioned input schema rather than silently changing feature positions.

## Vanilla AI boundary

The plugin removes the villager's registered MobGoals through Paper's Mob Goal API. This removes the vanilla GoalSelector goals while leaving the entity AI tick and Paper Pathfinder available for plugin-directed movement.

This does not fully disable the villager Brain. Brain-driven activities such as schedules, profession behavior, sleeping, and breeding are not all exposed through the stable Bukkit API. Fully replacing those behaviors requires version-specific server internals and a compatible custom navigation implementation; setting the entity AI flag to false would also stop the current Pathfinder-based movement. The current setting is therefore explicitly limited to vanilla MobGoals.

Existing loaded villagers are processed on plugin enable. Newly spawned villagers and villagers in newly loaded chunks are processed by event listeners.

## Safety model

- Brightness is a risk signal, not an absolute truth.
- The network selects an action; the observation resolver supplies movement direction and the best known shelter.
- When a suitable home is found through the villager's `HOME` memory, retreat prefers it over generic shelters and straight-line escape.
- Generic shelter candidates are searched around the villager's current elevation instead of assuming the highest block is a safe indoor position.
- A shelter candidate needs a solid floor and roof, at least two solid surrounding sides, sufficient light, and no nearby hostile mob.
- Candidate destinations are checked for passability and light.
- Unknown or malformed actions are ignored.
- All Bukkit API access stays on the main thread.

Reinforcement learning, reward collection, and online weight updates are intentionally not part of this phase.
