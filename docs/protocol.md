# Neural inference protocol v6

Protocol version: `6`. Every request and response includes the numeric `protocolVersion` field. The engine rejects unsupported versions, and the plugin rejects mismatched versions.

Transport: TCP on localhost by default. Encoding: UTF-8 JSON Lines. One request line receives one response line. The plugin opens a short-lived connection per observation batch.

## Decision request

Each observation contains villager identity and position, health, day/night state, local and directional light, nearby hostile count and direction, best shelter direction and distance, food inventory availability, nearest mature crop availability and direction, measured needs, and persistent personality traits.

Nullable needs are paired with availability flags in the model input so unknown values are not confused with zero.

The request also carries `deaths`, the UUIDs of villagers that died or transformed since the last request. Their pending decision ends the episode with a reward of -5.

Observations include the direction and distance of the nearest villager within 16 blocks for `socialize`.

The request also carries `failures`, the UUIDs of villagers whose last decision could not be executed (missing food, unsafe destination or no path). The pending transition gets an extra reward of -0.25.

## Decision response

The engine samples one proposal per villager from the policy distribution: `observe`, `seek_light`, `retreat`, `eat`, `rest`, `gather_food`, or `socialize`.

Each decision includes `actionIndex`, `logProbability`, and `valueEstimate`. These describe the sampled proposal before execution validation. If the proposal is rejected, the executed action can be `observe` while the original index and log probability remain unchanged.

The resolver validates whether a proposed action is currently executable and derives its target direction from the observation. The Kotlin controller performs a second validation before interacting with the world.

## Model

Burn evaluates a shared 42-64-32 network with a seven-logit actor head and a scalar critic head on the CPU. The checkpoint uses Burnpack format and defaults to `models/villager-v7.bpk`.

The engine collects rewards between consecutive observations and updates the network online with actor-critic training.
