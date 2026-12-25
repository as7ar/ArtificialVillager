# Neural inference protocol v3

Protocol version: `3`. Every request and response includes the numeric `protocolVersion` field. The engine rejects unsupported versions, and the plugin rejects responses that omit or mismatch the version.

Transport: TCP on localhost by default. Encoding: UTF-8 JSON Lines. One request line receives one response line. The plugin opens a short-lived connection per observation batch.

## Decision request

Each observation contains villager identity and position, health, day/night state, local and directional light, nearby hostile count and direction, best shelter direction and distance, food inventory availability, nearest mature crop availability and direction, measured needs, and persistent personality traits.

The Kotlin schema uses camelCase. Nullable needs are paired with availability flags in the model input so unknown values are not confused with zero.

## Decision response

The engine returns one proposal per villager: `observe`, `seek_light`, `retreat`, `eat`, `rest`, or `gather_food`.

The neural network selects the action with the highest output probability. The policy resolver no longer selects actions from hunger or energy thresholds and does not force retreat merely because a hostile was observed. It only validates whether a proposed action is currently executable and derives its target direction from the observation. The Kotlin controller performs a second validation before interacting with the world.

## Model

Burn evaluates a shared 38-64-32-6 multilayer perceptron on the CPU. The checkpoint uses Burnpack format and defaults to `models/villager-v4.bpk`.

The model is still initialized but untrained. This change makes the neural network the actual action selector, but it does not magically create learned behavior: there is still no reward endpoint, replay buffer, backpropagation, or online weight update. Until training is implemented and a trained checkpoint is supplied, its decisions are not reliable learned behavior.
