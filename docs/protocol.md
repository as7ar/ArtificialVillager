# Neural inference protocol v3

Protocol version: `3`. Every request and response includes the numeric `protocolVersion` field. The engine rejects unsupported versions, and the plugin rejects responses that omit or mismatch the version.

Transport: TCP on localhost by default. Encoding: UTF-8 JSON Lines. One request line receives one response line. The plugin opens a short-lived connection per observation batch.

## Decision request

Each observation contains villager identity and position, health, day/night state, local and directional light, nearby hostile count and direction, best shelter direction and distance, food inventory availability, nearest mature crop availability and direction, measured needs, and persistent personality traits.

The Kotlin schema uses camelCase. Nullable needs are paired with availability flags in the model input so unknown values are not confused with zero.

## Decision response

The engine returns one proposal per villager: `observe`, `seek_light`, `retreat`, `eat`, `rest`, or `gather_food`.

Hostile-mob retreat has highest priority. Hunger selects eating when food is carried, or gathering when a mature crop is nearby. The Kotlin controller validates movement destinations and harvests crops only when the villager reaches them.

## Model

Burn evaluates a shared 38-64-32-6 multilayer perceptron on the CPU. The checkpoint uses Burnpack format and defaults to `models/villager-v4.bpk`.

The model is initialized but untrained. Need thresholds and emergency overrides are deterministic rules, not learned behavior. There is still no reward endpoint, replay buffer, backpropagation, or online weight update.
