# Neural inference protocol v2

Protocol version: `2`. Every request and response includes the numeric `protocolVersion` field. The engine rejects requests using an unsupported version, and the plugin rejects responses that omit or mismatch the version. A breaking change to request fields, response fields, or action semantics must increment this value.

Transport: TCP, bound to localhost by default. Encoding: UTF-8 JSON Lines. One request line receives one response line. The plugin opens a short-lived connection per observation batch.

## Decision request

The plugin sends a bounded batch of at most 256 villager observations. Each observation contains:

- Villager ID and world position
- Health and day/night state
- Current light and four directional light samples
- Nearby hostile count and normalized direction
- Best shelter direction, distance, score, and whether it is the villager's home

The Kotlin observation schema is serialized in camelCase. Needs are nullable and paired with availability flags in the model input, so unavailable measurements are not mistaken for zero need. Personality traits are persistent per-villager values stored in entity data.

## Decision response

The Rust engine returns one action proposal per villager:

- observe
- seek_light
- retreat

Each response includes the selected action probability as confidence. The policy resolver applies the emergency hostile-mob retreat override and translates the selected action into a direction or shelter target. The Kotlin controller validates destinations before moving a villager.

## Model

The engine uses a Burn 35-64-32-3 multilayer perceptron and batches observations into one forward pass. Burn Flex runs the model on the CPU. The checkpoint is stored in Burnpack format at AV_MODEL_PATH, defaulting to models/villager-v1.bpk.

A missing checkpoint is initialized and saved on startup. The model is currently untrained: there is no reward endpoint, replay buffer, backpropagation, or online weight update in this phase.
