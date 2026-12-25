# Neural inference protocol v1

Transport: TCP, bound to localhost by default. Encoding: UTF-8 JSON Lines. One request line receives one response line. The plugin opens a short-lived connection per observation batch.

## Decision request

The plugin sends a bounded batch of villager observations. Each observation contains the current light and four directional light samples, nearby hostile count and direction, health, time of day, and the best shelter candidate. A shelter discovered from the villager's home memory is marked with `shelterIsHome`.

## Decision response

The Rust engine returns one neural-network action prediction per villager:

- `observe`
- `seek_light`
- `retreat`

The response includes the selected action probability as confidence. Direction and shelter targeting are resolved from the observation after the network selects the action. The Kotlin controller validates destinations before moving a villager.

## Model file

The engine loads its model from `AV_MODEL_PATH`, defaulting to `models/villager-v1.json` relative to the engine working directory. If no model exists, it writes a versioned bootstrap model. Invalid versions, dimensions, or non-finite weights cause startup to fail instead of silently replacing the model.

The bootstrap weights are a conservative initial policy, not trained weights. Neural inference is implemented; reinforcement learning and reward collection are intentionally out of scope.
