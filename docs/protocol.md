# Engine protocol v1

Transport: TCP, bound to localhost by default. Encoding: UTF-8 JSON Lines. One request line receives one response line. The initial plugin opens a short-lived connection per batch.

## Decision request

The plugin sends villager observations, including the nearest hostile direction and the best nearby shelter candidate when one is found.

## Decision response

A decision can include `shelterTarget` and `targetDistance`. When a hostile is nearby and a suitable shelter exists, Rust prefers that shelter over blindly moving away from the hostile.

## Reward request

When a villager reaches its pending shelter target and the plugin verifies that the location is still sheltered, the plugin sends:

```json
{
  "type": "reward",
  "id": "00000000-0000-0000-0000-000000000000",
  "reward": 1.0,
  "reason": "reached_safe_shelter"
}
```

The engine responds with `{"type":"reward_recorded"}` and accumulates reward totals and event counts per villager UUID. Reward collection is telemetry for the next learning phase; it does not update neural-network weights yet.
