# Engine protocol v1

Transport: TCP, bound to localhost by default. Encoding: UTF-8 JSON Lines. One request line receives one response line. The initial plugin opens a short-lived connection per batch.

## Request

```json
{
  "type": "decide",
  "villagers": [
    {
      "id": "00000000-0000-0000-0000-000000000000",
      "world": "world",
      "x": 0.5,
      "y": 64.0,
      "z": 0.5,
      "health": 20.0,
      "currentLight": 12,
      "northLight": 15,
      "eastLight": 11,
      "southLight": 8,
      "westLight": 9,
      "nearbyHostiles": 1,
      "threatDx": -1.0,
      "threatDz": 0.0,
      "isNight": false
    }
  ]
}
```

## Response

```json
{
  "type": "decisions",
  "decisions": [
    {
      "id": "00000000-0000-0000-0000-000000000000",
      "action": "retreat",
      "confidence": 0.7,
      "dx": -1.0,
      "dz": 0.0,
      "reason": "hostile detected nearby"
    }
  ]
}
```

Supported proposal names: `observe`, `seek_light`, `retreat`, and `explore`. The plugin treats output as untrusted input and independently validates it before moving an entity.
