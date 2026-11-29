# Tier 0 — ESP32 presence & light sensor

| File | Purpose |
|---|---|
| `edgesight_sensor/edgesight_sensor.ino` | Arduino sketch: PIR (GPIO 27) + LDR (GPIO 34) → MQTT `edgesight/<site>/tier0`, light-sleep between samples, wakes on PIR |
| `diagram.json`, `libraries.txt` | Wokwi circuit (ESP32 DevKit-C v4, PIR, photoresistor module) |
| `sim_sensor.py` | Python stub emitting the **identical** JSON so the demo never depends on Wokwi |

Run on Wokwi: new ESP32 project → paste the sketch, `diagram.json`, `libraries.txt` → start the
[Wokwi IoT Gateway](https://docs.wokwi.com/guides/esp32-wifi#the-private-gateway) on the laptop so
`host.wokwi.internal` reaches the local Mosquitto → set `MQTT_PASS` to `MQTT_PASS_SENSOR` from `.env`
(Phase C enables auth) → click the PIR to trigger motion, drag the LDR slider to change light.

Stub: `python -m tier0_esp32.sim_sensor --site site_a --pattern demo|sparse|always|never`.

Message: `{"site_id":"site_a","ts":1764400000.0,"motion":true,"light":512.0,"device":"esp32"}`
