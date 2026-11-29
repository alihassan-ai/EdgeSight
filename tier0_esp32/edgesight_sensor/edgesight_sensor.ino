/*
 * EdgeSight Tier 0 — ESP32 presence/light sensor (PIR + LDR) -> MQTT.
 *
 * Publishes to  edgesight/<SITE_ID>/tier0  every PUBLISH_MS and immediately on motion edges:
 *   {"site_id":"site_a","ts":1764400000.0,"motion":true,"light":512.0,"device":"esp32"}
 * (identical schema to tier0_esp32/sim_sensor.py, validated by the fog).
 *
 * The billboard node (Tier 1) uses `motion` for duty cycling: no motion for N s -> pause detection
 * and dim the screen; motion -> resume. The ESP32 itself light-sleeps between samples and wakes on
 * the PIR interrupt (GPIO 27, ext0) so the MCU tier is also duty-cycled.
 *
 * Wokwi: open diagram.json at https://wokwi.com (ESP32 project), add library "PubSubClient".
 * Broker: with the Wokwi IoT Gateway running on the laptop use MQTT_HOST "host.wokwi.internal" (in the
 * broker certificate's SAN). Security: TLS 1.2 to port 8883, broker verified against the EdgeSight CA
 * (paste certs/ca.crt into CA_CERT), per-device credentials <site>_tier0 / MQTT_PASS_<SITE>_TIER0 from .env.
 * The broker ACL lets this identity publish ONLY to edgesight/<site>/tier0.
 */
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <PubSubClient.h>
#include <time.h>
#include "esp_sleep.h"

// ---------------- configuration ----------------
const char* WIFI_SSID = "Wokwi-GUEST";
const char* WIFI_PASS = "";
const char* MQTT_HOST = "host.wokwi.internal";
const uint16_t MQTT_PORT = 8883;                // TLS only (plaintext 1883 is disabled on the broker)
const char* MQTT_USER = "site_a_tier0";
const char* MQTT_PASS = "CHANGE_ME";          // from .env MQTT_PASS_SITE_A_TIER0 — never commit the real value
// Paste the contents of certs/ca.crt (public CA certificate, not secret):
const char* CA_CERT = R"EOF(
-----BEGIN CERTIFICATE-----
PASTE certs/ca.crt HERE
-----END CERTIFICATE-----
)EOF";
const char* SITE_ID   = "site_a";
const uint32_t PUBLISH_MS = 2000;

const int PIR_PIN = 27;   // HC-SR501 OUT
const int LDR_PIN = 34;   // photoresistor module AO (ADC1)
const int LED_PIN = 2;    // on-board LED mirrors motion

WiFiClientSecure net;
PubSubClient mqtt(net);
char topic[64];
bool lastMotion = false;
uint32_t lastPublish = 0;

void connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) { delay(250); Serial.print("."); }
  Serial.printf("\nWiFi OK %s\n", WiFi.localIP().toString().c_str());
  configTime(0, 0, "pool.ntp.org");               // epoch timestamps for the fog's replay window
}

void connectMQTT() {
  while (!mqtt.connected()) {
    String cid = String("esp32-") + SITE_ID;
    if (mqtt.connect(cid.c_str(), MQTT_USER, MQTT_PASS)) {
      Serial.println("MQTT OK");
    } else {
      Serial.printf("MQTT rc=%d, retry\n", mqtt.state());
      delay(2000);
    }
  }
}

float readLight() {
  // ADC 0..4095 -> 0..1000 (relative light level; brighter = higher)
  return analogRead(LDR_PIN) * 1000.0f / 4095.0f;
}

void publish(bool motion, float light) {
  time_t now = time(nullptr);
  char payload[160];
  snprintf(payload, sizeof(payload),
           "{\"site_id\":\"%s\",\"ts\":%ld.0,\"motion\":%s,\"light\":%.1f,\"device\":\"esp32\"}",
           SITE_ID, (long)now, motion ? "true" : "false", light);
  mqtt.publish(topic, payload);
  Serial.println(payload);
}

void setup() {
  Serial.begin(115200);
  pinMode(PIR_PIN, INPUT);
  pinMode(LED_PIN, OUTPUT);
  analogReadResolution(12);
  snprintf(topic, sizeof(topic), "edgesight/%s/tier0", SITE_ID);
  connectWiFi();
  net.setCACert(CA_CERT);
  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  connectMQTT();
}

void loop() {
  if (!mqtt.connected()) connectMQTT();
  mqtt.loop();
  bool motion = digitalRead(PIR_PIN) == HIGH;
  digitalWrite(LED_PIN, motion);
  uint32_t nowMs = millis();
  if (motion != lastMotion || nowMs - lastPublish >= PUBLISH_MS) {   // edge-triggered + heartbeat
    publish(motion, readLight());
    lastMotion = motion;
    lastPublish = nowMs;
  }
  if (!motion) {
    // MCU duty cycling: light sleep until the next heartbeat or a PIR rising edge.
    esp_sleep_enable_timer_wakeup((uint64_t)PUBLISH_MS * 1000ULL);
    esp_sleep_enable_ext0_wakeup((gpio_num_t)PIR_PIN, 1);
    esp_light_sleep_start();            // Wi-Fi stays associated (modem sleep)
  } else {
    delay(100);
  }
}
