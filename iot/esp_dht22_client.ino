/*
 * FruitLife AI — Optional ESP8266 / ESP32 + DHT22 Environmental Monitor Client
 *
 * Wiring:
 *   DHT22 VCC  -> 3.3V
 *   DHT22 GND  -> GND
 *   DHT22 DATA -> GPIO 4 (D2 on NodeMCU ESP8266) with 10k ohm pull-up to 3.3V
 *
 * Libraries required in Arduino IDE:
 *   - DHT sensor library (Adafruit)
 *   - Adafruit Unified Sensor
 *   - ArduinoJson (v6 or v7)
 */

#if defined(ESP32)
  #include <WiFi.h>
  #include <HTTPClient.h>
#elif defined(ESP8266)
  #include <ESP8266WiFi.h>
  #include <ESP8266HTTPClient.h>
  #include <WiFiClient.h>
#endif

#include <DHT.h>

// -------- CONFIGURATION (Edit before flashing) --------
const char* WIFI_SSID     = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

// Replace with your PC's local IP address running Django: python manage.py runserver 0.0.0.0:8000
const char* SERVER_URL    = "http://192.168.1.100:8000/iot/api/readings/";
const char* DEVICE_ID     = "esp32-box-01";
const char* API_TOKEN     = "PASTE_DEVICE_TOKEN_FROM_FRUITLIFE_UI";

#define DHTPIN 4
#define DHTTYPE DHT22
const unsigned long POST_INTERVAL_MS = 60000;  // Send every 60 seconds
// ------------------------------------------------------

DHT dht(DHTPIN, DHTTYPE);
unsigned long lastSend = 0;

void connectWiFi() {
  if (WiFi.status() == WL_CONNECTED) return;
  Serial.print("Connecting to WiFi");
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println("\nWiFi connected. IP: " + WiFi.localIP().toString());
}

void setup() {
  Serial.begin(115200);
  dht.begin();
  connectWiFi();
}

void loop() {
  connectWiFi();
  unsigned long now = millis();
  if (now - lastSend < POST_INTERVAL_MS && lastSend != 0) {
    delay(500);
    return;
  }
  lastSend = now;

  float temperature = dht.readTemperature();
  float humidity = dht.readHumidity();

  if (isnan(temperature) || isnan(humidity)) {
    Serial.println("Failed to read from DHT22 sensor. Check wiring.");
    return;
  }

  String payload = "{";
  payload += "\"device_id\":\"" + String(DEVICE_ID) + "\",";
  payload += "\"api_token\":\"" + String(API_TOKEN) + "\",";
  payload += "\"temperature\":" + String(temperature, 2) + ",";
  payload += "\"humidity\":" + String(humidity, 2);
  payload += "}";

  HTTPClient http;
#if defined(ESP8266)
  WiFiClient client;
  http.begin(client, SERVER_URL);
#else
  http.begin(SERVER_URL);
#endif

  http.addHeader("Content-Type", "application/json");
  int httpCode = http.POST(payload);
  String response = http.getString();
  http.end();

  Serial.printf("POST %s -> HTTP %d | %s\n", SERVER_URL, httpCode, response.c_str());
}
