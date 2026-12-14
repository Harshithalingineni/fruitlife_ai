# Optional IoT Setup Guide (ESP8266 / ESP32 + DHT22)

FruitLife AI operates completely without hardware. When an optional ESP8266 or ESP32 + DHT22 sensor is connected, live ambient temperature and humidity readings adjust room-temperature/pantry shelf-life estimates and trigger threshold alerts.

When no readings have been received in the past 24 hours, the UI honestly reports: **"IoT device not connected."**

---

## 1. Hardware & Wiring

- **Board:** ESP32 DevKit v1 or NodeMCU ESP8266
- **Sensor:** DHT22 (AM2302) Temperature & Humidity Sensor
- **Pull-up:** 10 kOhm resistor between DATA and 3.3V (if using bare 4-pin DHT22)

| DHT22 Pin | ESP32 / ESP8266 Pin |
|---|---|
| VCC (+) | 3.3V |
| GND (-) | GND |
| DATA (OUT) | GPIO 4 (D2 on NodeMCU) |

---

## 2. Register Device in FruitLife AI

1. Sign in to FruitLife AI and open **IoT** (`/iot/`).
2. Register a device (e.g., `device_id`: `esp32-box-01`) with your desired min/max temperature and humidity thresholds.
3. Copy the auto-generated `api_token`.

---

## 3. Flash Firmware

1. Open `iot/esp_dht22_client.ino` in Arduino IDE.
2. Install libraries: `DHT sensor library` (Adafruit) and `Adafruit Unified Sensor`.
3. Update `WIFI_SSID`, `WIFI_PASSWORD`, `SERVER_URL` (your PC's LAN IP, e.g. `http://192.168.1.100:8000/iot/api/readings/`), `DEVICE_ID`, and `API_TOKEN`.
4. Run Django listening on LAN:
   ```powershell
   python manage.py runserver 0.0.0.0:8000
   ```
5. Flash the board and monitor Serial output (`115200` baud).

---

## 4. API Endpoint & JSON Payload

- **Endpoint:** `POST /iot/api/readings/`
- **Content-Type:** `application/json`

```json
{
  "device_id": "esp32-box-01",
  "api_token": "<your-device-token>",
  "temperature": 21.4,
  "humidity": 62.5
}
```
