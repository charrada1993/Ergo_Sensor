#pragma once

#define WIFI_SSID "replace-with-wifi-name"
#define WIFI_PASSWORD "replace-with-wifi-password"

// Use your backend's reachable address. Keep plain HTTP on a trusted LAN only.
#define API_ENDPOINT "http://192.168.1.100:5000/api/data"

// Set one unique backend-supported ID per node, such as NECK or UPPER_BACK.
#define SENSOR_ID "NECK"

// Leave empty unless SENSOR_API_KEY is configured on the backend.
#define SENSOR_API_KEY ""

// For HTTPS, paste the server CA certificate here (PEM string); never disable
// certificate verification to make TLS work.
#define ROOT_CA_CERT ""
