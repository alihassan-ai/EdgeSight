#!/usr/bin/env bash
# Self-signed CA + broker certificate for MQTT over TLS (certs/ is gitignored).
# SANs: localhost, 127.0.0.1, mosquitto (compose DNS), host.docker.internal, host.wokwi.internal, LAN IP.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p certs && chmod 700 certs
cd certs
LAN_IP=$(../.venv/bin/python -c "import sys; sys.path.insert(0,'..'); from common.net import lan_ip; print(lan_ip())" 2>/dev/null || echo 127.0.0.1)
if [ ! -f ca.key ]; then
  openssl genrsa -out ca.key 4096 2>/dev/null
  openssl req -x509 -new -key ca.key -sha256 -days 825 -subj "/CN=EdgeSight Dev CA" -out ca.crt
fi
cat > server.ext <<EXT
basicConstraints=CA:FALSE
keyUsage=digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
subjectAltName=DNS:localhost,DNS:mosquitto,DNS:host.docker.internal,DNS:host.wokwi.internal,IP:127.0.0.1,IP:${LAN_IP}
EXT
openssl genrsa -out server.key 2048 2>/dev/null
openssl req -new -key server.key -subj "/CN=mosquitto" -out server.csr
openssl x509 -req -in server.csr -CA ca.crt -CAkey ca.key -CAcreateserial -days 825 -sha256 -extfile server.ext -out server.crt 2>/dev/null
rm -f server.csr server.ext
chmod 600 ca.key server.key; chmod 644 ca.crt server.crt
# mosquitto runs as uid 1883 inside the container and must read the key
cp server.key server.mosquitto.key && chmod 644 server.mosquitto.key
echo "certs: CA + server cert (SAN incl. ${LAN_IP})"
