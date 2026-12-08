#!/usr/bin/env bash
# =====================================================================
#  Asistente PT – API permanente en una VM PEQUEÑA y GRATUITA (1 GB RAM)
#  Pensado para tu VM de Google Cloud que ya existe (p. ej. "oracle-reintento",
#  e2-micro). No usa TensorFlow: el modelo visual corre en TFLite (LiteRT).
#  Deja corriendo 24/7, con reinicio automático:
#    - asistente-api   : API Flask (gunicorn) en 127.0.0.1:5000
#    - asistente-tunel : Cloudflare Tunnel con URL pública https
#  No toca tus otros servicios (filtro, oracle-reintento, etc.).
# =====================================================================
set -euo pipefail

SK_VER="${SK_VER:-PEGAR_VERSION_SKLEARN}"     # la que imprimió Colab, ej. 1.6.1
OCR_MOTOR="${OCR_MOTOR:-tesseract}"            # en 1 GB no cabe EasyOCR
if [[ "$SK_VER" == PEGAR* ]]; then echo "ERROR: ejecuta así ->  SK_VER=1.6.1 bash instalar_api_gratis.sh"; exit 1; fi

USUARIO="$(whoami)"; BASE=/opt/asistente; APP="$BASE/repo/proyecto_final"
REPO_URL=https://github.com/fercepeda/asistente-Productos-Terminados-chatbot.git

echo "==> [1/7] Paquetes del sistema"
sudo apt-get update -qq
sudo apt-get install -y -qq git python3-venv python3-pip tesseract-ocr tesseract-ocr-spa wget curl > /dev/null

echo "==> [2/7] Swap de 2 GB (solo si no hay swap)"
if [ "$(swapon --noheadings | wc -l)" -eq 0 ]; then
  sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile >/dev/null && sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi
free -h | head -3

echo "==> [3/7] Código desde GitHub"
sudo mkdir -p "$BASE" && sudo chown "$USUARIO":"$USUARIO" "$BASE"
if [ -d "$BASE/repo/.git" ]; then git -C "$BASE/repo" pull -q; else git clone -q "$REPO_URL" "$BASE/repo"; fi

echo "==> [4/7] Modelos (los que subiste a tu carpeta de inicio)"
mkdir -p "$APP/fase2/modelos" "$APP/logs"
for f in modelo_empaques.tflite modelo_intenciones.joblib resultados_visuales.json; do
  [ -f "$HOME/$f" ] && cp "$HOME/$f" "$APP/fase2/modelos/"
done
for f in modelo_empaques.tflite modelo_intenciones.joblib; do
  [ -f "$APP/fase2/modelos/$f" ] || { echo "ERROR: falta $f. Súbelo con el botón 'Subir archivo' de la ventana SSH."; exit 1; }
done

echo "==> [5/7] Entorno de Python ligero (2-4 minutos)"
python3 -m venv "$BASE/venv"
"$BASE/venv/bin/pip" install -q --upgrade pip
"$BASE/venv/bin/pip" install -q -r "$APP/requirements-vm.txt" "scikit-learn==$SK_VER"
"$BASE/venv/bin/python" -m nltk.downloader -q stopwords punkt >/dev/null 2>&1 || true

echo "==> [6/7] Cloudflare Tunnel"
if ! command -v cloudflared >/dev/null; then
  ARQ=$(dpkg --print-architecture)
  wget -q "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-$ARQ.deb" -O /tmp/cloudflared.deb
  sudo dpkg -i /tmp/cloudflared.deb >/dev/null
fi

echo "==> [7/7] Servicios permanentes (systemd)"
sudo tee /etc/systemd/system/asistente-api.service >/dev/null <<UNIT
[Unit]
Description=Asistente PT - API Flask
After=network-online.target
[Service]
User=$USUARIO
WorkingDirectory=$APP
Environment=OCR_MOTOR=$OCR_MOTOR
Environment=LIMITE_POR_MIN=300
ExecStart=$BASE/venv/bin/gunicorn -w 1 --threads 4 --timeout 120 -b 127.0.0.1:5000 api.app:app
Restart=always
RestartSec=5
MemoryMax=700M
[Install]
WantedBy=multi-user.target
UNIT
sudo tee /etc/systemd/system/asistente-tunel.service >/dev/null <<UNIT
[Unit]
Description=Asistente PT - Cloudflare Tunnel
After=asistente-api.service
[Service]
ExecStart=/usr/bin/cloudflared tunnel --url http://127.0.0.1:5000 --no-autoupdate
Restart=always
RestartSec=5
[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable --now asistente-api asistente-tunel >/dev/null 2>&1
sudo systemctl restart asistente-api asistente-tunel

echo "Esperando a que carguen los modelos (40 s)..."; sleep 40
echo; echo "---- /health ----"
curl -s 127.0.0.1:5000/health || echo "No responde: revisa  sudo journalctl -u asistente-api -n 60"
echo; echo; echo "---- URL pública (pégala en los Secrets de Streamlit como API_URL) ----"
sudo journalctl -u asistente-tunel --no-pager -n 300 | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' | tail -1
