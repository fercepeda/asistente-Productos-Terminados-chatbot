#!/usr/bin/env bash
# URL pública actual del túnel + estado de la API + memoria libre
sudo journalctl -u asistente-tunel --no-pager -n 300 | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' | tail -1
curl -s 127.0.0.1:5000/health; echo; free -h | head -2
