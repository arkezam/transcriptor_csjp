#!/usr/bin/env bash
# Instala el worker como servicio de systemd (Ubuntu en WSL o nativo).
# Uso, desde la carpeta del pipeline:  sudo ./worker/instalar.sh [usuario]
# Por defecto el servicio corre con el usuario que llamó a sudo.
set -euo pipefail
cd "$(dirname "$0")/.."
PIPELINE="$(pwd)"
USUARIO="${1:-${SUDO_USER:-}}"

[ "$(id -u)" -eq 0 ] || { echo "Ejecutar con sudo: sudo ./worker/instalar.sh" >&2; exit 1; }
if [ -z "$USUARIO" ] || [ "$USUARIO" = root ]; then
  echo "Indica el usuario que correrá el worker (no root): sudo ./worker/instalar.sh <usuario>" >&2; exit 1
fi
id "$USUARIO" >/dev/null 2>&1 || { echo "No existe el usuario $USUARIO" >&2; exit 1; }
id -nG "$USUARIO" | tr ' ' '\n' | grep -qx docker || {
  echo "El usuario $USUARIO no está en el grupo docker: sudo usermod -aG docker $USUARIO (y volver a entrar)" >&2; exit 1; }
python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || { echo "Se necesita Python 3.10 o superior" >&2; exit 1; }
[ -d /run/systemd/system ] || {
  echo "systemd no está activo. En WSL: agrega [boot] systemd=true a /etc/wsl.conf y reinicia con wsl --shutdown" >&2; exit 1; }

if [ ! -f worker/worker.env ]; then
  install -m 600 -o "$USUARIO" worker/worker.env.example worker/worker.env
  echo "Se creó worker/worker.env: completa SERVIDOR_URL y WORKER_ID y vuelve a ejecutar este script."
  exit 1
fi
chown "$USUARIO" worker/worker.env
chmod 600 worker/worker.env
mkdir -p data/worker
chown "$USUARIO" data data/worker

echo "== Diagnóstico"
sudo -u "$USUARIO" python3 -m worker --diagnostico || echo "(Hay puntos por resolver; el servicio se instala igual y reintenta solo.)"

sed -e "s|@USUARIO@|$USUARIO|g" -e "s|@PIPELINE@|$PIPELINE|g" worker/transcriptor-worker.service \
  > /etc/systemd/system/transcriptor-worker.service
systemctl daemon-reload
systemctl enable transcriptor-worker
systemctl restart transcriptor-worker
echo
echo "Servicio instalado y en marcha. Registro: journalctl -u transcriptor-worker -f"
