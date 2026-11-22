#!/usr/bin/env bash
# Lab PC GPU settings for the thesis training (needs root): fan fixed at FAN %, power limit POWER W, persistence mode on.
# The GPU forgets these at every reboot, so "install" also adds a small boot service that applies them again after
# each power cut. The boot service runs a root-owned copy in /usr/local/sbin (not this user-writable file).
#
#   sudo bash gpu_root_setup.sh install [POWER] [FAN]   apply now and at every boot (defaults: 120 W, 90 %)
#   sudo bash gpu_root_setup.sh apply   [POWER] [FAN]   apply now only (lost at the next reboot)
#   sudo bash gpu_root_setup.sh undo                    back to the card's defaults: fan automatic, power 140 W,
#                                                       persistence off, boot service removed
#   bash gpu_root_setup.sh status                       show the current settings (no root needed)
#
# RTX A4000: power limit 100-140 W (default 140), fan 30-100 % (default automatic). The card's own protection stays
# active whatever is set here: slowdown at 100 C, shutdown at 103 C.
set -euo pipefail
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
CMD=${1:-status}; POWER=${2:-120}; FAN=${3:-90}
SBIN=/usr/local/sbin/lab-gpu-settings
UNIT=/etc/systemd/system/lab-gpu-settings.service

need_root() { [ "$(id -u)" = 0 ] || { echo "This needs root: sudo bash $0 $CMD"; exit 1; }; }

fan() {  # fan <percent> | fan auto   (NVML, the NVIDIA driver library; works without a desktop session)
  /usr/bin/python3 -I - "$1" <<'EOF'
import ctypes as C, sys
nv = C.CDLL("libnvidia-ml.so.1"); nv.nvmlErrorString.restype = C.c_char_p
def ok(rc, what):
    if rc != 0:
        sys.exit(f"{what}: NVML error {rc} ({nv.nvmlErrorString(rc).decode()})")
ok(nv.nvmlInit_v2(), "init")
h = C.c_void_p(); ok(nv.nvmlDeviceGetHandleByIndex_v2(0, C.byref(h)), "GPU 0")
n = C.c_uint(); ok(nv.nvmlDeviceGetNumFans(h, C.byref(n)), "number of fans")
for i in range(n.value):
    if sys.argv[1] == "auto":
        ok(nv.nvmlDeviceSetDefaultFanSpeed_v2(h, i), f"fan {i} to automatic")
    else:
        ok(nv.nvmlDeviceSetFanSpeed_v2(h, i, int(sys.argv[1])), f"fan {i} to {sys.argv[1]} %")
print(f"fan: {'automatic' if sys.argv[1] == 'auto' else sys.argv[1] + ' % (fixed)'}")
nv.nvmlShutdown()
EOF
}

wait_gpu() { for _ in $(seq 60); do nvidia-smi -L >/dev/null 2>&1 && return 0; sleep 2; done; echo "GPU not ready"; exit 1; }

status() {
  nvidia-smi --query-gpu=temperature.gpu,fan.speed,power.draw,power.limit,power.default_limit,clocks.sm,persistence_mode \
    --format=csv,noheader | awk -F', ' '{print "GPU " $1 " C | fan " $2 " | power " $3 " of limit " $4 " (default " $5 ") | clock " $6 " | persistence " $7}'
  if [ -e "$UNIT" ]; then echo "boot service: $(systemctl is-enabled lab-gpu-settings.service 2>/dev/null) ($(grep -o 'fan.*W' "$UNIT" | head -1))"
  else echo "boot service: not installed"; fi
}

apply() {
  need_root
  [[ $POWER =~ ^[0-9]+$ ]] && [ "$POWER" -ge 100 ] && [ "$POWER" -le 140 ] || { echo "power must be 100-140 W"; exit 2; }
  [[ $FAN =~ ^[0-9]+$ ]] && [ "$FAN" -ge 30 ] && [ "$FAN" -le 100 ] || { echo "fan must be 30-100 %"; exit 2; }
  wait_gpu
  nvidia-smi -pm 1 >/dev/null && echo "persistence mode: on (keeps the settings while the PC runs)"
  nvidia-smi -pl "$POWER" | grep -i 'power limit' || true
  fan "$FAN"
  status
}

case "$CMD" in
  apply) apply ;;
  install)
    need_root
    install -o root -g root -m 755 "$0" "$SBIN"
    cat > "$UNIT" <<EOF
[Unit]
Description=Lab PC GPU settings for thesis training: fan $FAN %, power limit $POWER W
After=systemd-modules-load.service

[Service]
Type=oneshot
ExecStart=$SBIN apply $POWER $FAN
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF
    systemctl daemon-reload
    systemctl enable lab-gpu-settings.service
    apply
    echo "Installed: these settings are applied again at every boot. Undo: sudo bash $0 undo" ;;
  undo)
    need_root
    systemctl disable lab-gpu-settings.service 2>/dev/null || true
    rm -f "$UNIT" "$SBIN"; systemctl daemon-reload
    fan auto
    nvidia-smi -pl "$(nvidia-smi --query-gpu=power.default_limit --format=csv,noheader,nounits | cut -d. -f1)" | grep -i 'power limit' || true
    nvidia-smi -pm 0 >/dev/null && echo "persistence mode: off"
    status ;;
  status) status ;;
  *) echo "usage: sudo bash $0 install|apply|undo [POWER_W] [FAN_PCT]   or   bash $0 status"; exit 2 ;;
esac
