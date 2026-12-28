#!/bin/bash
# Runs ONCE, by itself, when a new server starts (cloud-init calls it as root).
# It prepares the server, then deploy.sh starts the app.
# Log: /var/log/bandit-boot.log

set -euo pipefail                          # stop at the first error
exec > >(tee -a /var/log/bandit-boot.log) 2>&1
trap 'echo "BOOT FAILED at line $LINENO"' ERR

cd /opt/bandit
source ./server.env                        # AWS_REGION, REGISTRY, VOLUME_ID
step() { echo "=== $(date -u +%H:%M:%SZ) $*"; }

COMPOSE_VERSION=v5.8.1
COMPOSE_SHA256=cf2713394ca63900da5d00e0be12045634cea93a504e1ab2f2ae24eed7f2d359
DISK_WAIT_S=120

# --- 0. CloudWatch agent -----------------------------------------------------
# Sends memory, disk and this log to CloudWatch. It is first, so we can read
# from the laptop why a later step failed. If the agent itself fails, the app
# must still start.
step "0/5 install the CloudWatch agent"
{ dnf install -y -q amazon-cloudwatch-agent &&
  /opt/aws/amazon-cloudwatch-agent/bin/amazon-cloudwatch-agent-ctl \
    -a fetch-config -m ec2 -s -c file:/opt/bandit/agent.json; } ||
  echo "WARNING: no CloudWatch agent. Memory and disk alarms will not work."

# --- 1. Docker + Compose -----------------------------------------------------
# Amazon Linux has Docker, but not Compose. We download one exact version and
# compare its fingerprint, so a changed file is never used.
step "1/5 install Docker and Compose"
dnf install -y docker
plugin_dir=/usr/local/lib/docker/cli-plugins
mkdir -p "$plugin_dir"
curl -fsSL --retry 3 -o /tmp/docker-compose \
  "https://github.com/docker/compose/releases/download/$COMPOSE_VERSION/docker-compose-linux-x86_64"
echo "$COMPOSE_SHA256  /tmp/docker-compose" | sha256sum -c -
install -m 755 /tmp/docker-compose "$plugin_dir/docker-compose"
systemctl enable --now docker              # enable = also start after a reboot

# --- 2. Secrets and images ---------------------------------------------------
# Before the disk: AWS connects the disk a little later than the server starts,
# so we use that time to download.
step "2/5 download secrets and images"
./deploy.sh download

# --- 3. Wait for the data disk -----------------------------------------------
# A disk's serial number is its AWS volume ID without the dash. So we can never
# touch the system disk by mistake.
step "3/5 wait for the data disk $VOLUME_ID"
serial=${VOLUME_ID/-/}
device=""
for ((waited = 0; waited < DISK_WAIT_S; waited += 3)); do
  device=$(lsblk -dpno NAME,SERIAL | awk -v s="$serial" '$2 == s {print $1}')
  [ -n "$device" ] && break
  sleep 3
done
if [ -z "$device" ]; then
  echo "ERROR: data disk not found after $DISK_WAIT_S s. No container was started."
  exit 1
fi
echo "data disk is $device"

# --- 4. Format (only if empty) and mount -------------------------------------
# blkid -p: 0 = it found something, 2 = the disk is empty, other = read error.
# Only a clear "empty" may lead to formatting.
step "4/5 connect the disk to /data"
found=0
blkid -p "$device" || found=$?
if [ "$found" -eq 2 ]; then
  echo "the disk is empty: formatting it (first time only)"
  mkfs.xfs "$device"                       # refuses if it finds a file system
elif [ "$found" -ne 0 ]; then
  echo "ERROR: can't read the disk (blkid code $found). Nothing was changed."
  exit 1
fi

mkdir -p /data
# /etc/fstab = Linux's list of disks to mount after a reboot. nofail = if the
# disk is missing, Linux still starts, so we can log in and repair.
uuid=$(blkid -p -s UUID -o value "$device")
echo "UUID=$uuid /data xfs defaults,nofail 0 2" >> /etc/fstab
systemctl daemon-reload
mount /data
mountpoint -q /data

# After a reboot, Docker must not start before the disk is there. Otherwise
# Chroma and Redis would write into an empty folder on the system disk.
mkdir -p /etc/systemd/system/docker.service.d
printf '[Unit]\nRequiresMountsFor=/data\n' > /etc/systemd/system/docker.service.d/data-disk.conf
systemctl daemon-reload

# --- 5. Folders and start ----------------------------------------------------
step "5/5 start the app"
mkdir -p /data/caddy /data/chroma /data/redis /data/models
./deploy.sh start
step "boot finished"
