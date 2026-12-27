#!/bin/bash
# Starts the version that is written in Parameter Store (/bandit/prod/IMAGE_TAG).
#
#   sudo /opt/bandit/deploy.sh            download, then start (new version, rollback)
#   sudo /opt/bandit/deploy.sh download   only the first half (used by boot.sh)
#   sudo /opt/bandit/deploy.sh start      only the second half (used by boot.sh)

set -euo pipefail
cd /opt/bandit
source ./server.env                        # AWS_REGION, REGISTRY, VOLUME_ID
export AWS_REGION HOME=/root                # cloud-init does not set HOME, and Docker needs it
READY_WAIT_S=300

# Reads one value from Parameter Store. The server's IAM role gives access.
get() {
  aws ssm get-parameter --region "$AWS_REGION" --name "/bandit/prod/$1" \
    --with-decryption --query Parameter.Value --output text ||
    { echo "ERROR: can't read /bandit/prod/$1" >&2; return 1; }
}

download() {
  # Each value goes into a variable first: if one is missing, the script stops
  # here and the running version is not touched.
  local tag hf anthropic hmac
  tag=$(get IMAGE_TAG)
  hf=$(get HF_TOKEN)
  anthropic=$(get ANTHROPIC_API_KEY)
  hmac=$(get RATE_LIMIT_HMAC_SECRET)

  umask 077                                # new files: only root can read them
  cat > secrets.env <<EOF
HF_TOKEN=$hf
ANTHROPIC_API_KEY=$anthropic
RATE_LIMIT_HMAC_SECRET=$hmac
EOF

  # A temporary ECR password. Docker saves it for root only.
  aws ecr get-login-password --region "$AWS_REGION" |
    docker login --username AWS --password-stdin "$REGISTRY"

  # Compose reads .env to fill in the image names in compose.prod.yaml.
  printf 'REGISTRY=%s\nIMAGE_TAG=%s\n' "$REGISTRY" "$tag" > .env.new
  docker compose --env-file .env.new -f compose.prod.yaml pull --quiet
  mv .env.new .env                         # only after the download worked
  echo "downloaded version $tag"
}

start() {
  mountpoint -q /data || { echo "ERROR: /data is not mounted"; exit 1; }
  source ./.env                            # IMAGE_TAG

  # The app runs as the user "bandit", not root, so this folder must be its own.
  local uid code=000
  uid=$(docker run --rm --entrypoint id "$REGISTRY/bandit-api:$IMAGE_TAG" -u)
  chown "$uid" /data/models

  docker compose -f compose.prod.yaml up -d --remove-orphans

  echo "waiting for /ready (max $READY_WAIT_S s)"
  local waited
  for ((waited = 0; waited < READY_WAIT_S; waited += 5)); do
    code=$(curl -s -m 15 -o /tmp/ready.json -w '%{http_code}' http://127.0.0.1:8000/ready || true)
    if [ "$code" = 200 ]; then
      echo "version $IMAGE_TAG is running"
      return
    fi
    sleep 5
  done

  echo "ERROR: version $IMAGE_TAG is not ready (last answer: $code)"
  [ "$code" = 503 ] && cat /tmp/ready.json && echo
  docker compose -f compose.prod.yaml logs --tail 40 api
  exit 1
}

case "${1:-all}" in
  download) download ;;
  start)    start ;;
  all)      download; start ;;
  *)        echo "use: deploy.sh [download|start]"; exit 2 ;;
esac
