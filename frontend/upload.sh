#!/usr/bin/env bash
# Builds the website and puts it online.   Use: bash frontend/upload.sh
#
# Order matters: first the files that index.html asks for, then index.html.
# Old JS and CSS files stay in the bucket: someone may still have the old page open.
set -euo pipefail
cd "$(dirname "$0")"

BUCKET=$(terraform -chdir=../terraform/base output -raw site_bucket | tr -d '\r')

rm -rf dist
npm run build

# The notes for CloudFront and the browser:
FOREVER="public, max-age=31536000, immutable"   # 1 year: new content = new name
ONE_DAY="public, max-age=86400"
ASK_FIRST="no-cache"                            # keep it, but always ask if it changed

# up WHICH TYPE NOTE. We write the type ourselves: on Windows, aws can guess a
# wrong type for .js files, and then the browser refuses to run them.
up() {
  aws s3 cp dist "s3://$BUCKET" --recursive --exclude "*" --include "$1" \
    --content-type "$2" --cache-control "$3" --only-show-errors
  echo "uploaded: $1"
}

# A new kind of file (a .png, for example) needs its own line below.
unknown=$(find dist -type f ! -name '*.js' ! -name '*.css' ! -name '*.woff2' ! -name '*.svg' ! -name '*.html')
if [ -n "$unknown" ]; then
  echo "STOP, nothing was uploaded. No rule for:"; echo "$unknown"; exit 1
fi

up "assets/*.js"    "text/javascript"          "$FOREVER"
up "assets/*.css"   "text/css"                 "$FOREVER"
up "assets/*.woff2" "font/woff2"               "$FOREVER"
up "favicon.svg"    "image/svg+xml"            "$ONE_DAY"
up "index.html"     "text/html; charset=utf-8" "$ASK_FIRST"

echo "Done: https://essay-buddy.me"
