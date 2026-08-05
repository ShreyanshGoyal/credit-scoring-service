#!/usr/bin/env bash
#
# Publish this repository to a Hugging Face Space.
#
# A Space is its own git repo. This script stages a clean copy of the service
# with the right entrypoint and frontmatter for the chosen SDK, then pushes it.
# It creates the Space first if it does not already exist.
#
# Usage:
#   HF_TOKEN=hf_xxx ./deploy/huggingface/deploy.sh <hf-username> <space-name> [docker|gradio]
#
# Example:
#   HF_TOKEN=hf_xxx ./deploy/huggingface/deploy.sh ShreyanshGoyal credit-scoring-service gradio
#
# SDK choice:
#   docker  Cleanest fit. Uses the repo Dockerfile, which trains the model at
#           build time. Requires Docker Spaces to be available on your account.
#   gradio  Always free. Runs the same FastAPI app via deploy/huggingface/app.py,
#           with a Gradio UI mounted at /ui. Model is trained on first boot.
#
# Get a WRITE token at https://huggingface.co/settings/tokens

set -euo pipefail

USER="${1:?usage: deploy.sh <hf-username> <space-name> [docker|gradio]}"
SPACE="${2:?usage: deploy.sh <hf-username> <space-name> [docker|gradio]}"
SDK="${3:-gradio}"
: "${HF_TOKEN:?set HF_TOKEN to a Hugging Face token with write access}"

case "$SDK" in
  docker|gradio) ;;
  *) echo "SDK must be 'docker' or 'gradio', got '$SDK'" >&2; exit 1 ;;
esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HF_DIR="$REPO_ROOT/deploy/huggingface"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

echo "==> Ensuring the Space exists"
if command -v hf >/dev/null 2>&1; then
  hf auth login --token "$HF_TOKEN" --add-to-git-credential >/dev/null 2>&1 || true
  hf repo create "$USER/$SPACE" --repo-type space --space_sdk "$SDK" -y >/dev/null 2>&1 \
    || echo "    (already exists, or create skipped - continuing)"
else
  echo "    hf CLI not found. Create the Space manually at:"
  echo "      https://huggingface.co/new-space   (SDK: $SDK, hardware: CPU basic)"
fi

echo "==> Staging Space contents ($SDK) in $STAGE"
cp -r "$REPO_ROOT/src"     "$STAGE/src"
cp -r "$REPO_ROOT/scripts" "$STAGE/scripts"

if [ "$SDK" = "docker" ]; then
  cp "$REPO_ROOT/Dockerfile" "$REPO_ROOT/requirements.txt" "$STAGE/"
  cp "$HF_DIR/README.docker.md" "$STAGE/README.md"
else
  cp "$HF_DIR/app.py" "$STAGE/app.py"
  cp "$HF_DIR/requirements.gradio.txt" "$STAGE/requirements.txt"
  cp "$HF_DIR/README.gradio.md" "$STAGE/README.md"
fi

find "$STAGE" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
find "$STAGE" \( -name '.DS_Store' -o -name '*.pyc' \) -delete 2>/dev/null || true

echo "    files to be published:"
(cd "$STAGE" && find . -type f | sort | sed 's/^/      /')

cd "$STAGE"
git init -q
git checkout -q -b main
git add -A
git -c user.email=deploy@local -c user.name=deploy commit -q -m "Deploy credit-scoring-service ($SDK)"

echo "==> Pushing to https://huggingface.co/spaces/$USER/$SPACE"
git push -q --force "https://oauth2:${HF_TOKEN}@huggingface.co/spaces/${USER}/${SPACE}" main

cat <<EOF

Done. The Space is building now (first build takes a few minutes).

  Space:   https://huggingface.co/spaces/${USER}/${SPACE}
  Demo:    https://${USER}-${SPACE}.hf.space/
  Docs:    https://${USER}-${SPACE}.hf.space/docs

Watch the build logs on the Space page. Once it is running, send the URL over
and it can be linked from the repo and profile READMEs.
EOF
