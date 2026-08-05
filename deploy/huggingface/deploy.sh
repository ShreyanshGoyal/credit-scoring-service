#!/usr/bin/env bash
#
# Publish this repository to a Hugging Face Space (Docker SDK).
#
# A Space is its own git repo. This script builds a clean copy of the service
# with the Space's YAML frontmatter README at the root, then pushes it.
#
# One-time setup:
#   1. Create a Space at https://huggingface.co/new-space
#        SDK: Docker  ->  Blank
#        Hardware: CPU basic (free)
#   2. Create a WRITE token at https://huggingface.co/settings/tokens
#
# Usage:
#   HF_TOKEN=hf_xxx ./deploy/huggingface/deploy.sh <hf-username> <space-name>
#
# Example:
#   HF_TOKEN=hf_xxx ./deploy/huggingface/deploy.sh ShreyanshGoyal credit-scoring-service

set -euo pipefail

USER="${1:?usage: deploy.sh <hf-username> <space-name>}"
SPACE="${2:?usage: deploy.sh <hf-username> <space-name>}"
: "${HF_TOKEN:?set HF_TOKEN to a Hugging Face token with write access}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

echo "Staging Space contents in $STAGE"

# Only the files the container actually needs to build and run.
cp -r "$REPO_ROOT/src"      "$STAGE/src"
cp -r "$REPO_ROOT/scripts"  "$STAGE/scripts"
cp    "$REPO_ROOT/Dockerfile" "$REPO_ROOT/requirements.txt" "$STAGE/"

# The Space README carries the frontmatter that configures the Space.
cp "$REPO_ROOT/deploy/huggingface/README.md" "$STAGE/README.md"

find "$STAGE" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
find "$STAGE" -name '.DS_Store' -delete 2>/dev/null || true

cd "$STAGE"
git init -q
git checkout -q -b main
git add -A
git -c user.email=deploy@local -c user.name=deploy commit -q -m "Deploy credit-scoring-service"

echo "Pushing to https://huggingface.co/spaces/$USER/$SPACE"
git push -q --force "https://oauth2:${HF_TOKEN}@huggingface.co/spaces/${USER}/${SPACE}" main

echo
echo "Done. The Space will build (a few minutes on first deploy)."
echo "  https://huggingface.co/spaces/${USER}/${SPACE}"
