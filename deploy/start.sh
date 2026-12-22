#!/bin/sh
# Start Atlas's public demo. Hugging Face sets SPACE_HOST, which becomes the allowed host name.
set -eu
export ATLAS_DEMO=1
exec python -m rag_agent.web.demo serve --host 0.0.0.0 --port "${PORT:-7860}"
