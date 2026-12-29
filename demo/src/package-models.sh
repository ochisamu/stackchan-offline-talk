#!/bin/bash
# The public browser assets are already packaged. Do not extract microphone
# test recordings or private voices from an embedded firmware image.
set -eu
cd "$(dirname "$0")/../r113"
sha256sum -c room2/SHA256SUMS
