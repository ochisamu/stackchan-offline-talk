#!/bin/bash
set -eu
cd "$(dirname "$0")"
room=../../demo/src
"$room/node_modules/.bin/esbuild" "$room/room.js" --bundle --format=esm --supported:template-literal=false --minify --legal-comments=inline --outfile=../scene.mjs
