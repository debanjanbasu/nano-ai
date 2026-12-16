#!/usr/bin/env bash
# Build, deploy, and benchmark Yowie-2B on the attached iPhone SE 3 (A15, 4 GB).
# Primary path: xtool — cargo builds the Rust staticlib, `xtool dev build`
# (SwiftPM, ios/Package.swift) produces the signed IPA, `xtool install`/`launch`
# talk to the device. Model artifact still goes via `xcrun devicectl device copy`
# (xtool has no file-copy), and bench output is captured with devicectl's
# `--console` (xtool launch streams no stdout).
# Requires xtool on PATH (`brew install xtool`).
set -euo pipefail
cd "$(dirname "$0")/.."
command -v xtool >/dev/null 2>&1 || { echo "Error: xtool not found on PATH (brew install xtool)."; exit 1; }

if [[ -z "${UDID:-}" ]]; then
    UDID=$(xtool devices 2>/dev/null | grep -oE '[0-9A-F]{8}-[0-9A-F]{16}' | head -1 || true)
fi
UDID=${UDID:-$(xcrun devicectl list devices 2>/dev/null | grep "iPhone SE" | grep "available" | grep -oE '[0-9A-F]{8}-[0-9A-F]{16}' | head -1 || true)}
if [[ -z "$UDID" ]]; then
    echo "Error: No connected iPhone SE detected. Connect via USB and ensure Developer Mode is enabled."
    echo "Or set UDID manually: UDID=00008110-001A44C63E10401E $0"
    exit 1
fi
echo "Using device: $UDID"

PROMPT=${PROMPT:-'Write a concise Rust function `fn binary_search<T: Ord>(s: &[T], target: &T) -> Option<usize>`.'}

BID=com.debanjanbasu.nanoai
echo "== Rust static lib build =="
"$HOME/.cargo/bin/cargo" build --release --offline -p nano-ios --target aarch64-apple-ios

echo "== xtool build (SwiftPM -> signed IPA) =="
(cd ios && xtool dev build --configuration release --sign --ipa)

echo "== Install (xtool) =="
xtool install --udid "$UDID" ios/xtool/NanoAI.ipa

# xtool rewrites the bundle id with an XTL-team prefix; resolve the real id.
BID=$(xcrun devicectl device info apps --device "$UDID" 2>/dev/null \
    | grep -oE '[A-Za-z0-9-]+-[A-Z0-9]{10}\.[A-Za-z0-9.-]*com\.debanjanbasu\.nanoai' | tail -1)
[[ -n "$BID" ]] || { echo "Error: NanoAI not found among installed apps."; exit 1; }
echo "Installed bundle id: $BID"

echo "== Single-file Yowie-2B artifact (copied when updated or missing) =="
xcrun devicectl device copy to --device "$UDID" \
    --domain-type appDataContainer \
    --domain-identifier "$BID" \
    --source "models/yowie-2b/yowie-2b.bin" \
    --destination "Documents/yowie-2b.bin"

echo "== Headless benchmark =="
xcrun devicectl device process launch --device "$UDID" --console --terminate-existing \
    "$BID" \
    --prompt "$PROMPT"
