#!/usr/bin/env bash
# Build, deploy, and benchmark Yowie-2B on the attached iPhone SE 3 (A15, 4 GB).
set -euo pipefail
cd "$(dirname "$0")/.."

UDID=${UDID:-00008110-001A44C63E10401E}

echo "== Xcode + Rust static lib build =="
xcodebuild -project ios/NanoAI.xcodeproj -scheme NanoAI -configuration Release \
    -destination "id=$UDID" -derivedDataPath target/ios-dd -allowProvisioningUpdates build

echo "== Install =="
xcrun devicectl device install app --device "$UDID" \
    target/ios-dd/Build/Products/Release-iphoneos/NanoAI.app

echo "== Single-file Yowie-2B artifact (copied when updated or missing) =="
xcrun devicectl device copy to --device "$UDID" --domain-type appDataContainer \
    --domain-identifier com.debanjanbasu.nanoai \
    --source "models/yowie-2b/yowie-2b.bin" \
    --destination "Documents/yowie-2b.bin"

echo "== Headless benchmark =="
xcrun devicectl device process launch --device "$UDID" --console --terminate-existing \
    com.debanjanbasu.nanoai \
    --prompt 'Write a concise Rust function `fn binary_search<T: Ord>(s: &[T], target: &T) -> Option<usize>`.' \
    --max-tokens 96
