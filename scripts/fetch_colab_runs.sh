#!/bin/bash
# B09: copy a finished Colab run folder (DRIVE_DIR) to the Mac and verify every file against MANIFEST.json.
#
#   scripts/fetch_colab_runs.sh SRC [DEST]
#
# SRC   the DRIVE_DIR folder as seen on the Mac: Google Drive for desktop
#       (~/Library/CloudStorage/GoogleDrive-<you>/My Drive/deep-svm-runs/<TAG>) or an unzipped Drive download.
#       It must contain MANIFEST.json (written by scripts/colab_train_notebook.py after its own verify).
# DEST  default ~/deep-svm-runs/colab/<tag from the manifest>. It must be a plain local folder, resolved
#       with symlinks followed and refused under ~/Documents, ~/Desktop, Mobile Documents or Library/CloudStorage
#       (checkpoints are about 5 GB per run and a sync folder would upload and evict them). Existing files are only overwritten when they differ.
#
# Every file in the manifest is checked (sha256, then size) in DEST after the copy; a missing or differing file
# fails the script (exit 1). Files in DEST that the manifest does not list are reported, not deleted. Nothing is
# ever sent anywhere; labels and sealed inputs are not involved. B05 evaluates from DEST.
set -euo pipefail

src="${1:-}"
[[ -n "$src" && -f "$src/MANIFEST.json" ]] || { echo "usage: $0 SRC [DEST]  (SRC must contain MANIFEST.json)" >&2; exit 2; }
src="${src%/}"

# The manifest is the contract: all_verified must be true, and it names the tag.
tag="$(python3 -I -c 'import json,sys; m=json.load(open(sys.argv[1])); print(m["tag"]) if m.get("all_verified") else sys.exit(3)' "$src/MANIFEST.json")" || {
  echo "MANIFEST.json says all_verified is not true (or has no tag): the Colab session did not finish cleanly; not fetching" >&2; exit 3; }
[[ "$tag" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "unsafe tag in manifest: $tag" >&2; exit 3; }

dest="${2:-$HOME/deep-svm-runs/colab/$tag}"
# DEST must be a plain local folder: resolve it first (relative paths, symlinks) and refuse sync folders.
# Documents and Desktop are iCloud-synced on this Mac; Drive for desktop (CloudStorage) is a sync folder too.
mkdir -p "$dest"
dest="$(cd "$dest" && pwd -P)"
home="$(cd "$HOME" && pwd -P)"
case "$dest" in
  "$home/Documents"|"$home/Documents/"*|"$home/Desktop"|"$home/Desktop/"*|*"/Mobile Documents/"*|*"/Library/CloudStorage/"*)
    echo "refusing DEST inside a synced folder (iCloud Documents/Desktop, Mobile Documents, CloudStorage): $dest" >&2; exit 2 ;;
esac

echo "fetching $src -> $dest (tag $tag)"
rsync -a --partial "$src"/ "$dest"/

# Verify against the manifest, with shasum (macOS) or sha256sum (Linux): "<sha>  <path>" lines.
if command -v sha256sum >/dev/null; then sumcmd=(sha256sum); else sumcmd=(shasum -a 256); fi
lines="$(mktemp)"; trap 'rm -f "$lines"' EXIT
python3 -I - "$dest/MANIFEST.json" >"$lines" <<'PY'
import json, sys
for f in json.load(open(sys.argv[1]))["files"]:
    p = f["path"]
    assert not p.startswith("/") and ".." not in p.split("/"), p
    print(f'{f["sha256"]}  {p}')
PY
n="$(wc -l <"$lines" | tr -d ' ')"
(cd "$dest" && "${sumcmd[@]}" -c --quiet "$lines") || { echo "VERIFY FAILED: a file differs from or is missing against the manifest" >&2; exit 1; }
# Sizes too (cheap, and the manifest records them).
python3 -I - "$dest" <<'PY' || { echo "VERIFY FAILED: size mismatch" >&2; exit 1; }
import json, os, sys
d = sys.argv[1]
m = json.load(open(os.path.join(d, "MANIFEST.json")))
bad = [f["path"] for f in m["files"] if os.path.getsize(os.path.join(d, f["path"])) != f["bytes"]]
listed = {f["path"] for f in m["files"]} | {"MANIFEST.json"}
extra = [os.path.relpath(os.path.join(r, n), d) for r, _, ns in os.walk(d) for n in ns]
extra = [e for e in extra if e not in listed]
if extra:
    print(f"note: {len(extra)} file(s) in DEST not listed in the manifest (kept): {extra[:5]}")
sys.exit(1 if bad else 0)
PY
echo "OK: $n files verified against MANIFEST.json in $dest"
