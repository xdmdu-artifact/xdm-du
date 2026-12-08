set -euo pipefail
if [[ $# -ne 1 ]]; then
  echo "usage: bash clone_official.sh DESTINATION" >&2
  exit 2
fi
if [[ ! ${FILTER_COMMIT:-} =~ ^[0-9a-fA-F]{40}$ ]]; then
  echo "set FILTER_COMMIT to a full 40-character commit hash" >&2
  exit 2
fi
destination=$1
if [[ -e $destination ]]; then
  echo "destination already exists: $destination" >&2
  exit 2
fi
git clone --filter=blob:none --no-checkout --branch FILTER --single-branch \
  https://github.com/Rainysponge/FILTER.git "$destination"
git -C "$destination" fetch --depth 1 origin "$FILTER_COMMIT"
git -C "$destination" checkout --detach "$FILTER_COMMIT"
