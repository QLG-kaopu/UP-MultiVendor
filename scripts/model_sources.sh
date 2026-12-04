# Shared by the benchmark and image inference entry points before changing directory.
DETR_SOURCE=$(realpath -m "${DETR_SOURCE:-$work/src/detr}")
YOLO26_DETECT_SOURCE=$(realpath -m "${YOLO26_DETECT_SOURCE:-$work/src/yolo26-det}")
YOLO26_CLASSIFY_SOURCE=$(realpath -m "${YOLO26_CLASSIFY_SOURCE:-$work/src/yolo26-cls}")
export DETR_SOURCE YOLO26_DETECT_SOURCE YOLO26_CLASSIFY_SOURCE

unpack_source() (
  local repo=$1 rev=$2 digest=$3 dir=$4
  local cache="$work/downloads/sources" stage archive
  if [[ -e "$dir" ]]; then
    if [[ -f "$dir/.up-source" && $(<"$dir/.up-source") == "$digest" ]]; then return; fi
    if [[ -e "$dir/.git" ]] &&
      [[ $(git -c safe.directory="$dir" -C "$dir" rev-parse HEAD) == "$rev" ]] &&
      git -c safe.directory="$dir" -C "$dir" diff --quiet HEAD --; then return; fi
    echo "Expected $repo at $rev in $dir" >&2
    return 1
  fi
  mkdir -p "$cache" "$(dirname "$dir")"
  stage=$(mktemp -d "$(dirname "$dir")/.up-source-XXXXXXXX")
  trap 'rm -rf -- "$stage"' EXIT
  archive="$cache/$rev.tar.gz"
  if [[ ! -f "$archive" ]]; then
    curl -fL --retry 2 --connect-timeout 15 --speed-limit 1024 --speed-time 60 \
      "https://codeload.github.com/$repo/tar.gz/$rev" -o "$stage/download"
    echo "$digest  $stage/download" | sha256sum -c -
    mv "$stage/download" "$archive"
  else
    echo "$digest  $archive" | sha256sum -c -
  fi
  mkdir "$stage/tree"
  tar xzf "$archive" --strip-components=1 -C "$stage/tree"
  printf '%s\n' "$digest" > "$stage/tree/.up-source"
  mv -T "$stage/tree" "$dir"
)
