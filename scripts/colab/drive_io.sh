# Drive I/O helpers for Colab jobs (sourced by gpu_job.sh and score_job.sh).
# User rule 2026-12-05 (after a Drive "rateLimitExceeded" lost part of an upload):
#  - many small files (log-prob shards, decode outputs) are packed into a few tar files before upload;
#  - rclone runs with --tpslimit 8 --retries 10, and each call is retried with backoff;
#  - every upload leaves a manifest (/content/logs/<JOB>.manifest: "<run>/<path>\t<size>") that the VPS driver checks
#    against Drive (file count and sizes) before it releases the runtime.
REMOTE=${REMOTE:-gdrive:persian_asr}
RC=(--tpslimit 8 --retries 10 --low-level-retries 20 -q)

rc_retry() {  # rclone with backoff: 30 s, 60 s, 120 s, 240 s between attempts
  local a
  for a in 1 2 3 4 5; do
    rclone "$@" "${RC[@]}" && return 0
    echo "[drive] rclone $1 failed (attempt $a/5)"
    [ $a -lt 5 ] && sleep $((30 * 2 ** (a - 1)))
  done
  return 1
}

# Pack every exp/<run>/decode*/<set>/ark/ (16 log-prob shards) into exp/<run>/decode*/<set>/ark.tar.
pack_arks() {
  local exp=$1 d
  for d in "$exp"/decode*/*/ark; do
    [ -d "$d" ] && ls "$d"/decode.*.ark >/dev/null 2>&1 || continue
    tar -cf "$d.tar.tmp" -C "$(dirname "$d")" ark && mv "$d.tar.tmp" "$d.tar"
  done
}

# Filters for what goes to Drive from exp/<run> besides check/: no lattices, log-prob shards only as ark.tar.
EXP_EXCLUDES=(--exclude "check/**" --exclude "**/lat/**" --exclude "decode*/*/ark/**" --exclude "*.tmp")

# Manifest lines for exp/<run> (what must be on Drive): every file except lat/ and the packed shards.
manifest_run() {
  local run=$1 exp=$DATA/exp/$1
  (cd "$exp" && find . -type f ! -path '*/lat/*' ! -path './decode*/*/ark/*' ! -name '*.tmp' -printf '%P\t%s\n') |
    sed "s|^|$run/|"
}
