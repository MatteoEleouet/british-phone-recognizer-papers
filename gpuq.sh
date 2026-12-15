#!/usr/bin/env bash
# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through this queue on CUDA, never on the CPU.
# gpuq.sh: the GPU job queue. Every GPU job goes through it; ./run.sh is a submit-and-wait on it.
#   ./gpuq.sh submit [--mem GB] [--verify] [--priority N] [--name LABEL] -- <script.py> [args]
#                                    queues the job, prints its id (the environment run.sh passes is captured now)
#   ./gpuq.sh wait <id> [--follow]   blocks until the job ends (--follow: streams its log meanwhile), prints
#                                    "<id> exit <status> log <path>" on stderr and exits with the job's status
#   ./gpuq.sh status                 the card (memory, GPU), running jobs (container CPU), pending jobs in dispatch order, recent ends
#   ./gpuq.sh timeline [N]           start and end of the last N jobs and the gaps when no queued job ran (default 20)
#   ./gpuq.sh cancel <id>            a pending job is dropped, a running one stopped
#   ./gpuq.sh dispatch               the dispatcher; submit starts it when none runs (one instance, lock .gpuq/dispatch.lock)
#
# One dispatcher decides every start, so there is no admission race. Order: supervised first runs (--verify) first, then higher
# --priority, then submission order. A job starts as soon as (a) fewer than GPUQ_MAX_JOBS (3) jobs run, (b) the card's memory
# minus the reservations of the running jobs leaves its --mem, and (c) nvidia-smi's free memory, minus what jobs started in the
# last minute have not allocated yet, leaves it too (other programs use the card). A job that does not fit lets later ones that
# fit go first, unless it is a --verify job or has waited GPUQ_STARVE seconds (600): then nothing passes it. The dispatcher wakes
# when a job is submitted or ends (USR1), else every 2 s, and exits after GPUQ_IDLE seconds (180) with nothing pending.
#
# Each running job has a supervisor (this script, _supervise): it runs the container (2 CPU cores, the bench's GPU image extended
# by ./Dockerfile), writes its output to .gpuq/logs/<id>.log, and runs the watchdog. Its reservation is .gpu.slots/<supervisor
# pid> (GB), the ledger the former run.sh read. Files: .gpuq/{pending,running,done}/<id>.job (moved by rename), done/<id>.end.
# Exit status: the script's, 3 refused (not GPU-VERIFIED), 4 stopped by the watchdog, 125 supervisor lost, 130 cancelled.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd)"
self="$here/gpuq.sh"
Q="$here/.gpuq"
SLOTS="$here/.gpu.slots"
LOCK="$Q/dispatch.lock"
MAX_JOBS="${GPUQ_MAX_JOBS:-3}"
STARVE="${GPUQ_STARVE:-600}"
IDLE="${GPUQ_IDLE:-180}"
GRACE=30           # seconds of Python/CUDA start-up the watchdog never counts
MARGIN_MIB=256     # kept free on the card beyond a job's --mem
# The environment run.sh passes to the container, captured at submission.
CAPTURED=(BENCH_DATA CORPORA OUT_TAG L2A_SPEAKERS UNMERGED ORT_PROVIDER DECIMALS OUT_DIR RESULTS_DIR CACHE_DIR GPU_MEM_GB
          SYNTH_DIR BENCH_AUDIO)
MODEL_SCRIPTS="finetune.py logits.py onnx_logits.py"   # exempt from the GPU-VERIFIED marker, not from the watchdog
mkdir -p "$Q/pending" "$Q/running" "$Q/done" "$Q/logs" "$Q/tmp" "$SLOTS"

now() { date +%s; }
now_ms() { date +%s%3N; }
alive() { [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null; }
say() { echo "$(date '+%F %T') $*" >> "$Q/dispatch.log"; }
to_mib() { awk -v g="$1" 'BEGIN { printf "%d", g * 1024 }'; }
ceil_gb() { awk -v g="$1" 'BEGIN { c = int(g); if (c < g) c++; print c }'; }
dispatcher_pid() { local p; p="$(cat "$LOCK/pid" 2>/dev/null)"; alive "$p" && echo "$p"; }
wake() { local p; p="$(dispatcher_pid)" && kill -USR1 "$p" 2>/dev/null; true; }
# "#META verify priority seq need_gb submitted_ms owner": the first line of a job file, read without sourcing it.
meta() { local x; read -r x M_VERIFY M_PRIO M_SEQ M_NEED M_SUB M_OWNER < "$1"; }
card() {  # total, free and used MiB, GPU %
  IFS=, read -r C_TOTAL C_FREE C_USED C_GPU < <(nvidia-smi --query-gpu=memory.total,memory.free,memory.used,utilization.gpu \
    --format=csv,noheader,nounits | head -1 | tr -d ' \r')
}
end_record() {  # id status reason start_ms: written whole, then renamed, so that a reader never sees half of it
  local t="$Q/tmp/$1.end.$$"
  printf 'RC=%s\nSTART=%s\nEND=%s\nREASON=%q\n' "$2" "$4" "$(now_ms)" "$3" > "$t" && mv -f "$t" "$Q/done/$1.end"
}
locked() {  # runs "$@" holding .gpu.admit, the short admission lock the former run.sh took (still taken by its running copies)
  local admit="$here/.gpu.admit" h age
  until mkdir "$admit" 2>/dev/null; do
    h="$(cat "$admit/pid" 2>/dev/null || true)"
    age=$(( $(now) - $(stat -c %Y "$admit" 2>/dev/null || now) ))
    if { [ -n "$h" ] && ! alive "$h"; } || [ "$age" -gt 60 ]; then rm -rf "$admit"; continue; fi
    sleep 0.2
  done
  echo $$ > "$admit/pid"
  "$@"
  rm -rf "$admit"
}

# ---------------------------------------------------------------- submit
submit() {
  local need="" verify=0 prio=0 name="" owner=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --mem) need="$2"; shift 2 ;;
      --verify) verify=1; shift ;;
      --priority) prio="$2"; shift 2 ;;
      --name) name="$2"; shift 2 ;;
      --owner) owner="$2"; shift 2 ;;   # run.sh's pid: the job is cancelled if that process disappears
      --) shift; break ;;
      -*) echo "gpuq: unknown option $1" >&2; return 2 ;;
      *) break ;;
    esac
  done
  local script="${1:-}"; [ -n "$script" ] || { echo "gpuq: submit needs a script" >&2; return 2; }
  shift
  [ -n "${BENCH_DATA:-}" ] || { echo "gpuq: set BENCH_DATA to the bench data folder" >&2; return 2; }
  if [ ! -f "$here/$script" ]; then
    local sub
    for sub in src src/core src/eval src/mech src/data_prep src/tools src/acoustics src/f1; do
      [ -f "$here/$sub/$script" ] && { script="$sub/$script"; break; }
    done
  fi
  [ -f "$here/$script" ] || { echo "gpuq: no $script in $here" >&2; return 2; }
  [[ "$prio" =~ ^-?[0-9]+$ ]] || { echo "gpuq: --priority takes an integer" >&2; return 2; }
  # Scripts whose array work is not yet verified to run on CUDA run only as a supervised first run (--verify, GPU_VERIFY=1 for
  # run.sh) under the strict watchdog. A script carries the line "# GPU-VERIFIED" once such a run showed the GPU doing the work.
  case " $MODEL_SCRIPTS " in
    *" ${script##*/} "*) ;;
    *) if ! grep -q "^# GPU-VERIFIED" "$here/$script" 2>/dev/null; then
         if [ "$verify" = 1 ]; then echo "gpuq: supervised first run of $script (not yet GPU-VERIFIED)." >&2
         else
           echo "gpuq: refused, $script is not marked GPU-VERIFIED. Port it to CUDA, then run it once with GPU_VERIFY=1 (AGENTS.md)." >&2
           return 3
         fi
       fi ;;
  esac
  # finetune.py: 16.4 GB allocated at its peak (100 s batches, fp32, audio held on the GPU); 18 fits beside the ~4 GB other programs keep.
  case "${script##*/}" in finetune.py) need="${need:-${GPU_MEM_GB:-18}}" ;; *) need="${need:-${GPU_MEM_GB:-8}}" ;; esac
  [[ "$need" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "gpuq: --mem takes a number of GB" >&2; return 2; }
  need="$(ceil_gb "$need")"
  # Folders given relative to the caller's directory are made absolute: the supervisor runs elsewhere.
  local v
  for v in BENCH_DATA OUT_DIR RESULTS_DIR CACHE_DIR SYNTH_DIR; do
    if [ -n "${!v:-}" ] && [[ ! "${!v}" =~ ^(/|[A-Za-z]:) ]] && [ -d "${!v}" ]; then
      printf -v "$v" '%s' "$(cd "${!v}" && pwd -W 2>/dev/null || pwd)"; export "${v?}"
    fi
  done
  # The id: a sequence number under a short lock.
  local seq id t
  until mkdir "$Q/seq.lock" 2>/dev/null; do
    [ $(( $(now) - $(stat -c %Y "$Q/seq.lock" 2>/dev/null || now) )) -gt 10 ] && rm -rf "$Q/seq.lock"
    sleep 0.1
  done
  seq=$(( $(cat "$Q/seq" 2>/dev/null || echo 0) + 1 ))
  echo "$seq" > "$Q/seq.new" && mv -f "$Q/seq.new" "$Q/seq"
  rm -rf "$Q/seq.lock"
  id="$(printf 'q%04d' "$seq")"
  t="$Q/tmp/$id.job"
  {
    echo "#META $verify $prio $seq $need $(now_ms) ${owner:--}"
    printf 'ID=%q\nNAME=%q\nSCRIPT=%q\n' "$id" "${name:-${script##*/}}" "$script"
    printf 'ARGS=('; [ $# -eq 0 ] || printf '%q ' "$@"; printf ')\n'
    for v in "${CAPTURED[@]}"; do [ -z "${!v+x}" ] || printf 'export %s=%q\n' "$v" "${!v}"; done
  } > "$t"
  mv "$t" "$Q/pending/$id.job"
  echo "$id"
  if ! dispatcher_pid >/dev/null; then
    bash "$self" dispatch < /dev/null >> "$Q/dispatch.log" 2>&1 &
    disown 2>/dev/null || true
  else
    wake
  fi
}

# ---------------------------------------------------------------- dispatcher
take_lock() {
  if mkdir "$LOCK" 2>/dev/null; then echo $$ > "$LOCK/pid"; else
    local h; h="$(cat "$LOCK/pid" 2>/dev/null)"
    if [ -z "$h" ]; then  # being written, or a holder that died before writing it
      [ $(( $(now) - $(stat -c %Y "$LOCK" 2>/dev/null || now) )) -gt 5 ] || return 1
    elif alive "$h"; then return 1; fi
    # A stale lock is taken over by renaming it away: only one taker's rename succeeds.
    mv "$LOCK" "$LOCK.stale.$$" 2>/dev/null || return 1
    rm -rf "$LOCK.stale.$$"
    mkdir "$LOCK" 2>/dev/null || return 1
    echo $$ > "$LOCK/pid"
  fi
  sleep 0.3
  [ "$(cat "$LOCK/pid" 2>/dev/null)" = "$$" ]
}
drop_lock() { [ "$(cat "$LOCK/pid" 2>/dev/null)" = "$$" ] && rm -rf "$LOCK"; true; }

pending_order() {  # ids in dispatch order: --verify first, then higher priority, then submission order
  local f
  for f in "$Q/pending"/*.job; do
    [ -e "$f" ] || continue
    meta "$f"
    echo "$((1 - M_VERIFY)) $((-M_PRIO)) $M_SEQ $(basename "$f" .job)"
  done | sort -k1,1n -k2,2n -k3,3n | awk '{ print $4 }'
}

reap() {  # jobs whose supervisor vanished, and pending jobs whose owner (run.sh) is gone
  local f id sup start
  for f in "$Q/running"/*.job; do
    [ -e "$f" ] || continue
    id="$(basename "$f" .job)"
    read -r sup start < "$Q/running/$id.sup" 2>/dev/null || continue
    if ! alive "$sup" && [ -e "$f" ] && [ ! -e "$Q/done/$id.end" ]; then
      docker stop "gpuq-$id" >/dev/null 2>&1 || true
      end_record "$id" 125 "supervisor lost" "$start"
      mv -f "$f" "$Q/done/$id.job" 2>/dev/null; rm -f "$Q/running/$id.sup" "$SLOTS/$sup"
      say "$id: supervisor $sup gone, job ended as lost"
    fi
  done
  for f in "$Q/pending"/*.job; do
    [ -e "$f" ] || continue
    meta "$f"
    if [ "$M_OWNER" != - ] && ! alive "$M_OWNER"; then
      id="$(basename "$f" .job)"
      if mv "$f" "$Q/done/$id.job" 2>/dev/null; then end_record "$id" 130 "owner gone before start" ""; say "$id: owner $M_OWNER gone, dropped"; fi
    fi
  done
}

start_job() {  # id need_gb: claims the job (rename) and starts its supervisor
  local id="$1" sup
  mv "$Q/pending/$id.job" "$Q/running/$id.job" 2>/dev/null || return 1
  bash "$self" _supervise "$id" < /dev/null >> "$Q/logs/$id.log" 2>&1 &
  sup=$!
  disown 2>/dev/null || true
  echo "$2" > "$SLOTS/$sup"
  echo "$sup $(now_ms)" > "$Q/running/$id.sup.new" && mv -f "$Q/running/$id.sup.new" "$Q/running/$id.sup"
  say "$id: started (supervisor $sup, $2 GB)"
}

admit() {  # one admission pass over the pending jobs, in order
  local reserved=0 young=0 njobs=0 f p g age id need_mib
  for f in "$SLOTS"/*; do
    [ -e "$f" ] || continue
    p="${f##*/}"
    if alive "$p"; then
      g="$(cat "$f" 2>/dev/null)"; [[ "$g" =~ ^[0-9]+$ ]] || g=0
      reserved=$((reserved + g * 1024)); njobs=$((njobs + 1))
      age=$(( $(now) - $(stat -c %Y "$f" 2>/dev/null || now) ))
      [ "$age" -lt 60 ] && young=$((young + g * 1024))
    else rm -f "$f"; fi
  done
  # A holder of the former single-job lock counts as a large job until it ends.
  p="$(cat "$here/.gpu.lock/pid" 2>/dev/null || true)"
  if alive "$p"; then reserved=$((reserved + 20480)); njobs=$((njobs + 1)); fi
  card
  for id in "$@"; do
    [ -e "$Q/pending/$id.job" ] || continue
    meta "$Q/pending/$id.job"
    need_mib=$((M_NEED * 1024))
    if [ "$njobs" -lt "$MAX_JOBS" ] && [ $((C_TOTAL - reserved)) -ge "$need_mib" ] \
       && [ $((C_FREE - young)) -ge $((need_mib + MARGIN_MIB)) ]; then
      start_job "$id" "$M_NEED" || continue
      reserved=$((reserved + need_mib)); young=$((young + need_mib)); njobs=$((njobs + 1))
    elif [ "$M_VERIFY" = 1 ] || [ $(( $(now_ms) - M_SUB )) -gt $((STARVE * 1000)) ]; then
      break  # nothing passes a supervised first run, nor a job that has waited too long
    fi
  done
}

dispatch() {
  trap '' HUP
  take_lock || exit 0
  trap 'drop_lock' EXIT
  trap ':' USR1
  say "dispatcher $$ started"
  local idle_since order s
  idle_since=$(now)
  while :; do
    [ "$(cat "$LOCK/pid" 2>/dev/null)" = "$$" ] || { say "dispatcher $$: lock taken over, exiting"; trap - EXIT; exit 0; }
    reap
    mapfile -t order < <(pending_order)
    if [ ${#order[@]} -eq 0 ]; then
      if [ $(( $(now) - idle_since )) -ge "$IDLE" ]; then
        drop_lock
        # A job submitted while the lock was being dropped saw a live dispatcher and did not start one: take the queue back.
        if compgen -G "$Q/pending/*.job" >/dev/null && take_lock; then idle_since=$(now); continue; fi
        say "dispatcher $$: queue empty for ${IDLE} s, exiting"; trap - EXIT; exit 0
      fi
    else
      idle_since=$(now)
      locked admit "${order[@]}"
    fi
    sleep 2 & s=$!
    wait "$s" 2>/dev/null; kill "$s" 2>/dev/null
  done
}

# ---------------------------------------------------------------- supervisor (one per running job)
supervise() {
  trap '' HUP
  local id="$1" f="$Q/running/$1.job" v name start rc=0 reason="" job strike=0 last cpu gpu cpu_bound limit verify
  for v in "${CAPTURED[@]}" ID NAME SCRIPT ARGS; do unset "$v"; done
  meta "$f"; verify="$M_VERIFY"
  # shellcheck disable=SC1090
  source <(tail -n +2 "$f")
  read -r _ start < "$Q/running/$id.sup" 2>/dev/null || start="$(now_ms)"
  name="gpuq-$id"
  finish() {
    end_record "$id" "$rc" "$reason" "$start"
    mv -f "$f" "$Q/done/$id.job" 2>/dev/null; rm -f "$Q/running/$id.sup" "$Q/running/$id.cancel" "$SLOTS/$$"
    wake
  }
  stop_container() { docker stop "$name" >/dev/null 2>&1 || true; }
  trap 'stop_container; rc=125; reason="supervisor stopped"; finish; exit 125' TERM INT
  echo "gpuq: $id ($NAME) started $(date '+%F %T'), ${M_NEED} GB reserved"
  if [ -e "$Q/running/$id.cancel" ]; then rc=130; reason="cancelled"; finish; return; fi
  local data="$BENCH_DATA" extra=()
  [ -z "${RESULTS_DIR:-}" ] || extra+=(-v "$RESULTS_DIR:/results")
  [ -z "${CACHE_DIR:-}" ] || extra+=(-v "$CACHE_DIR:/cache")
  # The private synthetic bench, read only as /bench (its path stays in the caller's environment); BENCH_AUDIO, another audio
  # folder of it mounted over /bench/wav.
  [ -z "${SYNTH_DIR:-}" ] || extra+=(-v "$SYNTH_DIR:/bench:ro")
  [ -z "${SYNTH_DIR:-}" ] || [ -z "${BENCH_AUDIO:-}" ] || extra+=(-v "$SYNTH_DIR/$BENCH_AUDIO:/bench/wav:ro")
  docker build -q -t british-phone-recognizer "$here" >/dev/null
  # The GPU does the work; the CPU only feeds it: two cores and two threads per library, never more.
  MSYS_NO_PATHCONV=1 docker run --rm --name "$name" --label "gpuq.id=$id" --gpus all --cpus 2 -e OMP_NUM_THREADS=2 \
    -e MKL_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e NUMEXPR_NUM_THREADS=2 --shm-size 8g \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e L2A_SPEAKERS -e OUT_TAG -e UNMERGED -e CORPORA -e ORT_PROVIDER \
    -e DECIMALS -e BENCH_AUDIO -e PYTHONPATH=/src:/src/src:/src/src/core -v "$here:/src:ro" -v "$data:/data:ro" -v "${OUT_DIR:-$data/precomputed}:/out" \
    ${extra[@]+"${extra[@]}"} -v pron-hf-cache:/root/.cache/huggingface british-phone-recognizer \
    python -u "/src/$SCRIPT" /data /out ${ARGS[@]+"${ARGS[@]}"} &
  job=$!
  # Watchdog: a container above 1.2 CPU cores while the GPU is below half busy is computing on the CPU (analysis scripts: above
  # 1.2 cores whatever the GPU does). After `limit` seconds of that in a row (60 in a supervised first run, 90 otherwise) it is
  # stopped and the event logged in .gpu.cpu-kills.log. The first GRACE seconds (Python, CUDA and model start-up) never count.
  limit=90; [ "$verify" = 1 ] && limit=60
  last=$(now)
  while alive "$job"; do
    sleep 5
    alive "$job" || break
    if [ -e "$Q/running/$id.cancel" ]; then reason="cancelled"; rc=130; stop_container; break; fi
    if [ "$M_OWNER" != - ] && ! alive "$M_OWNER"; then reason="owner gone"; rc=130; stop_container; break; fi
    if [ $(( $(now_ms) - start )) -lt $((GRACE * 1000)) ]; then last=$(now); continue; fi
    cpu="$(docker stats --no-stream --format '{{.CPUPerc}}' "$name" 2>/dev/null | tr -d '%\r' | cut -d. -f1 || true)"
    [ -n "$cpu" ] || continue  # the container has ended
    card; gpu="${C_GPU:-0}"
    cpu_bound=0
    case " $MODEL_SCRIPTS " in
      *" ${SCRIPT##*/} "*) [ "$cpu" -gt 120 ] && [ "$gpu" -lt 50 ] && cpu_bound=1 ;;
      *) [ "$cpu" -gt 120 ] && cpu_bound=1 ;;
    esac
    if [ "$cpu_bound" = 1 ]; then strike=$((strike + $(now) - last)); else strike=0; fi
    last=$(now)
    if [ "$strike" -ge "$limit" ]; then
      echo "$(date '+%F %T') $SCRIPT stopped: CPU ${cpu} % with the GPU at ${gpu} % for ${strike} s" >> "$here/.gpu.cpu-kills.log"
      echo "gpuq: $SCRIPT stopped, it computes on the CPU (CPU ${cpu} %, GPU ${gpu} %). Port it to CUDA (AGENTS.md)."
      reason="watchdog: CPU ${cpu} %, GPU ${gpu} %"; rc=4; stop_container; break
    fi
  done
  if [ -z "$reason" ]; then wait "$job"; rc=$?; reason="exited"; else wait "$job" 2>/dev/null; fi
  finish
}

# ---------------------------------------------------------------- wait, cancel, status, timeline
where() {  # pending, running, done or nothing
  local s; for s in done running pending; do [ -e "$Q/$s/$1.job" ] && { echo "$s"; return; }; done; [ -e "$Q/done/$1.end" ] && echo done
}

waitjob() {
  local id="" follow=0 log off=0 size RC START END REASON
  for a in "$@"; do case "$a" in --follow) follow=1 ;; *) id="$a" ;; esac; done
  [ -n "$(where "$id")" ] || { echo "gpuq: no job $id" >&2; return 2; }
  log="$Q/logs/$id.log"
  flush() {
    [ "$follow" = 1 ] && [ -e "$log" ] || return 0
    size=$(stat -c %s "$log" 2>/dev/null || echo "$off")
    if [ "$size" -gt "$off" ]; then tail -c +$((off + 1)) "$log" | head -c $((size - off)); off=$size; fi
  }
  while [ ! -e "$Q/done/$id.end" ]; do flush; sleep 1; done
  flush
  # shellcheck disable=SC1090
  source "$Q/done/$id.end"
  echo "gpuq: $id exit $RC ($REASON) log $log" >&2
  return "$RC"
}

cancel() {
  local id="$1"
  if mv "$Q/pending/$id.job" "$Q/done/$id.job" 2>/dev/null; then end_record "$id" 130 "cancelled before start" ""; echo "$id cancelled"
  elif [ -e "$Q/running/$id.job" ]; then : > "$Q/running/$id.cancel"; echo "$id: stopping"
  else echo "gpuq: $id is not pending or running" >&2; return 1; fi
  wake
}

hms() { [ -n "${1:-}" ] && date -d "@$(( $1 / 1000 ))" +%T || echo "-"; }
dur() { local s=$(( ${1:-0} / 1000 )); printf '%dm%02ds' $((s / 60)) $((s % 60)); }

status() {
  local f id sup start known=" " p stats line name cpu
  card
  local d; d="$(dispatcher_pid)" || d="none"
  printf 'card: %s / %s MiB used, GPU %s %%   dispatcher: %s   max jobs %s\n' "$C_USED" "$C_TOTAL" "$C_GPU" "$d" "$MAX_JOBS"
  stats="$(docker stats --no-stream --format '{{.Name}} {{.CPUPerc}}' 2>/dev/null | tr -d '\r')"
  echo "RUNNING"
  for f in "$Q/running"/*.job; do
    [ -e "$f" ] || continue
    id="$(basename "$f" .job)"; meta "$f"
    read -r sup start < "$Q/running/$id.sup" 2>/dev/null || { sup=?; start=$(now_ms); }
    known+="$sup "
    cpu="$(awk -v n="gpuq-$id" '$1 == n { print $2 }' <<< "$stats")"
    printf '  %s  %-34s %3s GB  %8s  CPU %-7s %s\n' "$id" "$(sed -n 's/^NAME=//p' "$f" | head -1)" "$M_NEED" \
      "$(dur $(( $(now_ms) - start )))" "${cpu:--}" "$( [ "$M_VERIFY" = 1 ] && echo verify)"
  done
  for f in "$SLOTS"/*; do  # reservations of the former run.sh still running
    [ -e "$f" ] || continue; p="${f##*/}"
    [[ "$known" == *" $p "* ]] || ! alive "$p" || printf '  legacy run.sh pid %s  %s GB\n' "$p" "$(cat "$f")"
  done
  while read -r name cpu; do [ -n "$name" ] && printf '  legacy container %s  CPU %s\n' "$name" "$cpu"; done < <(grep '^gpujob-' <<< "$stats")
  echo "PENDING (dispatch order)"
  while read -r id; do
    [ -n "$id" ] || continue; meta "$Q/pending/$id.job" 2>/dev/null || continue
    printf '  %s  %-34s %3s GB  waited %s  priority %s%s\n' "$id" "$(sed -n 's/^NAME=//p' "$Q/pending/$id.job" | head -1)" \
      "$M_NEED" "$(dur $(( $(now_ms) - M_SUB )))" "$M_PRIO" "$( [ "$M_VERIFY" = 1 ] && echo ', verify')"
  done < <(pending_order)
  echo "DONE (last 8)"
  for f in $(ls -t "$Q/done"/*.end 2>/dev/null | head -8); do
    id="$(basename "$f" .end)"
    local RC START END REASON; source "$f"
    printf '  %s  %-34s exit %-3s %-22s %s  ended %s\n' "$id" "$(sed -n 's/^NAME=//p' "$Q/done/$id.job" 2>/dev/null | head -1)" \
      "$RC" "$REASON" "$( [ -n "$START" ] && dur $((END - START)) || echo '-')" "$(hms "$END")"
  done
  return 0
}

timeline() {  # the last N started jobs by start time, and the gaps during which no queued job ran
  local n="${1:-20}" f id start end rows=()
  for f in "$Q/done"/*.end "$Q/running"/*.sup; do
    [ -e "$f" ] || continue
    if [[ "$f" == *.end ]]; then
      id="$(basename "$f" .end)"; local RC START END REASON; source "$f"; [ -n "$START" ] || continue; start=$START; end=$END
    else id="$(basename "$f" .sup)"; read -r _ start < "$f"; end=-; fi
    rows+=("$start $end $id")
  done
  printf '%s\n' "${rows[@]}" | sort -n | tail -n "$n" | {
    local covered=0 s e i name mem
    printf '  %-6s %-9s %-9s %-9s %4s  %s\n' id start end duration GB name
    while read -r s e i; do
      [ -n "$s" ] || continue
      if [ "$covered" -gt 0 ] && [ "$s" -gt "$covered" ]; then
        printf '  -- %s s with no queued job running\n' "$(awk -v g=$((s - covered)) 'BEGIN { printf "%.1f", g / 1000 }')"
      fi
      name="$(sed -n 's/^NAME=//p' "$Q"/*/"$i.job" 2>/dev/null | head -1)"; meta "$(ls "$Q"/*/"$i.job" | head -1)"
      printf '  %-6s %-9s %-9s %-9s %4s  %s\n' "$i" "$(hms "$s")" "$( [ "$e" = - ] && echo running || hms "$e")" \
        "$( [ "$e" = - ] && dur $(( $(now_ms) - s )) || dur $((e - s)))" "$M_NEED" "$name"
      [ "$e" = - ] && e=$(now_ms)
      [ "$e" -gt "$covered" ] && covered=$e
    done
  }
}

cmd="${1:-status}"; shift || true
case "$cmd" in
  submit) submit "$@" ;;
  wait) waitjob "$@" ;;
  status) status ;;
  timeline) timeline "$@" ;;
  cancel) cancel "$@" ;;
  dispatch) dispatch ;;
  _supervise) supervise "$@" ;;
  *) sed -n '3,12p' "$self" >&2; exit 2 ;;
esac
