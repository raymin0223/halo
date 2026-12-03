#!/usr/bin/env bash
# Grade a completed SWE run in the prepared local QEMU guest. Safe to restart.
set -euo pipefail
cd "$(dirname "$0")/../../.."
output=$(realpath -e "${1:?supply the SWE run directory}")
vm=$(realpath -e private_record/phase1/swe-vm)
ssh_guest=(bash "$vm/guest-ssh.sh")
scratch=/tmp/halo-swe-qemu-$(id -u)
mkdir -p -m 700 "$scratch"
exec 9>"$output/grade-queue.lock"
flock -n 9 || { echo "Another SWE grading queue owns this output."; exit 1; }
status() {
  date -u "+%FT%TZ $*" | tee "$output/grade-status.tmp"
  mv "$output/grade-status.tmp" "$output/grade-status.txt"
}
trap 'status "Queue stopped at line $LINENO (exit $?)"; exit 1' ERR
if [[ -f "$output/scores.json" ]]; then status "Scores already present"; exit 0; fi
exec 8>"$vm/worker.lock"
flock -n 8 || { echo "Another evaluation is using the SWE guest."; exit 1; }
wait_ssh() {
  for ((n=0; n<240; n++)); do
    if "${ssh_guest[@]}" 'sudo -n docker info >/dev/null 2>&1' </dev/null >/dev/null 2>&1; then return; fi
    sleep 5
  done
  return 1
}
guest_alive() {
  [[ -s "$vm/qemu.pid" ]] && [[ $(ps -p "$(cat "$vm/qemu.pid")" -o comm=) == qemu-system-x86* ]]
}
sealed() {
  guest_alive && tr '\0' '\n' <"/proc/$(cat "$vm/qemu.pid")/cmdline" | rg -q 'user,id=nat,restrict=on,'
}
if ! sealed; then
  status "Preparing trusted benchmark images in the guest"
  if ! guest_alive; then bash "$vm/start-guest.sh" prepare; fi
  wait_ssh
  "${ssh_guest[@]}" 'sudo -n usermod -aG docker evaluator; sudo -n docker version --format "Guest Docker {{.Server.Version}}"'
  "${ssh_guest[@]}" 'cat > /tmp/swe-images.txt' < "$vm/images.txt"
  "${ssh_guest[@]}" 'sudo -n bash -s' <<'GUEST'
set -euo pipefail
mkdir -p /var/tmp/swe-image-logs
xargs -r -P 3 -n 1 bash -c '
  image=$0
  log=/var/tmp/swe-image-logs/${image##*/}
  if ! docker image inspect "$image" >/dev/null 2>&1; then
    for attempt in 1 2 3; do
      if docker pull "$image" >"$log" 2>&1; then break; fi
      tail -2 "$log" >&2; sleep 10
    done
  fi
  date -u +%FT%TZ; docker image inspect "$image" --format "{{index .RepoTags 0}} {{.Size}}"
' < /tmp/swe-images.txt
GUEST
  status "Shutting down the preparation guest to disable outbound networking"
  "${ssh_guest[@]}" 'sudo -n sync; sudo -n systemctl poweroff --no-block' || :
  for ((n=0; n<120; n++)); do
    if ! guest_alive; then break; fi
    sleep 2
  done
  if guest_alive; then echo "Guest shutdown incomplete"; exit 1; fi
  cp "$vm/serial.log" "$vm/serial-prepare.log"
  bash "$vm/start-guest.sh" grade
fi
sealed
wait_ssh
# Verify rootless host access is confined to the guest. Model weights and host directories are never mounted.
"${ssh_guest[@]}" 'docker info >/dev/null && ! curl --noproxy "*" -sfS --connect-timeout 2 --max-time 4 http://10.0.2.2:18760/v1/models >/dev/null && ! curl --noproxy "*" -sfS --connect-timeout 2 --max-time 4 https://example.com/ >/dev/null'
# Snapshot the mutable registry tags as content-addressed image IDs, for both checkpoints.
"${ssh_guest[@]}" 'xargs -r docker image inspect --format "{{json .RepoTags}} {{json .RepoDigests}} {{.Id}}"' < "$vm/images.txt" > "$output/official-image-digests.tmp"
[[ $(wc -l < "$output/official-image-digests.tmp") -eq 48 ]]
mv "$output/official-image-digests.tmp" "$output/official-image-digests.txt"
status "Guest sealed; waiting for 48 generated patches"
while ! python - "$output/generation-progress.json" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
if not p.is_file(): sys.exit(1)
v=json.loads(p.read_text())
sys.exit(0 if v["total"]==48 and len(set(v["completed_ids"]))==48 else 1)
PY
do sleep 10; done
socket="$scratch/grade-docker.sock"
control="$scratch/grade-ssh-control"
if [[ -S "$control" ]]; then ssh -S "$control" -O exit evaluator@127.0.0.1 >/dev/null 2>&1 || :; fi
rm -f "$socket"
ssh -fNT -M -S "$control" -o BatchMode=yes -o ExitOnForwardFailure=yes -o IdentitiesOnly=yes \
  -o StrictHostKeyChecking=yes -o UserKnownHostsFile="$vm/guest-knownhosts" -i "$vm/vm-access-ed25519" \
  -p 23952 -L "$socket:/var/run/docker.sock" evaluator@127.0.0.1
trap 'ssh -S "$control" -O exit evaluator@127.0.0.1 >/dev/null 2>&1 || :' EXIT
export DOCKER_HOST="unix://$socket"
status "Running the official 48-issue Docker grader inside the sealed guest"
private_record/.venv-swe/bin/python -c 'import docker; c=docker.from_env(); assert c.ping(); print("Guest Docker", c.version()["Version"], flush=True)'
private_record/.venv-swe/bin/python -u competition/gemma12b/agents/swe.py grade --output "$output"
status "Official SWE-bench scores written"
"${ssh_guest[@]}" 'sudo -n sync; sudo -n systemctl poweroff --no-block' || :
