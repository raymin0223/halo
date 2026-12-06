#!/usr/bin/env bash
# Run one grader controller against a disposable overlay of the prewarmed private guest.
set -euo pipefail
umask 077
root=${HALO_SWE_CHECKOUT:-$(cd "$(dirname "$0")/../../.." && pwd)}
# The launcher can outlive a checkout update; copy its current version before any blocking operation.
if [[ -z ${HALO_SWE_LAUNCH_COPY:-} ]]; then
    copy=$(mktemp /tmp/halo-mixed-worker-XXXXXXXX.sh)
    cp "$0" "$copy"
    code=0
    HALO_SWE_LAUNCH_COPY=$copy HALO_SWE_CHECKOUT=$root bash "$copy" "$@" || code=$?
    rm -f "$copy"
    exit "$code"
fi
vm=$root/private_record/phase1/swe-vm
fixture=$root/private_record/phase1/jobs/smith-prettytable-grader-20261204
guest_cpus=${HALO_SWE_GUEST_CPUS-4}
case $guest_cpus in
    4) guest_ram=12G ;;
    8) guest_ram=24G ;;
    *) echo 'HALO_SWE_GUEST_CPUS must be 4 or 8' >&2; exit 2 ;;
esac

# Keep VM and image locks in the launcher rather than in the daemons it starts.
without_launcher_locks() { "$@" 5>&- 6>&- 7>&- 8>&- 9>&-; }

run_native() (
    local cwd=$1 socket=$2 module=$3
    shift 3
    local py=$root/private_record/.venv-swe/bin/python
    local control_memory=
    if [[ ${controls:-false} == true ]]; then control_memory=${guest_ram%G}; fi
    cd "$cwd"
    env -i PATH="$fixture/bin:/usr/local/bin:/usr/bin:/bin" LC_ALL=C.UTF-8 USER=osi_lab \
        PYTHONPATH="$root:$fixture/SWE-smith-9b74ac08118a85c39c356802f7961893af73e07f" PYTHONDONTWRITEBYTECODE=1 \
        SMITH_TRAIN_PYTHON="$py" DOCKER_HOST="unix://$socket" HALO_SWE_PATCH_CPUS="${HALO_SWE_PATCH_CPUS-2}" \
        HALO_SWE_PATCH_WORKERS="${HALO_SWE_PATCH_WORKERS-}" HALO_SWE_GUEST_CPUS="$guest_cpus" \
        HALO_SWE_SLOT_DIR="${HALO_SWE_SLOT_DIR-}" \
        HALO_SWE_CONTROL_GUEST_MEMORY_GIB="$control_memory" \
        "$py" -m "competition.gemma12b.mixed_rl.$module" "$@"
)
if [[ ${1:-} == --reuse-guest ]]; then
    if [[ $# != 6 || $3 != --instance || $5 != --batch || ! $2 =~ ^/tmp/halo-swe-[[:alnum:]_]{8}/docker\.sock$ ]]; then
        echo 'Expected a local guest socket, issue and patch batch.' >&2
        exit 2
    fi
    socket=$2
    guest_dir=${socket%/*}
    if [[ ! -S $socket || ! -f $guest_dir/instance || $(<"$guest_dir/instance") != "$4" ]]; then
        echo 'Missing live socket for this SWE issue.' >&2
        exit 75
    fi
    active_guest_cpus=4
    if [[ -f $guest_dir/guest-cpus ]]; then active_guest_cpus=$(<"$guest_dir/guest-cpus"); fi
    if [[ $guest_cpus != "$active_guest_cpus" ]]; then
        echo 'Live SWE guest CPU count does not match this grading request.' >&2
        exit 75
    fi
    # Native harnesses write per-issue logs relative to cwd. Each batch gets a fresh directory.
    scratch=$(mktemp -d "$guest_dir/grade-XXXXXXXX")
    trap 'rm -rf "$scratch"' EXIT
    shift 2
    run_native "$scratch" "$socket" software_batch --borrow-guest "$@"
    exit 0
fi
q=$vm/qemu-root
module=software_native
image_tar=$fixture/prettytable.tar
image_tag=jyangballin/swesmith.x86_64.prettytable_1776_prettytable.ca90b055:i-was-a-digest
args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
    if [[ ${args[i]} == --batch ]]; then batch=true; fi
    if [[ ${args[i]} == --controls ]]; then controls=true; fi
    if [[ ${args[i]} == --warm || ${args[i]} == --warm-bounded ]]; then warm=true; fi
    if [[ ${args[i]} == --warm-bounded ]]; then bounded_cache=true; fi
    if [[ ${args[i]} == --actor-socket ]]; then actor_ready=${args[i+1]}; fi
    if [[ ${args[i]} == --instance ]]; then
        instance=${args[i+1]:-}
        if [[ $instance =~ ^[[:alnum:]_.-]+__[[:alnum:]_.-]+-[0-9]+$ ]]; then
            module=software_gym
            gym_data=$root/private_record/phase1/mixed-rl/software/gym-fixtures/$instance
            image_tar="$gym_data/image.tar"
            if [[ ! -f $gym_data/binding.json || ! -s $image_tar ]]; then
                echo 'Prepare the Gym image and its pinned inputs with software_gym --prepare first.' >&2
                exit 75
            fi
            image_tag=$(python -c 'import sys,json;print(json.load(open(sys.argv[1]))["image"]+":i-was-a-digest")' "$gym_data/binding.json")
        elif [[ $instance =~ ^[[:alnum:]_.-]+$ && $instance != prettytable__prettytable.ca90b055.* ]]; then
            smith_data=$root/private_record/phase1/mixed-rl/software/smith-fixtures/$instance
            image_tar="$smith_data/image.tar"
            if [[ ! -f $smith_data/binding.json || ! -s $image_tar ]]; then
                echo 'Prepare this Smith image and issue branch with software_smith first.' >&2
                exit 75
            fi
            image_tag=$(python -c 'import sys,json;print(json.load(open(sys.argv[1]))["public_image"]+":i-was-a-digest")' "$smith_data/binding.json")
        fi
    fi
done
if [[ ${controls:-false} == true && $guest_cpus == 4 && ${HALO_SWE_PATCH_CPUS:-2} == 2 ]]; then
    case ${HALO_SWE_CONTROL_GUEST_MEMORY_GIB:-12} in
        8) guest_ram=8G ;;
        12) ;;
        *) echo 'HALO_SWE_CONTROL_GUEST_MEMORY_GIB must be 8 or 12' >&2; exit 2 ;;
    esac
fi
slot_root=${HALO_SWE_SLOT_DIR:-$root/private_record/phase1/mixed-rl/software/worker-slots}
mkdir -p "$slot_root"
exec 4>"$slot_root/allocation.lock"
flock -x 4
slot=
for candidate in {0..7}; do
    exec 9>"$slot_root/$candidate.lock"
    if flock -n 9; then
        slot=$candidate
        break
    fi
    exec 9>&-
done
if [[ -z $slot ]]; then echo 'All eight grading slots are occupied' >&2; exit 75; fi
if [[ $guest_cpus == 8 ]]; then
    extra_slot=
    for candidate in {0..7}; do
        if [[ $candidate == "$slot" ]]; then continue; fi
        exec 5>"$slot_root/$candidate.lock"
        if flock -n 5; then
            extra_slot=$candidate
            break
        fi
        exec 5>&-
    done
    if [[ -z $extra_slot ]]; then echo 'Two grading slots are needed for an 8-vCPU guest' >&2; exit 75; fi
fi
exec 4>&-
# The backing image is shared with the existing SWE evaluator, whose writes use this lock exclusively.
exec 8<>"$vm/worker.lock"
flock -s -n 8 || { echo 'Shared SWE backing image is in use by a writer' >&2; exit 75; }
# Reuse untouched snapshots for fixtures that point to the same official image.
cache_root="$root/private_record/phase1/mixed-rl/software/worker-images"
image_path=$(readlink -f -- "$image_tar")
snapshot_identity() {
    stat -Lc '%n %s %i %Y %y' "$vm/grading-overlay.qcow2" "$vm/noble-server-cloudimg-amd64.img" "$1" | sha256sum | cut -d' ' -f1
}
cache="$cache_root/$(snapshot_identity "$image_path")"
if [[ $image_path != "$image_tar" && ! -s "$cache/guest.qcow2" ]]; then
    legacy_cache="$cache_root/$(snapshot_identity "$image_tar")"
    if [[ -s "$legacy_cache/guest.qcow2" ]]; then cache=$legacy_cache; fi
fi
mkdir -p "$cache"
backing="$vm/grading-overlay.qcow2"
if [[ ${HALO_SWE_REQUIRE_WARM_GUEST:-0} == 1 && ! -s "$cache/guest.qcow2" ]]; then
    echo 'No warm SWE spare guest snapshot available' >&2
    exit 75
fi
# Automatic warm snapshots share a 128 GiB disk budget. Full caches fall back to cold guests.
cache_limit_kib=$((128 * 1024 * 1024))
cache_used_kib() { du -sk "$cache_root" | cut -f1; }
if [[ ${warm:-false} == true ]]; then
    exec 7>"$cache/prepare.lock"
    flock 7
    if [[ -s "$cache/guest.qcow2" ]]; then exit 0; fi
    if [[ ${bounded_cache:-false} == true && $(cache_used_kib) -ge $cache_limit_kib ]]; then exit 0; fi
elif [[ -s "$cache/guest.qcow2" ]]; then
    backing="$cache/guest.qcow2"
fi
port=$((23960 + slot))
work=$(mktemp -d /tmp/halo-swe-XXXXXXXX)
disk_work=
guest_is_live() {
    [[ -r /proc/$1/cmdline ]] && tr '\0' '\n' <"/proc/$1/cmdline" | grep -Fxq "halo-mixed-$slot"
}
cleanup() {
    local pid
    if [[ -f "$work/qemu.pid" ]]; then
        pid=$(cat "$work/qemu.pid")
        if guest_is_live "$pid"; then
            kill "$pid" 2>/dev/null || true
            for _ in {1..20}; do guest_is_live "$pid" || break; sleep 0.1; done
            if guest_is_live "$pid"; then kill -KILL "$pid" 2>/dev/null || true; fi
        fi
    fi
    rm -rf -- "$work" "$disk_work"
}
trap cleanup EXIT
trap 'exit 143' TERM
# Keep guest disk writes off the default /tmp tmpfs and sockets at their short, fixed path.
disk_work=$(mktemp -d -p "${TMPDIR:-/var/tmp}" halo-swe-disk-XXXXXXXX)
overlay=$disk_work/guest.qcow2
export QEMU_MODULE_DIR="$q/usr/lib/x86_64-linux-gnu/qemu"
export LD_LIBRARY_PATH="$q/usr/lib/x86_64-linux-gnu"
"$q/usr/bin/qemu-img" create -q -f qcow2 -F qcow2 -b "$backing" "$overlay"
without_launcher_locks "$q/usr/bin/qemu-system-x86_64" -name "halo-mixed-$slot" -machine q35 -accel tcg,thread=multi \
    -cpu max -smp "$guest_cpus" -m "$guest_ram" -nodefaults -display none -monitor none -daemonize -pidfile "$work/qemu.pid" \
    -L "$q/usr/share/qemu" -bios "$q/usr/share/seabios/bios-256k.bin" -serial "file:$work/serial.log" \
    -drive "if=none,id=guest,file=$overlay,format=qcow2" -device virtio-blk-pci,drive=guest,bootindex=1 \
    -drive "if=none,id=seed,file=$vm/cloud-seed.iso,readonly=on,format=raw" -device virtio-blk-pci,drive=seed \
    -drive "if=none,id=image,file=$image_tar,readonly=on,format=raw" -device virtio-blk-pci,drive=image,serial=haloimage \
    -netdev "user,id=nat,restrict=on,hostfwd=tcp:127.0.0.1:$port-:22" -device virtio-net-pci,netdev=nat,romfile=
unset LD_LIBRARY_PATH
ssh_opts=(-o BatchMode=yes -o ConnectTimeout=3 -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes \
    -o "UserKnownHostsFile=$vm/guest-knownhosts" -o 'HostKeyAlias=[127.0.0.1]:23952' -i "$vm/vm-access-ed25519" -p "$port")
ready=false
for _ in {1..75}; do
    if ssh "${ssh_opts[@]}" evaluator@127.0.0.1 sudo -n docker info > /dev/null 2>&1; then ready=true; break; fi
    sleep 2
done
if [[ $ready != true ]]; then tail "$work/serial.log" >&2; exit 75; fi
ssh "${ssh_opts[@]}" evaluator@127.0.0.1     "sudo -n docker image inspect '$image_tag' >/dev/null 2>&1 || sudo -n docker load --input /dev/disk/by-id/virtio-haloimage"
if [[ ${warm:-false} == true ]]; then
    ssh "${ssh_opts[@]}" evaluator@127.0.0.1 'sudo -n sync; sudo -n systemctl poweroff --no-block'
    for _ in {1..120}; do [[ ! -e "$work/qemu.pid" ]] && break; sleep 1; done
    if [[ -e "$work/qemu.pid" ]]; then echo 'Guest shutdown incomplete; refusing to cache' >&2; exit 75; fi
    LD_LIBRARY_PATH="$q/usr/lib/x86_64-linux-gnu" "$q/usr/bin/qemu-img" check -q "$overlay"
    exec 6>"$cache_root/publication.lock"
    flock 6
    if [[ ${bounded_cache:-false} == true ]]; then
        snapshot_kib=$(du -sk "$overlay" | cut -f1)
        if (( $(cache_used_kib) + snapshot_kib > cache_limit_kib )); then exit 0; fi
    fi
    cp --sparse=always "$overlay" "$cache/guest.tmp"
    mv "$cache/guest.tmp" "$cache/guest.qcow2"
    exit 0
fi
without_launcher_locks ssh -fNT -M -S "$work/ssh.sock" "${ssh_opts[@]}" -o ExitOnForwardFailure=yes \
    -L "$work/docker.sock:/var/run/docker.sock" evaluator@127.0.0.1
if [[ -n ${actor_ready:-} ]]; then
    printf '%s\n' "$instance" > "$work/instance"
    printf '%s\n' "$guest_cpus" > "$work/guest-cpus"
    printf '%s\n' "$work/docker.sock" > "$actor_ready.tmp"
    mv "$actor_ready.tmp" "$actor_ready"
    # The owner holds stdin open until the last independent rollout container is gone.
    read -r _ || true
    exit 0
fi
# Arguments are absolute paths because native harness logs are isolated per guest invocation.
if [[ ${batch:-false} == true ]]; then module=software_batch; fi
without_launcher_locks run_native "$work" "$work/docker.sock" "$module" "$@"
