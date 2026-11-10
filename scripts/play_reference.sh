#!/usr/bin/env bash
# Open the game window and run the verified reference visual policy at 60 FPS.
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$task_root"

export FCA_GAMES="$task_root/configs/games_reference.toml"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

display_args=(--show)
if [[ "${1:-}" == "--headless" ]]; then
    display_args=()
    shift
fi

for task_asset in \
    .venv/bin/python \
    data/roms_reference/smb_world.nes \
    data/local_policy/reference_fceux_vision_ending.npz \
    data/local_policy/reference_fceux_32_events.npz \
    data/local_policy/reference_smb_screen_font.npz; do
    if [[ ! -f "$task_asset" ]]; then
        printf 'Missing required file: %s/%s\nSee docs/visual-reference-32-2026-11-10.md\n' \
            "$task_root" "$task_asset" >&2
        exit 2
    fi
done

task_result="runs/visual-$(date +%Y%m%d-%H%M%S)-$$/result.json"
exec "$task_root/.venv/bin/python" -u "$task_root/scripts/play_screen.py" \
    --game supermario_reference --policy memory --backend fceux \
    "${display_args[@]}" \
    --model data/local_policy/reference_fceux_vision_ending.npz \
    --events data/local_policy/reference_fceux_32_events.npz \
    --smb-font data/local_policy/reference_smb_screen_font.npz \
    --max-frames 70000 --out "$task_result" "$@"
