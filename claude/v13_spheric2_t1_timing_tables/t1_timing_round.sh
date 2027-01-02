#!/bin/bash
# t1_timing_round.sh ROUND SETTING [SETTING ...] - brief T1, step 4c: one round of the timing comparison on
# SPHERIC test 2 at 5 mm, 6 s, no output, nothing else on the machine. Settings, in the order given:
#   A  ours, the free-surface configuration, a defrag every 25 steps: both cards one card each at the same time,
#      then two cards with the moving cut (a look at the load every 200 steps); in round 1 also the fixed cut
#   B  DualSPHysics v6.0, the settings of its packaged dam-break example
#   C  B with Fourtakas' density diffusion
#   D  DualSPHysics, the equal settings with the laminar viscosity 1e-6
#      (B, C, D: both cards one card each at the same time, then its multi-GPU solver on both cards)
#   E  our framework with the one-sweep scheme (B's algorithm), B's step count, a defrag every 50 steps: both cards
#      one card each, then two cards with the moving cut (run-time grids, a look at the load every 200 steps)
# Results: ours in claude/v13_spheric2_t1_timing_{ours,single_sweep} (runs.csv, trial = ROUND), DualSPHysics in
# its run folder's records_T1_timing.log and per-run Run.out; GPU samples beside them.
ROUND=$1; shift
V13=/c/Users/cchen/PycharmProjects/vulkan-demo-v13-dlb
DS=/c/Users/cchen/bench/dualsphysics_v6/runs/03_Spheric2
PY=/c/Users/cchen/PycharmProjects/vulkan-demo/.venv/Scripts/python.exe
export OPENBLAS_NUM_THREADS=1 PYTHONIOENCODING=utf-8
QUERY=timestamp,index,utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm

ours() {  # output folder, case directory, case file, steps, limit, configurations, extra options...
    local out=$1 case_directory=$2 case_file=$3 steps=$4 limit=$5 configurations=$6
    shift 6
    cd $V13 || exit 1
    $PY -X utf8 experiment/v13/analysis/dambreak_trials.py --out $out --case $case_directory --case-file $case_file \
        --steps $steps --first-trial $ROUND --trials 1 --limit-seconds $limit --configurations $configurations "$@" \
        | grep -E "^trial"
}

dualsphysics() {  # setting
    local setting=$1 tag=T1${1}5_t${ROUND}
    cd $DS || exit 1
    nvidia-smi --query-gpu=$QUERY --format=csv -l 2 > records/${tag}_single.gpu.csv & local monitor=$!
    sleep 4
    bash run_spheric2_t1.sh ${tag}_g0 $setting 0.005 gpu0 none & local first=$!
    bash run_spheric2_t1.sh ${tag}_g1 $setting 0.005 gpu1 none & local second=$!
    wait $first $second
    sleep 4; kill $monitor
    nvidia-smi --query-gpu=$QUERY --format=csv -l 2 > records/${tag}_dual.gpu.csv & monitor=$!
    sleep 4
    bash run_spheric2_t1.sh ${tag}_mg $setting 0.005 mgpu none
    sleep 4; kill $monitor
    for name in ${tag}_g0 ${tag}_g1 ${tag}_mg; do      # keep Run.out and Run.csv, drop the particle files
        [ -d "${name:?}_out/data" ] && rm -f "${name:?}_out/data"/* && rmdir "${name:?}_out/data"
        rm -f "case_${name:?}"/*.bi4 "case_${name:?}"/*.vtk
    done
}

for setting in "$@"; do
    echo "$(date +%T) round $ROUND setting $setting starts"
    case $setting in
        A)  configurations=one_card,two_balanced_sparse
            [ "$ROUND" = 1 ] && configurations=one_card,two_balanced_sparse,two_static
            ours claude/v13_spheric2_t1_timing_ours cases/dambreak3d_spheric2_dx5mm case_nu1e6.yaml 92894 9000 \
                $configurations --static-pool-safety 2.0 --defrag-cadence 25 --balance-every 8 ;;
        B|C|D) dualsphysics $setting ;;
        E)  ours claude/v13_spheric2_t1_timing_single_sweep cases/dambreak3d_spheric2_dx5mm_dbc case.yaml 174439 \
                6000 one_card,two_balanced_sparse --defrag-cadence 50 --balance-every 4 --dynamic-grid \
                --switch V13_SINGLE_SWEEP=1 --switch V13_GHOST_LAYERS=1 --switch V13_TRANSPORT_EXTENSION=1 \
                --switch V13_DEEP_WALL_SKIP=0 ;;
        *)  echo "unknown setting $setting" ;;
    esac
done
echo "$(date +%T) round $ROUND done"
