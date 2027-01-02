#!/usr/bin/env bash
# run_spheric2_t1.sh NAME SETTING DP SOLVER OUTPUT - SPHERIC benchmark test 2 with DualSPHysics v6.0, the settings of
# the comparison of 2027-01-02 (brief T1):
#   SETTING  B  the settings of the packaged dam-break example (artificial viscosity 0.1, Verlet, no density
#               diffusion, no shifting, h = sqrt(3) dp)
#            C  B with Fourtakas' density diffusion switched on, nothing else changed
#            D  the equal settings with the laminar viscosity 1e-6 (h = 2 dp, symplectic, density diffusion, shifting)
#   SOLVER   gpu0 | gpu1  the one-card solver on that card;  mgpu  the multi-GPU solver on both cards (its own
#            dynamic balancing, -svdomainvtk as in the earlier trials)
#   OUTPUT   parts  a particle file every 0.01 s (for the gauges and sensors);  none  only the first and the last
#            (timing runs)
# The definition file is written from the packaged CaseDambreak_Def.xml by
# experiment/v13/analysis/spheric2_dualsphysics_case.py of the v13 worktree. Output NAME_out, case files case_NAME/.
NAME=$1; SETTING=$2; DP=$3; SOLVER=$4; OUTPUT=$5
cd /c/Users/cchen/bench/dualsphysics_v6/runs/03_Spheric2 || exit 1
B=../../DualSPHysics_v6.0/bin/windows
PY=/c/Users/cchen/PycharmProjects/vulkan-demo/.venv/Scripts/python.exe
[ -e "${NAME}_out" ] && { echo "output folder exists: ${NAME}_out"; exit 1; }
case $SETTING in
    B) OPTIONS="--settings own" ;;
    C) OPTIONS="--settings own --density-diffusion" ;;
    D) OPTIONS="--settings equal --laminar 1e-6" ;;
    *) echo "SETTING B, C or D"; exit 1 ;;
esac
case $OUTPUT in
    parts) TIME_OUT=0.01 ;;
    none)  TIME_OUT=6 ;;
    *) echo "OUTPUT parts or none"; exit 1 ;;
esac
mkdir -p records "case_$NAME"
"$PY" /c/Users/cchen/PycharmProjects/vulkan-demo-v13-dlb/experiment/v13/analysis/spheric2_dualsphysics_case.py \
    --source ../01_DamBreak/CaseDambreak_Def.xml $OPTIONS --dp "$DP" --time-max 6 --time-out $TIME_OUT \
    --out "${NAME}_Def.xml" > /dev/null || exit 1
$B/GenCase_win64.exe "${NAME}_Def" "case_$NAME/$NAME" -save:all > "records/gencase_$NAME.txt" 2>&1 < /dev/null
case $SOLVER in
    gpu0) timeout -k 10 30000 $B/DualSPHysics6.0_win64.exe -gpu:0 "case_$NAME/$NAME" "${NAME}_out" > "records/$NAME.console.txt" 2>&1 < /dev/null ;;
    gpu1) timeout -k 10 30000 $B/DualSPHysics6.0_win64.exe -gpu:1 "case_$NAME/$NAME" "${NAME}_out" > "records/$NAME.console.txt" 2>&1 < /dev/null ;;
    mgpu) timeout -k 10 30000 $B/DualSPHysics6.0MGPU_win64.exe -gpus:2 "case_$NAME/$NAME" "${NAME}_out" -svdomainvtk > "records/$NAME.console.txt" 2>&1 < /dev/null ;;
    *) echo "SOLVER gpu0, gpu1 or mgpu"; exit 1 ;;
esac
code=$?
echo "$(date +%T) $NAME ($SETTING, dp $DP, $SOLVER, output $OUTPUT) exit $code | $(grep -E '^(Simulation Runtime|Steps of simulation|Excluded particles|Number of load)' ${NAME}_out/Run.out 2>/dev/null | sed -E 's/\.+:/ =/' | tr '\n' ';' | cut -c1-200) | $(grep -E 'Total particles' records/gencase_$NAME.txt | tail -1 | cut -c1-100)"
