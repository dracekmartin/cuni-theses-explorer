#!/bin/bash
# Embeds the shards of an export on one GPU: `explorer-batch embed run` for a run folder in
# /work, optionally for a range of shards. Submit it from the root of the copy of the
# repository:
#
#   sbatch -A ksiprj apps/explorer-batch/slurm/embed.sbatch /work/<login>/explorer/runs/<run> [0-99]
#   sbatch -A ksiprj --array=1-4 apps/explorer-batch/slurm/embed.sbatch /work/<login>/explorer/runs/<run> 4
#
# By default it takes the first free L40S of gpu-ffa for at most 12 hours. A longer run
# goes to gpu-ffa-long with -p gpu-ffa-long -t 3-00:00:00. In a job array the second
# argument is the number of parts, and each task embeds the part with its own number on its
# own L40S. scancel stops the job for good: SLURM sends SIGTERM to the shell, which then
# ends without returning the job to the queue.
#
#SBATCH --job-name=explorer-embed
#SBATCH --account=ksiprj
#SBATCH --partition=gpu-ffa
#SBATCH --gres=gpu:L40:1
#SBATCH --exclude=mff-a2-19
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/work/%u/explorer/logs/%x-%j.out

set -uo pipefail
cd "$SLURM_SUBMIT_DIR" || exit 1
. apps/explorer-batch/slurm/env.sh || exit 1
# A GPU node may not reach the internet. install.sbatch has put the model into the cache.
export HF_HUB_OFFLINE=1

run_folder=$1
command=(embed run "$run_folder" --device cuda)
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  # The number of the task is the number of its part, not its place in the array, so a task
  # that failed can be submitted again alone, such as --array=3 with the same 4 parts.
  if [ -z "${2:-}" ]; then
    echo "a job array needs the number of parts as the second argument" >&2
    exit 2
  fi
  command+=(--part "$SLURM_ARRAY_TASK_ID/$2")
elif [ -n "${2:-}" ]; then
  command+=(--shards "$2")
fi
# The script returns the job to the queue at most this often, so that a claim left by
# a killed job or a fault that every start repeats does not keep it in the queue forever.
max_restarts=3

# Two minutes before the time limit SLURM sends USR1 to this shell only (B: in --signal),
# and the shell asks the command to stop with SIGTERM. USR1 rather than SIGTERM, because
# scancel sends SIGTERM, and a cancelled job must not return to the queue. The command runs
# in the background, so that the shell passes the signal on at once and not after the end.
explorer-batch "${command[@]}" &
child=$!
warned=0
trap 'warned=1; kill -TERM "$child" 2>/dev/null' USR1
wait "$child"
code=$?
# A wait returns when the trap has run, while the command still finishes its shard.
while kill -0 "$child" 2>/dev/null; do
  wait "$child"
  code=$?
done
# The command may have ended between the last wait and the check, bash keeps its code.
if [ "$code" -gt 128 ]; then
  wait "$child"
  code=$?
fi
echo "explorer-batch ${command[*]} exited with $code" >&2

# 75: the command stopped, and a later run continues. Above 128 after the warning: the
# command was killed before it could stop, for example when the warning came before it
# set up its handling of signals. After 1, 2, 78 or a kill without the warning another
# run would fail the same way, so a person decides.
if [ "$code" -eq 75 ] || { [ "$code" -gt 128 ] && [ "$warned" -eq 1 ]; }; then
  restarts=${SLURM_RESTART_COUNT:-0}
  if [ "$restarts" -lt "$max_restarts" ]; then
    echo "returning job $SLURM_JOB_ID to the queue, $((restarts + 1)) of $max_restarts times" >&2
    scontrol requeue "$SLURM_JOB_ID"
  else
    echo "job $SLURM_JOB_ID returned to the queue $restarts times, a person decides" >&2
  fi
fi
exit "$code"
