# The MFF cluster

Heavy batch jobs run on the cluster of the Faculty of Mathematics and Physics
([0005](decisions/0005-batch-jobs-on-the-faculty-cluster.md)). They run from a uv
environment in `/work`, installed from the same `uv.lock` as the computer of the
maintainer, which runs Windows 11 and has no NVIDIA GPU. The job scripts lie in
`apps/explorer-batch/slurm/`.

## Access and rules

- The login is `ssh <login>@hpc.cuni.cz`, and the SLURM cluster is `chimera`. The GPU
  nodes of the former gpulab belong to it, so the old front-end of gpulab (port 42222) is
  not needed. An SSH key is added once through the terminal of JupyterHub, as the
  documentation of the cluster describes.
- Every `sbatch`, `srun`, `salloc` and `squeue` takes `-A ksiprj`. The coordinator of the
  computer science section assigned this account and asks for it in every command. The
  job scripts set it as well.
- The login node runs only SLURM commands and work with files. Installation, downloads and
  computation run as jobs.
- A pending job that is no longer needed is cancelled with `scancel`.

## Storage

The project keeps everything in `/work/<login>/explorer/`, and
`apps/explorer-batch/slurm/env.sh` sets the paths for every job:

| Path | Contents |
| --- | --- |
| `bin/` | uv |
| `python/` | the Python that uv installs |
| `cache/uv/` | the cache of uv |
| `cache/hf/` | the models from Hugging Face |
| `venv/` | the environment with the batch tools |
| `repo/` | the copy of the repository: the root `pyproject.toml`, `uv.lock`, `libs/` and `apps/` |
| `logs/` | the output of the jobs, `<job name>-<job id>.out` |

- `/home` has a quota of 10 GB and 0.5 million files. On 2026-12-01 the environment took
  6.6 GB, the model 4.3 GB and the cache of uv 1.4 GB, 56,000 files in all.
- `/work` has no backup. Passages and vectors come from the catalog on the computer of the
  maintainer, and the rest from `uv.lock`, PyPI and Hugging Face, so every file there can
  be made again.
- `/work/<login>` gets the permissions 700 in step 1 below. A new directory on `/work` is
  readable by every user of the cluster, and passages of theses lie there during a build.
- `/work` is a Lustre file system shared by all users. A job must not flush or open and
  close files many times per second, and must not create millions of files in one
  directory.
- `$TMPDIR` of a job lies in RAM and counts towards `--mem`, so jobs read their input from
  `/work` directly.

## Partitions and GPUs

| Partition | Used for | Nodes | Time limit |
| --- | --- | --- | --- |
| `ffa-short` | installation | a part of `ffa`, where `r43` and `c67t02` reached the internet | 2 hours |
| `gpu-ffa` | short GPU jobs, the check of a node | L40 and L40S | 12 hours |
| `gpu-ffa-long` | long GPU jobs | 8 L40S on `uk-g6-05` to `uk-g6-08` | 7 days, at least 12 hours |

No other job preempts a job in these partitions, so only its time limit stops it: SLURM
sends SIGTERM and 30 seconds later SIGKILL. With `--signal`, a job gets its signal
earlier.

- A job names the type of its GPU, never only `--gpus=1`. The nodes with L40S report
  `gpu:L40`, like the nodes with the older L40, so a job chooses an L40S by its node:
  `--gres=gpu:L40:1 -w uk-g6-05`. In `gpu-ffa`, `-x mff-a2-19` instead of `-w` takes the
  first free L40S, because `mff-a2-19` is the only node there with an older L40. On
  2026-12-14 `gpu-ffa` also listed `ucjf-a4-01` with one `gpu:L40` of a model not checked
  yet, so a job there may get an L40. The description of each shard in `out/` names the
  GPU models of the node that embedded it.
- A GPU that needs a reset (`nvidia-smi` reports "GPU requires reset") looks free to
  SLURM, because every job on it fails at once. SLURM then sends the waiting tasks of an
  array to that node: on 2026-12-13 all 8 tasks of an array ended there with 78 within
  6 minutes. `nvidia-smi` in a job that takes every GPU of the node, such as
  `--gres=gpu:L40:2 -w uk-g6-06`, shows such a GPU, and `-x` leaves its node out. `-x` on
  the command line replaces `--exclude=mff-a2-19` of `embed.sbatch`, so it names
  `mff-a2-19` again: `-x mff-a2-19,uk-g6-06`.
- `bw01` is left out: the build of torch for CUDA 12.6 has no code for its Blackwell GPUs.
- `gpu-short-ksi` and `gpu-long-ksi` of the account have no L40S, and jobs there can be
  preempted.
- A GPU node may not reach the internet. A job there sets `HF_HUB_OFFLINE=1` and loads the
  model from the cache.

## Setting up the environment

The commands run on the computer of the maintainer, in PowerShell or Git Bash, from the
root of the repository.

1. The permissions and the directories, on the login node:

   ```sh
   ssh <login>@hpc.cuni.cz 'chmod 700 /work/<login> && mkdir -p /work/<login>/explorer/logs'
   ```

2. The copy of the repository. Only the workspace goes to the cluster: the jobs need
   nothing else. `git archive` takes the committed state, so changes that are not
   committed stay on the computer of the maintainer. The environment installs the
   packages of the workspace editable, so a job reads their code from `repo/`, and the
   copy is replaced only when no job of the project runs:

   ```sh
   git archive --format=tar.gz -o explorer.tar.gz HEAD pyproject.toml uv.lock libs apps
   scp explorer.tar.gz <login>@hpc.cuni.cz:/work/<login>/explorer/
   rm explorer.tar.gz
   ssh <login>@hpc.cuni.cz 'cd /work/<login>/explorer && rm -rf repo && mkdir repo && tar -xzf explorer.tar.gz -C repo && rm explorer.tar.gz'
   ```

3. The installation, as a job on a CPU node. `install.sbatch` installs uv 0.13.7 when it
   is missing, then the batch tools with
   `uv sync --frozen --package explorer-batch --extra cu126`
   ([0010](decisions/0010-packages-and-lock-file.md)), and downloads BGE-M3 at the
   revision of its reference outputs. On 2026-12-01 it took 19 minutes, 9 of them
   downloading packages.

   ```sh
   ssh <login>@hpc.cuni.cz 'cd /work/<login>/explorer/repo && sbatch -A ksiprj apps/explorer-batch/slurm/install.sbatch'
   ```

4. The check of a GPU node. `check-gpu.sbatch` loads BGE-M3 on the GPU in float16 and
   compares the vectors of its reference texts with the stored ones, as every program
   that uses the model does when it starts. The job fails when a cosine is below 0.999.

   ```sh
   ssh <login>@hpc.cuni.cz 'cd /work/<login>/explorer/repo && sbatch -A ksiprj --gres=gpu:L40:1 -w uk-g6-05 apps/explorer-batch/slurm/check-gpu.sbatch'
   ```

   On 2026-12-01 the check passed in 49 seconds on an L40S of `uk-g6-02`, with the driver
   615.71.09, torch 2.14.1+cu126 and CUDA 12.6. On an L40S of `fuuk-13` the lowest cosine
   was 0.99997, for the reference text longer than 512 tokens, and the other six were
   0.999999.

A change of the code needs step 2 again. A change of `uv.lock` or of the reference outputs
needs steps 2 and 3, because a GPU node downloads nothing. uv then changes only what
differs, and a model that is already in the cache stays.

`squeue --me -A ksiprj` lists the jobs, `sacct -j <job id>` shows the state of one, and
`seff <job id>` shows the time and memory that a finished job used.

## Embedding the chunks of an index spec

Each run has a folder of its own, on the computer of the maintainer in
`data/explorer/cluster/<run>/`. The export reads the catalog of the deployment there and
writes the chunks of the dense index spec of the deployment, in its scope, into `in/` of
the run folder. It needs the password of the database in `EXPLORER_DATABASE_PASSWORD`:

```sh
uv run explorer-batch --config config/deployment/dev.toml embed export data/explorer/cluster/<run>
```

The vectors fill the build of the same spec that `index build` keeps in step with the
model of the deployment, such as `chunks-1000.bge-m3`. When the deployment lists more than
one dense spec in `index_specs`, `--spec <name>` picks one, and the export refuses a spec
that the deployment does not list. `in/` holds shards of 5,000 chunks (`--shard-size`
changes it), each followed by the reference texts, and `manifest.json` with the spec, the
chunking, the snapshot of the catalog, the encoder and the SHA-256 of every shard. The
export first checks the encoder of the spec in the registry, so a mistake shows before the
job on the cluster. A stopped export leaves no `in/` and exits with 75, and a run folder
that has an `in/` already is refused. The export prints its counts only at the end.

The run folder then goes to `/work/<login>/explorer/runs/<run>/`, and a job embeds its
shards there:

```sh
ssh <login>@hpc.cuni.cz 'mkdir -p /work/<login>/explorer/runs/<run>'
scp -r data/explorer/cluster/<run>/in <login>@hpc.cuni.cz:/work/<login>/explorer/runs/<run>/
ssh <login>@hpc.cuni.cz 'cd /work/<login>/explorer/repo && sbatch -A ksiprj apps/explorer-batch/slurm/embed.sbatch /work/<login>/explorer/runs/<run>'
```

`embed.sbatch` runs `explorer-batch embed run` on the first free L40S of `gpu-ffa` for at
most 12 hours. A second argument such as `0-99` embeds only those shards, and
`-p gpu-ffa-long -t 3-00:00:00` before the script gives a job more time. The command needs
no database and no deployment configuration: it takes the encoder from the manifest of
the export and checks the reference outputs of the model on the GPU first.

- The command writes the vectors of each shard into `out/` and skips the shards that have
  them, so a job that returns to the queue continues with the next shard.
- Before it embeds a shard, the command compares its SHA-256 with the manifest. A shard
  damaged on the way stops the command with 78, and the message asks to copy it again.
- SLURM warns the script with USR1 2 minutes before the time limit. The script asks the
  command to stop with SIGTERM, the command finishes its shard and exits with 75, and the
  script returns the job to the queue, at most three times. After another code a person
  decides. `scancel` sends SIGTERM instead, and the job ends without a return.
- A run claims its range of shards with `out/claim-<first>-<last>.json`, and a run whose
  shards another job claims exits with 75. A job killed without the time for its shard
  leaves its claim behind, and the message of the next run names the file to delete.

Several GPUs embed one run at once as a job array. The second argument of the script is
then the number of parts N, and the task with the number K embeds part K of N parts of
consecutive shards on its own L40S. The parts differ in size by at most one shard:

```sh
ssh <login>@hpc.cuni.cz 'cd /work/<login>/explorer/repo && sbatch -A ksiprj --array=1-4 -p gpu-ffa-long apps/explorer-batch/slurm/embed.sbatch /work/<login>/explorer/runs/<run> 4'
```

- The script passes the part to `embed run`, such as `--part 3/4` for the task 3. A task
  number outside 1 to N ends the task with 2.
- Every task claims its part, returns to the queue by itself and writes its log under its
  own job id. `squeue` lists the tasks as `<array id>_<task>`, and `scancel <array id>`
  stops all of them.
- A task skips the shards that have vectors. A task that failed is submitted again alone
  with the same number of parts, such as `--array=3` with `4`. Another number of parts
  gives other ranges, which may overlap the claims of tasks that still run.

On 2026-12-01 the export of v1 ran on the notebook that the maintainer used then. It took
3 minutes and wrote 963,758 chunks of 5,010 theses into 193 shards, 374 MB. The job
embedded them on an L40S of `fuuk-13` in 46 minutes. The first shard was done after
4 minutes, because the job first starts Python, loads the model and checks it. Each
further shard took 12.5 s. The job used 7.1 GB of memory and about one of its eight cores.
The vectors in `out/` take 2.0 GB, and `scp` copied them to the notebook in 7 minutes.

On 2026-12-14 the export of the whole university (`full.toml`) ran on the desktop of the
maintainer. For `chunks-1000.bge-m3` it took 32 minutes and wrote 30,856,313 chunks of
159,535 theses into 6,172 shards, 12 GB. For `metadata-cs-en.bge-m3` it wrote 334,923
chunks of 169,118 theses into 67 shards in 2 minutes. A tar stream over ssh
(`tar -cf - in | ssh ... 'tar -xf -'`) copied `in/` of the chunks to the cluster in
31 minutes. An array of 8 tasks in both GPU partitions embedded the chunks:

```sh
ssh <login>@hpc.cuni.cz 'cd /work/<login>/explorer/repo && sbatch -A ksiprj --array=1-8 -p gpu-ffa-long,gpu-ffa -x mff-a2-19,uk-g6-06 apps/explorer-batch/slurm/embed.sbatch /work/<login>/explorer/runs/<run> 8'
```

Every task got an L40S and took 2 h 36 min to 2 h 47 min, about 12 s per shard. Seven
tasks started within 22 minutes, and the eighth waited 1 h 24 min for a free GPU, so the
array ended 4 hours after it was submitted. A task took up to 26 s per shard for a few
minutes while another task started on the same node. The vectors take 66 GB. A tar stream
brought the 58 GB of the seven tasks that had ended to the desktop in 69 minutes, while
the eighth task still ran. The 8.2 GB of the eighth task came in 6 minutes by a second
stream at the same time. One job embedded the 67 shards of the metadata in 25 minutes.

When the job has ended, the vectors come back to the computer of the maintainer:

```sh
scp -r <login>@hpc.cuni.cz:/work/<login>/explorer/runs/<run>/out data/explorer/cluster/<run>/
```

The index build then takes the vectors instead of the model:

```sh
uv run explorer-batch --config config/deployment/dev.toml index build --vectors data/explorer/cluster/<run>
```

With `--vectors` the command builds only the index spec that the manifest of the export
names. The deployment has to list that spec in `index_specs`, and its file must not have
changed since the export. The command reads the vectors of every shard and refuses a run
folder whose shards come from another export, another encoder, or from two versions of
the model, which give the reference texts other vectors. It also compares the SHA-256 of
each file of vectors with the description that the job wrote next to it, so a file damaged
on the way back stops the import with 78.

Theses that came or changed after the export have chunks that the export does not hold,
and the model of the deployment embeds them in the same run. When there are such chunks,
the command prints before the build how many there are and in how many versions, then
loads the model. The deployment runs the model on the CPU (`device = "cpu"` in
`[models]`), so the embedding takes long, and a stopped run continues where it stopped.
After a stopped run the count also includes the versions that it already added. The model
has to give the reference texts the vectors of the job, otherwise the command exits with
78 before the build. The line at the end of the run and the record of the run give the
number of chunks that the model embedded as `texts_embedded_by_the_model`. The manifest of
the build names in `vectors_from` the jobs, nodes, GPUs, driver and torch of the last run
with `--vectors` that added vectors.

Once the vectors are imported, `in/` on the cluster is deleted. `out/` stays as the source
for another import.
