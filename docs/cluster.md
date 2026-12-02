# The MFF cluster

Heavy batch jobs run on the cluster of the Faculty of Mathematics and Physics
([0005](decisions/0005-batch-jobs-on-the-faculty-cluster.md)). They run from a uv
environment in `/work`, installed from the same `uv.lock` as the notebook. The job scripts
lie in `apps/explorer-batch/slurm/`.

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
- `/work` has no backup. Passages and vectors come from the catalog on the notebook, and
  the rest from `uv.lock`, PyPI and Hugging Face, so every file there can be made again.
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
  first free L40S, because `mff-a2-19` is the only node there with an older L40.
- `bw01` is left out: the build of torch for CUDA 12.6 has no code for its Blackwell GPUs.
- `gpu-short-ksi` and `gpu-long-ksi` of the account have no L40S, and jobs there can be
  preempted.
- A GPU node may not reach the internet. A job there sets `HF_HUB_OFFLINE=1` and loads the
  model from the cache.

## Setting up the environment

The commands run on the notebook, from the root of the repository.

1. The permissions and the directories, on the login node:

   ```sh
   ssh <login>@hpc.cuni.cz 'chmod 700 /work/<login> && mkdir -p /work/<login>/explorer/logs'
   ```

2. The copy of the repository. Only the workspace goes to the cluster: the jobs need
   nothing else. `git archive` takes the committed state, so changes that are not
   committed stay on the notebook. The environment installs the packages of the workspace
   editable, so a job reads their code from `repo/`, and the copy is replaced only when
   no job of the project runs:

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

Each run has a folder of its own, on the notebook in `data/explorer/cluster/<run>/`. The
export reads the database of the notebook and writes the chunks of a dense index spec in
the scope of the deployment into `in/` of the run folder. It needs the password of the
database in `EXPLORER_DATABASE_PASSWORD`:

```sh
uv run explorer-batch --config config/deployment/dev.toml embed export config/index-specs/chunks-1000.bge-m3-cluster.toml data/explorer/cluster/<run>
```

`in/` holds shards of 5,000 chunks (`--shard-size` changes it), each followed by the
reference texts, and `manifest.json` with the chunking, the snapshot of the catalog, the
encoder and the SHA-256 of every shard. The export first checks the encoder of the spec in
the registry. Like `index build --vectors`, it also refuses a spec that the deployment
lists in `index_specs`. Both mistakes then show before the job on the cluster. A stopped
export leaves no `in/` and exits with 75, and a run folder that has an `in/` already is
refused. The export prints its counts only at the end.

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
- SLURM warns the script with USR1 2 minutes before the time limit. The script asks the
  command to stop with SIGTERM, the command finishes its shard and exits with 75, and the
  script returns the job to the queue, at most three times. After another code a person
  decides. `scancel` sends SIGTERM instead, and the job ends without a return.
- A run claims its range of shards with `out/claim-<first>-<last>.json`, and a run whose
  shards another job claims exits with 75. A job killed without the time for its shard
  leaves its claim behind, and the message of the next run names the file to delete.

On 2026-12-01 the export of v1 took 3 minutes and wrote 963,758 chunks of 5,010 theses
into 193 shards, 374 MB. The job embedded them on an L40S of `fuuk-13` in 46 minutes. The
first shard was done after 4 minutes, because the job first starts Python, loads the model
and checks it. Each further shard took 12.5 s. The job used 7.1 GB of memory and about one
of its eight cores. The vectors in `out/` take 2.0 GB, and `scp` copied them to the
notebook in 7 minutes.

When the job has ended, the vectors come back to the notebook:

```sh
scp -r <login>@hpc.cuni.cz:/work/<login>/explorer/runs/<run>/out data/explorer/cluster/<run>/
```

The index build on the notebook then takes the vectors instead of the model:

```sh
uv run explorer-batch --config config/deployment/dev.toml index build --vectors data/explorer/cluster/<run>
```

With `--vectors` the command builds only the index spec that the manifest of the export
names, so `chunks-1000.bge-m3-cluster` needs no place in the deployment. It refuses a spec
that the deployment lists, because its build takes the vectors of the model in every other
run. It reads the vectors of every shard and refuses a run folder whose shards come from
another export, another encoder, or from two versions of the model, which give the
reference texts other vectors. Before it writes any vector, it checks that the export
holds every chunk to build. When the chunker split new versions since the export, the
chunks have to be exported and embedded again, so the chunker waits from the export until
the build. The manifest of the build names in `vectors_from` the jobs, nodes, GPUs, driver
and torch of the last run with `--vectors` that added vectors.

Once the vectors are imported, `in/` on the cluster is deleted. `out/` stays as the source
for another import.
