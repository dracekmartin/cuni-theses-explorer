# 0005: Batch jobs on the faculty cluster

Date: 2026-11-02, jobs on the MFF cluster from a uv environment on 2026-12-01, one index
spec for both sources of vectors on 2026-12-13. Status: accepted. Supersedes the point of
[0002](0002-containerization.md) that all batch steps run as compose commands.

## Context

The whole university is about 30 million passages at the current chunking. Embedding them
takes over 100 hours on the notebook GPU, and the serving node is not known yet. The MFF
HPC cluster has GPU nodes (A100, H100, L40) and schedules jobs with SLURM. It has no
Docker: the gpulab nodes offer Podman and Charliecloud, and the Chimera cluster, which has
GPU nodes as well, offers Apptainer. Jobs have time limits from 12 hours to 7 days and can
be preempted and requeued. MetaCentrum is the alternative, with PBS instead of SLURM.

Decision 0002 runs batch steps as one-off compose commands against the same database
service. A cluster job cannot reach the database of the serving node, and pgvector cannot
build its HNSW index on a GPU. A built index moves between machines only as a copy of the
whole PostgreSQL data directory, which would also replace the catalog and the caches of
the serving node.

## Decision

- Heavy batch work runs as jobs on the faculty cluster: bulk embeddings and other data for
  full index builds, evaluation runs at full scale and builds of the topic map. MetaCentrum
  is the fallback with the same jobs.
- The jobs run the same container images as the rest of the system, under Podman on the
  gpulab nodes or as an Apptainer image converted from them.
- On the MFF cluster the jobs run from a uv environment in `/work` instead, installed from
  the same `uv.lock` as the computer of the maintainer ([cluster.md](../cluster.md)). A
  probe on 2026-11-29 ran such an environment on V100, A100 and L40S nodes, the old gpulab
  nodes included. No container tool works on all of them: volta02 has no Apptainer,
  Podman fails in a job there, and Charliecloud needs the libraries of the driver copied
  into the image after every change of the driver. The lock pinned the libraries of the
  notebook that the maintainer used then, and the vectors of 2,000 passages had a cosine of
  at least 0.9998 with those of the notebook.
- The probe on 2026-11-29 found one SLURM cluster, `chimera`, with the login
  `hpc.cuni.cz`. The GPU nodes of the former gpulab belong to it, so the context above,
  with gpulab and Chimera as two clusters, no longer holds. Jobs run under the account
  `ksiprj`, which the coordinator of the computer science section assigned. A GPU job takes
  an L40S in `gpu-ffa` for up to 12 hours or in `gpu-ffa-long` for up to 7 days, and no
  other job preempts it there.
- A job writes its results as files: vectors in shards with a manifest (model, revision,
  snapshot, counts). The batch tools on the serving node import the vectors together with
  the manifest, and the database there builds the index over them. The files stay as the
  source for a repeated import. A data directory is never copied, because it would replace
  the catalog and the caches of the serving node.
- Vectors from the cluster are a finished input for the build of an index spec that the
  deployment lists in `index_specs`. Without them, `index build` embeds the chunks of the
  same spec with the model of the deployment. A build from the cluster has no index spec
  and no setup of its own: search over the two builds passed the regression against each
  other (Consequences), and a second spec would double every setup over it with its
  verdict and golden run. A machine that builds an index from vectors of the cluster needs
  no GPU for the model.
- Every job can be stopped and started again and continues where it stopped, because the
  cluster may preempt it.
- Light batch work stays on the serving node as in 0002: synchronization with DSpace,
  chunking, incremental index updates, imports. Cron starts it.

## Consequences

- The images must not rely on features only Docker has, so that Podman and Apptainer can
  run them.
- The serving node needs the memory and the time to build the vector index. For 30 million
  passages in half precision that is an estimated 80 GB of maintenance memory for
  PostgreSQL and several hours. Quantization or a smaller index lowers it, which is
  a decision still to come.
- Thesis texts have to be stored on the cluster during a job. Whether they may stay in its
  `/work` storage is still to be asked.
- On 2026-11-29 the administrators of the cluster answered that passages of theses and
  their vectors may lie in `/work`. Only the passages and their ids go to the cluster, no
  metadata of the catalog. The passages of a body text include its title page, so the
  names of the author and the supervisor go there all the same. The shards of passages are
  deleted after the import, and the vectors stay as the source for another import.
- On 2026-12-14 the maintainer counted the metadata chunks of the chunking `metadata_cs_en`
  among the passages. Their titles, keywords and abstract are public in DSpace, and the body
  text of a public thesis holds them on its title page and in its abstract. They go to the
  cluster with the index spec `metadata-cs-en.bge-m3`, those of theses with a locked text
  included. The names of people and the other fields of the catalog stay off the cluster.
- The first run, on 2026-12-01, embedded the 963,758 passages of evaluation set v1 on one
  L40S in 46 minutes. The probe estimated 3.6 hours for them on the notebook. Search over
  the build from these vectors and the build from the notebook passed the criteria of the
  regression against each other: MRR@10 0.878 against 0.875 of the notebook, nDCG@10 0.636
  for both, a mean RBO of 0.969, and no significant difference in the randomization test.
  The cosine of the vectors themselves is no criterion
  ([0021](0021-models-live-services-and-regression-in-ci.md)). For this comparison the
  build from the cluster had a spec of its own, `chunks-1000.bge-m3-cluster`, with the
  setup `bge-m3-dense-cluster`. Neither stays in the repository, and the build `index_2`
  stays in the development database as the record of the comparison. The export of this
  run names the removed spec, so its vectors cannot fill the build of `chunks-1000.bge-m3`,
  and a build of that spec from the cluster needs a new export and job.
- Job state must be kept per shard of the corpus, so that a requeued job does not start
  from the beginning.

## Alternatives considered

- **Everything on the serving node.** Simplest, but needs a large GPU there, and the node
  is not known.
- **Only MetaCentrum.** Larger and documented, but the account has to be renewed every
  year and the scheduler is PBS. It stays as the fallback.
- **Embeddings through e-INFRA.** Ruled out by [0004](0004-models-at-query-time.md):
  corpus embeddings come only from models whose weights the project holds.
