# Run the models on Compute Canada and download the results

This guide uses the project's [Slurm launcher](run_models.sh) on a Digital
Research Alliance of Canada cluster. The examples use
`/scratch/YOUR_USERNAME/exp-driven-mario-level` for the cluster checkout and
`~/ENV` for the Python environment. Replace `YOUR_USERNAME` in the login and
path examples with your Alliance username.

If you already have checkpoints, go to [Generate and evaluate levels from
checkpoints](#6-generate-and-evaluate-levels-from-checkpoints).

## 1. Get the project onto the cluster

From your **local terminal**, connect to your cluster. Use `fir.alliancecan.ca`
for Fir or `nibi.sharcnet.ca` for Nibi. [Fir connection example](https://mint.westdri.ca/bash/intro_transfer.html), [Nibi connection guide](https://github.com/sharcnet/guide/blob/main/index.md#connecting-to-nibi-)

```bash
ssh YOUR_USERNAME@fir.alliancecan.ca
```

On the **cluster login node**, clone the `target` branch, which contains the
launcher used here. If you already have the project at this path, enter that
checkout and make sure it contains the launcher and hyperparameter files you
intend to use.

```bash
git clone --branch target https://github.com/ferdouszislam/exp-driven-mario-level.git \
  /scratch/YOUR_USERNAME/exp-driven-mario-level
cd /scratch/YOUR_USERNAME/exp-driven-mario-level
```

The checkout includes the preprocessed dataset used for training. Confirm the
metadata and split directories are present.

```bash
dataset=datasets/fun-study-dataset-analysis/preprocessed_dataset
ls -d "$dataset/channels.json" "$dataset/manifest.json" \
  "$dataset/train_set" "$dataset/validation_set"
```

## 2. Create the Python environment

Run these commands once on the **cluster login node**. They use the modules
currently specified in `run_models.sh` and install the project's four dependencies
from the Alliance wheelhouse. The local [requirements file](requirements.txt)
records Mac package versions, so this install lets pip select compatible cluster
wheels. [Alliance Python setup](https://github.com/sharcnet/guide/blob/main/index.md#using-python-), [Alliance PyTorch setup](https://ualberta-rcg.github.io/ragflow-wiki-data/en/software/pytorch/#installing-our-wheel)

```bash
module load python/3.11 cuda/12.2
virtualenv --no-download "$HOME/ENV"
source "$HOME/ENV/bin/activate"
python -m pip install --no-index 'torch>=2.5.1' numpy matplotlib Pillow
python -m pip check
python model-training/concat-latent-space/initial_model_architecture_softmax_weighted_staged_fixed_kl/train.py --help
```

If a module fails to load, check `module spider python/3.11` and
`module spider cuda/12.2`. Keep the setup and launcher module versions in sync.
If pip cannot find a package, use `avail_wheels` with its name, for example
`avail_wheels torch`, while the Python module is loaded. [Alliance wheel lookup](https://github.com/ComputeCanada/avail_wheels)

## 3. Configure the training job

Check your Slurm account and the cluster's GPU partitions on the login node.
Set `#SBATCH --account` in `run_models.sh` to your GPU allocation account. Set
`#SBATCH --partition` if your cluster requires it. The launcher requests one
H100, four CPU cores, 16 GiB of memory, and one hour **per array task**.
If the launcher's `cd` points to a different checkout, update it to your
project path under `/scratch/YOUR_USERNAME/`.

```bash
sacctmgr -nP show assoc where user="$USER" format=Cluster,Account%40,Partition,QOS
sinfo -o '%P %G'
```

The array runs the following variants. Each output directory is relative to
`model-training/concat-latent-space/runs/` in the cluster checkout.

| Task ID | Variant | Output directory |
| --- | --- | --- |
| 0 | M0, fixed KL | `initial_model_architecture_softmax_weighted_staged_fixed_kl_target` |
| 1 | M0, linear KL | `initial_model_architecture_softmax_weighted_staged_linear_kl_target` |
| 2 | M2, fixed KL | `model_arch_2_architecture_softmax_weighted_staged_fixed_kl_target` |
| 3 | M2, linear KL | `model_arch_2_architecture_softmax_weighted_staged_linear_kl_target` |

Each task reads its trainer's `hyperparameter-combinations.txt` and trains a
fresh model for each row. With the current files, that is 31 combinations at
150 epochs each. Set the wall time for the whole sweep. For a repeat run, give
each selected command a fresh `--output-dir` to preserve earlier results.

**To download trained weights, enable checkpoints before submitting.** The
launcher currently saves reports, metrics, and curves by default. Append the
following flags inside each selected command string in `run_models.sh` to save
epoch 150 for each completed combination. If you change `--epochs`, match the
checkpoint bounds to the desired epoch. [Checkpoint options](model-training/concat-latent-space/TRAINING.md#9-saved-outputs-curves-and-checkpoints)

```bash
--checkpoint-start-epoch 150 --checkpoint-end-epoch 150
```

Add `--device cuda` to the same command strings if you want the trainers to fail
when CUDA is unavailable. Add `set -e` on the first line after the `#SBATCH`
directives to make module, environment, and training failures propagate to
Slurm. [Slurm job exit codes](https://slurm.schedmd.com/job_exit_code.html)

## 4. Submit and check completion

For a quick CUDA check, request an interactive H100 shell from the login node.
Replace `YOUR_GPU_ACCOUNT` with your allocation account and add
`--partition=YOUR_GPU_PARTITION` if your cluster requires it.

```bash
srun --account=YOUR_GPU_ACCOUNT --gpus=h100:1 --cpus-per-task=4 \
  --mem=16G --time=00:10:00 --pty bash
```

In the allocated shell, load the modules and environment you set up earlier.
The check should print the GPU name and `1.0`. Use `exit` to return to the
login node and release the allocation.

```bash
module load python/3.11 cuda/12.2
source "$HOME/ENV/bin/activate"
python -c 'import torch; print(torch.cuda.get_device_name(0)); print(torch.ones(1, device="cuda").item())'
```

From the **cluster repository root**, create `logs/` before submission so Slurm
can open its output files. Submit all four variants using `sbatch run_models.sh`.
To submit just one, pass its task ID, for example `sbatch --array=0 run_models.sh`
for M0 with fixed KL.

```bash
cd /scratch/YOUR_USERNAME/exp-driven-mario-level
mkdir -p logs
sbatch run_models.sh
```

Replace `123456` with the job ID printed by `sbatch`. `squeue` shows active tasks
and their pending reasons. `sacct` shows their recorded status and exit codes.
[Slurm array tasks](https://slurm.schedmd.com/job_array.html), [Slurm accounting](https://slurm.schedmd.com/sacct.html)

```bash
job_id=123456
squeue -r -j "$job_id"
sacct -j "$job_id" --format=JobID,State,ExitCode,Elapsed,Timelimit
```

Once task 0 starts, follow its log with
`tail -f "logs/mario_vae_arr-${job_id}_0.out"`. Change `_0` to the task ID
you selected. Press Ctrl+C to stop following the log.

Check that each selected task reached `COMPLETED` and its log says
`Completed all ... configurations`. Open `REPORT.md` in its output directory
for links to each combination's curves. `experiments.json` records combination
status. If checkpoints were enabled, the weights are under each combination's
`checkpoints/` directory. Use `du -sh model-training/concat-latent-space/runs/*` on the cluster to
check sizes before downloading.

## 5. Copy the results to your computer

After training finishes, zip the entire `runs/` folder **on the cluster**.

```bash
cd /scratch/YOUR_USERNAME/exp-driven-mario-level/model-training/concat-latent-space
zip -r runs.zip runs/
```

From your **local terminal outside SSH**, replace both `YOUR_USERNAME`
placeholders and use your cluster's hostname. The final `.` saves `runs.zip`
in your current directory.

```bash
scp YOUR_USERNAME@fir.alliancecan.ca:/scratch/YOUR_USERNAME/exp-driven-mario-level/model-training/concat-latent-space/runs.zip .
```

To extract the `runs/` folder in the same directory, run `unzip runs.zip`.

To extract it into a folder of your choice, replace `my-results` with your
preferred folder name.

```bash
unzip runs.zip -d "my-results"
```

The extracted files will be under `my-results/runs/`.

## 6. Generate and evaluate levels from checkpoints

[run_evaluations.sh](run_evaluations.sh) runs one checkpoint at a time. It
generates unranked levels, calculates accuracy and F1, and generates ranked
levels. The job uses `~/ENV` from [section 2](#2-create-the-python-environment)
and the preprocessed export in the cluster checkout, including `test_set/`.

### Upload checkpoints from your computer

Run these commands from the **local repository root, outside SSH**. This
example uses Rorqual. Replace `YOUR_USERNAME`, adjust `cluster_login` if you
use another cluster, and substitute the paths to checkpoints you want to evaluate.
The destination starts with `/scratch/`. The uploads give the two checkpoints
distinct filenames, which determine their results directory names.
[Rorqual transfer instructions](https://ualberta-rcg.github.io/ragflow-wiki-data/en/clusters/rorqual/#storage)

```bash
cluster_user=YOUR_USERNAME
cluster_login="$cluster_user@rorqual.alliancecan.ca"
cluster_repo="/scratch/$cluster_user/exp-driven-mario-level"
m0_run=model-training/concat-latent-space/runs-staged-kl/initial_model_architecture_softmax_weighted_staged_fixed_kl_target
m2_run=model-training/concat-latent-space/runs-staged-kl/model_arch_2_architecture_softmax_weighted_staged_fixed_kl_target
m0_checkpoint="$m0_run/3e-4_1e-1_1e-4_1e-2_3/checkpoints/epoch_085.pt"
m2_checkpoint="$m2_run/3e-4_1e-1_1e-4_1e-1_3/checkpoints/epoch_085.pt"

ssh "$cluster_login" "mkdir -p '$cluster_repo/checkpoints'"
scp "$m0_checkpoint" "$cluster_login:$cluster_repo/checkpoints/m0_epoch_085.pt"
scp "$m2_checkpoint" "$cluster_login:$cluster_repo/checkpoints/m2_epoch_085.pt"
```

Use a cluster checkout with the current generation and evaluation code. To
update the evaluation files from your local checkout, run this in the same
local terminal.

```bash
rsync -avR run_evaluations.sh generate-unranked/generate_unranked.py \
  generate-ranked/{generate_ranked,latent_search,source_pairs}.py \
  evaluation/level_inputs.py evaluation/accuracy-f1/evaluate.py \
  model-training/concat-latent-space/data.py model-training/concat-latent-space/ranking_metrics.py \
  "$cluster_login:$cluster_repo/"
```

### Configure and submit the evaluation job

On the **cluster**, open `run_evaluations.sh`. Set `LEVEL_COUNT` to the number
of unranked levels per checkpoint. The default is 1,000. List one quoted
checkpoint path per row in `CHECKPOINTS`. The two uploads to `checkpoints/`
match these entries.

```bash
CHECKPOINTS=(
    "checkpoints/m0_epoch_085.pt"
    "checkpoints/m2_epoch_085.pt"
)
```

Use an absolute path on the cluster or a path relative to the cluster repository
root. The job preserves the path after `selected-models/` with the trailing
`.pt` removed. For example, `selected-models/rank-net/m3_sw_e33.pt` saves
results under `rank-net/m3_sw_e33/` in each stage's results directory.
Checkpoints outside `selected-models/` use their filename without `.pt`,
such as `m0_epoch_085/`. Each checkpoint must have a distinct results path.

Ranked generation attempts one level per comparison in `train_set`,
`validation_set`, and `test_set` using the repository's preprocessed dataset.
By default, it searches up to 1,000 batches of 100 candidate draws per pair.
Add `--max-batches` to the ranked generation command in `run_evaluations.sh`
to change the cap. If no candidate exceeds the threshold by the cap, it records
the skip in the pair's
`generate-ranked/results/three-level-collections/<name>/<split>/<pair-id>/sample.json`
and continues with the next pair. The generator reports the total number of
skipped pairs at the end.
[Ranked generation options](generate-ranked/README.md)

The script requests one full H100 under `def-drafiei`, with four CPU cores
and 4 GiB of system memory. Its one-hour limit covers the full checkpoint list.
Slurm selects the partition.
[Rorqual job policy](https://ualberta-rcg.github.io/ragflow-wiki-data/en/clusters/rorqual/#site-specific-policies)

For comparable accuracy and F1, use the same CUDA environment as the training
run. The four selected checkpoints record PyTorch 2.14.1, reporting seed 43,
and batch size 16. The evaluator reads the seed and batch size from each
checkpoint. It samples the VAE's latent vectors during scoring, and CPU and
CUDA can draw different samples from the same seed. The job log records the
GPU model and the PyTorch, CUDA, and cuDNN versions for the evaluation run.
[PyTorch reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html)

From the **cluster repository root**, create `logs/` and submit the job.

```bash
cd /scratch/YOUR_USERNAME/exp-driven-mario-level
mkdir -p logs
sbatch run_evaluations.sh
```

Run `sbatch --test-only run_evaluations.sh` from the same directory to check
the request and get an estimated start time. To choose a different GPU
allocation, pass `--account=YOUR_GPU_ACCOUNT` to `sbatch`. Pass
`--time=HH:MM:SS` to change the time limit for a longer list.
[Slurm submission options](https://slurm.schedmd.com/sbatch.html)

You can also request a smaller H100 instance with
`sbatch --gpus=h100_2g.20gb:1 run_evaluations.sh`. Compare the new train and
validation scores with the metrics saved in the checkpoint when using a
different GPU configuration.
[Rorqual GPU instances](https://ualberta-rcg.github.io/ragflow-wiki-data/en/clusters/rorqual/#gpu-instances)

Replace `123456` with the submitted job ID. Check its status and follow output
once it starts. A failure during setup, unranked generation, or accuracy/F1
stops the job immediately. If ranked generation fails, the log identifies the
checkpoint and the job continues with the remaining checkpoints. After
processing the list, the script exits with a nonzero status if any ranked
generation failed. Check `sacct` for the final status and the log for skipped
ranked pairs before using the results.

```bash
job_id=123456
squeue -j "$job_id"
sacct -j "$job_id" --format=JobID,State,ExitCode,Elapsed
tail -f "logs/mario_eval-${job_id}.out"
```

| Stage | Output directory |
| --- | --- |
| Generate unranked levels | `generate-unranked/results/<name>/` |
| Accuracy and F1 | `evaluation/accuracy-f1/results/<name>/` |
| Generate ranked levels | `generate-ranked/results/generated-levels/<name>/<split>/` |
| Ranked three-level collections | `generate-ranked/results/three-level-collections/<name>/<split>/` |

### Download accuracy/F1, unranked, and ranked results

After the job ends, create the archive from the repository root
**on the cluster**. It includes the checkpoint results saved in the three
folders, including both the ranked generated levels and the three-level
collections.
Use a fresh ZIP filename in all the commands below to save a separate snapshot.

```bash
cd /scratch/YOUR_USERNAME/exp-driven-mario-level
zip -r evaluation-results.zip \
  evaluation/accuracy-f1/results/ \
  generate-unranked/results/ \
  generate-ranked/results/
ls -lh evaluation-results.zip
```

From your **local terminal outside SSH**, replace both `YOUR_USERNAME`
placeholders and use your cluster's hostname. The final `.` saves the archive
in the directory where you run the command.

```bash
scp YOUR_USERNAME@rorqual.alliancecan.ca:/scratch/YOUR_USERNAME/exp-driven-mario-level/evaluation-results.zip .
```

Run `unzip evaluation-results.zip` to extract into your current directory,
or use `-d` to choose a destination folder.

```bash
unzip evaluation-results.zip -d "my-evaluation-results"
```

The archive preserves the original folder structure. With the `-d` example,
the results are under `my-evaluation-results/evaluation/accuracy-f1/results/`,
`my-evaluation-results/generate-unranked/results/`, and
`my-evaluation-results/generate-ranked/results/`.
