# Run the models on Compute Canada and download the results

This guide uses the project's [Slurm launcher](run_models.sh) on a Digital
Research Alliance of Canada cluster. The examples use
`/scratch/YOUR_USERNAME/exp-driven-mario-level` for the cluster checkout and
`~/ENV` for the Python environment. Replace `YOUR_USERNAME` in the login and
path examples with your Alliance username.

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
python model-training/initial_model_architecture_softmax_weighted_staged_fixed_kl/train.py --help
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
`model-training/runs/` in the cluster checkout.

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
checkpoint bounds to the desired epoch. [Checkpoint options](model-training/TRAINING.md#9-saved-outputs-curves-and-checkpoints)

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
`checkpoints/` directory. Use `du -sh model-training/runs/*` on the cluster to
check sizes before downloading.

## 5. Copy the results to your computer

After training finishes, zip the entire `runs/` folder **on the cluster**.

```bash
cd /scratch/YOUR_USERNAME/exp-driven-mario-level/model-training
zip -r runs.zip runs/
```

From your **local terminal outside SSH**, replace both `YOUR_USERNAME`
placeholders and use your cluster's hostname. The final `.` saves `runs.zip`
in your current directory.

```bash
scp YOUR_USERNAME@fir.alliancecan.ca:/scratch/YOUR_USERNAME/exp-driven-mario-level/model-training/runs.zip .
```

To extract the `runs/` folder in the same directory, run `unzip runs.zip`.

To extract it into a folder of your choice, replace `my-results` with your
preferred folder name.

```bash
unzip runs.zip -d "my-results"
```

The extracted files will be under `my-results/runs/`.
