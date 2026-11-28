# A* playability

Run from the repository root with the root [Python environment](../../requirements.txt) and a Java 11 or newer JDK. The study's [Mario AI Framework JAR](../../datasets/fun-study-dataset-analysis/Mario-Fun-Study/smb/Mario-AI-Framework.jar) is included in this repository.

```bash
epoch_dir='model-training/runs-staged-kl/initial_model_architecture_softmax_weighted_staged_fixed_kl_target/3e-4_1e-1_1e-4_1e-2_3/reconstructions/generated/epoch_085'
.venv/bin/python evaluation/playability-a-star-baumgarted/evaluate.py "$epoch_dir"
```

Pass one generated epoch directory, such as `generated/epoch_085`. The expected files are `*_generated.npy` and `channels.json` in that directory. When available, `samples.json` identifies the arrays and their channel codebook. See the [generation guide](../../model-training/RECONSTRUCTION_AND_GENERATION.md).

The script uses `JAVA_HOME/bin/java` when `JAVA_HOME` is set and looks up `java` on `PATH` otherwise. You can explicitly select the JDK and name the results folder.

```bash
.venv/bin/python evaluation/playability-a-star-baumgarted/evaluate.py "$epoch_dir" \
  --java /path/to/jdk/bin/java \
  --output-name epoch_085
```

`--output-name epoch_085` saves to `results/epoch_085/` under this evaluator.
The argument takes a single folder name. By default, results go to
`results/<input-folder-name>-<path-hash>/`. The 12-character hash comes from the
resolved input path, using a project-relative path for folders inside the
project.

The CLI prints each level's outcome as the agent finishes it, followed by the percentage of generated samples it cleared in the epoch. A level that stalls can take longer to evaluate than a clear.

- `playability.csv` contains the epoch, input-relative sample path, game status, clear flag (1 for a win), completion ratio, farthest position in pixels, and generated-section progress for each sample.
- `summary.json` contains the `epoch`, evaluation settings, and level, win, loss, and timeout counts. It records the fraction of all samples cleared in `overall.playability` (0–1) and the percentage in `overall.playability_percent` (0–100).

See [EXPLAIN.md](EXPLAIN.md) for the metric, input padding, and references.
