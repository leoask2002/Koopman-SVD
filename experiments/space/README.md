# Controlled prediction experiments

Run from the root of a clean checkout after installing the package with its test extra. Use a CUDA build of PyTorch for the GPU runs. This study uses only NumPy and PyTorch. The two measured environments for predictions and training were the same Windows 11 workstation with Python 3.12.14, NumPy 2.2.6 and Torch 2.9.1+cu128. CPU forecasts used two Torch threads and one OpenBLAS thread.

Set OMP_NUM_THREADS=2 and OPENBLAS_NUM_THREADS=1 before launching Python. Use these commands for the full experiment. The data generator uses up to six local processes. Allow several hundred MB for local arrays and model files. Do not mix runs across revisions.

```sh
python -m pytest -q
python -m koopman_svd.experiments --quick --seeds 0 --output runs/quick-local
python -m experiments.space.checks
python -m experiments.space.pendulum
python -m experiments.space.data 90 101 102 103 104 105 106
python -m experiments.space.train --device cuda --seeds 90 101 102 103 104 105
python -m experiments.space.train --device cuda --seeds 106 --sizes 5
python -m experiments.space.train --device cuda --seeds 90 106 --sizes 5 --steps 8000
python -m experiments.space.score 90 101 102 103 104 105
python -c "from experiments.space.score import evaluate_seed as run; run(90,['5-8000']); run(106,['base','5','5-8000'])"
python -m experiments.space.alternative 90 101 102 103 104 105
python -m experiments.space.summary
python -m experiments.space.stress
```

For a smaller CPU check run the first four commands. To test the pipeline for one configuration, generate seed 90, train with `--device cpu --seeds 90 --sizes 0` and call `evaluate_seed(90, ['base','0'])`. Expect differences across hardware, numerical libraries and seeds. Validation selection is sensitive to small differences. The main study uses seeds 101–105. The development and extended runs on 90 and 106 do not enter those means.

## Artifacts

* `runs/space/<seed>/*.npz` contains observations, commands and tool mass in order. Training has 120 independent episodes of 256 commands. Other splits store independent resets forked at six origins per parent and five actions per origin. Sibling order is nominal, shoulder positive, shoulder negative, elbow positive, elbow negative. The fast split reuses the interpolation parents.
* `*.pt` stores state-pair estimators or the direct model's state and normalization. Controlled heads are refit from the training paths. Only load trusted checkpoints.
* Local score files preserve validation choices and squared errors grouped by episode. Aggregate results, loss traces, checks and paired comparisons go in [reports/space](../../reports/space/README.md). File names are deterministic. Use a separate working copy to preserve a previous run.
* Timing uses 100 warm batch-one twenty-step CPU forecasts after five warmups. It includes lifting and decoding. Concurrent workloads affect timing. No optimizer or hardware controller is timed.
