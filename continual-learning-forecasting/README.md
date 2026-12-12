# Continual learning for probabilistic forecasting

This project studies how forecasters adapt to recurring regimes while retaining accuracy on earlier regimes. It compares fine-tuning with experience replay, including full trajectories, context–target pairs, and temporal slicing, which retains only selected rollout targets.

## Notebooks

| Notebook | Experiment | Saved outputs |
| --- | --- | --- |
| [Continual forecasting benchmarks](notebooks/continual_forecasting_benchmarks.ipynb) | Final study on Gaussian AR(1), evolving Gaussian mixtures, and stochastically forced Navier–Stokes. Includes context, memory, regime conditioning, buffer selection, and a three-regime experiment. | [Tables and data](results/final-study/) · [Figures](figures/final-study/) |
| [Navier–Stokes replay comparison](notebooks/navier_stokes_replay_comparison.ipynb) | Deterministic and stochastic interpolant forecasters compared within model family on the same forcing change. | [Results](results/navier-stokes-replay/) · [Figures](figures/navier-stokes-replay/) |
| [Stochastic interpolants under recurring regimes](notebooks/stochastic_interpolants_under_recurring_regimes.ipynb) | Earlier A→B→A→B benchmark comparing fine-tuning, pair replay, and Replay-TS on three systems. Here the Gaussian mixture governs AR(1) innovations. The final study uses a separate evolving mixture benchmark. | [Results](results/recurring-regimes/) · [Figures](figures/recurring-regimes/) |

Open a notebook in Google Colab, select a GPU runtime, and run its cells in order. The final study includes the solver and generates its own data. Set `PROFILE = "SMOKE"` for a small run or use the default `T4_5H` profile to reproduce the reported configuration. Use a fresh `RUN_NAME` when changing profiles, and mount Drive to resume between sessions. The two earlier notebooks fetch pinned source files and verify their SHA-256 hashes during setup.

## Results

In the final study, the first switch from A to B increased the fine-tuned model's test CRPS on A by about 214% for Gaussian AR(1), 67% for the evolving Gaussian mixture, and 21% for Navier–Stokes. Replay-TS reduced the increase in all three benchmarks. See the [first-switch table](results/final-study/tables/finetuning_causes_forgetting.csv) and the [test trajectory figure](figures/final-study/evaluation_on_test_trajectories.png). The final study includes per-window and per-seed scores, experiment settings, and the vorticity arrays behind the field plots. The prespecified vorticity case and the case with the largest fine-tuning versus full-replay gap happened to be the same test window.

![Reference and forecast vorticity fields for the prespecified test case](figures/final-study/vorticity_prespecified.png)

## Source credits

The earlier experiments use [the reference stochastic interpolant implementation](https://github.com/interpolants/forecasting) for [Probabilistic Forecasting with Stochastic Interpolants and Föllmer Processes](https://arxiv.org/abs/2403.13724). The Navier–Stokes solver comes from the project's autoregressive PDE surrogate experiments. See the [solver license](LICENSE-navier-stokes-solver.txt).
