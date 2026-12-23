# Sepsis Treatment Policies with Reinforcement Learning

**Objective:** I trained reinforcement learning agents that choose drug and fluid doses for sepsis in a simulated intensive care unit.

## Problem

Treating sepsis means balancing vasopressors against intravenous fluids, step by step, while the outcome is known only at the end. I asked how well different learning methods find a good policy, and what holds them back.

This is a study on a simulator. It is not medical advice and must not guide care.

## Data

The [ICU Sepsis benchmark](https://github.com/icu-sepsis/icu-sepsis) (environment `Sepsis/ICU-Sepsis-v2`, MIT licence): a simulated decision process with 716 patient states and 25 possible treatments. Its authors built it from aggregate statistics of [MIMIC III](https://physionet.org/content/mimiciii/1.4/), a hospital database open only to credentialed users. This project did not use the hospital records themselves, and no patient level data is stored or shown here.

## Approach

* **Setting A, simple states:** I compared Policy Iteration, which knows how the simulator works, with Q Learning, which learns by trial.
* **Setting B, 47 clinical measurements:** I trained two deep learning agents, DQN and PPO, for 500,000 steps after tuning them with Optuna, and added sensor noise, missing values and sudden events.
* **Extension:** I tested exploration that adapts to patient age and severity.

## Results

Survival rate in simulation. I ran the project twice, once for the notebook and once for the report, and the gap between runs shows how noisy the measure is.

| Setting | Method | Notebook run | Report run |
|---|---|---|---|
| A | Random treatment | 74.8% | 68.0% |
| A | Q Learning | 78.0% | 73.6% |
| A | Policy Iteration | 79.0% | 79.4% |
| B | Random treatment | 65.6% | 66.3% |
| B | PPO | 65.3% | 65.1% |
| B | DQN | 66.6% | 67.4% |

![Policy Iteration against Q Learning](figures/policy_iteration_vs_q_learning.png)

*Setting A: Policy Iteration leads, and Q Learning stops improving early.*

![Effect of the discount factor](figures/discount_factor_tuning.png)

*Policy Iteration does best when it plans far ahead, with a discount factor near 0.99.*

![DQN, PPO and random treatment](figures/deep_rl_comparison.png)

*Setting B: neither deep agent clearly beats random treatment.*

![DQN survival under each type of disturbance](figures/robustness_to_noise.png)

*Noise and missing values do little harm to DQN. Sudden events cost the most.*

## Conclusions

* **Knowing the process beats learning by trial.** When the rules of the system are known, planning gives the best and most repeatable result.
* **Deep learning was not worth its cost here.** With realistic noise, DQN gained about one point over random treatment and PPO none.
* **The feedback is the bottleneck.** Episodes last only 9 to 10 steps and the result arrives at the end, so there is little to learn from. Smarter exploration did not change that.
* **For a business:** before investing in complex agents, check that the system gives frequent and informative feedback, and always compare against a simple baseline over several runs.

The full write up is in `report/sepsis_rl_report.pdf`.

## Tech stack

Python, Gymnasium, `icu-sepsis`, Stable Baselines3, PyTorch, Optuna, NumPy, pandas, Matplotlib, Seaborn

## How to run

The notebook is stored with its outputs, so it can be read directly. To run it again you also need the `envs` package (`env_setup.py`, `continuous_sepsis_env.py` and `wrappers.py`), which was written by a third party and is not included. With that package beside the notebook:

1. Run `pip install -r requirements.txt`.
2. Run `sepsis_rl.ipynb` from top to bottom.
