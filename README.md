# ppo-actor-critic-gymnasium

A high-performance, vectorized implementation of the **Proximal Policy Optimization (PPO)** algorithm built from scratch in **PyTorch** to solve complex continuous and discrete control tasks within the **Gymnasium** ecosystem. 

## 🏗️ System Architecture

This framework deploys a parallelized rollout collection network that accelerates training execution speeds by aggregating data over vector environments simultaneously before running policy matrix optimizations.

###  Core Module Breakdown

1. **`PPOBRAIN.py` (The Neural Backbones):** Contains decoupled configurations for both discrete domains (`PPOModule` using `Categorical` strategy sampling) and smooth continuous torque domains (`PPOModuleContinous` tracking parameter variance via Independent Normal Gaussians with adjustable $\mu$ and $\log \sigma$ parameters).
2. **`learning.py` (The Optimization Pipeline):** Orchestrates the deep math routines. It leverages clipping surrogates to enforce strict constraint boundary controls ($\epsilon = 0.2$), regularizes optimization via entropy maximization penalties to prevent early deterministic strategy collapses, and performs backward hindsight value tracking.
3. **`WatchBrain.py` (Inference & Evaluation):** Decouples structural calculus graph execution overhead via `with torch.no_grad()` blocks to perform clean evaluation inference rollouts across a visual UI.

---

##  Algorithmic Highlights

### 1. Vectorized Rollouts & Trajectory Management
The training script utilizes parallel environment environments (`gym.make_vec`) to handle multi-agent game state sequences natively:
* **Batch Slicing:** Collects fixed temporal step windows ($T=128$) across $16$ concurrent environments to yield unified evaluation matrices of size $2048$ structural elements per training phase.
* **Hindsight Boundary Splitting:** Trajectory sum sequences cut off rewards safely past terminal states by filtering horizons through a binary game mask:
$$\text{Return}_{t} = R_t + \gamma \cdot \text{Return}_{t+1} \cdot (1 - \text{Done})$$

### 2. Clipped Surrogate Objective
Policy optimization updates enforce stabilization steps by clamping the relative performance probability adjustments ($r_t(\theta)$), neutralizing extreme parameter gradient swings:

$$L^{CLIP}(\theta) = \hat{\mathbb{E}}_t \left[ \min(r_t(\theta)\hat{A}_t, \, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t) \right]$$

---

