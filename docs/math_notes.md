# Mathematical Notes: World Models for Error-Aware Planning

This document provides the mathematical foundations for the world model training and error-aware planning implemented in this repository.

## 1. Gaussian Negative Log-Likelihood for Dynamics Model

We train each ensemble member to predict a Gaussian distribution over state deltas:

$$p(\Delta s | s, a; \theta) = \mathcal{N}(\mu_\theta(s,a), \text{diag}(\sigma^2_\theta(s,a)))$$

The network outputs both the mean $\mu_\theta$ and log-variance $\log \sigma^2_\theta$ (we parameterize log-variance for numerical stability).

### Derivation of the Loss

For a single data point $(s, a, \Delta s)$, the negative log-likelihood is:

$$\begin{align}
-\log p(\Delta s | s, a) &= -\log \prod_{i=1}^{d} \frac{1}{\sqrt{2\pi\sigma_i^2}} \exp\left(-\frac{(\Delta s_i - \mu_i)^2}{2\sigma_i^2}\right) \\
&= \sum_{i=1}^{d} \left[ \frac{1}{2}\log(2\pi\sigma_i^2) + \frac{(\Delta s_i - \mu_i)^2}{2\sigma_i^2} \right] \\
&= \frac{d}{2}\log(2\pi) + \sum_{i=1}^{d} \left[ \frac{1}{2}\log\sigma_i^2 + \frac{(\Delta s_i - \mu_i)^2}{2\sigma_i^2} \right]
\end{align}$$

Dropping constants and using $\text{logvar}_i = \log\sigma_i^2$:

$$\mathcal{L} = \frac{1}{2}\sum_{i=1}^{d} \left[ \text{logvar}_i + (\Delta s_i - \mu_i)^2 \cdot \exp(-\text{logvar}_i) \right]$$

Note the equivalent formulation used in code:
```python
inv_var = torch.exp(-logvar)
mse = (delta_obs - mean) ** 2
loss = torch.mean(torch.sum(mse * inv_var + logvar, dim=-1))
```

### Log-Variance Clamping

We clamp log-variance to $[\text{min\_logvar}, \text{max\_logvar}] = [-10, 2]$ to prevent:
- Numerical instability from very small variances (exploding inverse variance)
- Degenerate solutions where the model predicts very high uncertainty everywhere

---

## 2. Ensemble Disagreement as Epistemic Uncertainty

Given an ensemble of $E$ models, each predicting $\mu_e(s,a)$, we define the ensemble disagreement:

$$U_{\text{epistemic}}(s,a) = \frac{1}{E} \sum_{e=1}^{E} \| \mu_e(s,a) - \bar{\mu}(s,a) \|^2$$

where $\bar{\mu}(s,a) = \frac{1}{E}\sum_{e=1}^{E} \mu_e(s,a)$ is the ensemble mean prediction.

### Why This Approximates Epistemic Uncertainty

**Epistemic uncertainty** captures model uncertainty due to limited training data. Intuitively:
- In regions with abundant training data, all ensemble members see similar examples and converge to similar predictions → low disagreement
- In regions with sparse or no training data, each member's random initialization leads to divergent predictions → high disagreement

This is formalized by noting that with random weight initialization and independent training, ensemble disagreement approximates the variance of the posterior predictive distribution under a Bayesian interpretation.

### Aleatoric Uncertainty

The **aleatoric uncertainty** (irreducible noise) is captured by the predicted variance:

$$U_{\text{aleatoric}}(s,a) = \frac{1}{E} \sum_{e=1}^{E} \sigma_e^2(s,a)$$

This represents the inherent stochasticity of the environment transition dynamics.

---

## 3. Compounding Error in World Model Rollouts

When performing multi-step rollouts in the learned world model, prediction errors compound:

$$\hat{s}_{t+1} = \hat{s}_t + f_\theta(\hat{s}_t, a_t) + \epsilon_t$$

where $\epsilon_t$ represents the prediction error at step $t$.

### Error Propagation Analysis

Let $e_t = \hat{s}_t - s_t$ be the error at step $t$. Without loss of generality, assume:

$$e_{t+1} = e_t + \Delta\epsilon_t$$

where $\Delta\epsilon_t$ is the additional error incurred at step $t$.

For i.i.d. errors with variance $\sigma^2_\epsilon$:

$$\mathbb{E}[\|e_H\|^2] = H \cdot \sigma^2_\epsilon$$

This linear growth (in expectation) explains why world model rollout quality degrades with horizon.

### In Practice

The actual error growth can be super-linear due to:
1. **Input distribution shift**: Errors push $\hat{s}_t$ out of distribution, leading to worse predictions
2. **Error correlation**: Errors in velocity affect position, creating correlated errors
3. **Unstable dynamics**: Small errors can be amplified in unstable regimes

Our experiments measure this empirically by computing MSE between predicted and true states at each horizon step using teacher-forced rollouts.

---

## 4. Error-Aware Planning Objective

Standard model-predictive control maximizes predicted return in the world model:

$$J = \sum_{t=0}^{H-1} \gamma^t \hat{r}_t$$

The error-aware objective incorporates an uncertainty penalty:

$$J_\lambda = \sum_{t=0}^{H-1} \gamma^t \left( \hat{r}_t - \lambda \cdot U_t \right)$$

where:
- $\hat{r}_t$ is the predicted reward at step $t$
- $U_t = U_{\text{epistemic}}(\hat{s}_t, a_t)$ is the ensemble disagreement
- $\lambda \geq 0$ is the uncertainty penalty coefficient

### Intuition

- **$\lambda = 0$**: Pure exploitation of the model. The planner may find action sequences that achieve high predicted reward by exploiting model errors (regions where the model incorrectly predicts high reward).

- **$\lambda > 0$**: Penalizes plans that venture into uncertain regions. This encourages the planner to stay in regions where the model is confident, reducing model exploitation.

### Connection to Pessimistic MPC

This objective is related to pessimistic MPC in the robust control literature, where one plans against the worst-case model in a confidence set. The uncertainty penalty can be seen as a soft version of this constraint.

---

## 5. Model Exploitation and Sim-to-Real Gap

**Model exploitation** occurs when the optimizer finds action sequences that achieve high reward according to the model but poor reward in the real environment.

### The Sim-to-Real Gap

For a policy/controller $\pi$:

$$\text{Gap} = \mathbb{E}_{\text{model}}[J(\pi)] - \mathbb{E}_{\text{real}}[J(\pi)]$$

A positive gap indicates model exploitation (the model overestimates performance).

### Why Uncertainty Penalty Reduces the Gap

The uncertainty penalty discourages the planner from:
1. Visiting states far from training data (high epistemic uncertainty)
2. Taking unusual action sequences that haven't been validated empirically
3. Planning beyond horizons where the model is accurate

This leads to more conservative plans that transfer better to the real environment.

### Experimental Validation

Our penalty sweep experiments validate that:
- $\lambda = 0$ often shows a larger sim-to-real gap
- Moderate $\lambda$ improves real environment performance
- Too large $\lambda$ is overly conservative and hurts performance

---

## 6. Cross-Entropy Method (CEM) for Planning

CEM is a derivative-free optimization method for finding good action sequences:

### Algorithm

1. Initialize Gaussian distribution $\mathcal{N}(\mu, \Sigma)$ over action sequences
2. For $i = 1, \ldots, I$ iterations:
   - Sample $K$ action sequences from current distribution
   - Evaluate each sequence using world model rollout (compute $J_\lambda$)
   - Select top $M$ elites (highest $J_\lambda$)
   - Refit $\mu, \Sigma$ to elites
3. Return mean of final distribution (or best sequence)

### Why CEM Works for MPC

- **Derivative-free**: Works with any differentiable or non-differentiable objective
- **Handles multimodality**: Unlike gradient descent, can explore multiple local optima
- **Computationally efficient**: Rollouts can be batched and parallelized
- **Simple to implement**: No backpropagation through dynamics required

### Default Parameters

| Parameter | Symbol | Value |
|-----------|--------|-------|
| Horizon | $H$ | 20 |
| Samples | $K$ | 512 |
| Elites | $M$ | 64 |
| Iterations | $I$ | 5 |
| Discount | $\gamma$ | 0.99 |

---

## References

1. Chua, K., et al. (2018). "Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models." NeurIPS.
2. Janner, M., et al. (2019). "When to Trust Your Model: Model-Based Policy Optimization." NeurIPS.
3. Lakshminarayanan, B., et al. (2017). "Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles." NeurIPS.
4. Rubinstein, R. Y., & Kroese, D. P. (2004). "The Cross-Entropy Method." Springer.
