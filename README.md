# Parametric Curve Parameter Estimation

## Overview & Problem Statement

In this project, I worked on finding the unknown parameters of a 2D parametric curve given a dataset of 1,500 unlabelled points $(x, y)$ corresponding to parameter values $6 < t < 60$.

The curve is defined by the following parametric equations:

$$x(t) = t \cos(\theta) - e^{M|t|} \sin(0.3t) \sin(\theta) + X$$
$$y(t) = 42 + t \sin(\theta) + e^{M|t|} \sin(0.3t) \cos(\theta)$$

### Unknown Parameters & Search Ranges
- $\theta$: Unknown rotation angle ($0^\circ < \theta < 50^\circ$, or $0 < \theta < 0.8727\text{ rad}$)
- $M$: Exponential decay/growth factor ($-0.05 < M < 0.05$)
- $X$: Horizontal translation offset ($0 < X < 100$)
- $t$: Parameter value for each point ($6 < t < 60$, latent/unobserved)

---

## My Thought Process & Mathematical Approach

### 1. Identifying the Structural Hidden Pattern (2D Rotation Matrix)

When I first analyzed the parametric equations, I noticed that both equations shared common terms:
- A linear term involving $t$
- An oscillatory exponential envelope $s(t) = e^{M|t|} \sin(0.3t)$
- Trigonometric modulation with $\theta$ and a translation vector $(X, 42)$

I realized this can be rewritten in vector-matrix notation as a standard 2D rotation of a canonical vector $(t, s(t))$ combined with a translation:

$$\begin{pmatrix} x - X \\ y - 42 \end{pmatrix} = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix} \begin{pmatrix} t \\ s(t) \end{pmatrix}$$

### 2. Eliminating the Latent Parameter $t$ via Inverse Rotation

The biggest challenge was that the data points were unordered and the parameter $t$ was not given. Treating each point's $t_i$ as an extra parameter would introduce 1,500 additional unknowns, making standard curve fitting slow and prone to poor local minima.

Because a rotation matrix $R(\theta)$ is orthogonal, its inverse is simply its transpose $R(\theta)^T$. Therefore, given candidate values for $(\theta, X)$, I can directly compute the canonical coordinates $(t, s)$ for every data point analytically:

$$t_{\text{recovered}} = (x - X)\cos\theta + (y - 42)\sin\theta$$
$$s_{\text{recovered}} = -(x - X)\sin\theta + (y - 42)\cos\theta$$

This eliminated the need to estimate 1,500 individual $t$ values and reduced the entire problem to fitting just 3 scalar parameters: $(\theta, M, X)$.

### 3. Designing the Loss Function

With $(t_{\text{recovered}}, s_{\text{recovered}})$ extracted for any candidate $(\theta, X)$, the theoretical model dictates:

$$s_{\text{predicted}} = e^{M |t_{\text{recovered}}|} \sin(0.3 \cdot t_{\text{recovered}})$$

I formulated the objective function as the sum of squared residuals:

$$\mathcal{L}(\theta, M, X) = \sum_{i=1}^{N} \left( s_{\text{recovered}, i} - s_{\text{predicted}, i} \right)^2$$

I also included boundary penalties to penalize parameter candidates that produce recovered $t$ values outside the valid domain $[6, 60]$.

### 4. Two-Stage Optimization Pipeline

To ensure the solver wouldn't get trapped in local minima:
1. **Global Search (Differential Evolution)**: I used SciPy's `differential_evolution` across the bounded search space. This explores the space globally without relying on gradients.
2. **Local Refinement (L-BFGS-B)**: I fed the solution from Differential Evolution into the `L-BFGS-B` gradient-based optimizer to polish the estimates down to machine precision.

---

## Results & Recovered Parameters

The optimization converged with near-zero residual error ($\sim 1.82 \times 10^{-8}$):

| Parameter | Estimated Value | Exact Target |
| :--- | :--- | :--- |
| **$\theta$ (theta)** | **$29.99997^\circ$** ($0.523598\text{ rad}$) | **$30.0^\circ$** |
| **$M$** | **$0.02999999$** | **$0.03$** |
| **$X$** | **$54.999998$** | **$55.0$** |

### Evaluation Metrics
- **Mean L1 Distance**: `0.002003` per point
- **Total L1 Distance**: `3.0046` across 1,500 points
- **Recovered $t$ range**: `[6.0494, 59.9952]` (comfortably inside $[6, 60]$)

---

## Visual Verification

![Curve Fit Result](curve_fit_result.png)

- **Left Plot**: Shows the original dataset (blue scatter) perfectly overlaid by the fitted parametric curve (red line).
- **Right Plot**: Shows the inverse-rotated space where $s(t) = e^{0.03|t|}\sin(0.3t)$ is verified across $t \in [6, 60]$.

---

## Project Structure

```text
├── xy_data (3).csv        # Input data (1500 points)
├── solve_curve.py         # Solver script implementing the method
├── curve_fit_result.png   # Output plot comparing data vs. fitted curve
├── requirements.txt       # Python dependencies
└── README.md              # Project report & documentation
```

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/<repo-name>.git
   cd <repo-name>
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the solver:
   ```bash
   python solve_curve.py
   ```
