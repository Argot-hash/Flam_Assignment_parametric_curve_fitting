import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv(r"C:\Users\ROHAN\Documents\antigravity\goofy-volta\xy_data (3).csv")
x_data = df['x'].values
y_data = df['y'].values
print(f"Loaded {len(x_data)} data points")
print(f"x range: [{x_data.min():.2f}, {x_data.max():.2f}]")
print(f"y range: [{y_data.min():.2f}, {y_data.max():.2f}]")


def loss_function(params, x_data, y_data):
    theta, M, X = params
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    dx = x_data - X
    dy = y_data - 42.0

    t_recovered = dx * cos_t + dy * sin_t
    s_recovered = -dx * sin_t + dy * cos_t

    s_predicted = np.exp(M * np.abs(t_recovered)) * np.sin(0.3 * t_recovered)

    residual = np.sum((s_recovered - s_predicted) ** 2)

    t_min, t_max = t_recovered.min(), t_recovered.max()
    penalty = 0.0
    if t_min < 5.0:
        penalty += 1e6 * (5.0 - t_min) ** 2
    if t_max > 61.0:
        penalty += 1e6 * (t_max - 61.0) ** 2

    return residual + penalty


# Stage 1: Global search
print("\n=== Stage 1: Differential Evolution ===")
bounds = [
    (np.radians(0), np.radians(50)),
    (-0.05, 0.05),
    (0, 100)
]

result_de = differential_evolution(
    loss_function, bounds, args=(x_data, y_data),
    seed=42, tol=1e-15, maxiter=5000,
    popsize=30, mutation=(0.5, 1.5), recombination=0.9, polish=True
)

theta_de, M_de, X_de = result_de.x
print(f"theta = {np.degrees(theta_de):.6f} deg  ({theta_de:.8f} rad)")
print(f"M     = {M_de:.8f}")
print(f"X     = {X_de:.6f}")
print(f"Loss  = {result_de.fun:.10e}")

# Stage 2: Refine
print("\n=== Stage 2: L-BFGS-B refinement ===")
result = minimize(
    loss_function, result_de.x, args=(x_data, y_data),
    method='L-BFGS-B', bounds=bounds,
    options={'ftol': 1e-18, 'gtol': 1e-14, 'maxiter': 50000}
)

theta_f, M_f, X_f = result.x
print(f"theta = {np.degrees(theta_f):.8f} deg  ({theta_f:.10f} rad)")
print(f"M     = {M_f:.10f}")
print(f"X     = {X_f:.8f}")
print(f"Loss  = {result.fun:.10e}")

# Validation
print("\n=== Validation ===")
cos_t = np.cos(theta_f)
sin_t = np.sin(theta_f)
dx = x_data - X_f
dy = y_data - 42.0
t_rec = dx * cos_t + dy * sin_t
s_rec = -dx * sin_t + dy * cos_t
s_pred = np.exp(M_f * np.abs(t_rec)) * np.sin(0.3 * t_rec)

print(f"Recovered t range: [{t_rec.min():.4f}, {t_rec.max():.4f}]")
print(f"Max  |residual|: {np.max(np.abs(s_rec - s_pred)):.8f}")
print(f"Mean |residual|: {np.mean(np.abs(s_rec - s_pred)):.8f}")

# L1 distance
t_curve = np.linspace(6, 60, 10000)
x_c = t_curve * cos_t - np.exp(M_f * np.abs(t_curve)) * np.sin(0.3 * t_curve) * sin_t + X_f
y_c = 42.0 + t_curve * sin_t + np.exp(M_f * np.abs(t_curve)) * np.sin(0.3 * t_curve) * cos_t

l1 = []
for i in range(len(x_data)):
    d = np.abs(x_c - x_data[i]) + np.abs(y_c - y_data[i])
    l1.append(d.min())

print(f"\nL1 total: {np.sum(l1):.6f}")
print(f"L1 mean:  {np.mean(l1):.8f}")
print(f"L1 max:   {np.max(l1):.8f}")

# Plot
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
axes[0].scatter(x_data, y_data, s=3, alpha=0.5, label='Data', color='blue')
axes[0].plot(x_c, y_c, 'r-', linewidth=1, alpha=0.8, label='Fit')
axes[0].set_xlabel('x'); axes[0].set_ylabel('y')
axes[0].set_title(f'theta={np.degrees(theta_f):.4f} deg, M={M_f:.6f}, X={X_f:.4f}')
axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].scatter(t_rec, s_rec, s=3, alpha=0.5, label='Recovered s(t)', color='blue')
t_p = np.linspace(t_rec.min(), t_rec.max(), 1000)
axes[1].plot(t_p, np.exp(M_f * np.abs(t_p)) * np.sin(0.3 * t_p), 'r-', linewidth=1.5, label='Model')
axes[1].set_xlabel('t'); axes[1].set_ylabel('s(t)')
axes[1].set_title('Inverse-Rotated Space'); axes[1].legend(); axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(r"C:\Users\ROHAN\Documents\antigravity\goofy-volta\curve_fit_result.png", dpi=150)
print("\nPlot saved to curve_fit_result.png")

print("\n" + "="*50)
print("FINAL ANSWER")
print("="*50)
print(f"theta = {np.degrees(theta_f):.8f} degrees")
print(f"        {theta_f:.10f} radians")
print(f"M     = {M_f:.10f}")
print(f"X     = {X_f:.8f}")
print("="*50)
