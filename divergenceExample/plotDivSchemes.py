#!/usr/bin/env python3
"""
Plot multiple line1_T_*.xy files from OpenFOAM, with normalized x-coordinates.
Generates two figures:
  1. Combined plot of all schemes
  2. Grid of subplots (2 columns) showing each scheme individually
"""

import glob
import os
import math
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
data_dir = "."
pattern = os.path.join(data_dir, "line1_T_*.xy")

# -----------------------------------------------------------------------------
# Load and normalize data
# -----------------------------------------------------------------------------
schemes_data = []  # list of tuples (scheme_name, x_norm, T)

files = sorted(glob.glob(pattern))
if not files:
    print("No 'line1_T_*.xy' files found.")
    exit(1)

for file in files:
    try:
        # Load data (two columns: x and T)
        data = []
        with open(file) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2:
                    data.append([float(parts[0]), float(parts[1])])
        if not data:
            continue
        x, T = zip(*data)

        # Normalize x
        xmin, xmax = min(x), max(x)
        x_norm = [(xi - xmin) / (xmax - xmin) for xi in x]

        # Derive scheme name from filename
        scheme_name = os.path.splitext(os.path.basename(file))[0].replace("line1_T_", "")

        schemes_data.append((scheme_name, x_norm, T))
    except Exception as e:
        print(f"Error reading {file}: {e}")

print("🐍 Plotting")
# -----------------------------------------------------------------------------
# Figure 1: Combined plot of all schemes
# -----------------------------------------------------------------------------
plt.figure(figsize=(10, 6))
plt.title("Normalized Comparison of Scalar Transport Schemes", fontsize=14)
plt.xlabel("Normalized distance (x / L)", fontsize=12)
plt.ylabel("Temperature T", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.5)

for scheme_name, x_norm, T in schemes_data:
    plt.plot(x_norm, T, label=scheme_name)

# Add reference lines
plt.vlines(x=0.5, ymin=0, ymax=1, colors="black", linestyles="dashed", linewidth=1.0, label="Exact")
plt.hlines(y=1, xmin=0, xmax=0.5, colors="black", linestyles="dashed", linewidth=1.0)
plt.hlines(y=0, xmin=0.5, xmax=1.0, colors="black", linestyles="dashed", linewidth=1.0)

plt.legend(title="Scheme", fontsize=9, loc="best")
plt.tight_layout()
plt.savefig("schemes_comparison_all.png", dpi=200)
print("✅ Saved: schemes_comparison_all.png")

# -----------------------------------------------------------------------------
# Figure 2: Individual subplots (4-column grid)
# -----------------------------------------------------------------------------
n_schemes = len(schemes_data)
ncols = 4
nrows = math.ceil(n_schemes / ncols)

fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3 * nrows), sharex=True, sharey=True)
axes = axes.flatten()

for i, (scheme_name, x_norm, T) in enumerate(schemes_data):
    ax = axes[i]
    ax.plot(x_norm, T, color="tab:blue")
    ax.vlines(x=0.5, ymin=0, ymax=1, colors="black", linestyles="dashed", linewidth=1.0, label="Exact")
    ax.hlines(y=1, xmin=0, xmax=0.5, colors="black", linestyles="dashed", linewidth=1.0)
    ax.hlines(y=0, xmin=0.5, xmax=1.0, colors="black", linestyles="dashed", linewidth=1.0)
    ax.set_title(scheme_name, fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)

# Hide any unused subplot boxes (if odd number of schemes)
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])

fig.suptitle("Individual Scheme Results (Normalized)", fontsize=14, y=0.95)
for ax in axes[-ncols:]:
    ax.set_xlabel("Normalized distance (x / L)")
for ax in axes[::ncols]:
    ax.set_ylabel("Temperature T")

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("schemes_comparison_subplots.png", dpi=200)
plt.show()

print("✅ Saved: schemes_comparison_subplots.png")
