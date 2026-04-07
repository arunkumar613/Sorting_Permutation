import numpy as np
import os
from experiments.final_panel import build_final_panel


# ===============================
# Load Saved Confusion Matrices
# ===============================

same_conf = np.load("results/plots/same_conf.npy")
gen_conf = np.load("results/plots/gen_conf.npy")


# ===============================
# Manually Insert Metrics
# (Use your printed results)
# ===============================

same_metrics = {
    "model_acc": 0.725,
    "kendall": 0.903,
    "model_time": 0.00065
}

gen_metrics = {
    "model_acc": 0.0,
    "kendall": 0.14,
    "model_time": 0.00078
}


# ===============================
# Build Final Research Panel
# ===============================

build_final_panel(
    same_metrics,
    gen_metrics,
    same_conf,
    gen_conf
)