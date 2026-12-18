"""PROTOCOL_v3.1: pre-deployment observables of one scenario, computed from training-window PU labels and the
label-free density penalty only (no test label, no true training label)."""
import numpy as np


def label_diag(s_c, d_c):
    """s_c: PU labels of the training candidates (1 = reported positive); d_c: graded core penalty of the same
    candidates (0 outside the dense core, up to 1 in its densest part)."""
    s_c = np.asarray(s_c).astype(bool); d_c = np.asarray(d_c, float)
    core = d_c > 0
    base = float(core.mean())
    lp_core = float(core[s_c].mean()) if s_c.any() else float("nan")
    return dict(n_lab=int(s_c.sum()), log10_n_lab=float(np.log10(max(1, s_c.sum()))),
                core_cov=base, lp_core_share=lp_core,
                lp_core_enrich=lp_core / base if base > 0 else float("nan"),
                lp_mean_pen=float(d_c[s_c].mean()) if s_c.any() else float("nan"),
                all_mean_pen=float(d_c.mean()))
