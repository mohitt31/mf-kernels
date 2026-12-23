#!/usr/bin/env python3
"""model_v1n_1.py - model v1n (NEON within-element forms, model_v1n.py) on top of model v1.1.

model_v1n.py builds on model v1's kernel counts: its BP1 layout prediction calls v1.contract_fx for the
y and z passes and v1.bp1_cross for the cross-element layout. model_v1n_1 is model_v1n with model v1
replaced by model v1.1 (model_v1_1.py: the five track-Q count changes), obtained with
model_v1_1.view(model_v1n, "v1"): every function of model_v1n is re-bound so that its name `v1` means
model_v1_1. model_v1n.py, model_v1.py and the machine files are not edited.

What changes against v1n: the cross-element layout (bp1_cross -> contract_fx) and the y/z passes of the
within layouts (contract_fx). What does not change: the within-element x pass in its four NEON forms
(passx_within_form uses no contract_fx), so the within_bench predictions are v1n's.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_v1_1 as v11  # noqa: E402
import model_v1n as _v1n  # noqa: E402

_ns = v11.view(_v1n, "v1")
for _k, _v in vars(_ns).items():
    if not _k.startswith("__"):
        globals()[_k] = _v
VERSION = "v1n.1"
v1 = v11    # the base model of every function above
