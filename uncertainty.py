"""Prediction intervals for the deployed model, measured instead of assumed (split conformal prediction).

For a set of held-out pairs, the half-width h is the ceil((n + 1) * coverage)-th smallest absolute error |recorded pKd -
predicted pKd|. For a new pair that is exchangeable with those pairs, |recorded pKd - predicted pKd| <= h holds with
probability at least `coverage` (Vovk et al.; Lei et al. 2018). The error of the model differs a lot

- between the applicability groups of applicability.py (a drug like the training drugs, a drug far from all of them,
  a protein the model never saw); inside the group "inside" the drugs whose fingerprint is that of a training drug
  (a drug the model has seen with other proteins) are told apart from the merely similar ones, because the error of
  the two differs a lot, and
- between pairs it predicts as weak and pairs it predicts as binders: about half of the recorded labels are the cutoff
  pKd 5 ("Kd above 10 uM", the exact value is unknown), the model predicts them at about 5 with a small error, and a
  half-width measured on all pairs of a group would be too narrow for the pairs it predicts above that.

so there is one half-width for every combination of calibration group and prediction band (a "Mondrian" conformal
predictor), each measured on held-out pairs of that combination only. A combination with fewer than MIN_GROUP pairs
takes the half-width of its group, and a group with fewer than that the half-width of all pairs.

dti_uncertainty.py measures the half-widths on held-out pairs of networks trained with the recipe of the deployed model
and `export` writes them to DTI_MLP/uncertainty.json. Needs only numpy, so the web app and its tests start fast.
"""
import json
import os

import numpy as np

import applicability

COVERAGE = 0.8
IDENTICAL = 1.0       # drug similarity (rounded to 3 decimals, as the app shows it) of a drug with a training drug's fingerprint
GROUPS = ("inside_identical", "inside_similar", "edge", "outside_drug", "outside_protein")   # the calibration groups
MIN_GROUP = 30        # fewer calibration pairs than this: the half-width of the wider set is used
BAND_CUT = 5.5        # predicted pKd below this: band "low" (at or below the assay cutoff of pKd 5, where the model is
                      # right for most of the pairs), otherwise "high"; 5.5 is the cut train_mlp.py reports as well
BANDS = ("low", "high")
FILE = "uncertainty.json"


def calibration_group(group, similarity):
    """The group a pair is calibrated in: its applicability group (applicability.Domain.level), with "inside" split into
    a drug whose fingerprint is a training drug's and one that is only similar to training drugs."""
    if group == "inside":
        return "inside_identical" if similarity >= IDENTICAL else "inside_similar"
    return group


def band(pkd):
    return "low" if pkd < BAND_CUT else "high"


def cell(group, pkd):
    """The key of the half-width that applies to a pair of this calibration group and this predicted pKd."""
    return "%s|%s" % (group, band(pkd))


def half_width(abs_errors, coverage=COVERAGE):
    """The ceil((n + 1) * coverage)-th smallest absolute error; inf when n is too small for that coverage."""
    e = np.sort(np.asarray(abs_errors, dtype=float))
    k = int(np.ceil((len(e) + 1) * coverage))
    return float(e[k - 1]) if 1 <= k <= len(e) else float("inf")


def half_widths(groups, predicted, abs_errors, coverage=COVERAGE, min_group=MIN_GROUP, by_band=True, scales=None):
    """{key: (half-width, n)} with the keys None (all pairs), a group ("edge"), and with by_band a cell ("edge|high").

    groups: calibration group (GROUPS) of every calibration pair; predicted: its predicted pKd; abs_errors: |error|.
    With `scales` (one positive number per pair, for example the spread of an ensemble) the half-width is measured on
    |error| / scale, and the interval of a pair is predicted pKd +- half-width * its own scale.
    """
    groups = np.asarray(groups)
    bands = np.array([band(p) for p in np.asarray(predicted, dtype=float)])
    scores = np.asarray(abs_errors, dtype=float)
    if scales is not None:
        scores = scores / np.asarray(scales, dtype=float)
    pooled = (half_width(scores, coverage), len(scores))
    out = {None: pooled}
    for g in sorted(set(groups.tolist())):
        in_group = groups == g
        part = scores[in_group]
        out[g] = (half_width(part, coverage), len(part)) if len(part) >= min_group else pooled
        if by_band:
            for b in BANDS:
                sub = scores[in_group & (bands == b)]
                out["%s|%s" % (g, b)] = (half_width(sub, coverage), len(sub)) if len(sub) >= min_group else out[g]
    return out


def lookup(widths, group, pkd):
    """(half-width, n, key) that applies to a pair: its cell if there is one, else its group, else all pairs."""
    for key in (cell(group, pkd), group, None):
        if key in widths:
            return widths[key][0], widths[key][1], key
    raise KeyError("no half-width for %r" % group)


def interval(pkd, widths, group, scale=None):
    """(low, high) around a predicted pKd; `widths` as returned by half_widths (or read back with widths_of)."""
    h = lookup(widths, group, pkd)[0] * (1.0 if scale is None else scale)
    return pkd - h, pkd + h


def load(folder):
    """The measured half-widths of the model in `folder` (DTI_MLP/uncertainty.json), or None when the file is not there.

    ValueError if it was measured for another model than the one in the folder (applicability.check_same_model)."""
    path = os.path.join(folder, FILE)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        info = json.load(f)
    applicability.check_same_model(folder, info)
    return info


def widths_of(info):
    """{key: (half_width, n)} from the json (the key None is stored as "all")."""
    return {(None if k == "all" else k): (float(v["half_width"]), int(v["n"])) for k, v in info["half_widths"].items()}


def widths_to_json(widths):
    return {("all" if k is None else k): {"half_width": round(h, 4), "n": int(n)} for k, (h, n) in widths.items()}
