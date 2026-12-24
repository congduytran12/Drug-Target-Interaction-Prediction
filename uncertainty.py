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
has no half-width of its own: lookup() takes the one of its group, and for a group with fewer than that the one of all
pairs, and says which of them it took (the key and the number of pairs it was measured on).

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


def half_widths(groups, predicted, abs_errors, coverage=COVERAGE, min_group=MIN_GROUP, by_band=True, scales=None, pairs=None):
    """{key: (half-width, n)} with the keys None (all pairs), a group ("edge"), and with by_band a cell ("edge|high").

    groups: calibration group (GROUPS) of every calibration row; predicted: its predicted pKd; abs_errors: |error|.
    With `scales` (one positive number per row, for example the spread of an ensemble) the half-width is measured on
    |error| / scale, and the interval of a pair is predicted pKd +- half-width * its own scale.

    A group or cell with fewer than `min_group` pairs gets no entry: lookup() then falls back to the wider set and reports
    that set's key and n, so a fallback is never mistaken for a measurement of the sparse cell.

    pairs: the identifier of the drug-target pair of every row. A pair that is a held-out pair of two kinds of split has
    two rows (predicted by networks with different training sets); n counts it once, and min_group is applied to that
    count, while the half-width is the quantile of all the rows. Without `pairs` every row is a pair.
    """
    groups = np.asarray(groups)
    bands = np.array([band(p) for p in np.asarray(predicted, dtype=float)])
    scores = np.asarray(abs_errors, dtype=float)
    if scales is not None:
        scores = scores / np.asarray(scales, dtype=float)
    pairs = None if pairs is None else np.asarray(pairs)

    def count(mask):
        return int(len(np.unique(pairs[mask]))) if pairs is not None else int(mask.sum())

    everything = np.ones(len(scores), dtype=bool)
    out = {None: (half_width(scores, coverage), count(everything))}
    for g in sorted(set(groups.tolist())):
        in_group = groups == g
        if count(in_group) < min_group:
            continue
        out[g] = (half_width(scores[in_group], coverage), count(in_group))
        if by_band:
            for b in BANDS:
                in_cell = in_group & (bands == b)
                if count(in_cell) >= min_group:
                    out["%s|%s" % (g, b)] = (half_width(scores[in_cell], coverage), count(in_cell))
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


def check_usable(info, where=FILE):
    """ValueError unless `info` (the json) can be served by the app: measured around the single network the app serves,
    with an entry for all pairs and finite positive half-widths (an infinite one is what a calibration set that is too
    small gives, and the Kd bounds of the page cannot be computed from it)."""
    if info.get("base", "single") != "single":
        raise ValueError("%s was measured around %r, but the app serves one network: its intervals would not have the "
                         "measured coverage. Run `python dti_uncertainty.py export` again." % (where, info.get("base")))
    widths = info.get("half_widths") or {}
    if "all" not in widths:
        raise ValueError("%s has no half-width for all pairs" % where)
    for key, v in widths.items():
        h = float(v["half_width"])
        if not (np.isfinite(h) and h > 0):
            raise ValueError("%s has the half-width %r for %r, which is not a finite positive number" % (where, v["half_width"], key))


def load(folder, model_sha256=None):
    """The measured half-widths of the model in `folder` (DTI_MLP/uncertainty.json), or None when the file is not there.

    ValueError if it was measured for another model than the one in the folder (applicability.check_same_model), or is
    not usable (check_usable). model_sha256: the SHA-256 of the weights the caller has loaded (Predictor.sha256); it is
    compared with the file's instead of the model file on disk, which may have been replaced since."""
    path = os.path.join(folder, FILE)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        info = json.load(f)
    applicability.check_same_model(folder, info, model_sha256)
    check_usable(info, path)
    return info


def write_atomically(path, write, mode="wb", encoding=None):
    """write(file) into a temporary file next to `path`, then move it over `path`: an interrupted write (or a reader that
    comes in the middle of it) never sees half a file, and the previous file stays where it was."""
    temporary = "%s.%d.tmp" % (path, os.getpid())
    try:
        with open(temporary, mode, encoding=encoding) as f:
            write(f)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def widths_of(info):
    """{key: (half_width, n)} from the json (the key None is stored as "all")."""
    return {(None if k == "all" else k): (float(v["half_width"]), int(v["n"])) for k, v in info["half_widths"].items()}


def widths_to_json(widths):
    return {("all" if k is None else k): {"half_width": round(h, 4), "n": int(n)} for k, (h, n) in widths.items()}
