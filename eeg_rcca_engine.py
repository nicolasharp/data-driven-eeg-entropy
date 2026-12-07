#!/usr/bin/env python3
"""
Resting-state EEG entropy vs. clinical profile: ridge-regularised CCA (rCCA)
============================================================================

One engine, several EEG predictor sets; everything else is shared between them.

  GLOBAL             global_entropy only                                       overall level
  REGIONS            the k regional means (PRIMARY)                            level + pattern
  REGION_SD          SD of entropy across each region's channels, per participant
                     (raw entropy, observed channels)                          within-region variability
  CHANNELS           every channel; missing values set to the training-fold
                     mean after adjustment (POSTADJ_MEAN)                      level + pattern, channel resolution

Shared across models
  * Participants: with RCCA_COMMON_SAMPLE=1 (default) every model uses the intersection of
    participants eligible for every model listed in RCCA_MODELS, so N is identical.
  * Nuisance adjustment: age, sex, age^2, age x sex, diagnosis and any RCCA_EXTRA_COVARIATES, fitted on
    training rows only.
  * Cross-validation folds (N_REPEATS x N_SPLITS), the ridge grid, and nested lambda selection.
  * Permutations: the same row shuffles in every model (same seeds, same N), so model
    differences can be compared against a shared null in the figures stage.
  * Bootstrap resamples (same seeds), used for the out-of-bag 95% CIs of r and of every loading.

Stages (--stage, or RCCA_STAGE)
  cluster  run find_eeg_regions_stability.py for this condition to define the regions, then draw
           the regions-only stability map (fig0_regions_stability) and quantify region overlap
           (soft membership, consensus PAC, distance-controlled boundary test; fig0b_region_overlap)
  overlap  redo only the region-overlap analysis/figure on an existing clustering folder
           (RCCA_EXISTING_CLUSTER_DIR); the regions themselves are not recomputed
  check    load and merge, report sample flow and channel/electrode matching, fit nothing
  fit      one model x clinical set x exclusion: CV, full-sample fit, permutations, bootstrap
  figures  one clinical set x exclusion: combine all fitted models into the figures and
           the model-comparison table
  all      fit every model in RCCA_MODELS for one clinical set x exclusion, then figures

Every setting is an environment variable (RCCA_*); see the SETTINGS block and README.md.
Study-specific settings that would identify participants (exclusion lists, diagnosis styles) are read
from a separate JSON file (RCCA_STUDY_CONFIG; see study_config.example.json).

Outputs
  <RCCA_OUTPUT_DIR>/<condition>/<exclusion>/<clinical set>/<MODEL>/   per-model results
  <RCCA_OUTPUT_DIR>/<condition>/<exclusion>/<clinical set>/figures/   comparison figures
"""

import os
import re
import time
import argparse
import importlib.util
import json
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.figure
import matplotlib.text
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize, to_rgb
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, Polygon, Patch
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import squareform
from scipy.stats import chi2, t as t_dist

warnings.filterwarnings("ignore")


# =============================================================================
# SETTINGS (all overridable through environment variables)
# =============================================================================

def _env(name, default=""):
    value = os.environ.get(name)
    return default if value is None or str(value).strip() == "" else str(value).strip()


def _env_flag(name, default="1"):
    return _env(name, default).lower() not in ("0", "false", "no", "off")


SEED = int(_env("RCCA_SEED", "20261006"))
N_SPLITS = int(_env("RCCA_N_SPLITS", "5"))
N_REPEATS = int(_env("RCCA_N_REPEATS", "10"))
# Models whose nested-CV permutation p is at or above RCCA_WEAK_P are drawn de-emphasised (grey, dashed
# guide line) in the scatter plots and with open markers in the forest plot.
WEAK_P = float(_env("RCCA_WEAK_P", "0.05"))
# Number of CV repeats the out-of-fold canonical scores and the signed out-of-fold r are averaged over.
OOF_REPEATS = max(1, min(int(_env("RCCA_OOF_REPEATS", str(N_REPEATS))), N_REPEATS))
INNER_SPLITS = int(_env("RCCA_INNER_SPLITS", "5"))
N_PERM = int(_env("RCCA_N_PERM", "5000"))
# Worker processes for the permutations (the slowest part of a fit). Defaults to the CPUs Slurm gave
# the task. Results are identical to a single process: every permutation is drawn up front, in order.
N_WORKERS = max(1, int(_env("RCCA_N_WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "1"))))
N_BOOT = int(_env("RCCA_N_BOOT", "1000"))
NESTED = _env_flag("RCCA_NESTED", "1")
# Leave-one-clinical-variable-out: for each clinical variable, repeat the cross-validated rCCA without
# it (same folds, lambda selection, adjustment and imputations) and compare the held-out r with the
# full set. Written to leave_one_clinical_out.csv in each model folder. 0 switches it off.
LEAVE_ONE_CLINICAL_OUT = _env_flag("RCCA_LEAVE_ONE_CLINICAL_OUT", "1")
# Leave-one-covariate-out: for each adjustment covariate, repeat the cross-validated rCCA without
# adjusting for it (same participants, folds and imputations) and compare the held-out r and the
# loadings with the full adjustment. Written to covariate_influence.csv in each model folder, drawn
# in fig4_covariate_influence. 0 switches it off.
LEAVE_ONE_COVARIATE_OUT = _env_flag("RCCA_LEAVE_ONE_COVARIATE_OUT", "1")
COMMON_SAMPLE = _env_flag("RCCA_COMMON_SAMPLE", "1")
LAMBDA_GRID = np.array([float(v) for v in _env(
    "RCCA_LAMBDA_GRID", "0,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1,1,3,10,30,100").split(",")])
EXPECTED_CHANNELS = int(_env("RCCA_EXPECTED_CHANNELS", "96"))
# Regional SD model: a participant's region SD needs at least this many observed channels in the region.
REGION_SD_MIN_CHANNELS = int(_env("RCCA_REGION_SD_MIN_CHANNELS", "3"))
# Output tables. Off (default): only the essential tables are written as CSV (model_summary,
# participant_flow, leave_one_clinical_out, covariate_influence, model_comparison, the
# sample_clinical_demographics table); everything the figures stage needs is kept in one fit_results.pkl
# per model. On: every CSV table is written too (loadings, scores, permutations, CV folds, ...).
WRITE_TABLES = _env_flag("RCCA_WRITE_TABLES", "0")
# model_summary.csv (per model) and model_comparison.csv (per clinical set x exclusion) are always written.

ID_COL, SEX_COL, AGE_COL, DIAG_COL = "IDnum", "sex", "age", "MainCode.Combined"
CONDITION = _env("EEG_CONDITION", "EO").upper()

FILE_EEG_REGIONS = _env("RCCA_FILE_EEG_REGIONS")
FILE_EEG_LONG = _env("RCCA_FILE_EEG_LONG")
FILE_CLINICAL = _env("RCCA_FILE_CLINICAL")
FILE_SEX = _env("RCCA_FILE_SEX")
FILE_AGE = _env("RCCA_FILE_AGE")
FILE_DIAGNOSIS = _env("RCCA_FILE_DIAGNOSIS")
# Optional inclusion list: only participants whose ID is in this file are analysed (e.g.
# EEG_PVSS_within_15_days.csv: surveys collected within 15 days of the EEG). Empty = no restriction.
FILE_INCLUSION = _env("RCCA_FILE_INCLUSION")
INCLUSION_LABEL = _env("RCCA_INCLUSION_LABEL", "surveys within 15 days of EEG (inclusion list)")
REGION_MEMBERSHIP_CSV = _env("RCCA_REGION_MEMBERSHIP_CSV")
CHANNEL_WEIGHTS_CSV = _env("RCCA_CHANNEL_WEIGHTS_CSV")
HEAD_SVG = _env("RCCA_HEAD_SVG")
OUTPUT_DIR = _env("RCCA_OUTPUT_DIR", "./rcca_engine_output")

# Topography: Gaussian-kernel interpolation, no triangulation (so no facets at the edges).
TOPO_SIGMA_SCALE = float(_env("RCCA_TOPO_SIGMA_SCALE", "0.9"))   # x median electrode spacing
TOPO_GRID = int(_env("RCCA_TOPO_GRID", "260"))
TOPO_MIN_OPACITY = float(_env("RCCA_TOPO_MIN_OPACITY", "0.25"))  # palest weighted electrode
# Regions map: stability -> fill opacity, a continuous scale from the chance level (0% opaque, only
# the outline shows) to 1 (100% opaque). RCCA_STAB_GAMMA > 1 stretches the upper range (default 1 = linear).
STAB_MIN_OPACITY = float(_env("RCCA_STAB_MIN_OPACITY", "0.0"))
STAB_GAMMA = float(_env("RCCA_STAB_GAMMA", "1.0"))
# Regions map electrode markers: size relative to the head SVG's electrode circles (2 = twice the
# diameter), and outline width in points.
# Core electrodes (stay in their own region in >= CORE_THRESHOLD of bootstraps) get an outline
# REGION_CORE_EDGE_FACTOR times as thick.
REGION_MARKER_SCALE = float(_env("RCCA_REGION_MARKER_SCALE", "1.75"))
REGION_MARKER_EDGE = float(_env("RCCA_REGION_MARKER_EDGE", "0.6"))
REGION_CORE_EDGE_FACTOR = float(_env("RCCA_REGION_CORE_EDGE_FACTOR", "3.0"))
# Territory shading behind the electrodes: its opacity follows the stability of the electrodes in
# that area (the same 0% at chance to 100% at 1 scale as the electrodes, times REGION_SHADE_MAX).
REGION_SHADE_MAX = float(_env("RCCA_REGION_SHADE_MAX", "0.36"))
# Region overlap ("watercolour") analysis in the cluster stage.
OVERLAP_N_BOOT = int(_env("RCCA_OVERLAP_N_BOOT", "500"))      # subject bootstraps for soft membership
OVERLAP_N_ROT = int(_env("RCCA_OVERLAP_N_ROT", "1000"))       # rotations for the boundary test
OVERLAP_N_SPLIT = int(_env("RCCA_OVERLAP_N_SPLIT", "20"))     # participant split-halves for the boundary test
CORE_THRESHOLD = float(_env("RCCA_CORE_THRESHOLD", "0.80"))   # membership prob. that makes a core electrode
PAC_BAND = (0.10, 0.90)                                        # consensus values counted as ambiguous
# Loading colour scale (diverging, 7 evenly spaced anchors):
#   -1 deep royal plum, slate purple, pale lavender, 0 neutral off-white, pale sage, leaf green, +1 deep emerald
TOPO_CMAP = LinearSegmentedColormap.from_list(
    "loading_plum_offwhite_green",
    ["#4D004B", "#8C96C6", "#D4B9DA", "#F7F7F7", "#A1D99B", "#41AB5D", "#005A32"], N=256)
TOPO_NORM = Normalize(vmin=-1.0, vmax=1.0, clip=True)            # shared by every model
# Figure 1 topography scaling: "absolute" (shared -1..+1), "permap" (each map stretched to its own
# range, own colour bar, still in loading units), or "both" (default: writes both versions).
TOPO_SCALE = _env("RCCA_TOPO_SCALE", "both").lower()
if TOPO_SCALE not in ("absolute", "permap", "both"):
    raise ValueError(f"RCCA_TOPO_SCALE must be absolute, permap or both, not {TOPO_SCALE!r}")


def permap_scale(values):
    """
    Colour scale for one map, in loading units, stretched to that map's own range:
      all positive -> the positive half of TOPO_CMAP from the map's minimum to its maximum
      all negative -> the negative half, from the map's minimum (most negative) to its maximum
      mixed signs  -> the full diverging TOPO_CMAP, symmetric about zero (the zero colour stays at 0)
    A map with a single value (e.g. Global) gets a narrow band around it.
    Returns (cmap, norm, description).
    """
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    if not len(v):
        return TOPO_CMAP, TOPO_NORM, "shared"
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-3:                                   # one value everywhere (e.g. Global)
        lo, hi = max(lo - 0.05, -1.0), min(hi + 0.05, 1.0)
        if lo >= 0 or hi <= 0:                            # keep the value at the strong end of its half
            lo, hi = (lo, float(v.max())) if lo >= 0 else (float(v.min()), hi)
    pos_half = ListedColormap(TOPO_CMAP(np.linspace(0.5, 1.0, 256)), name="loading_pos")
    neg_half = ListedColormap(TOPO_CMAP(np.linspace(0.0, 0.5, 256)), name="loading_neg")
    if lo >= 0:
        return pos_half, Normalize(vmin=lo, vmax=hi, clip=True), "positive"
    if hi <= 0:
        return neg_half, Normalize(vmin=lo, vmax=hi, clip=True), "negative"
    m = max(abs(lo), abs(hi))
    return TOPO_CMAP, Normalize(vmin=-m, vmax=m, clip=True), "mixed"

CLINICAL_SETS = {
    "FOCUSED_REWARD": ["dars_hobbies", "dars_food", "dars_social",
                       "pvss_hobby", "pvss_food", "pvss_social"],
    "EXTENDED_REWARD": ["dars_hobbies", "dars_food", "dars_social",
                        "pvss_hobby", "pvss_food", "pvss_social",
                        "ami_total", "who5_total", "wsas_total"],
    "TOTAL_FIVE": ["dars_total", "pvss_total", "ami_total", "who5_total", "wsas_total"],
}
# Study-specific settings that identify participants are kept out of the code, in a JSON file named by
# RCCA_STUDY_CONFIG (template: study_config.example.json):
#   exclusion_sets     {set name: [participant IDs to exclude]}; the first set is the default
#   diagnosis_styles   {diagnosis code or combination: [colour, marker]} for the scatter plots
#   diagnosis_names    {diagnosis code or combination: display name}
# Without it, the only exclusion set is "none" and every diagnosis is drawn in grey.
STUDY_CONFIG = _env("RCCA_STUDY_CONFIG")


def _load_study_config(path):
    if not path:
        return {}
    if not os.path.isfile(path):
        raise FileNotFoundError(f"RCCA_STUDY_CONFIG file not found: {path!r}")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


_STUDY = _load_study_config(STUDY_CONFIG)
EXCLUSION_SETS = {str(k): [str(i) for i in v] for k, v in _STUDY.get("exclusion_sets", {}).items()}
EXCLUSION_SETS.setdefault("none", [])
DEFAULT_EXCLUSION = next(iter(EXCLUSION_SETS))
# Clinical variables whose sign is reversed after loading, so that every measure reads higher = better:
#   DARS (hedonic capacity), PVSS (reward responsiveness), WHO-5 (wellbeing): higher = better, kept;
#   AMI (apathy) and WSAS (functional impairment): higher = worse, reversed -> -AMI, -WSAS.
# Variables are z-scored before the CCA, so -WSAS is equivalent to (40 - WSAS) and -AMI to a reversed AMI total.
# RCCA_REVERSE_PREFIXES=none keeps every original direction.
REVERSED_PREFIXES = tuple(p.strip() for p in _env("RCCA_REVERSE_PREFIXES", "ami_,wsas_").split(",")
                          if p.strip() and p.strip().lower() != "none")
# Diagnosis recodes applied before covariate adjustment and plotting: a participant whose codes are
# exactly this set is recoded to the target. F32 + F33 (single episode + recurrent MDD), however it is
# written ("F32; F33", "F33;F32", ...), becomes one category "F32; F33" with its own covariate level,
# colour and legend entry. Use [({"F32", "F33"}, "F33")] to merge it into recurrent MDD instead.
DIAG_RECODE = [({"F32", "F33"}, "F32; F33")]
# Participants with no diagnosis (blank / "unknown" in the diagnosis file, or absent from it) are
# dropped (RCCA_UNKNOWN_DIAGNOSIS=exclude, default) or kept with their own "unknown" diagnosis category (=include).
UNKNOWN_DIAGNOSIS = _env("RCCA_UNKNOWN_DIAGNOSIS", "exclude").lower()
if UNKNOWN_DIAGNOSIS not in ("include", "exclude"):
    raise ValueError(f"RCCA_UNKNOWN_DIAGNOSIS must be 'include' or 'exclude', not {UNKNOWN_DIAGNOSIS!r}")
UNKNOWN_CODE = "unknown"
# How diagnosis enters the adjustment (when RCCA_ADJUST_DIAGNOSIS=1):
#   "combination" (default): one indicator per diagnosis or diagnosis combination (e.g. F33, F32; F33).
#   "depression": one indicator for depression present (any code in RCCA_DEPRESSION_CODES, default F32 and
#                 F33, i.e. single-episode and/or recurrent MDD, including combinations such as F33; F43)
#                 vs absent. With RCCA_UNKNOWN_DIAGNOSIS=include, unknown diagnoses stay a separate category.
# The imputation of missing survey scores always uses the full diagnosis categories, and the figures always
# show the full diagnoses.
DIAGNOSIS_CODING = _env("RCCA_DIAGNOSIS_CODING", "combination").lower()
if DIAGNOSIS_CODING not in ("combination", "depression"):
    raise ValueError(f"RCCA_DIAGNOSIS_CODING must be 'combination' or 'depression', not {DIAGNOSIS_CODING!r}")
DEPRESSION_CODES = {c.strip().upper() for c in _env("RCCA_DEPRESSION_CODES", "F32 F33").replace(",", " ").split()}


def diagnosis_for_adjustment(codes):
    """Diagnosis labels as entered in the adjustment, under DIAGNOSIS_CODING."""
    codes = np.asarray(codes, dtype=object).astype(str)
    if DIAGNOSIS_CODING == "combination":
        return codes
    out = []
    for c in codes:
        if c == UNKNOWN_CODE:
            out.append(UNKNOWN_CODE)
            continue
        parts = {p.strip().upper() for p in re.split(r"[;,]", c) if p.strip()}
        out.append("depression" if parts & DEPRESSION_CODES else "no depression")
    return np.array(out, dtype=object)
# Diagnosis in the nuisance adjustment. 1 (default): age, sex, age^2, age x sex and diagnosis dummies.
# 0: age, sex, age^2 and age x sex only (a check of how much the diagnosis adjustment matters; who is
# included is unchanged, so with the default RCCA_UNKNOWN_DIAGNOSIS=exclude the sample is the same).
ADJUST_DIAGNOSIS = _env_flag("RCCA_ADJUST_DIAGNOSIS", "1")
# Extra numeric covariates in the nuisance adjustment (linear terms, centred on the training fold),
# also used as predictors when imputing clinical scores. Default: eeg_pvss_diff (the EEG-PVSS
# interval in days). "none" switches this off. The column is looked for in RCCA_FILE_EXTRA_COVARIATES
# if set, otherwise in the inclusion list, clinical, age, sex and diagnosis files (in that order).
# Participants without a value are removed (shown in the participant flow).
_extra = _env("RCCA_EXTRA_COVARIATES", "eeg_pvss_diff").replace(",", " ").split()
EXTRA_COVARIATES = [] if [c.lower() for c in _extra] == ["none"] else _extra
FILE_EXTRA_COVARIATES = _env("RCCA_FILE_EXTRA_COVARIATES", "")
# Covariates loaded for display only (fig1c colours the scatter plots by the first one), not adjusted
# for. Participants without a value are still removed, so runs with and without the adjustment use
# the same people. Default eeg_pvss_diff; "none" switches this off.
_disp = _env("RCCA_DISPLAY_COVARIATES", "eeg_pvss_diff").replace(",", " ").split()
DISPLAY_COVARIATES = [] if [c.lower() for c in _disp] == ["none"] else _disp
LOAD_COVARIATES = list(dict.fromkeys(EXTRA_COVARIATES + DISPLAY_COVARIATES))   # adjusted + display-only
# Figures stage: "full" (default) draws every figure; "minimal" draws only Figure 1 with per-map
# colour scales (fig1_topography_and_variates_permap, POSTADJ_MEAN all-channels column) and fig1c.
FIGURE_SET = _env("RCCA_FIGURE_SET", "full").lower()
if FIGURE_SET not in ("full", "minimal"):
    raise ValueError(f"RCCA_FIGURE_SET must be 'full' or 'minimal', not {FIGURE_SET!r}")
# Optional name of this analysis specification (e.g. "M2: all eligible; baseline covariates + time
# interval"), shown in the figure titles in place of the automatic sensitivity-analysis note.
SPEC_LABEL = _env("RCCA_SPEC_LABEL", "")
# Label of the first extra covariate in the figures (the scatter version coloured by it).
EXTRA_COVARIATE_LABEL = _env("RCCA_EXTRA_COVARIATE_LABEL", "EEG-PVSS interval, days")
# Missing clinical scores. Participants are kept if at least RCCA_CLINICAL_MIN_OBSERVED of the
# clinical scores are observed: "half" (default; half of the set's scores, rounded up, so 3 of 5 for
# TOTAL_FIVE and 5 of 9 for EXTENDED_REWARD) or a number (1 = anyone with at least one survey).
# "impute" (default, primary analysis): their missing scores are filled by multiple imputation
# (RCCA_N_IMPUTATIONS completed datasets, default 20) from the other clinical scores, age, sex and
# diagnosis only (no EEG), once, before the analysis (chained equations with predictive mean
# matching, so imputed values are real observed values of that score). The observed results average
# over the imputations; each permutation and each bootstrap resample uses one imputation in turn,
# so the null distribution and the confidence intervals include the imputation uncertainty (this
# makes the permutation p slightly conservative). Leaving the EEG out of the imputation model keeps
# entropy information out of the filled-in scores; it tends to pull associations slightly towards
# zero (conservative). Fits take longer than without imputation (about 1.5 to 2 times).
# "complete" (sensitivity analysis): participants missing any clinical score are dropped.
# "pairwise" (sensitivity analysis): each score is adjusted on its observed participants, clinical
# covariances come from pairwise-complete participants (made positive semi-definite), and a
# participant's clinical canonical score uses their observed scores with the weights rescaled to the
# full weight norm.
# Run each choice into its own RCCA_OUTPUT_DIR.
CLINICAL_MISSING = _env("RCCA_CLINICAL_MISSING", "impute").lower()
if CLINICAL_MISSING not in ("complete", "pairwise", "impute"):
    raise ValueError(f"RCCA_CLINICAL_MISSING must be 'complete', 'pairwise' or 'impute', not {CLINICAL_MISSING!r}")
N_IMPUTATIONS = max(1, int(_env("RCCA_N_IMPUTATIONS", "20")))
CLINICAL_MIN_OBSERVED = _env("RCCA_CLINICAL_MIN_OBSERVED", "half").lower()
if CLINICAL_MIN_OBSERVED != "half" and not CLINICAL_MIN_OBSERVED.isdigit():
    raise ValueError(f"RCCA_CLINICAL_MIN_OBSERVED must be 'half' or a whole number, not {CLINICAL_MIN_OBSERVED!r}")

LABELS = {
    "global_entropy": "Global entropy",
    "dars_hobbies": "DARS hobbies", "dars_food": "DARS food", "dars_social": "DARS social",
    "pvss_hobby": "PVSS hobby", "pvss_food": "PVSS food", "pvss_social": "PVSS social",
    "dars_total": "DARS total", "pvss_total": "PVSS total", "ami_total": "AMI total",
    "who5_total": "WHO-5 total", "wsas_total": "WSAS total",
}

# Diagnosis colours, markers and display names for the canonical-variate plots (from RCCA_STUDY_CONFIG).
DIAG_STYLE = {str(k): tuple(v) for k, v in _STUDY.get("diagnosis_styles", {}).items()}
DIAG_STYLE.setdefault('unknown', ('#888888', 'o'))
# Sex coding in FILE_SEX (0/1), for the sample figure: RCCA_SEX_LABELS="0=Male;1=Female" (default).
SEX_LABELS = {int(k): v.strip() for k, v in (item.split("=", 1) for item in
              _env("RCCA_SEX_LABELS", "0=Male;1=Female").split(";") if "=" in item)}
# Marker sizes in the scatter plots (area, points^2). Star, pentagon and hexagon look small and are
# drawn larger; the square looks large (it fills its whole box) and is drawn smaller.
MARKER_AREA = {"*": 50, "p": 50, "h": 50, "H": 50, "s": 24}
MARKER_SCALE = 0.45          # Figure 1 scatter panels are about 40 mm wide at print size


def marker_area(mk):
    return MARKER_AREA.get(mk, 40)
DIAG_DECODE = {str(k): str(v) for k, v in _STUDY.get("diagnosis_names", {}).items()}
# Region colours: vermillion, blue, teal, indigo (Wong / Paul Tol colour-blind-safe colours), in region
# order.
REGION_COLORS = ["#D55E00", "#0077BB", "#009988", "#332288",      # vermillion, blue, teal, indigo
                 "#CC3311", "#33BBEE", "#882255", "#117733"]      # used only if there are more than 4 regions
# One colour for the bootstrap CI of r in every canonical-variate panel.
CI_BAND_COLOR = "#c9ced6"
TOPO_RING_COLOR = (0.35, 0.38, 0.42, 0.45)   # loading maps: neutral translucent grey electrode outline
REG_LINE_COLOR = "#4b5563"     # fitted line, same in every panel
REG_LINE_WIDTH = 1.1

# Figure colours. fade_to is the colour low-weight electrodes fade towards: the loading scale's zero
# colour, so a faded electrode always reads as "weaker".
THEME = dict(bg=None, fade_to=tuple(to_rgb(TOPO_CMAP(0.5))), ear="#eef1f5", head="#f6f7f9",
             head_edge="#7d8796", ring=TOPO_RING_COLOR, missing_face="white", missing_edge="#9aa3af",
             label="#1f2937", grid="#cfd5dd", spine="#9aa3af", box_face="white", box_edge="#c8ced8",
             ci=CI_BAND_COLOR, reg=REG_LINE_COLOR, ellipse="#334155", marker_edge="white",
             bar_edge="#6b7280", err="#1f2937", zero="#374151", bar_grid="#e5e7eb", err_halo=None, rc={})

MODEL_ORDER = ["GLOBAL", "REGIONS", "REGION_SD", "CHANNELS"]
DEFAULT_MODELS = ["GLOBAL", "REGIONS", "REGION_SD", "CHANNELS"]
CHANNEL_MODELS = ("CHANNELS",)
PRIMARY_MODEL = "REGIONS"
MODELS = {
    "GLOBAL": dict(label="Global entropy", short="Global", what="overall level",
                   missing="complete", color="#6b7280", marker="s"),
    "REGIONS": dict(label="Four regions", short="Regions", what="level + regional pattern",
                    missing="complete", color="#1f4e79", marker="o"),
    "REGION_SD": dict(label="Regional SD", short="Region SD", what="within-region variability of entropy",
                      missing="complete", color="#7c3aed", marker="v"),
    "CHANNELS": dict(label="All channels (POSTADJ_MEAN)", short="Channels",
                     what="level + pattern at channel resolution",
                     missing="postadj", color="#0f766e", marker="D"),
}
DESIGN_MODELS = [m.upper() for m in _env("RCCA_MODELS", " ".join(DEFAULT_MODELS)).replace(",", " ").split()]
for _m in DESIGN_MODELS:
    if _m not in MODELS:
        raise ValueError(f"Unknown model {_m!r} in RCCA_MODELS; expected {MODEL_ORDER}")
DESIGN_MODELS = [m for m in MODEL_ORDER if m in DESIGN_MODELS]

# Pairwise comparisons written to model_comparison.csv: (A, B, question).
COMPARISONS = [
    ("REGIONS", "GLOBAL", "Do the regions add beyond overall level?"),
    ("REGIONS", "REGION_SD", "Regional mean vs within-region variability"),
    ("CHANNELS", "REGIONS", "Does channel resolution add beyond the regions?"),
]


# =============================================================================
# SMALL HELPERS
# =============================================================================

def log(msg):
    print(msg, flush=True)


# ---- Figure style --------------------------------------------------------------------------------
# Font: RCCA_FONT (default Arial). If it is not installed, the first available of Liberation Sans /
# Arimo (metrically identical to Arial), Helvetica, DejaVu Sans is used, and the log says which.
# Every text in every figure is at least RCCA_MIN_FONT points (default 6; most text is drawn at 8),
# except axis tick labels, which are at least RCCA_MIN_TICK_FONT points (default 5); PNGs are saved at
# RCCA_FIG_DPI (default 300 dpi); SVGs are vector. RCCA_ANNOTATION_BOXES=0 hides the statistics text
# (the two lines above each scatter panel, and the PAC and border-effect boxes in fig0b).
FIG_FONT = _env("RCCA_FONT", "Arial")
MIN_FONT = float(_env("RCCA_MIN_FONT", "6"))
MIN_TICK_FONT = float(_env("RCCA_MIN_TICK_FONT", "5"))
FIG_DPI = int(_env("RCCA_FIG_DPI", "300"))
# Maximum printed width of every figure (journal limit). Figures are laid out at this width, so the
# font sizes and dpi above are true at print size. RCCA_FIG_WIDTH_MM changes it (default 183 mm).
FIG_WIDTH_IN = float(_env("RCCA_FIG_WIDTH_MM", "183")) / 25.4
# Numeric tick labels in Figure 1 (scatter axes, bar axes, colour bars); at least RCCA_MIN_TICK_FONT.
FIG1_TICK_FONT = float(_env("RCCA_FIG1_TICK_FONT", "6"))
# Models shown as columns in Figure 1 (all fitted ones by default). Fewer columns = larger panels at
# the fixed print width, e.g. RCCA_FIG1_MODELS="GLOBAL REGIONS CHANNELS". Figures 2 and 3 and the
# tables still show every model.
FIG1_MODELS = _env("RCCA_FIG1_MODELS", "").upper().split()
ANNOTATION_BOXES = _env_flag("RCCA_ANNOTATION_BOXES", "1")


def _register_font_files():
    """Make Arial available even where it is not installed system-wide: matplotlib is given any Arial
    .ttf files found in RCCA_FONT_DIR (a folder you point at, e.g. one holding arial.ttf, arialbd.ttf)
    or the usual user/system font folders."""
    import glob as _g
    import os as _o
    from matplotlib import font_manager
    dirs = [d for d in (_o.environ.get("RCCA_FONT_DIR", ""),) if d]
    dirs += [_o.path.expanduser("~/.fonts"), _o.path.expanduser("~/.local/share/fonts"),
             "/usr/share/fonts", "/usr/local/share/fonts", "/Library/Fonts", "C:/Windows/Fonts"]
    for d in dirs:
        if not _o.path.isdir(d):
            continue
        for f in _g.glob(_o.path.join(d, "**", "*.[tT][tT][fF]"), recursive=True):
            if _o.path.basename(f).lower().startswith("arial"):
                try:
                    font_manager.fontManager.addfont(f)
                except Exception:
                    pass


_ARIAL_STANDINS = ("Liberation Sans", "Arimo")      # metrically identical to Arial


def _svg_to_arial(fname, chosen):
    """If Arial was not available and a metric-identical stand-in drew the figure, name Arial as the
    font in the SVG, so the SVG shows Arial wherever it is opened (same text widths, same layout)."""
    if chosen not in _ARIAL_STANDINS:
        return
    try:
        with open(fname, encoding="utf-8") as fh:
            txt = fh.read()
        for name in _ARIAL_STANDINS:
            txt = txt.replace(f"'{name}'", "'Arial'").replace(f'"{name}"', '"Arial"').replace(name, "Arial")
        with open(fname, "w", encoding="utf-8") as fh:
            fh.write(txt)
    except Exception:
        pass


def _setup_figure_style():
    from matplotlib import font_manager
    _register_font_files()
    chosen = "DejaVu Sans"
    for fam in (FIG_FONT, "Arial", "Liberation Sans", "Arimo", "Helvetica", "DejaVu Sans"):
        try:
            font_manager.findfont(font_manager.FontProperties(family=fam), fallback_to_default=False)
            chosen = fam
            break
        except Exception:
            continue
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]   # DejaVu fills any missing symbol
    matplotlib.rcParams["svg.fonttype"] = "none"                      # SVG text stays editable text
    if getattr(matplotlib.figure.Figure.savefig, "_style_patched", False):
        return                                           # already set up (e.g. by the other script)
    _orig_savefig = matplotlib.figure.Figure.savefig
    note = {"done": False}

    def savefig(self, fname, *args, **kwargs):
        if not note["done"]:
            print(f"Figure font: {chosen}; minimum size {MIN_FONT:g} pt ({MIN_TICK_FONT:g} pt for tick labels); "
                  f"PNG {FIG_DPI} dpi", flush=True)
            if chosen != FIG_FONT:
                print(f"WARNING: {FIG_FONT} is not installed here, so PNGs are drawn in {chosen}"
                      + (" (metrically identical to Arial; SVGs are labelled Arial)" if chosen in _ARIAL_STANDINS
                         else "")
                      + f". For {FIG_FONT} PNGs, set RCCA_FONT_DIR to a folder holding its .ttf files "
                      "(e.g. arial.ttf, arialbd.ttf).", flush=True)
            note["done"] = True
        ticks = set()                                     # axis tick labels may be smaller
        for a in self.axes:
            for axis in (a.xaxis, a.yaxis):
                ticks.update(id(t) for t in axis.get_ticklabels(which="both"))
        for t in self.findobj(matplotlib.text.Text):      # no text smaller than the minimum
            floor = MIN_TICK_FONT if id(t) in ticks else MIN_FONT
            if t.get_text() and t.get_fontsize() < floor:
                t.set_fontsize(floor)
        if str(fname).lower().endswith(".png") or kwargs.get("format") == "png":
            kwargs["dpi"] = FIG_DPI
        out = _orig_savefig(self, fname, *args, **kwargs)
        if FIG_FONT == "Arial" and str(fname).lower().endswith(".svg") and os.path.isfile(str(fname)):
            _svg_to_arial(str(fname), chosen)
        try:                                              # check the saved (cropped) width
            if not (str(fname).lower().endswith(".png") and os.path.isfile(str(fname))):
                return out                     # PNG and SVG share one layout: the saved PNG is checked
            from PIL import Image
            with Image.open(fname) as im:
                w = im.size[0] / FIG_DPI
            if w > FIG_WIDTH_IN + 0.02:
                print(f"WARNING: {os.path.basename(str(fname))} is {w * 25.4:.0f} mm wide "
                      f"(limit {FIG_WIDTH_IN * 25.4:.0f} mm)", flush=True)
        except Exception:
            pass
        return out
    savefig._style_patched = True
    matplotlib.figure.Figure.savefig = savefig


_setup_figure_style()

# Letter suffixes dropped from numeric IDs so every file matches (PAM277a / 277a -> 277). Some files
# keep the suffix and others do not. RCCA_ID_SUFFIXES lists the letters (default "a"); "none" keeps
# suffixes. If a file then holds two rows for one participant (277 and 277a), the run stops with the IDs.
_suffix_env = _env("RCCA_ID_SUFFIXES", "a").strip()
ID_SUFFIXES = "" if _suffix_env.lower() == "none" else re.sub(r"[^A-Za-z]", "", _suffix_env)


def norm_id(s):
    """PAM101 / pam 101 / 101.0 / ' 101 ' / 101a -> '101' (pandas StringDtype)."""
    s = s.astype("string").str.strip()
    s = s.replace({"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "None": pd.NA, "<NA>": pd.NA})
    s = s.str.replace(r"(?i)^PAM\s*", "", regex=True).str.strip()
    s = s.str.replace(r"\.0$", "", regex=True)
    if ID_SUFFIXES:
        s = s.str.replace(rf"^(\d+)\s*[{ID_SUFFIXES}]$", r"\1", regex=True, case=False)
    s = s.replace({"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "None": pd.NA, "<NA>": pd.NA})
    return s.astype("string")


def _log_suffix_matches(raw, normed, name, strict=True):
    """Report IDs whose letter suffix was dropped. If two raw IDs became one participant: stop
    (strict, EEG files), or return them as {id: "raw1, raw2"} so the caller can decide (non-EEG files)."""
    pairs = pd.DataFrame({"raw": raw.astype("string").str.strip(), "id": normed}).dropna().drop_duplicates()
    if not ID_SUFFIXES:
        return {}
    suffixed = pairs[pairs["raw"].str.contains(rf"\d\s*[{ID_SUFFIXES}]$", case=False, regex=True)]
    if len(suffixed):
        log(f"{name}: letter suffix dropped to match the other files: "
            + ", ".join(f"{r.raw} -> {r.id}" for r in suffixed.itertuples(index=False)))
    clash = pairs.groupby("id")["raw"].nunique()
    clash = clash[clash > 1]
    found = {i: ", ".join(sorted(pairs.loc[pairs.id == i, "raw"])) for i in clash.index}
    if found and strict:
        detail = "; ".join(f"{i}: {v}" for i, v in found.items())
        raise ValueError(f"{name}: after dropping the letter suffix, these IDs refer to the same participant "
                         f"({detail}). Keep one of them in the file, or set RCCA_ID_SUFFIXES=none.")
    return found


def find_id_column(d, name):
    found = [c for c in d.columns if str(c).strip().lower() in ("idnum", "subjectid", "subject_id")]
    if len(found) != 1:
        raise KeyError(f"{name}: expected exactly one ID column (IDnum/subjectID/subject_ID); "
                       f"found {found}. Columns: {list(d.columns)}")
    return found[0]


def read_unique(path, name, strict=True):
    """Read a one-row-per-participant file. Duplicate IDs (also after dropping a letter suffix) stop the
    run when strict (EEG files). Otherwise those rows are set aside in d.attrs["ambiguous"] and the run
    stops later only if the participant has EEG (see check_ambiguous); others are ignored with a note."""
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"{name} file not found: {path!r}")
    d = pd.read_csv(path)
    idc = find_id_column(d, name)
    if idc != ID_COL:
        d = d.rename(columns={idc: ID_COL})
    raw = d[ID_COL].copy()
    d[ID_COL] = norm_id(d[ID_COL])
    ambiguous = _log_suffix_matches(raw, d[ID_COL], f"{name} file", strict=strict)
    d = d.dropna(subset=[ID_COL])
    dup = d[ID_COL].duplicated(keep=False)
    for i in d.loc[dup, ID_COL].astype(str).unique():
        ambiguous.setdefault(i, f"{i} appears {int((d[ID_COL] == i).sum())} times")
    if ambiguous and strict:
        raise ValueError(f"{name}: duplicate participant IDs: {sorted(ambiguous)}")
    d = d[~d[ID_COL].isin(list(ambiguous))].copy()
    d.attrs["ambiguous"] = ambiguous
    d.attrs["name"] = name
    return d


def load_extra_covariates(frames):
    """Table of ID + LOAD_COVARIATES. `frames`: [(name, DataFrame)] already loaded, searched in order
    after RCCA_FILE_EXTRA_COVARIATES (if set) and the inclusion list."""
    if not LOAD_COVARIATES:
        return None, ""
    def read_cov_file(path, name):
        """Repeated rows for one participant are fine if they give the same values."""
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{name} file not found: {path!r}")
        f = pd.read_csv(path)
        idc = find_id_column(f, name)
        f = f.rename(columns={idc: ID_COL}) if idc != ID_COL else f
        f[ID_COL] = norm_id(f[ID_COL])
        f = f.dropna(subset=[ID_COL])
        if not all(c in f.columns for c in LOAD_COVARIATES):
            return f
        f = f.drop_duplicates(subset=[ID_COL] + LOAD_COVARIATES)
        dup = f[ID_COL].duplicated(keep=False)
        amb = {i: f"{i} has conflicting {', '.join(LOAD_COVARIATES)} values"
               for i in f.loc[dup, ID_COL].astype(str).unique()}
        f = f[~f[ID_COL].isin(list(amb))].copy()
        f.attrs.update(ambiguous=amb, name=name)
        return f
    cands = []
    if FILE_EXTRA_COVARIATES:
        cands.append(("extra covariates", read_cov_file(FILE_EXTRA_COVARIATES, "extra covariates")))
    if FILE_INCLUSION:
        cands.append(("inclusion list", read_cov_file(FILE_INCLUSION, "inclusion list")))
    cands += frames
    for name, f in cands:
        if all(c in f.columns for c in LOAD_COVARIATES):
            out = f[[ID_COL] + LOAD_COVARIATES].copy()
            out.attrs.update(ambiguous=f.attrs.get("ambiguous", {}), name=name)
            for c in LOAD_COVARIATES:
                out[c] = pd.to_numeric(out[c], errors="coerce")
            return out, name
    raise KeyError(f"Covariate column(s) {LOAD_COVARIATES} not found in the "
                   f"{', '.join(n for n, _ in cands)} file(s). Set RCCA_FILE_EXTRA_COVARIATES to the file that "
                   "has them, or RCCA_EXTRA_COVARIATES=none and RCCA_DISPLAY_COVARIATES=none to leave them out.")


def read_id_list(path, name):
    """Set of participant IDs listed in a file (same ID cleaning as the data files; repeats are fine)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{name} file not found: {path!r}")
    d = pd.read_csv(path)
    ids = norm_id(d[find_id_column(d, name)]).dropna().astype(str)
    return set(ids)


def check_ambiguous(frames, eeg_ids):
    """Stop if a participant with EEG has duplicate rows (or two IDs that become one after dropping the
    letter suffix) in a clinical, sex, age or diagnosis file; ignore such rows for everyone else."""
    problems, ignored = [], []
    for f in frames:
        for i, what in f.attrs.get("ambiguous", {}).items():
            (problems if i in eeg_ids else ignored).append(f"{f.attrs.get('name')} file: {i} ({what})")
    if ignored:
        log("Duplicate IDs ignored (these participants have no EEG): " + "; ".join(ignored))
    if problems:
        raise ValueError("Duplicate IDs for participants WITH EEG, so it is unclear which row to use: "
                         + "; ".join(problems) + ". Keep one row per participant in that file "
                         "(or set RCCA_ID_SUFFIXES=none if the suffix marks a different participant).")


def norm_condition(value):
    """1 / 1.0 / 'EO' -> 'EO'; 0 / 0.0 / 'EC' -> 'EC'."""
    text = str(value).strip().upper()
    if text in ("1", "1.0", "EO", "EYES OPEN", "EYES_OPEN", "OPEN", "TRUE"):
        return "EO"
    if text in ("0", "0.0", "EC", "EYES CLOSED", "EYES_CLOSED", "CLOSED", "FALSE"):
        return "EC"
    return text


def electrode_number(value):
    """12 / 12.0 / 'ch_12' / 'ch_12_0' / 'elec-12' / 'x12' / 'Channel 12' -> '12'; else None."""
    name = str(value).strip().lower()
    name = re.sub(r"^(?:channel|chan|ch|elec|x)[\s_-]*", "", name)
    m = re.fullmatch(r"(\d+)_0+", name)
    if m:
        name = m.group(1)
    try:
        f = float(name)
        return str(int(f)) if np.isfinite(f) and f.is_integer() else None
    except ValueError:
        return None


def channel_var(value):
    key = electrode_number(value)
    if key is not None:
        return f"ch_{key}"
    safe = re.sub(r"[^A-Za-z0-9]+", "_", str(value).strip()).strip("_")
    return "ch_" + safe


def region_key(name):
    digits = re.sub(r"\D", "", str(name))
    return (int(digits) if digits else 10 ** 6, str(name))


# Anatomical names for the regions, in region-number order (region_1, region_2, ...). They describe
# the current EO clustering: if the regions are re-clustered, check the numbering before reusing them.
# RCCA_REGION_NAMES="Name 1;Name 2;..." overrides; RCCA_REGION_NAMES=none shows "Region 1", "Region 2", ...
_DEFAULT_REGION_NAMES = "Frontal;Parieto-occipital;Bilateral frontotemporal;Centrotemporal"
_names_env = _env("RCCA_REGION_NAMES", _DEFAULT_REGION_NAMES).strip()
REGION_NAMES = ({} if _names_env.lower() == "none" else
                {f"region_{i + 1}": n.strip() for i, n in enumerate(_names_env.split(";")) if n.strip()})


def region_label(name):
    """Display name of a region ('region_2' -> 'Parieto-occipital'); 'Region k' if it has no name."""
    name = str(name)
    return REGION_NAMES.get(name, name.replace("region_", "Region "))


def var_label(v):
    if v in LABELS and REVERSED_PREFIXES and v.startswith(REVERSED_PREFIXES):
        return "-" + LABELS[v]                       # sign-reversed variable, e.g. -DARS total
    if v in LABELS:
        return LABELS[v]
    if v.endswith("_sd") and v.startswith("region_"):
        return region_label(v[:-3]) + " SD"
    if v.startswith("region_"):
        return region_label(v)
    if v.startswith("ch_"):
        return "Ch " + v[3:]
    return v


def fmt_p(p, n_perm):
    """'= 0.031', or '≤ 0.0002' when no permutation reached the observed value."""
    if not np.isfinite(p):
        return "= n/a"
    floor = 1.0 / (n_perm + 1)
    if p <= floor + 1e-15:
        return f"≤ {floor:.4g}"
    return f"= {p:.4f}" if p < 0.01 else f"= {p:.3f}"


def abscorr(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return np.nan
    xs, ys = x[ok], y[ok]
    if xs.std(ddof=1) <= 1e-12 or ys.std(ddof=1) <= 1e-12:
        return np.nan
    return abs(float(np.corrcoef(xs, ys)[0, 1]))


def masked_corr(X, M, u):
    """Column-wise Pearson r of X with u, using only rows where M (and u) are observed."""
    X = np.asarray(X, float)
    M = np.asarray(M, bool) & np.isfinite(u)[:, None] & np.isfinite(X)
    Mf = M.astype(float)
    n = Mf.sum(0)
    Xz = np.where(M, X, 0.0)
    U = np.where(M, np.nan_to_num(u)[:, None], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sx, su = Xz.sum(0), U.sum(0)
        cov = (Xz * U).sum(0) - sx * su / n
        vx = (Xz ** 2).sum(0) - sx ** 2 / n
        vu = (U ** 2).sum(0) - su ** 2 / n
        r = cov / np.sqrt(vx * vu)
    r[(n < 3) | ~np.isfinite(r)] = np.nan
    return np.clip(r, -1, 1)


def make_folds(n, seed, n_splits, n_repeats):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_repeats):
        idx = rng.permutation(n)
        parts = np.array_split(idx, n_splits)
        for k in range(n_splits):
            out.append((np.sort(np.concatenate([parts[j] for j in range(n_splits) if j != k])),
                        np.sort(parts[k])))
    return out


def write_table(df, out, name, store=None, always=False):
    """Keep the table for the figures stage; write it as CSV only when asked for."""
    if store is not None:
        store[name] = df
    if always or WRITE_TABLES:
        df.to_csv(os.path.join(out, f"{name}.csv"), index=False)


def out_dir_for(clinical_set, exclusion, model=None):
    base = os.path.join(OUTPUT_DIR, CONDITION, exclusion, clinical_set)
    return os.path.join(base, model) if model else os.path.join(base, "figures")


# =============================================================================
# DATA
# =============================================================================

def load_regions():
    d = read_unique(FILE_EEG_REGIONS, "regional EEG")
    region_cols = sorted([c for c in d.columns if re.fullmatch(r"region_\d+", str(c))], key=region_key)
    if not region_cols or "global_entropy" not in d.columns:
        raise KeyError(f"Regional EEG file needs region_1..region_k and global_entropy; "
                       f"found {list(d.columns)}")
    if "Condition" in d.columns or "condition_label" in d.columns:
        col = "condition_label" if "condition_label" in d.columns else "Condition"
        d = d[d[col].map(norm_condition) == CONDITION].copy()
    for c in region_cols + ["global_entropy"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d[[ID_COL] + region_cols + ["global_entropy"]].copy(), region_cols


def load_channels():
    if not FILE_EEG_LONG or not os.path.isfile(FILE_EEG_LONG):
        raise FileNotFoundError(f"Long-format EEG file not found: {FILE_EEG_LONG!r}")
    d = pd.read_csv(FILE_EEG_LONG)
    idc = find_id_column(d, "long EEG")
    if idc != ID_COL:
        d = d.rename(columns={idc: ID_COL})
    for c in ("Condition", "Channel", "Entropy"):
        if c not in d.columns:
            raise KeyError(f"Long EEG file is missing column {c!r}")
    raw = d[ID_COL].copy()
    d[ID_COL] = norm_id(d[ID_COL])
    _log_suffix_matches(raw, d[ID_COL], "long EEG file")
    d["Condition"] = d["Condition"].map(norm_condition)
    d["Entropy"] = pd.to_numeric(d["Entropy"], errors="coerce")
    d = d.dropna(subset=[ID_COL, "Condition", "Channel"])
    present = sorted(d["Condition"].unique().tolist())
    d = d[d["Condition"] == CONDITION].copy()
    if d.empty:
        raise ValueError(f"No long-format EEG rows for condition {CONDITION}; present: {present}")
    d["ChannelVar"] = d["Channel"].map(channel_var)
    # Average the available recordings within participant x channel; NaNs do not contribute.
    sc = d.groupby([ID_COL, "ChannelVar"], observed=True)["Entropy"].mean().reset_index()
    wide = sc.pivot(index=ID_COL, columns="ChannelVar", values="Entropy")

    def ckey(c):
        k = electrode_number(c)
        return (0, int(k), "") if k is not None else (1, 0, str(c))
    cols = sorted(wide.columns, key=ckey)
    wide = wide[cols]
    if EXPECTED_CHANNELS and len(cols) != EXPECTED_CHANNELS:
        log(f"WARNING: expected {EXPECTED_CHANNELS} channels, found {len(cols)}.")
    wide.index = wide.index.astype("string")
    return wide.reset_index(), cols


def impute_clinical(Y, age, sex, diag, m, seed, n_iter=10, k_donors=5, extra=None):
    """
    Multiple imputation of missing clinical scores by chained equations (MICE) with predictive mean
    matching. Each incomplete score is regressed on the other scores (current values) plus age, age^2,
    sex and diagnosis dummies; a regression is drawn from its posterior (Bayesian linear regression),
    and each missing value is replaced by the observed value of one of the k_donors participants whose
    predicted values are closest. Returns m complete copies of Y (identical to Y where Y is observed).
    No EEG is used, so the imputation can be done once, outside the cross-validation.
    """
    Y = np.asarray(Y, float)
    miss = np.isnan(Y)
    if not miss.any():
        return [Y.copy() for _ in range(m)]
    ac = age - np.nanmean(age)
    levels = sorted(set(diag.tolist()))
    ex = [] if extra is None else [extra[:, j] - np.nanmean(extra[:, j]) for j in range(extra.shape[1])]
    Z = np.column_stack([np.ones(len(Y)), ac, ac ** 2, sex] + ex + [(diag == lev).astype(float) for lev in levels[1:]])
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(m):
        Yi = Y.copy()
        col_mean = np.nanmean(Y, axis=0)
        Yi[miss] = np.take(col_mean, np.nonzero(miss)[1])          # start from the column means
        for _ in range(n_iter):
            for j in np.flatnonzero(miss.any(axis=0)):
                obs, mis = ~miss[:, j], miss[:, j]
                D = np.column_stack([Z, np.delete(Yi, j, axis=1)])
                Do, yo = D[obs], Y[obs, j]
                p = D.shape[1]
                XtX = Do.T @ Do + 1e-6 * np.eye(p)
                beta_hat = np.linalg.solve(XtX, Do.T @ yo)
                resid = yo - Do @ beta_hat
                dof = max(len(yo) - p, 1)
                sigma2 = float(resid @ resid) / rng.chisquare(dof)
                beta = rng.multivariate_normal(beta_hat, sigma2 * np.linalg.inv(XtX))
                pred_obs, pred_mis = Do @ beta_hat, D[mis] @ beta
                donors_val = yo
                for r, pm in zip(np.flatnonzero(mis), pred_mis):
                    nearest = np.argsort(np.abs(pred_obs - pm))[:k_donors]
                    Yi[r, j] = donors_val[rng.choice(nearest)]
        out.append(Yi)
    return out


def id_sort_key(x):
    """Sort participant IDs numerically where possible ('99' before '100'), others after."""
    x = str(x)
    return (0, int(x), "") if x.isdigit() else (1, 0, x)


def flow_report(flow):
    """Text lines for the participant flow table: N and number removed at each step, then the IDs
    removed at each step with the reasons (which surveys or covariates were missing)."""
    tab = flow[["stage", "N", "removed"]].copy()
    tab["removed"] = tab["removed"].map(lambda v: "" if v == 0 else f"-{v}")
    lines = ["", "PARTICIPANT FLOW (from the participants with EEG)", tab.to_string(index=False), "",
             "Removed at each step (participant IDs):"]
    for r in flow.itertuples(index=False):
        if r.removed or r.detail:
            lines.append(f"  {r.stage.strip()}: " + (r.removed_ids if r.removed else "none removed"))
            if r.detail:
                lines.append(f"      {r.detail}")
    lines.append("")
    return lines


class Dataset:
    """Merged, filtered analysis sample plus everything a model needs."""

    def __init__(self, clinical_set, exclusion, running_model=None, verbose=True):
        if clinical_set not in CLINICAL_SETS:
            raise ValueError(f"Unknown clinical set {clinical_set}")
        if exclusion not in EXCLUSION_SETS:
            raise ValueError(f"Unknown exclusion set {exclusion}")
        self.clinical_set, self.exclusion = clinical_set, exclusion
        self.clin_cols = CLINICAL_SETS[clinical_set]

        regions, self.region_cols = load_regions()
        involved = set(DESIGN_MODELS) | {running_model}
        need_channels = bool(involved & set(CHANNEL_MODELS)) or "REGION_SD" in involved
        if need_channels:
            chans, self.ch_cols = load_channels()
        else:
            chans, self.ch_cols = None, []

        clin = read_unique(FILE_CLINICAL, "clinical", strict=False)
        sex = read_unique(FILE_SEX, "sex", strict=False)
        age = read_unique(FILE_AGE, "age", strict=False)
        diag = read_unique(FILE_DIAGNOSIS, "diagnosis", strict=False)
        eeg_ids = set(regions[ID_COL].astype(str)) | (set(chans[ID_COL].astype(str)) if chans is not None else set())
        check_ambiguous([clin, sex, age, diag], eeg_ids)
        extra, extra_src = load_extra_covariates([("clinical", clin), ("age", age), ("sex", sex),
                                                  ("diagnosis", diag)])
        if extra is not None:
            check_ambiguous([extra], eeg_ids)
            if verbose:
                log(f"Covariate(s) {', '.join(LOAD_COVARIATES)} from the {extra_src} file (adjusted for: "
                    f"{', '.join(EXTRA_COVARIATES) or 'none'})")
        for name, frame, cols in (("clinical", clin, self.clin_cols), ("sex", sex, [SEX_COL]),
                                  ("age", age, [AGE_COL]), ("diagnosis", diag, [DIAG_COL])):
            miss = [c for c in cols if c not in frame.columns]
            if miss:
                raise KeyError(f"{name} file is missing {miss}")
        for c in self.clin_cols:
            clin[c] = pd.to_numeric(clin[c], errors="coerce")
        # Raw (not sign-reversed) survey totals, for the sample figure.
        self.raw_score_cols = [c for c in CLINICAL_SETS["TOTAL_FIVE"] if c in clin.columns] or list(self.clin_cols)
        clin_raw = clin[[ID_COL]].copy()
        for c in self.raw_score_cols:
            clin_raw[c] = pd.to_numeric(clin[c], errors="coerce")
        self.reversed_cols = [c for c in self.clin_cols if REVERSED_PREFIXES and c.startswith(REVERSED_PREFIXES)]
        for c in self.reversed_cols:
            clin[c] = -clin[c]                              # e.g. -AMI, -WSAS: higher = better
        sex[SEX_COL] = pd.to_numeric(sex[SEX_COL], errors="coerce")
        age[AGE_COL] = pd.to_numeric(age[AGE_COL], errors="coerce")
        diag[DIAG_COL] = diag[DIAG_COL].astype("string").str.strip().replace(
            {"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "None": pd.NA})
        # Written-out unknowns count as missing, so they are handled with the blanks.
        diag.loc[diag[DIAG_COL].str.lower().isin(["unknown", "unk", "na", "n/a", "?", "missing"]).fillna(False),
                 DIAG_COL] = pd.NA

        def recode(code):
            if pd.isna(code):
                return code
            parts = {p.strip().upper() for p in re.split(r"[;,]", str(code)) if p.strip()}
            for codes, target in DIAG_RECODE:
                if parts == codes:
                    return target
            return code
        before = diag[DIAG_COL].copy()
        diag[DIAG_COL] = diag[DIAG_COL].map(recode).astype("string")
        changed = (before.fillna("") != diag[DIAG_COL].fillna(""))
        self.diag_recoded = int(changed.sum())
        if verbose and self.diag_recoded:
            pairs = before[changed].value_counts()
            log("Diagnosis recodes: " + ", ".join(f"{k} -> {recode(k)} (n={v})" for k, v in pairs.items()))

        # ---- Participant flow, starting from the participants with EEG. Every step records who it
        # removed (IDs) and why; the final sample is the same as with any other order of the steps.
        flow = []

        def _ids(frame):
            return set(frame[ID_COL].astype(str))

        def step(label, new, prev, detail="", always=False):
            """Record a step; `detail` (the reason) is kept only when someone was removed, or always=True."""
            removed = sorted(_ids(prev) - _ids(new), key=id_sort_key)
            flow.append(dict(stage=label, N=len(new), removed=len(removed),
                             removed_ids=", ".join(removed), detail=detail if (removed or always) else ""))
            return new

        models_for_sample = [m for m in (DESIGN_MODELS if COMMON_SAMPLE else [running_model]) if m]
        eeg = regions.copy()
        if chans is not None:
            eeg = eeg.merge(chans, on=ID_COL, how="outer")
        d = eeg
        flow.append(dict(stage="participants with EEG" + (" (regional or channel entropy file)" if chans is not None
                                                          else " (regional entropy file)"),
                         N=len(d), removed=0, removed_ids="", detail=""))
        region_models = {"GLOBAL", "REGIONS", "REGION_SD"} & set(models_for_sample)
        if region_models:
            d = step("usable EEG (every region and global entropy defined)",
                     d[d[self.region_cols + ["global_entropy"]].notna().all(axis=1)].copy(), d,
                     "no regional value (absent from the regional file, or a region with no observed channels)")
        # Everyone with usable EEG, after this exclusion set: the sample the regions were clustered on.
        # Kept with their raw survey totals, sex, age and diagnosis (missing where not recorded).
        es = d[[ID_COL]][~d[ID_COL].isin(EXCLUSION_SETS[exclusion])]
        for frame, cols in ((clin_raw, self.raw_score_cols), (sex, [SEX_COL]), (age, [AGE_COL]),
                            (diag, [DIAG_COL])):
            es = es.merge(frame[[ID_COL] + cols], on=ID_COL, how="left")
        self.eeg_sample = es.reset_index(drop=True)
        d = step("in the clinical file", d.merge(clin[[ID_COL] + self.clin_cols], on=ID_COL, how="inner"), d)
        if FILE_INCLUSION:
            incl = read_id_list(FILE_INCLUSION, "inclusion list")
            if verbose:
                log(f"Inclusion list {FILE_INCLUSION}: {len(incl)} participant IDs ({INCLUSION_LABEL})")
            d = step(INCLUSION_LABEL, d[d[ID_COL].astype(str).isin(incl)].copy(), d,
                     f"not in {os.path.basename(FILE_INCLUSION)}")
        d = step("with a sex record", d.merge(sex[[ID_COL, SEX_COL]], on=ID_COL, how="inner"), d)
        d = step("with an age record", d.merge(age[[ID_COL, AGE_COL]], on=ID_COL, how="inner"), d)
        keep_unknown = UNKNOWN_DIAGNOSIS == "include"
        if keep_unknown:
            merged = d.merge(diag[[ID_COL, DIAG_COL]], on=ID_COL, how="left", indicator=True)
            absent = sorted(merged.loc[merged["_merge"] == "left_only", ID_COL].astype(str), key=id_sort_key)
            d = step("with a diagnosis record (absent ones kept as unknown)", merged.drop(columns="_merge"), d,
                     f"absent from the diagnosis file, kept as unknown: {', '.join(absent)}" if absent else "",
                     always=True)
        else:
            d = step("with a diagnosis record", d.merge(diag[[ID_COL, DIAG_COL]], on=ID_COL, how="inner"), d)
        if extra is not None:
            d = d.merge(extra, on=ID_COL, how="left")
            has = d[LOAD_COVARIATES].notna().all(axis=1)
            d = step(f"with {', '.join(LOAD_COVARIATES)}", d[has].copy(), d,
                     f"no {', '.join(LOAD_COVARIATES)} value")
        self.sd_cols = [f"{r}_sd" for r in self.region_cols]
        if "REGION_SD" in involved:
            # SD of raw entropy (averaged over recordings) across each region's observed channels.
            # Unweighted: every channel in the region counts equally.
            members = load_membership(REGION_MEMBERSHIP_CSV)
            if not members:
                raise FileNotFoundError("REGION_SD needs the region membership file (RCCA_REGION_MEMBERSHIP_CSV).")
            by_region = {r: [c for c in self.ch_cols if members.get(electrode_number(c)) == r]
                         for r in self.region_cols}
            for r, sc in zip(self.region_cols, self.sd_cols):
                rchans = by_region[r]
                if len(rchans) < 2:
                    raise ValueError(f"{r} has {len(rchans)} channel(s) in the data; an SD needs at least 2.")
                n_obs = d[rchans].notna().sum(axis=1)
                d[sc] = d[rchans].std(axis=1, ddof=1).where(n_obs >= max(REGION_SD_MIN_CHANNELS, 2))
            self.region_sd_channels = {r: len(c) for r, c in by_region.items()}
        d = step(f"after exclusions ({exclusion})", d[~d[ID_COL].isin(EXCLUSION_SETS[exclusion])].copy(), d)

        # Clinical scores: who is missing which surveys.
        k = len(self.clin_cols)
        n_miss = d[self.clin_cols].isna().sum(axis=1)
        def _missing_list(rows):
            return "; ".join(f"{r[ID_COL]} ({', '.join(var_label(c) for c in self.clin_cols if pd.isna(r[c]))})"
                             for _, r in rows.sort_values(ID_COL, key=lambda s: s.map(id_sort_key)).iterrows())
        incomplete = d[n_miss > 0]
        survey_counts = ", ".join(f"{var_label(c)} {int(incomplete[c].isna().sum())}" for c in self.clin_cols
                                  if incomplete[c].isna().any())
        dist = ", ".join(f"{j} missing: {int((n_miss == j).sum())}" for j in range(1, k + 1) if (n_miss == j).any())
        self.n_clinical_partial = 0
        if CLINICAL_MISSING in ("pairwise", "impute"):
            need = int(np.ceil(k / 2)) if CLINICAL_MIN_OBSERVED == "half" else max(1, int(CLINICAL_MIN_OBSERVED))
            need = min(need, k)
            kept = d[d[self.clin_cols].notna().sum(axis=1) >= need]
            partial = kept[kept[self.clin_cols].isna().any(axis=1)]
            self.n_clinical_partial = len(partial)
            detail = (f"{len(incomplete)} with incomplete survey data ({survey_counts}; {dist}). Removed (fewer than "
                      f"{need} of {k}): {_missing_list(d[~d.index.isin(kept.index)]) or 'none'}. Kept with some "
                      f"scores missing ({CLINICAL_MISSING}): {_missing_list(partial) or 'none'}")
            d = step(f"at least {need} of {k} clinical score{'s' if need > 1 else ''}", kept.copy(), d, detail,
                     always=bool(len(incomplete)))
        else:
            detail = (f"{len(incomplete)} with incomplete survey data ({survey_counts}; {dist}): "
                      f"{_missing_list(incomplete)}") if len(incomplete) else ""
            d = step(f"complete clinical scores ({k})", d.dropna(subset=self.clin_cols).copy(), d, detail)

        # Covariates (written-out unknown diagnoses count as missing unless kept as their own category).
        n_no_diag = int(d[DIAG_COL].isna().sum())
        if keep_unknown:
            unk = sorted(d.loc[d[DIAG_COL].isna(), ID_COL].astype(str), key=id_sort_key)
            d[DIAG_COL] = d[DIAG_COL].fillna(UNKNOWN_CODE)
            flow.append(dict(stage="  of whom diagnosis unknown (own category)", N=n_no_diag, removed=0,
                             removed_ids="", detail=", ".join(unk)))
        cov_cols = [SEX_COL, AGE_COL, DIAG_COL]
        cov_name = {SEX_COL: "sex", AGE_COL: "age", DIAG_COL: "diagnosis unknown"}
        cov_missing = d[d[cov_cols].isna().any(axis=1)]
        detail = "; ".join(f"{r[ID_COL]} ({', '.join(cov_name[c] for c in cov_cols if pd.isna(r[c]))})"
                           for _, r in cov_missing.sort_values(ID_COL, key=lambda s: s.map(id_sort_key)).iterrows())
        d = step("complete covariates (sex, age, diagnosis)", d.dropna(subset=cov_cols).copy(), d, detail)

        def requirement(model):
            if model in ("GLOBAL", "REGIONS"):
                return d[self.region_cols + ["global_entropy"]].notna().all(axis=1)
            if model == "REGION_SD":
                return d[self.region_cols + ["global_entropy"] + self.sd_cols].notna().all(axis=1)
            return d[self.ch_cols].notna().any(axis=1)          # channel models: any observed channel

        keep = pd.Series(True, index=d.index)
        prev = d
        for m in models_for_sample:
            keep &= requirement(m)
            now = d[keep]
            reason = {"REGION_SD": f"fewer than {REGION_SD_MIN_CHANNELS} observed channels in a region",
                      "CHANNELS": "no observed channel"}.get(m, "")
            step(f"eligible for {m}" + (" (and all previous)" if COMMON_SAMPLE else ""), now, prev, reason)
            prev = now
        d = d[keep].copy()
        if not d[SEX_COL].isin([0, 1]).all():
            raise ValueError(f"Sex must be coded 0/1; observed {sorted(d[SEX_COL].unique())}")
        if len(d) < 20:
            raise ValueError(f"Only N={len(d)} participants after filtering.")

        self.df = d.sort_values(ID_COL).reset_index(drop=True)
        if "REGION_SD" in involved and verbose:
            for r, sc in zip(self.region_cols, self.sd_cols):
                v = self.df[sc].to_numpy(float)
                log(f"{region_label(r)} SD ({self.region_sd_channels[r]} channels): median {np.nanmedian(v):.4f}, "
                    f"range {np.nanmin(v):.4f} to {np.nanmax(v):.4f}; r with the region's mean = "
                    f"{np.corrcoef(v, self.df[r].to_numpy(float))[0, 1]:+.2f}")
        self.flow = pd.DataFrame(flow, columns=["stage", "N", "removed", "removed_ids", "detail"])
        self.n = len(self.df)
        self.Y = self.df[self.clin_cols].to_numpy(float)
        # Multiple imputation of missing clinical scores (RCCA_CLINICAL_MISSING=impute): one complete
        # clinical matrix per imputation, from the clinical scores and covariates only.
        self.Y_imputations = None
        if CLINICAL_MISSING == "impute":
            self.Y_imputations = impute_clinical(self.Y, self.df[AGE_COL].to_numpy(float),
                                                 self.df[SEX_COL].to_numpy(float),
                                                 self.df[DIAG_COL].astype(str).to_numpy(), N_IMPUTATIONS, SEED + 7,
                                                 extra=self.df[EXTRA_COVARIATES].to_numpy(float)
                                                 if EXTRA_COVARIATES else None)
            if verbose and np.isnan(self.Y).any():
                log(f"Clinical scores imputed: {int(np.isnan(self.Y).sum())} value(s) in "
                    f"{int(np.isnan(self.Y).any(axis=1).sum())} participant(s), {N_IMPUTATIONS} imputations "
                    "(chained equations, predictive mean matching; predictors: other clinical scores, age, sex, "
                    "diagnosis" + "".join(f", {c}" for c in EXTRA_COVARIATES) + ")")
        self.cov = dict(age=self.df[AGE_COL].to_numpy(float),
                        sex=self.df[SEX_COL].to_numpy(float),
                        diag=diagnosis_for_adjustment(self.df[DIAG_COL].astype(str).to_numpy()),
                        extra=self.df[EXTRA_COVARIATES].to_numpy(float) if EXTRA_COVARIATES
                        else np.zeros((len(self.df), 0)))
        if verbose:
            for line in flow_report(self.flow):
                log(line)
            log(f"Final N = {self.n} (common sample across {DESIGN_MODELS}: {COMMON_SAMPLE})")

    def model_cols(self, model):
        return {"GLOBAL": ["global_entropy"], "REGIONS": self.region_cols, "REGION_SD": self.sd_cols,
                "CHANNELS": self.ch_cols}[model]

    def X(self, model):
        return self.df[self.model_cols(model)].to_numpy(float)

    def channel_coverage(self):
        if not self.ch_cols:
            return pd.DataFrame()
        n_obs = self.df[self.ch_cols].notna().sum()
        return pd.DataFrame({"channel": self.ch_cols, "N_observed": n_obs.values,
                             "coverage": (n_obs / self.n).values})


# =============================================================================
# NUISANCE ADJUSTMENT AND rCCA
# =============================================================================

def design_matrices(cov, tr, te):
    age, sex, diag = cov["age"], cov["sex"], cov["diag"]
    extra = cov.get("extra", np.zeros((len(age), 0)))
    amean = float(age[tr].mean())
    emean = extra[tr].mean(0) if extra.shape[1] else np.zeros(0)
    levels = sorted(set(diag[tr].tolist()))

    drop = cov.get("drop", ())        # covariate terms left out (leave-one-covariate-out analysis)

    def make(idx):
        ac = age[idx] - amean
        sx = sex[idx]
        cols = [np.ones(len(idx))]
        cols += [] if "age" in drop else [ac]
        cols += [] if "sex" in drop else [sx]
        cols += [] if "age2" in drop else [ac ** 2]
        cols += [] if "agesex" in drop else [ac * sx]
        if "extra" not in drop:
            cols += [extra[idx, j] - emean[j] for j in range(extra.shape[1])]   # e.g. eeg_pvss_diff, linear
        if ADJUST_DIAGNOSIS and "diag" not in drop:
            cols += [(diag[idx] == lev).astype(float) for lev in levels[1:]]
        return np.column_stack(cols)
    return make(tr), make(te), amean, (levels[0] if levels else None)


def _resid_complete(ztr, zte, pz, atr, ate):
    if np.isnan(atr).any() or np.isnan(ate).any():
        raise ValueError("complete-case adjustment received missing values")
    beta = pz @ atr
    rtr, rte = atr - ztr @ beta, ate - zte @ beta
    mu, sd = rtr.mean(0), rtr.std(0, ddof=1)
    if np.any(sd <= 1e-12):
        raise ValueError("zero residual SD after nuisance adjustment")
    return (rtr - mu) / sd, (rte - mu) / sd


def _resid_postadj(ztr, zte, pz, atr, ate):
    """
    POSTADJ_MEAN: per channel, regress on the nuisance design using observed TRAINING
    values only, standardise on the training residuals, then set missing values to 0
    (= the training-fold mean after adjustment). Returns filled arrays + observed masks.
    """
    p = ztr.shape[1]
    rtr = np.full(atr.shape, np.nan)
    rte = np.full(ate.shape, np.nan)
    otr = np.isfinite(atr)
    full = otr.all(0)
    if full.any():
        beta = pz @ atr[:, full]
        rtr[:, full] = atr[:, full] - ztr @ beta
        rte[:, full] = ate[:, full] - zte @ beta
    for j in np.flatnonzero(~full):
        o = otr[:, j]
        if o.sum() <= p + 2:
            continue                                   # too sparse in this fold: all filled with 0
        beta = np.linalg.pinv(ztr[o]) @ atr[o, j]
        rtr[o, j] = atr[o, j] - ztr[o] @ beta
        rte[:, j] = ate[:, j] - zte @ beta
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mu = np.nanmean(rtr, 0)
        sd = np.nanstd(rtr, 0, ddof=1)
    bad = ~np.isfinite(sd) | (sd <= 1e-12)
    sd = np.where(bad, 1.0, sd)
    rtr, rte = (rtr - mu) / sd, (rte - mu) / sd
    rtr[:, bad] = np.nan
    rte[:, bad] = np.nan
    mtr, mte = np.isfinite(rtr), np.isfinite(rte)
    return np.where(mtr, rtr, 0.0), np.where(mte, rte, 0.0), mtr, mte


def adjust(cov, tr, te, X, Y, mode):
    ztr, zte, amean, dref = design_matrices(cov, tr, te)
    pz = np.linalg.pinv(ztr)
    if CLINICAL_MISSING == "pairwise" and np.isnan(Y).any():
        # Missing clinical scores stay NaN after adjustment; CovPrep and score_y use the observed ones.
        ytr, yte, ymtr, ymte = _resid_postadj(ztr, zte, pz, Y[tr], Y[te])
        ytr, yte = np.where(ymtr, ytr, np.nan), np.where(ymte, yte, np.nan)
    else:
        ytr, yte = _resid_complete(ztr, zte, pz, Y[tr], Y[te])
    if mode == "postadj":
        xtr, xte, mtr, mte = _resid_postadj(ztr, zte, pz, X[tr], X[te])
    else:
        xtr, xte = _resid_complete(ztr, zte, pz, X[tr], X[te])
        mtr, mte = np.ones(xtr.shape, bool), np.ones(xte.shape, bool)
    return xtr, xte, ytr, yte, mtr, mte, {"age_mean": amean, "diagnosis_reference": dref}


def pairwise_cov(x, m):
    """Covariance of standardised data from each pair's jointly observed rows (m = observed mask).
    Pairs observed together in fewer than 3 rows get 0 (variance 1 on the diagonal)."""
    m = np.asarray(m, bool)
    z = np.where(m, x, 0.0)
    mf = m.astype(float)
    n = mf.T @ mf                                   # rows observed for both i and j
    sx = z.T @ mf                                   # sum of x_i over rows where j is observed
    sxy = z.T @ z
    with np.errstate(invalid="ignore", divide="ignore"):
        c = (sxy - sx * sx.T / n) / (n - 1)
    bad = ~np.isfinite(c) | (n < 3)
    c[bad] = 0.0
    d = np.diag(c).copy()
    d[~np.isfinite(d) | (d <= 1e-12)] = 1.0
    np.fill_diagonal(c, d)
    return (c + c.T) / 2


def nearest_psd(a, eps=1e-8):
    v, q = np.linalg.eigh((a + a.T) / 2)
    return (q * np.maximum(v, eps)) @ q.T


def score_y(y, b):
    """Clinical canonical score. With missing clinical scores (NaN; RCCA_CLINICAL_MISSING=pairwise):
    from each participant's observed scores, weights rescaled to the full weight norm; else y @ b."""
    obs = np.isfinite(y)
    if obs.all():
        return y @ b
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.linalg.norm(b) / np.sqrt(obs.astype(float) @ (b ** 2))
    out = np.where(obs, y, 0.0) @ b * scale
    out[~np.isfinite(scale)] = np.nan
    return out


class CovPrep:
    """Covariances and their eigendecompositions, computed once and reused for every lambda.
    With missing clinical scores (RCCA_CLINICAL_MISSING=pairwise), covariances come from
    pairwise-complete rows (joint EEG + clinical matrix, made positive semi-definite)."""

    def __init__(self, x, y):
        n = len(x)
        ym = np.isfinite(y)
        if not ym.all():
            p = x.shape[1]
            xm = np.ones(x.shape, bool)
            joint = nearest_psd(pairwise_cov(np.column_stack([x, np.where(ym, y, 0.0)]),
                                             np.column_stack([xm, ym])))
            self.sxx, self.syy, self.sxy = joint[:p, :p], joint[p:, p:], joint[:p, p:]
        else:
            self.sxx = x.T @ x / (n - 1)
            self.syy = y.T @ y / (n - 1)
            self.sxy = x.T @ y / (n - 1)
        self.vx, self.qx = np.linalg.eigh((self.sxx + self.sxx.T) / 2)
        self.vy, self.qy = np.linalg.eigh((self.syy + self.syy.T) / 2)

    def fit(self, lam):
        ix = (self.qx * (1 / np.sqrt(np.maximum(self.vx + lam, 1e-12)))) @ self.qx.T
        iy = (self.qy * (1 / np.sqrt(np.maximum(self.vy + lam, 1e-12)))) @ self.qy.T
        u, _, vt = np.linalg.svd(ix @ self.sxy @ iy, full_matrices=False)
        a, b = ix @ u[:, 0], iy @ vt[0]
        a = a / np.sqrt(max(float(a @ self.sxx @ a), 1e-12))
        b = b / np.sqrt(max(float(b @ self.syy @ b), 1e-12))
        return a, b


def _fold_scores(cov, tr, te, X, Y, mode):
    """|test r| for every lambda on one train/test split (NaN where undefined)."""
    out = np.full(len(LAMBDA_GRID), np.nan)
    try:
        xtr, xte, ytr, yte, mtr, mte, _ = adjust(cov, tr, te, X, Y, mode)
        prep = CovPrep(xtr, ytr)
    except Exception:
        return out
    for li, lam in enumerate(LAMBDA_GRID):
        try:
            a, b = prep.fit(lam)
            out[li] = abscorr(xte @ a, score_y(yte, b))
        except Exception:
            pass
    return out


def cv_evaluate(cov, X, Y, mode, seed, nested=NESTED):
    """
    Repeated k-fold CV over the lambda grid.
      cv_r         mean test |r| at the lambda with the best mean (non-nested; optimistic)
      cv_r_nested  mean test |r| where each outer fold's lambda is chosen by an inner CV
                   on that fold's training rows only (unbiased by the lambda choice)
    """
    n = len(Y)
    fs = make_folds(n, seed, N_SPLITS, N_REPEATS)
    scores = np.full((len(LAMBDA_GRID), len(fs)), np.nan)
    nested_r = np.full(len(fs), np.nan)
    nested_lam = np.full(len(fs), np.nan)
    for fi, (tr, te) in enumerate(fs):
        scores[:, fi] = _fold_scores(cov, tr, te, X, Y, mode)
        if nested:
            inner = make_folds(len(tr), (seed, fi), INNER_SPLITS, 1)
            isc = np.column_stack([_fold_scores(cov, tr[a], tr[b], X, Y, mode) for a, b in inner])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = np.nanmean(isc, 1)
            if np.isfinite(m).any():
                best = int(np.nanargmax(m))
                nested_r[fi] = scores[best, fi]
                nested_lam[fi] = LAMBDA_GRID[best]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        curve = np.nanmean(scores, 1)
    if not np.isfinite(curve).any():
        raise ValueError("All CV scores are undefined.")
    best = int(np.nanargmax(curve))
    return dict(lam=float(LAMBDA_GRID[best]), lam_index=best, curve=curve, scores=scores,
                cv_r=float(curve[best]), nested_r=nested_r, nested_lam=nested_lam,
                cv_r_nested=float(np.nanmean(nested_r)) if nested else np.nan)


# Sign of the canonical variates. A CCA solution and its mirror image (all weights x -1) fit equally
# well, so a rule picks one; the rule flips both blocks together, so only ONE thing can be anchored.
#   "eeg" (default): EEG loadings sum positive, so the entropy variate loads positively in every model
#             (higher variate = higher entropy; for REGION_SD, more within-region variability). Whether a
#             higher clinical variate means better wellbeing is then an empirical result: read it from
#             the clinical loadings (the "Better" arrow is drawn only when every model's clinical loadings
#             sum positive).
#   "clinical": clinical loadings sum positive. With the default reversals every measure
#             reads higher = better, so a higher variate means BETTER wellbeing / functioning in every
#             model and clinical set; the EEG maps show the entropy pattern that goes with it.
#   "anchor": the first variable of RCCA_ORIENT_ANCHOR present in the clinical set gets a
#             positive loading. Default anchors: dars_total (TOTAL_FIVE), then dars_hobbies (subscale
#             sets). Falls back to "eeg" if no anchor is present.
# Only one of these can hold: mirroring flips both blocks together.
ORIENTATION = _env("RCCA_ORIENTATION", "eeg").lower()
if ORIENTATION not in ("anchor", "eeg", "clinical"):
    raise ValueError(f"RCCA_ORIENTATION must be 'anchor', 'eeg' or 'clinical', not {ORIENTATION!r}")
ORIENT_ANCHORS = [v for v in re.split(r"[\s,]+", _env("RCCA_ORIENT_ANCHOR", "dars_total dars_hobbies").strip()) if v]
CLIN_NAMES = []          # clinical variable names of the current fit, in column order (set in run_fit)


def anchor_index(names):
    """Column index of the anchor variable in `names`, or None."""
    for v in ORIENT_ANCHORS:
        if v in list(names):
            return list(names).index(v)
    return None


def orientation_label(names=None):
    """Plain-language description of the orientation, for titles and logs."""
    if ORIENTATION == "anchor":
        i = anchor_index(names if names is not None else CLIN_NAMES)
        if i is not None:
            return f"{var_label(list(names if names is not None else CLIN_NAMES)[i])} loading positive"
        return "EEG loadings sum positive (no anchor variable in this set)"
    if ORIENTATION == "eeg":
        return "EEG loadings sum positive (higher = more entropy)"
    if set(REVERSED_PREFIXES) == {"ami_", "wsas_"}:
        return "clinical loadings sum positive (all measures scored higher = better; higher = better wellbeing)"
    return "clinical loadings sum positive"


def needs_flip(lx, ly, names=None):
    """True if the solution should be mirrored under ORIENTATION. `names` are the clinical variable
    names in the order of ly (default: the current fit's). Falls back to the EEG-sum rule when the
    anchor is absent or has a loading of (almost exactly) zero, and from EEG to clinical sums likewise."""
    sx, sy = float(np.nansum(lx)), float(np.nansum(ly))
    if ORIENTATION == "anchor":
        i = anchor_index(CLIN_NAMES if names is None else names)
        if i is not None and np.isfinite(ly[i]) and abs(float(ly[i])) > 1e-9:
            return float(ly[i]) < 0
        first, second = sx, sy
    else:
        first, second = (sx, sy) if ORIENTATION == "eeg" else (sy, sx)
    return (first < 0) if abs(first) > 1e-9 else (second < 0)


def full_sample_fit(cov, X, Y, mode, lam, ref_clinical_loadings=None):
    idx = np.arange(len(Y))
    x, _, y, _, mask, _, meta = adjust(cov, idx, idx, X, Y, mode)
    a, b = CovPrep(x, y).fit(lam)
    ux, vy = x @ a, score_y(y, b)
    ly = masked_corr(y, np.ones(y.shape, bool), vy)
    lx = masked_corr(x, mask, ux)
    # Orientation (see ORIENTATION); with a reference, align to it instead.
    if ref_clinical_loadings is None:
        flip = needs_flip(lx, ly)
    else:
        flip = np.nansum(ly * ref_clinical_loadings) < 0
    if flip:
        a, b, ux, vy, ly, lx = -a, -b, -ux, -vy, -ly, -lx
    return dict(x=x, y=y, mask=mask, a=a, b=b, ux=ux, vy=vy, lx=lx, ly=ly,
                r=abscorr(ux, vy), meta=meta)


def oriented_fit(xtr, ytr, lam, mtr=None):
    """Fit on training rows and orient them with the TRAINING loadings under the same rule as the
    full-sample fit (ORIENTATION), using no held-out information."""
    a, b = CovPrep(xtr, ytr).fit(lam)
    ly = masked_corr(ytr, np.ones(ytr.shape, bool), score_y(ytr, b))
    lx = masked_corr(xtr, np.ones(xtr.shape, bool) if mtr is None else mtr, xtr @ a)  # observed values only
    if needs_flip(lx, ly):
        a, b = -a, -b
    return a, b


def signed_r(u, v):
    ok = np.isfinite(u) & np.isfinite(v)
    if ok.sum() < 3 or np.std(u[ok]) <= 1e-12 or np.std(v[ok]) <= 1e-12:
        return np.nan
    return float(np.corrcoef(u[ok], v[ok])[0, 1])


def leave_one_clinical_out(ds, X, Ys, mode, cv_full, oof_full):
    """
    For each clinical variable: the same nested cross-validation as the main result (same folds, inner
    lambda selection, nuisance adjustment and, with imputation, the same completed datasets), with that
    variable left out of the clinical block. Returns one row for the full set and one per left-out
    variable:
      held_out_r            nested CV |r| (mean over test folds): the held-out canonical correlation
      out_of_fold_r         |r| of the out-of-fold canonical scores (first CV repeat)
      change_vs_all         held_out_r minus the full set's (negative = the variable helped)
      repeats_all_better    share of CV repeats in which the full set's held-out r was higher
    The comparison is descriptive (no p value): the same participants and folds are used throughout.
    """
    cols = list(ds.clin_cols)
    if len(cols) < 3:
        return pd.DataFrame()

    def run(keep):
        cvs = [cv_evaluate(ds.cov, X, Yi[:, keep], mode, SEED) for Yi in Ys]
        nested = np.nanmean([c["nested_r"] for c in cvs], axis=0)
        oof = []
        for Yi, c in zip(Ys, cvs):
            oof.append(oof_mean_abs_r(ds.cov, X, Yi[:, keep], mode, c, SEED))
        return nested, float(np.nanmean(oof))

    def per_repeat(r):
        return np.nanmean(np.asarray(r).reshape(-1, N_SPLITS), axis=1)

    full_nested, full_oof = np.asarray(cv_full["nested_r"], float), abs(float(oof_full))   # the main result
    full_rep = per_repeat(full_nested)
    rows = [dict(left_out="none (all clinical variables)", clinical_variables=", ".join(var_label(c) for c in cols),
                 n_clinical=len(cols), held_out_r=float(np.nanmean(full_nested)), out_of_fold_r=full_oof,
                 change_vs_all=0.0, repeats_all_better=np.nan)]
    for j, c in enumerate(cols):
        keep = [i for i in range(len(cols)) if i != j]
        nested, oof = run(keep)
        rep_r = per_repeat(nested)
        rows.append(dict(left_out=LABELS.get(c, c), clinical_variables=", ".join(var_label(cols[i]) for i in keep),
                         n_clinical=len(keep), held_out_r=float(np.nanmean(nested)), out_of_fold_r=oof,
                         change_vs_all=float(np.nanmean(nested) - np.nanmean(full_nested)),
                         repeats_all_better=float(np.mean(full_rep > rep_r))))
    return pd.DataFrame(rows)


def covariate_terms():
    """(label, terms left out) for each adjustment covariate in the current settings. Leaving out age
    or sex also leaves out the terms built from it (age squared, age x sex), so no model keeps an
    interaction without its main effect."""
    groups = [("age (with age² and age × sex)", {"age", "age2", "agesex"}),
              ("sex (with age × sex)", {"sex", "agesex"}),
              ("age²", {"age2"}),
              ("age × sex", {"agesex"})]
    if EXTRA_COVARIATES:
        groups.append(("EEG-PVSS interval" if EXTRA_COVARIATES == ["eeg_pvss_diff"]
                       else ", ".join(EXTRA_COVARIATES), {"extra"}))
    if ADJUST_DIAGNOSIS:
        groups.append(("diagnosis", {"diag"}))
    return groups


def _abs_corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan
    return float(abs(np.corrcoef(a[ok], b[ok])[0, 1]))


def leave_one_covariate_out(ds, X, Ys, mode, cv_full, oof_full, fit_full):
    """
    For each adjustment covariate: the same nested cross-validation as the main result (same
    participants, folds, inner lambda selection and imputed datasets), without adjusting for it.
      held_out_r              nested CV |r| without that covariate
      change_vs_full          held_out_r minus the full adjustment's (positive = the association looks
                              stronger without adjusting for it, i.e. the covariate explains part of it;
                              negative = adjusting for it sharpens the association)
      change_sd_repeats       SD of that change across the CV repeats (how stable it is)
      repeats_higher_without  share of CV repeats in which the r without the covariate was higher
      clinical_loading_similarity / eeg_loading_similarity
                              |correlation| between the loading patterns with and without it
                              (1 = same pattern; full-sample fit, first imputed dataset)
    Descriptive: no p value. Imputations are not redone (they use the covariates as predictors either way).
    """
    groups = covariate_terms()
    if not groups:
        return pd.DataFrame()
    full_nested = np.asarray(cv_full["nested_r"], float)

    def per_repeat(r):
        return np.nanmean(np.asarray(r).reshape(-1, N_SPLITS), axis=1)

    full_rep = per_repeat(full_nested)
    rows = [dict(left_out="none (full adjustment)", terms_left_out="", held_out_r=float(np.nanmean(full_nested)),
                 out_of_fold_r=abs(float(oof_full)), change_vs_full=0.0, change_sd_repeats=0.0,
                 repeats_higher_without=np.nan, clinical_loading_similarity=1.0, eeg_loading_similarity=1.0)]
    for label, terms in groups:
        cov2 = dict(ds.cov, drop=frozenset(terms))
        cvs = [cv_evaluate(cov2, X, Yi, mode, SEED) for Yi in Ys]
        nested = np.nanmean([c["nested_r"] for c in cvs], axis=0)
        oof = np.nanmean([oof_mean_abs_r(cov2, X, Yi, mode, c, SEED)
                          for Yi, c in zip(Ys, cvs)])
        curve = np.nanmean([c["curve"] for c in cvs], axis=0)
        lam = float(LAMBDA_GRID[int(np.nanargmax(curve))])
        fit2 = full_sample_fit(cov2, X, Ys[0], mode, lam)
        d_rep = per_repeat(nested) - full_rep
        rows.append(dict(left_out=label, terms_left_out=", ".join(sorted(terms)),
                         held_out_r=float(np.nanmean(nested)), out_of_fold_r=float(oof),
                         change_vs_full=float(np.nanmean(nested) - np.nanmean(full_nested)),
                         change_sd_repeats=float(np.nanstd(d_rep, ddof=1)) if len(d_rep) > 1 else np.nan,
                         repeats_higher_without=float(np.mean(d_rep > 0)),
                         clinical_loading_similarity=_abs_corr(fit_full["ly"], fit2["ly"]),
                         eeg_loading_similarity=_abs_corr(fit_full["lx"], fit2["lx"])))
    return pd.DataFrame(rows)


def out_of_fold_repeats(cov, X, Y, mode, cv, seed, repeats=None):
    """
    Cross-validated canonical scores for the first `repeats` CV repeats (default OOF_REPEATS). In each
    repeat every participant is scored once, by a model fitted without them, with each fold's own
    inner-selected lambda (nested CV), nuisance adjustment and standardisation on the training rows.
    Returns a dict:
      ux, vy         participant scores averaged over repeats (for plotting)
      r_rep          signed out-of-fold r of each repeat (the honest statistic: mean and spread over repeats)
      fold_first     fold index of each participant in repeat 1
      weight_cosine  mean cosine between the oriented EEG weight vectors of different folds (1 = stable)
      discordant     share of folds whose EEG weights point away from the other folds' mean (sign flips
                     that the orientation rule did not resolve); uses training information only
    """
    repeats = OOF_REPEATS if repeats is None else repeats
    n = len(Y)
    folds = make_folds(n, seed, N_SPLITS, N_REPEATS)
    U, V, r_rep, fold_first, A = [], [], [], np.full(n, -1), []
    for rp in range(repeats):
        ux, vy = np.full(n, np.nan), np.full(n, np.nan)
        for k in range(N_SPLITS):
            fi = rp * N_SPLITS + k
            tr, te = folds[fi]
            lam = cv["nested_lam"][fi] if NESTED and np.isfinite(cv["nested_lam"][fi]) else cv["lam"]
            try:
                xtr, xte, ytr, yte, mtr, mte, _ = adjust(cov, tr, te, X, Y, mode)
                a, b = oriented_fit(xtr, ytr, lam, mtr)
            except Exception:
                continue
            ux[te], vy[te] = xte @ a, score_y(yte, b)
            A.append(np.asarray(a, float).ravel() / (np.linalg.norm(a) or 1.0))
            if rp == 0:
                fold_first[te] = k
        U.append(ux)
        V.append(vy)
        r_rep.append(signed_r(ux, vy))
    A = np.array(A)
    cos, disc = np.nan, np.nan
    if len(A) >= 3 and A.shape[1] > 1:
        C = A @ A.T
        cos = float(np.mean(C[np.triu_indices(len(A), 1)]))
        ref = A.mean(axis=0)
        disc = float(np.mean(A @ ref < 0))
    return dict(ux=np.nanmean(U, axis=0), vy=np.nanmean(V, axis=0), r_rep=np.asarray(r_rep, float),
                fold_first=fold_first, weight_cosine=cos, discordant=disc)


def oof_mean_abs_r(cov, X, Y, mode, cv, seed):
    """|mean signed out-of-fold r over repeats| (used by the leave-one-out tables)."""
    return abs(float(np.nanmean(out_of_fold_repeats(cov, X, Y, mode, cv, seed)["r_rep"])))


def adjusted_global(ds):
    """Nuisance-adjusted global entropy (full sample) for the level cross-loading."""
    idx = np.arange(ds.n)
    G = ds.df[["global_entropy"]].to_numpy(float)
    ztr, zte, *_ = design_matrices(ds.cov, idx, idx)
    g, _, gm, _ = _resid_postadj(ztr, zte, np.linalg.pinv(ztr), G, G)
    g[~gm] = np.nan
    return g[:, 0]


# =============================================================================
# FIT STAGE
# =============================================================================

_PERM_JOB = None          # (cov, X, Y, mode, shuffles) for the permutation workers; set in run_fit


def _one_permutation(p):
    """One permutation: shuffle the clinical rows, rerun the CV (with its own seed) and the full fit."""
    cov, X, Ys, mode, orders = _PERM_JOB
    Yp = Ys[p % len(Ys)][orders[p]]          # with multiple imputation, one imputation per permutation
    try:
        cvp = cv_evaluate(cov, X, Yp, mode, SEED + 100000 + p)
        fp = full_sample_fit(cov, X, Yp, mode, cvp["lam"])
        return (p + 1, cvp["lam"], fp["r"], cvp["cv_r"], cvp["cv_r_nested"])
    except Exception as exc:
        log(f"permutation {p + 1} failed: {exc}")
        return (p + 1, np.nan, np.nan, np.nan, np.nan)


def run_fit(model, clinical_set, exclusion):
    t0 = time.time()
    info = MODELS[model]
    out = out_dir_for(clinical_set, exclusion, model)
    os.makedirs(out, exist_ok=True)
    log("=" * 78)
    log(f"FIT  model={model} ({info['what']})  clinical={clinical_set}  exclusion={exclusion}  "
        f"condition={CONDITION}")
    log(f"     permutations={N_PERM}  bootstrap={N_BOOT}  nested={NESTED}  output={out}")
    log("=" * 78)

    ds = Dataset(clinical_set, exclusion, running_model=model)
    global CLIN_NAMES
    CLIN_NAMES = list(ds.clin_cols)          # used by the orientation rule
    log(f"Orientation: {orientation_label()}")
    tables = {}
    # The participant flow goes in the clinical-set folder (<condition>/<exclusion>/<clinical set>/),
    # since every model uses the same participants (common sample); otherwise in each model's folder.
    write_table(ds.flow, os.path.dirname(out) if COMMON_SAMPLE else out, "participant_flow", tables, always=True)
    write_table(ds.df[[ID_COL]], out, "sample_ids", tables)
    cols = ds.model_cols(model)
    X, Y, mode = ds.X(model), ds.Y, info["missing"]
    write_table(pd.DataFrame({"eeg_variable": cols}), out, "eeg_variables_used")
    if model in CHANNEL_MODELS:
        cov_tab = ds.channel_coverage()
        write_table(cov_tab, out, "channel_coverage")
        log(f"Channels: {len(cols)}; coverage min {cov_tab.coverage.min():.1%}, "
            f"median {cov_tab.coverage.median():.1%}")

    # ---- observed CV + full-sample fit ----
    # With multiple imputation (RCCA_CLINICAL_MISSING=impute) every step below runs on each completed
    # clinical matrix: the CV results and loadings are averaged over the imputations, and each
    # bootstrap resample and each permutation uses one imputation in turn.
    Ys = ds.Y_imputations if ds.Y_imputations is not None else [Y]
    n_imp = len(Ys)
    if n_imp > 1:
        cvs = [cv_evaluate(ds.cov, X, Yi, mode, SEED) for Yi in Ys]
        curve = np.nanmean([c["curve"] for c in cvs], axis=0)
        best = int(np.nanargmax(curve))
        cv = dict(cvs[0], curve=curve, lam_index=best, lam=float(LAMBDA_GRID[best]),
                  scores=np.nanmean([c["scores"] for c in cvs], axis=0),
                  cv_r=float(np.nanmean([c["cv_r"] for c in cvs])),
                  cv_r_nested=float(np.nanmean([c["cv_r_nested"] for c in cvs])),
                  nested_r=np.nanmean([c["nested_r"] for c in cvs], axis=0))
        log(f"Imputations: {n_imp}; nested CV |r| per imputation from "
            f"{min(c['cv_r_nested'] for c in cvs):.3f} to {max(c['cv_r_nested'] for c in cvs):.3f}")
    else:
        cvs = None
        cv = cv_evaluate(ds.cov, X, Y, mode, SEED)
    log(f"CV: selected lambda {cv['lam']}, CV |r| {cv['cv_r']:.3f} (non-nested), "
        f"{cv['cv_r_nested']:.3f} (nested)")
    if cv["lam_index"] == len(LAMBDA_GRID) - 1 and X.shape[1] > 1:
        log("NOTE: the largest lambda was selected; consider extending RCCA_LAMBDA_GRID.")
    write_table(pd.DataFrame({"lambda": LAMBDA_GRID, "mean_abs_test_r": cv["curve"]}), out, "lambda_cv")
    n_f = len(cv["nested_r"])
    write_table(pd.DataFrame({"fold": np.arange(n_f), "repeat": np.arange(n_f) // N_SPLITS,
                  "test_r_selected_lambda": cv["scores"][cv["lam_index"]],
                  "test_r_nested": cv["nested_r"], "nested_lambda": cv["nested_lam"]}),
                out, "cv_folds", tables)

    fit = full_sample_fit(ds.cov, X, Ys[0], mode, cv["lam"])
    fits = [fit]
    if n_imp > 1:
        # Average the full-sample solution over the imputations (each aligned to the first).
        for Yi in Ys[1:]:
            fi = full_sample_fit(ds.cov, X, Yi, mode, cv["lam"], ref_clinical_loadings=fit["ly"])
            fits.append(fi)
        fit = dict(fit)
        for key in ("a", "b", "ux", "vy", "lx", "ly"):
            fit[key] = np.mean([f[key] for f in fits], axis=0)
        fit["r"] = float(np.mean([f["r"] for f in fits]))
        oofs = [out_of_fold_repeats(ds.cov, X, Yi, mode, ci_, SEED) for Yi, ci_ in zip(Ys, cvs)]
    else:
        oofs = [out_of_fold_repeats(ds.cov, X, Y, mode, cv, SEED)]
    oof_ux = np.nanmean([o["ux"] for o in oofs], axis=0)
    oof_vy = np.nanmean([o["vy"] for o in oofs], axis=0)
    oof_fold = oofs[0]["fold_first"]
    r_all = np.concatenate([o["r_rep"] for o in oofs])          # every repeat (and imputation)
    oof_r = float(np.nanmean(r_all))
    oof_r_sd = float(np.nanstd(r_all, ddof=1)) if np.isfinite(r_all).sum() > 1 else np.nan
    oof_cos = float(np.nanmean([o["weight_cosine"] for o in oofs]))
    oof_disc = float(np.nanmean([o["discordant"] for o in oofs]))
    log(f"Out-of-fold r per repeat: mean {oof_r:+.3f}, SD {oof_r_sd:.3f}, range [{np.nanmin(r_all):+.3f}, "
        f"{np.nanmax(r_all):+.3f}] over {len(r_all)} repeats; fold weight cosine {oof_cos:.2f}, "
        f"{100 * oof_disc:.0f}% of folds point away from the others")
    log(f"Cross-validated (out-of-fold) r = {oof_r:.3f}")
    if LEAVE_ONE_CLINICAL_OUT:
        t_loo = time.time()
        loo = leave_one_clinical_out(ds, X, Ys, mode, cv, oof_r)
        if len(loo):
            loo.insert(0, "model", model)
            write_table(loo.round(4), out, "leave_one_clinical_out", tables, always=True)
            log("Leave-one-clinical-variable-out (held-out r = nested CV |r|; "
                f"{time.time() - t_loo:.0f} s):")
            for row in loo.itertuples():
                log(f"  {row.left_out:<32s} held-out r = {row.held_out_r:.3f}"
                    + ("" if row.Index == 0 else f"  (change {row.change_vs_all:+.3f}; "
                       f"all-variable set higher in {row.repeats_all_better:.0%} of CV repeats)"))
    if LEAVE_ONE_COVARIATE_OUT:
        t_loo = time.time()
        loc = leave_one_covariate_out(ds, X, Ys, mode, cv, oof_r, fits[0] if n_imp > 1 else fit)
        if len(loc):
            loc.insert(0, "model", model)
            write_table(loc.round(4), out, "covariate_influence", tables, always=True)
            log(f"Leave-one-covariate-out (held-out r = nested CV |r|; {time.time() - t_loo:.0f} s):")
            for row in loc.itertuples():
                log(f"  {row.left_out:<32s} held-out r = {row.held_out_r:.3f}"
                    + ("" if row.Index == 0 else f"  (change {row.change_vs_full:+.3f} ± {row.change_sd_repeats:.3f} "
                       f"across repeats; clinical loadings similarity {row.clinical_loading_similarity:.2f})"))
    g = adjusted_global(ds)
    level_cross = float(masked_corr(g[:, None], np.isfinite(g)[:, None], fit["ux"])[0])
    log(f"Full-sample canonical r = {fit['r']:.3f}; level cross-loading = {level_cross:.3f}")

    # ---- bootstrap (resample participants, refit at the selected lambda) ----
    x, y, mask = fit["x"], fit["y"], fit["mask"]
    gm = np.isfinite(g)
    rng = np.random.default_rng(SEED + 555)
    boot_r = np.full(N_BOOT, np.nan)
    boot_lx = np.full((N_BOOT, x.shape[1]), np.nan)
    boot_ly = np.full((N_BOOT, y.shape[1]), np.nan)
    boot_lev = np.full(N_BOOT, np.nan)
    # Out-of-bag r: fit on the resampled participants (nuisance adjustment and standardisation
    # re-estimated on them), evaluate on the participants that resample left out. Unlike an
    # in-sample bootstrap of r, this is not inflated by overfitting.
    # Loadings are computed the same way: each variable's correlation with its block's canonical
    # score, in the left-out participants only (EEG with the observed-value mask), with the
    # solution's sign aligned to the full-sample one. These out-of-bag loadings give the CIs.
    oob_r = np.full(N_BOOT, np.nan)
    oob_lx = np.full((N_BOOT, x.shape[1]), np.nan)
    oob_ly = np.full((N_BOOT, y.shape[1]), np.nan)
    oob_lev = np.full(N_BOOT, np.nan)
    for bi in range(N_BOOT):
        idx = rng.integers(0, ds.n, ds.n)
        oob = np.setdiff1d(np.arange(ds.n), idx)
        Yb, fb = Ys[bi % n_imp], fits[bi % n_imp]          # one imputation per resample, in turn
        y = fb["y"]
        if len(oob) >= 5:
            try:
                xtr_b, xte_b, ytr_b, yte_b, mtr_b, mte_b, _ = adjust(ds.cov, idx, oob, X, Yb, mode)
                a_o, b_o = oriented_fit(xtr_b, ytr_b, cv["lam"], mtr_b)
                ux_o, vy_o = xte_b @ a_o, score_y(yte_b, b_o)
                ly_o = masked_corr(yte_b, np.ones(yte_b.shape, bool), vy_o)
                if np.nansum(np.nan_to_num(ly_o) * np.nan_to_num(fit["ly"])) < 0:
                    ux_o, vy_o, ly_o = -ux_o, -vy_o, -ly_o
                oob_r[bi] = signed_r(ux_o, vy_o)
                oob_ly[bi] = ly_o
                oob_lx[bi] = masked_corr(xte_b, mte_b, ux_o)
                oob_lev[bi] = masked_corr(g[oob][:, None], gm[oob][:, None], ux_o)[0]
            except Exception:
                pass
        try:
            a, b = CovPrep(x[idx], y[idx]).fit(cv["lam"])
        except Exception:
            continue
        ux, vy = x[idx] @ a, score_y(y[idx], b)
        ly = masked_corr(y[idx], np.ones((ds.n, y.shape[1]), bool), vy)
        if np.nansum(np.nan_to_num(ly) * np.nan_to_num(fit["ly"])) < 0:
            ux, vy, ly = -ux, -vy, -ly
        boot_r[bi] = abscorr(ux, vy)
        boot_ly[bi] = ly
        boot_lx[bi] = masked_corr(x[idx], mask[idx], ux)
        boot_lev[bi] = masked_corr(g[idx][:, None], gm[idx][:, None], ux)[0]
    # "eeg", "clinical" and "level" hold the out-of-bag loadings (used for every CI in the figures);
    # the in-sample bootstrap loadings are kept alongside for comparison.
    boot_store = dict(r=boot_r, oob_r=oob_r, eeg=oob_lx, clinical=oob_ly, level=oob_lev,
                      eeg_insample=boot_lx, clinical_insample=boot_ly, level_insample=boot_lev,
                      eeg_names=np.array(cols), clinical_names=np.array(ds.clin_cols))
    if WRITE_TABLES:
        np.savez_compressed(os.path.join(out, "bootstrap.npz"), **boot_store)

    def ci(arr):
        arr = arr[np.isfinite(arr)]
        return (np.percentile(arr, 2.5), np.percentile(arr, 97.5)) if len(arr) > 10 else (np.nan, np.nan)

    def same_sign(arr, ref):
        arr = arr[np.isfinite(arr)]
        return float(np.mean(np.sign(arr) == np.sign(ref))) if len(arr) else np.nan

    def row(block, var, point, oob_arr, ins_arr, weight, n_load):
        lo, hi = ci(oob_arr)
        ilo, ihi = ci(ins_arr)
        fin = oob_arr[np.isfinite(oob_arr)]
        return dict(block=block, variable=var, loading=point, ci_low=lo, ci_high=hi,
                    oob_median=float(np.median(fin)) if len(fin) else np.nan,
                    prop_same_sign=same_sign(oob_arr, point),
                    ci_low_insample=ilo, ci_high_insample=ihi, weight=weight, N_loading=n_load)

    rows = []
    for j, c in enumerate(cols):
        rows.append(row("EEG", c, fit["lx"][j], oob_lx[:, j], boot_lx[:, j], fit["a"][j], int(mask[:, j].sum())))
    for j, c in enumerate(ds.clin_cols):
        rows.append(row("Clinical", c, fit["ly"][j], oob_ly[:, j], boot_ly[:, j], fit["b"][j], ds.n))
    rows.append(row("Level_crossloading", "global_entropy", level_cross, oob_lev, boot_lev, np.nan, int(gm.sum())))
    loadings = pd.DataFrame(rows)
    write_table(loadings, out, "canonical_loadings", tables)
    write_table(pd.DataFrame({ID_COL: ds.df[ID_COL].astype(str), "diagnosis": ds.df[DIAG_COL].astype(str).to_numpy(),
                              **{c: ds.df[c].to_numpy(float) for c in LOAD_COVARIATES},
                              "entropy_score": fit["ux"], "clinical_score": fit["vy"],
                              "entropy_score_cv": oof_ux, "clinical_score_cv": oof_vy, "cv_fold": oof_fold}),
                out, "canonical_scores", tables)

    # ---- permutations (same shuffles in every model) ----
    rng = np.random.default_rng(SEED + 991)
    orders = [rng.permutation(ds.n) for _ in range(N_PERM)]      # same shuffles as the serial loop
    global _PERM_JOB
    _PERM_JOB = (ds.cov, X, Ys, mode, orders)
    perm_rows = []
    if N_WORKERS > 1 and N_PERM > 1:
        import multiprocessing as mp
        log(f"Permutations on {N_WORKERS} worker processes")
        with mp.get_context("fork").Pool(N_WORKERS) as pool:
            for row in pool.imap(_one_permutation, range(N_PERM), chunksize=4):
                perm_rows.append(row)
                if len(perm_rows) % 100 == 0:
                    log(f"permutation {len(perm_rows)}/{N_PERM}  ({(time.time() - t0) / 60:.1f} min)")
    else:
        for p in range(N_PERM):
            perm_rows.append(_one_permutation(p))
            if (p + 1) % 100 == 0:
                log(f"permutation {p + 1}/{N_PERM}  ({(time.time() - t0) / 60:.1f} min)")
    _PERM_JOB = None
    perm = pd.DataFrame(perm_rows, columns=["permutation", "selected_lambda", "full_sample_r",
                                            "cv_mean_abs_test_r", "cv_nested_abs_test_r"])
    write_table(perm, out, "permutation_results", tables)

    def perm_p(col, obs):
        v = perm[col].to_numpy(float)
        v = v[np.isfinite(v)]
        return (np.sum(v >= obs) + 1) / (len(v) + 1) if len(v) and np.isfinite(obs) else np.nan

    def null_stats(col):
        v = perm[col].to_numpy(float)
        v = v[np.isfinite(v)]
        return (float(v.mean()), float(np.percentile(v, 95))) if len(v) else (np.nan, np.nan)

    o_lo, o_hi = ci(oob_r)
    summary = dict(
        condition=CONDITION, model=model, model_label=MODELS[model]["label"],
        role="primary" if model == PRIMARY_MODEL else "comparison", represents=info["what"],
        missing_method={"postadj": "POSTADJ_MEAN"}.get(mode, "complete_case"),
        sign_reversed_clinical=";".join(ds.reversed_cols),
        orientation=f"{ORIENTATION}: {orientation_label()}",
        adjust_diagnosis=int(ADJUST_DIAGNOSIS), clinical_missing=CLINICAL_MISSING,
        diagnosis_coding=DIAGNOSIS_CODING if ADJUST_DIAGNOSIS else "",
        extra_covariates=";".join(EXTRA_COVARIATES),
        n_clinical_partial=getattr(ds, "n_clinical_partial", 0), n_imputations=n_imp,
        diagnosis_recodes="; ".join(f"{'+'.join(sorted(c))}->{t}" for c, t in DIAG_RECODE),
        n_diagnoses_recoded=ds.diag_recoded,
        unknown_diagnosis=UNKNOWN_DIAGNOSIS,
        n_unknown_diagnosis=int((ds.cov["diag"] == UNKNOWN_CODE).sum()),
        clinical_set=clinical_set, exclusion_set=exclusion, N=ds.n, n_eeg_variables=len(cols),
        common_sample=COMMON_SAMPLE, selected_lambda=cv["lam"],
        canonical_r=fit["r"],
        cv_out_of_fold_r=oof_r, cv_out_of_fold_r_sd=oof_r_sd, cv_out_of_fold_r_repeats=len(r_all),
        oof_weight_cosine=oof_cos, oof_discordant_fold_share=oof_disc, oob_r_ci_low=o_lo, oob_r_ci_high=o_hi,
        oob_r_median=float(np.nanmedian(oob_r)) if np.isfinite(oob_r).any() else np.nan,
        permutation_p=perm_p("full_sample_r", fit["r"]),
        cv_mean_abs_test_r=cv["cv_r"], cv_permutation_p=perm_p("cv_mean_abs_test_r", cv["cv_r"]),
        cv_nested_abs_test_r=cv["cv_r_nested"],
        cv_nested_permutation_p=perm_p("cv_nested_abs_test_r", cv["cv_r_nested"]),
        level_crossloading=level_cross,
        n_permutations=N_PERM, n_bootstrap=N_BOOT, cv_folds=N_SPLITS, cv_repetitions=N_REPEATS,
        inner_folds=INNER_SPLITS if NESTED else 0,
        age_center_full_sample=fit["meta"]["age_mean"],
        diagnosis_reference=fit["meta"]["diagnosis_reference"], minutes=(time.time() - t0) / 60)
    for col, key in (("full_sample_r", "full"), ("cv_mean_abs_test_r", "cv"),
                     ("cv_nested_abs_test_r", "cv_nested")):
        summary[f"null_mean_{key}"], summary[f"null_p95_{key}"] = null_stats(col)
    write_table(pd.DataFrame([summary]), out, "model_summary", tables, always=True)
    # Everything the figures stage needs, in one file (written before the figures, so a plotting
    # problem can never cost the permutations).
    pd.to_pickle(dict(tables=tables, boot=boot_store), os.path.join(out, "fit_results.pkl"))
    log(pd.Series(summary).to_string())

    log(f"Done in {(time.time() - t0) / 60:.1f} min")


# =============================================================================
# SCALP MAPS
# =============================================================================

def _svg_geometry(svg_path):
    root = ET.parse(svg_path).getroot()
    coords = {}
    for group in root.iter():
        gid = group.get("id", "")
        if not gid.startswith("elec-"):
            continue
        circles = [c for c in group if c.tag.rsplit("}", 1)[-1] == "circle"]
        if not circles:
            continue
        main = min(circles, key=lambda c: float(c.get("r", 0)))
        key = electrode_number(gid)
        if key is not None:
            coords[key] = (float(main.get("cx")), float(main.get("cy")), float(main.get("r")))
    if not coords:
        raise ValueError("No elec-N groups with circles in the head SVG")
    vb = root.get("viewBox", "")
    x0, y0, w, h = ([float(v) for v in vb.replace(",", " ").split()] if vb else (0.0, 0.0, 700.0, 700.0))
    cx, cy, head_r = x0 + w / 2, y0 + h / 2, min(w, h) / 2 - 60
    for el in root.iter():
        if el.tag.rsplit("}", 1)[-1] == "circle" and float(el.get("r", 0)) > min(w, h) * 0.3:
            head_r = float(el.get("r"))
            cx, cy = float(el.get("cx", cx)), float(el.get("cy", cy))
            break
    return dict(root=root, coords=coords, box=(x0, y0, w, h), cx=cx, cy=cy, head_r=head_r)


def load_membership(path):
    if not path or not os.path.isfile(path):
        return {}
    tab = pd.read_csv(path)
    if not {"channel", "region"}.issubset(tab.columns):
        raise ValueError("Region membership CSV needs 'channel' and 'region' columns")
    if "condition_label" in tab.columns:
        tab = tab[tab["condition_label"].map(norm_condition) == CONDITION]
    elif "Condition" in tab.columns:
        tab = tab[tab["Condition"].map(norm_condition) == CONDITION]
    mapping = {}
    for r in tab.itertuples(index=False):
        key = electrode_number(r.channel)
        if key is None:
            continue
        if key in mapping and mapping[key] != str(r.region):
            raise ValueError(f"Conflicting region assignment for electrode {key}")
        mapping[key] = str(r.region)
    return mapping


def load_channel_weights(path, membership_path):
    """Stability weights used to build the regional means (raw, not rescaled)."""
    candidates = [path] if path else []
    if membership_path:
        base = os.path.dirname(membership_path)
        candidates += [os.path.join(base, "channel_region_weights.csv"),
                       os.path.join(base, "channel_cluster_confidence.csv")]
    for c in candidates:
        if c and os.path.isfile(c):
            tab = pd.read_csv(c)
            col = "weight" if "weight" in tab.columns else ("stability" if "stability" in tab.columns else None)
            if col is None or "channel" not in tab.columns:
                continue
            w = {electrode_number(r.channel): float(getattr(r, col)) for r in tab.itertuples(index=False)
                 if electrode_number(r.channel) is not None and np.isfinite(getattr(r, col))}
            log(f"Channel weights from {c} ({col}, {len(w)} channels)")
            return w
    log("No channel weight file found; regional maps drawn at full opacity.")
    return {}


def load_stability(membership_csv):
    """
    Per-electrode clustering stability (subject-bootstrap, from find_eeg_regions_stability.py) and the
    chance level for regions of these sizes. Reads channel_cluster_confidence.csv and
    cluster_confidence_summary.csv next to the membership file; falls back to the weight file.
    """
    base = os.path.dirname(membership_csv) if membership_csv else ""
    stab, chance = {}, np.nan
    conf = os.path.join(base, "channel_cluster_confidence.csv")
    if os.path.isfile(conf):
        tab = pd.read_csv(conf)
        if {"channel", "stability"}.issubset(tab.columns):
            stab = {electrode_number(r.channel): float(r.stability) for r in tab.itertuples(index=False)
                    if electrode_number(r.channel) is not None and np.isfinite(r.stability)}
    if not stab:
        wfile = os.path.join(base, "channel_region_weights.csv")
        if os.path.isfile(wfile):
            tab = pd.read_csv(wfile)
            stab = {electrode_number(r.channel): float(r.weight) for r in tab.itertuples(index=False)
                    if electrode_number(r.channel) is not None and np.isfinite(r.weight)}
    summ = os.path.join(base, "cluster_confidence_summary.csv")
    if os.path.isfile(summ):
        t = pd.read_csv(summ)
        if "chance_stability" in t.columns and len(t):
            chance = float(t["chance_stability"].iloc[0])
    return stab, chance


def stability_opacity(stab, chance):
    """Fill opacity for a stability value: chance level (or below) -> transparent, 1 -> solid."""
    lo = chance if np.isfinite(chance) else 0.0
    t = np.clip((np.asarray(stab, float) - lo) / max(1.0 - lo, 1e-9), 0.0, 1.0)
    return STAB_MIN_OPACITY + (1.0 - STAB_MIN_OPACITY) * t ** STAB_GAMMA


def load_core(membership_csv):
    """Core electrodes (electrode numbers) from region_soft_membership.csv, written by the region-overlap
    analysis next to the membership file; an empty set if that file is not there."""
    path = os.path.join(os.path.dirname(membership_csv or ""), "region_soft_membership.csv")
    if not os.path.isfile(path):
        return set()
    tab = pd.read_csv(path)
    if not {"channel", "core"}.issubset(tab.columns):
        return set()
    flag = tab["core"].astype(str).str.lower().isin(["true", "1", "1.0"])
    return {electrode_number(c) for c in tab.loc[flag, "channel"] if electrode_number(c) is not None}


def core_outline_legend(fig, x_in, y_top_in):
    """Key for the outline widths (core vs not core), with its top at (x_in, y_top_in) in inches."""
    W, H = fig.get_size_inches()
    kw = dict(marker="o", color="none", markerfacecolor="white", markeredgecolor="#4b5563", markersize=8)
    handles = [Line2D([0], [0], markeredgewidth=REGION_MARKER_EDGE * REGION_CORE_EDGE_FACTOR,
                      label=f"Core: stays in its own region in ≥ {CORE_THRESHOLD:.0%} of bootstraps", **kw),
               Line2D([0], [0], markeredgewidth=REGION_MARKER_EDGE, label="Not core", **kw)]
    return fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(x_in / W, y_top_in / H), fontsize=8,
                      frameon=False, title="Outline", title_fontsize=8.5, alignment="left", borderaxespad=0,
                      handletextpad=0.3, labelspacing=0.4)


def draw_region_stability_map(ax, maps, stab, chance, core=None):
    """The regions map of fig0 (also panel A of fig0b): each electrode filled with its region's colour,
    opacity (fill and outline together) = clustering stability, from 0% at the chance level to 100% at 1;
    core electrodes get a thicker outline. Territory shading shows the dominant region and fades where
    nearby electrodes are unstable."""
    g = maps.geom
    cx, cy, R = g["cx"], g["cy"], g["head_r"]
    if core is None:
        core = load_core(maps.membership_csv)
    edge = maps.head(ax)
    # Territory shading: Gaussian-kernel vote of nearby electrodes for each region (smooth borders).
    keys = [k for k in maps.membership if k in g["coords"]]
    pts = np.array([g["coords"][k][:2] for k in keys])
    ridx = np.array([maps.regions.index(maps.membership[k]) for k in keys])
    spacing = np.median(cKDTree(pts).query(pts, k=2)[0][:, 1])
    sigma = TOPO_SIGMA_SCALE * spacing
    xx, yy = np.meshgrid(np.linspace(cx - R, cx + R, TOPO_GRID), np.linspace(cy - R, cy + R, TOPO_GRID))
    flat = np.column_stack([xx.ravel(), yy.ravel()])
    votes = np.zeros((len(flat), len(maps.regions)))
    elec_op = stability_opacity([stab.get(k, 1.0) for k in keys], chance) if stab else np.ones(len(keys))
    local_op = np.empty(len(flat))
    for s0 in range(0, len(flat), 20000):
        d2 = ((flat[s0:s0 + 20000, None, :] - pts[None]) ** 2).sum(-1)
        k = np.exp(-(d2 - d2.min(1, keepdims=True)) / (2 * sigma ** 2))
        for j in range(len(maps.regions)):
            votes[s0:s0 + 20000, j] = k[:, ridx == j].sum(1)
        local_op[s0:s0 + 20000] = (k @ elec_op) / k.sum(1)
    win = votes.argmax(1).reshape(xx.shape)
    rgba = np.zeros(xx.shape + (4,))
    for j, r in enumerate(maps.regions):
        rgba[win == j, :3] = to_rgb(maps.region_colors[r])
    shade = REGION_SHADE_MAX * local_op.reshape(xx.shape)     # follows the stability of nearby electrodes
    rgba[..., 3] = np.where((xx - cx) ** 2 + (yy - cy) ** 2 <= R ** 2, shade, 0.0)
    ax.imshow(rgba, extent=(cx - R, cx + R, cy + R, cy - R), interpolation="bilinear", zorder=2)
    ax.add_patch(Circle((cx, cy), R, fill=False, edgecolor=edge, lw=1.6, zorder=4))
    for key, (ex, ey, er) in g["coords"].items():
        er = er * REGION_MARKER_SCALE
        reg = maps.membership.get(key)
        if reg is None:                       # not clustered (or not in the data)
            ax.add_patch(Circle((ex, ey), er, facecolor="white", edgecolor="#9aa3af", lw=REGION_MARKER_EDGE,
                                ls=(0, (2, 1.5)), zorder=5))
            continue
        col = maps.region_colors[reg]
        a = float(stability_opacity(stab.get(key, 1.0), chance)) if stab else 1.0
        ax.add_patch(Circle((ex, ey), er, facecolor="white", edgecolor="none", zorder=5))
        ax.add_patch(Circle((ex, ey), er, facecolor=col, alpha=a, edgecolor="none", zorder=6))
        lw = REGION_MARKER_EDGE * (REGION_CORE_EDGE_FACTOR if key in core else 1.0)
        # outline in the fill's colour and opacity, so each electrode reads as one shape
        ax.add_patch(Circle((ex, ey), er, fill=False, edgecolor=col, alpha=a, lw=lw, zorder=7))
    return core


def region_legend_handles(maps, stab, extra=None):
    """Legend entries for the regions, from the fewest channels (top) to the most (bottom).
    `extra`: optional {region: text} appended to each label."""
    counts = pd.Series(maps.membership).value_counts()
    handles = []
    for r in sorted(maps.regions, key=lambda r: (int(counts.get(r, 0)), region_key(r))):
        chans = [k for k, v in maps.membership.items() if v == r]
        ms = np.nanmean([stab.get(k, np.nan) for k in chans]) if stab else np.nan
        lab = (f"{region_label(r)}  ({int(counts.get(r, 0))} ch"
               + (f", mean stability {ms:.2f}" if np.isfinite(ms) else "") + ")"
               + (f"\n{extra[r]}" if extra and r in extra else ""))
        handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor=maps.region_colors[r],
                              markeredgecolor=maps.region_colors[r], markersize=7, label=lab))
    return handles


def stability_colorbar(fig, chance, x_in, y_top_in, width_in=2.6):
    """Continuous key for the fill opacity: a bar running from the chance level (0% opaque) to 1 (100%
    opaque), placed with its title's top at (x_in, y_top_in), in inches from the figure's bottom left.
    Returns the bottom of the key (inches) and the artists for bbox_extra_artists."""
    W, H = fig.get_size_inches()
    title = fig.text(x_in / W, y_top_in / H, "Stability (opacity, 0% at chance to 100% at 1)",
                     fontsize=8.5, ha="left", va="top")
    bar_h, gap = 0.13, 0.26
    cax = fig.add_axes([(x_in + 0.05) / W, (y_top_in - gap - bar_h) / H, width_in / W, bar_h / H])
    lo, hi = (chance if np.isfinite(chance) else 0.0), 1.0
    xs = np.linspace(lo, hi, 256)
    rgba = np.zeros((1, len(xs), 4))
    rgba[..., :3] = (0.29, 0.33, 0.39)
    rgba[..., 3] = stability_opacity(xs, chance)
    cax.imshow(rgba, extent=(lo, hi, 0, 1), aspect="auto", interpolation="bilinear")
    cax.set_xlim(lo, hi)
    cax.set_yticks([])
    ticks = [lo] + [t for t in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0) if t > lo + 0.06]
    cax.set_xticks(ticks)
    cax.set_xticklabels([f"{t:.2f}" + ("\n(chance)" if i == 0 and np.isfinite(chance) else "")
                         for i, t in enumerate(ticks)], fontsize=8)
    cax.tick_params(axis="x", length=2.5, pad=1.5)
    for sp in cax.spines.values():
        sp.set_color("#4b5563")
        sp.set_linewidth(0.6)
    fig.canvas.draw()
    bottom = cax.get_tightbbox(fig.canvas.get_renderer()).y0 / fig.dpi
    return bottom, [title, cax]


STABILITY_NOTE = ("Stability: share of bootstrap resamples of participants in which an electrode stays grouped with its "
                  "region-mates.\nOpacity (fill and outline) runs continuously from 0% at the chance level to 100% "
                  "at 1. Shading shows the\ndominant region and fades where electrodes are unstable (illustrative).")


def figure_regions(maps, out, title, file_stem="fig0_regions_stability"):
    """Regions only (see draw_region_stability_map), with the regions legend ordered by size."""
    if not maps.ok or not maps.membership:
        log("Regions figure skipped: needs the head SVG and a region membership file.")
        return
    stab, chance = load_stability(maps.membership_csv)
    # Print width FIG_WIDTH_IN: head on the left (3.9 in), legends on the right, note underneath.
    W, H = FIG_WIDTH_IN, 4.6
    fig = plt.figure(figsize=(W, H))
    hw = 3.9
    ax = fig.add_axes([0.0, 0.42 / H, hw / W, hw / H])
    core = draw_region_stability_map(ax, maps, stab, chance)
    leg1 = fig.legend(handles=region_legend_handles(maps, stab), loc="upper left",
                      bbox_to_anchor=((hw + 0.05) / W, (0.42 + hw - 0.3) / H), fontsize=8, frameon=False,
                      title="Regions", title_fontsize=8.5, alignment="left", borderaxespad=0, handletextpad=0.3)
    legends = [leg1]
    if stab:
        fig.canvas.draw()
        y0 = leg1.get_window_extent(fig.canvas.get_renderer()).y0 / fig.dpi
        bottom, arts = stability_colorbar(fig, chance, hw + 0.05, y0 - 0.2)
        legends += arts
        if core:
            legends.append(core_outline_legend(fig, hw + 0.05, bottom - 0.2))
    legends.append(fig.text(0.5, 1 - 0.04 / H, title, ha="center", va="top", fontsize=9))
    legends.append(fig.text(0.5, 0.05 / H, STABILITY_NOTE, ha="center", va="bottom", fontsize=8,
                            color="#4b5563"))
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out, f"{file_stem}.{ext}"), dpi=FIG_DPI, bbox_inches="tight", pad_inches=0.03,
                    bbox_extra_artists=legends)
    plt.close(fig)
    log(f"Regions figure written to {out}")


class MapContext:
    """Head geometry, region membership, region colours and channel weights, shared by all maps."""

    def __init__(self, region_cols=None, membership_csv=None, weights_csv=None):
        membership_csv = membership_csv or REGION_MEMBERSHIP_CSV
        self.membership_csv = membership_csv
        self.ok = bool(HEAD_SVG) and os.path.isfile(HEAD_SVG)
        self.membership = load_membership(membership_csv)
        self.weights = load_channel_weights(weights_csv if weights_csv is not None else CHANNEL_WEIGHTS_CSV,
                                            membership_csv)
        regions = sorted(set(self.membership.values()) | set(region_cols or []), key=region_key)
        self.region_colors = {r: to_rgb(REGION_COLORS[i % len(REGION_COLORS)]) for i, r in enumerate(regions)}
        self.regions = regions
        wmax = max(self.weights.values()) if self.weights else 1.0
        self.rel_weight = {k: (v / wmax if wmax > 0 else 1.0) for k, v in self.weights.items()}
        if not self.ok:
            log(f"Head SVG not found ({HEAD_SVG!r}); scalp maps skipped.")
            return
        self.geom = _svg_geometry(HEAD_SVG)
        unmatched = sorted(set(self.membership) - set(self.geom["coords"]), key=int)
        if unmatched:
            log(f"WARNING: membership electrodes without SVG positions: {unmatched[:20]}")

    def electrode_values(self, model, loadings):
        """{electrode: (loading, opacity)} for the model's map."""
        eeg = loadings[loadings.block == "EEG"].set_index("variable")["loading"]
        coords = self.geom["coords"]
        targets = list(self.membership) or list(coords)
        vals = {}
        if model == "GLOBAL":
            v = float(eeg.get("global_entropy", np.nan))
            vals = {e: (v, 1.0) for e in targets}
        elif model in ("REGIONS", "REGION_SD"):
            suffix = {"REGIONS": "", "REGION_SD": "_sd"}[model]
            for e, reg in self.membership.items():
                v = eeg.get(reg + suffix, np.nan)
                # Stability weights shape the regional means, not the (unweighted) regional SDs.
                vals[e] = (float(v), 1.0 if model == "REGION_SD" else self.rel_weight.get(e, 1.0))
        else:
            for var, v in eeg.items():
                e = electrode_number(var)
                if e is not None:
                    vals[e] = (float(v), 1.0)
        return {e: t for e, t in vals.items() if e in coords and np.isfinite(t[0])}

    def head(self, ax):
        """Axes limits, ears, nose and the head background. Returns the outline colour."""
        g = self.geom
        cx, cy, R = g["cx"], g["cy"], g["head_r"]
        x0, y0, w, h = g["box"]
        ax.set_aspect("equal")
        ax.set_xlim(x0, x0 + w)
        ax.set_ylim(y0 + h, y0)
        ax.axis("off")
        T = THEME
        edge = T["head_edge"]
        # ears and nose behind the head
        for el in g["root"].iter():
            tag, eid = el.tag.rsplit("}", 1)[-1], el.get("id", "")
            if tag == "ellipse" and "ear" in eid:
                ax.add_patch(Ellipse((float(el.get("cx")), float(el.get("cy"))), 2 * float(el.get("rx")),
                                     2 * float(el.get("ry")), facecolor=T["ear"], edgecolor=edge,
                                     lw=1.1, zorder=0))
            elif tag == "path" and "nose" in eid:
                pts = re.findall(r"[-\d.]+,[-\d.]+", el.get("d", ""))
                if pts:
                    ax.add_patch(Polygon([tuple(map(float, p.split(","))) for p in pts], closed=True,
                                         facecolor=T["ear"], edgecolor=edge, lw=1.1, zorder=0))
        ax.add_patch(Circle((cx, cy), R, facecolor=T["head"], edgecolor="none", zorder=1))
        return edge

    def draw(self, ax, model, loadings, title="", label_electrodes=False, cmap=None, norm=None):
        cmap = TOPO_CMAP if cmap is None else cmap
        norm = TOPO_NORM if norm is None else norm
        g = self.geom
        cx, cy, R = g["cx"], g["cy"], g["head_r"]
        x0, y0, w, h = g["box"]
        vals = self.electrode_values(model, loadings)
        edge = self.head(ax)

        if len(vals) >= 3:
            keys = list(vals)
            pts = np.array([g["coords"][k][:2] for k in keys])
            v = np.array([vals[k][0] for k in keys])
            op = np.array([vals[k][1] for k in keys])
            spacing = np.median(cKDTree(pts).query(pts, k=2)[0][:, 1])
            sigma = max(TOPO_SIGMA_SCALE * spacing, 1e-6)
            gx = np.linspace(cx - R, cx + R, TOPO_GRID)
            gy = np.linspace(cy - R, cy + R, TOPO_GRID)
            xx, yy = np.meshgrid(gx, gy)
            flat = np.column_stack([xx.ravel(), yy.ravel()])
            # Gaussian-kernel (Nadaraya-Watson) interpolation: a smooth weighted blend of nearby
            # electrodes everywhere, including outside their convex hull, so there are no
            # triangulation facets at the forehead or the rim.
            surf = np.empty(len(flat))
            opac = np.empty(len(flat))
            for s in range(0, len(flat), 20000):
                chunk = flat[s:s + 20000]
                d2 = ((chunk[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
                k = np.exp(-(d2 - d2.min(1, keepdims=True)) / (2 * sigma ** 2))
                ks = k.sum(1)
                surf[s:s + 20000] = (k @ v) / ks
                opac[s:s + 20000] = (k @ op) / ks
            surf, opac = surf.reshape(xx.shape), opac.reshape(xx.shape)
            rgba = cmap(norm(surf))
            vis = TOPO_MIN_OPACITY + (1 - TOPO_MIN_OPACITY) * np.clip(opac, 0, 1)
            # lower weight = faded towards the scale's zero colour
            fade = np.asarray(THEME["fade_to"], float)
            rgba[..., :3] = vis[..., None] * rgba[..., :3] + (1 - vis[..., None]) * fade
            rgba[..., 3] = np.where((xx - cx) ** 2 + (yy - cy) ** 2 <= R ** 2, 1.0, 0.0)
            ax.imshow(rgba, extent=(cx - R, cx + R, cy + R, cy - R), interpolation="bilinear", zorder=2)

        ax.add_patch(Circle((cx, cy), R, fill=False, edgecolor=edge, lw=1.6, zorder=4))
        for key, (ex, ey, er) in g["coords"].items():
            if key in vals:
                val, o = vals[key]
                vis = TOPO_MIN_OPACITY + (1 - TOPO_MIN_OPACITY) * min(max(o, 0), 1)
                face = vis * np.array(to_rgb(cmap(norm(val)))) + (1 - vis) * np.asarray(THEME["fade_to"], float)
                ax.add_patch(Circle((ex, ey), er, facecolor=face, edgecolor=THEME["ring"], lw=0.9, zorder=5))
            else:
                ax.add_patch(Circle((ex, ey), er, facecolor=THEME["missing_face"], edgecolor=THEME["missing_edge"],
                                    lw=0.8, ls=(0, (2, 1.5)), zorder=5))
            if label_electrodes:
                ax.text(ex, ey, key, fontsize=8, ha="center", va="center", color=THEME["label"], zorder=6)
        if title:
            ax.set_title(title, fontsize=11, pad=4)


# =============================================================================
# FIGURES STAGE
# =============================================================================

def load_model_results(clinical_set, exclusion):
    res = {}
    for m in DESIGN_MODELS:
        d = out_dir_for(clinical_set, exclusion, m)
        pkl = os.path.join(d, "fit_results.pkl")
        if os.path.isfile(pkl):
            bundle = pd.read_pickle(pkl)
            t, boot = bundle["tables"], bundle["boot"]
        else:
            log(f"WARNING: {m} has no results in {d}; it is left out of the figures.")
            continue
        res[m] = dict(summary=t["model_summary"].iloc[0], loadings=t["canonical_loadings"],
                      scores=t["canonical_scores"], perm=t["permutation_results"], folds=t["cv_folds"],
                      ids=t["sample_ids"][ID_COL].astype(str).tolist(), boot=boot)
        check_reversal(m, res[m]["summary"], t["canonical_loadings"])
        check_settings(m, res[m]["summary"])
        reorient_result(m, res[m])
    return res


def analysis_note():
    """Non-default analysis settings, for figure titles (empty for the main analysis); the
    specification name instead when RCCA_SPEC_LABEL is set."""
    if SPEC_LABEL:
        return SPEC_LABEL
    parts = []
    if not ADJUST_DIAGNOSIS:
        parts.append("no diagnosis adjustment")
    elif DIAGNOSIS_CODING == "depression":
        parts.append("diagnosis adjusted as depression present/absent")
    if not EXTRA_COVARIATES:
        parts.append("no eeg_pvss_diff adjustment")
    elif EXTRA_COVARIATES != ["eeg_pvss_diff"]:
        parts.append("also adjusted for " + ", ".join(EXTRA_COVARIATES))
    if CLINICAL_MISSING == "complete":
        parts.append("complete clinical scores only")
    if CLINICAL_MISSING == "pairwise":
        parts.append("missing clinical scores: pairwise")
    if UNKNOWN_DIAGNOSIS == "include":
        parts.append("unknown diagnosis included")
    return ("Sensitivity analysis: " + "; ".join(parts)) if parts else ""


def check_settings(model, summary):
    """Stop if a stored fit used a different diagnosis adjustment or clinical missing-data rule than the
    current settings, so figures are never labelled with the wrong analysis."""
    stored_adj = summary.get("adjust_diagnosis", 1)
    stored_miss = summary.get("clinical_missing", "complete")
    stored_adj = 1 if pd.isna(stored_adj) else int(stored_adj)
    stored_miss = "complete" if not isinstance(stored_miss, str) else stored_miss
    if stored_adj != int(ADJUST_DIAGNOSIS) or stored_miss != CLINICAL_MISSING:
        raise ValueError(
            f"{model} was fitted with RCCA_ADJUST_DIAGNOSIS={stored_adj} and RCCA_CLINICAL_MISSING={stored_miss}, "
            f"but the current settings are {int(ADJUST_DIAGNOSIS)} and {CLINICAL_MISSING}. "
            "Draw these figures with the settings used for the fit.")
    stored_cod = summary.get("diagnosis_coding", "combination")
    stored_cod = stored_cod if isinstance(stored_cod, str) and stored_cod else "combination"
    if ADJUST_DIAGNOSIS and stored_cod != DIAGNOSIS_CODING:
        raise ValueError(
            f"{model} was fitted with RCCA_DIAGNOSIS_CODING={stored_cod}, but the current setting is "
            f"{DIAGNOSIS_CODING}. Refit, or draw these figures with RCCA_DIAGNOSIS_CODING={stored_cod}.")
    stored_extra = summary.get("extra_covariates", "")
    stored_extra = stored_extra if isinstance(stored_extra, str) else ""
    if stored_extra != ";".join(EXTRA_COVARIATES):
        raise ValueError(
            f"{model} was fitted with extra covariates [{stored_extra or 'none'}], but the current setting is "
            f"[{';'.join(EXTRA_COVARIATES) or 'none'}] (RCCA_EXTRA_COVARIATES). Refit, or draw these figures "
            f"with RCCA_EXTRA_COVARIATES={stored_extra.replace(';', ' ') or 'none'}.")


def check_reversal(model, summary, loadings):
    """Stop if a stored fit used different sign reversals from the current RCCA_REVERSE_PREFIXES:
    reversals are applied to the data, so they cannot be changed afterwards by the figures stage."""
    clin = loadings.loc[loadings.block == "Clinical", "variable"].astype(str).tolist()
    expected = [c for c in clin if REVERSED_PREFIXES and c.startswith(REVERSED_PREFIXES)]
    stored = summary.get("sign_reversed_clinical", np.nan)
    stored = [] if not isinstance(stored, str) or not stored else stored.split(";")
    if sorted(stored) != sorted(expected):
        raise ValueError(
            f"{model} was fitted with reversed variables {stored or 'none'}, but the current setting "
            f"reverses {expected or 'none'}. Refit, or redraw these fits with "
            f"RCCA_REVERSE_PREFIXES={','.join(sorted({c.split('_')[0] + '_' for c in stored})) or 'none'}.")


def reorient_result(model, r):
    """Apply the current ORIENTATION to stored results, so the figures follow RCCA_ORIENTATION even for
    fits stored under another rule. Mirroring changes only signs: r, p values, CV results and the size of every loading are unchanged."""
    L = r["loadings"]
    lx = L.loc[L.block == "EEG", "loading"].to_numpy(float)
    ly = L.loc[L.block == "Clinical", "loading"].to_numpy(float)
    names = L.loc[L.block == "Clinical", "variable"].astype(str).tolist()
    if not needs_flip(lx, ly, names):
        return
    L = L.copy()
    for col in ("loading", "oob_median", "weight"):
        if col in L:
            L[col] = -L[col]
    for lo, hi in (("ci_low", "ci_high"), ("ci_low_insample", "ci_high_insample")):
        if lo in L and hi in L:
            L[lo], L[hi] = -L[hi], -L[lo]
    r["loadings"] = L
    sc = r["scores"].copy()
    for col in ("entropy_score", "clinical_score", "entropy_score_cv", "clinical_score_cv"):
        if col in sc:
            sc[col] = -sc[col]
    r["scores"] = sc
    s = r["summary"].copy()
    if "level_crossloading" in s.index:
        s["level_crossloading"] = -s["level_crossloading"]
    r["summary"] = s
    r["boot"] = {k: (-v if k in ("eeg", "clinical", "level", "eeg_insample", "clinical_insample",
                                 "level_insample") else v) for k, v in r["boot"].items()}
    log(f"{model}: mirrored so that {orientation_label(names)} (signs only; r and p unchanged).")


def check_samples(res):
    ids = {m: tuple(r["ids"]) for m, r in res.items()}
    same = len(set(ids.values())) <= 1
    if not same:
        log("WARNING: models were fitted on different participants. Paired comparisons are not valid; "
            "rerun with RCCA_COMMON_SAMPLE=1.")
    return same


def _norm_code(code):
    """'F33;F43 ' -> 'F33; F43' so codes match DIAG_STYLE / DIAG_DECODE keys."""
    parts = [p.strip() for p in re.split(r"[;,]", str(code)) if p.strip()]
    return "; ".join(parts) if parts else "unknown"


def diag_name(code):
    """Display name: the decoded name, or each part decoded and joined with ' & '."""
    c = _norm_code(code)
    if c in DIAG_DECODE:
        return DIAG_DECODE[c]
    if c.lower() in ("unknown", "nan", "na", "none", ""):
        return "Unknown"
    return " & ".join(DIAG_DECODE.get(p, p) for p in c.split("; "))


def diagnosis_styles(res):
    """{raw diagnosis string: (colour, marker, legend label)}, ordered as DIAG_STYLE."""
    first = next(iter(res.values()))["scores"]
    counts = first["diagnosis"].astype(str).value_counts()
    order = {k: i for i, k in enumerate(DIAG_STYLE)}
    dx = sorted(counts.index, key=lambda d: (order.get(_norm_code(d), len(order)), _norm_code(d)))
    out, unmapped = {}, []
    for d in dx:
        c = _norm_code(d)
        if c in DIAG_STYLE:
            colour, marker = DIAG_STYLE[c]
        else:
            colour, marker = DIAG_STYLE["unknown"]
            unmapped.append(d)
        name = diag_name(d)
        if c == "unknown":
            label = f"Unknown (n={int(counts[d])})"
        elif name != c:
            label = f"{name} ({c}, n={int(counts[d])})"
        else:
            label = f"{c} (n={int(counts[d])})"
        out[d] = (colour, marker, label)
    if unmapped:
        log(f"WARNING: diagnoses without a DIAG_STYLE entry, drawn in grey: {unmapped}. "
            "Add them to DIAG_STYLE / DIAG_DECODE to give them their own style.")
    return out


def add_data_ellipse(ax, x, y, confidence=0.95, color="#334155"):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return
    vals, vecs = np.linalg.eigh(np.cov(x, y))
    order = vals.argsort()[::-1]
    vals, vecs = np.maximum(vals[order], 0), vecs[:, order]
    s = np.sqrt(chi2.ppf(confidence, df=2))
    ax.add_patch(Ellipse((x.mean(), y.mean()), 2 * s * np.sqrt(vals[0]), 2 * s * np.sqrt(vals[1]),
                         angle=np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])), fill=False,
                         lw=1.1, ls="--", edgecolor=color, alpha=0.8, zorder=2))


def standardised_scores(r):
    """Cross-validated (out-of-fold) scores; in-sample only for results fitted before they existed."""
    sc = r["scores"]
    cvd = "entropy_score_cv" in sc.columns
    ux = sc["entropy_score_cv" if cvd else "entropy_score"].to_numpy(float)
    vy = sc["clinical_score_cv" if cvd else "clinical_score"].to_numpy(float)
    return ((ux - np.nanmean(ux)) / np.nanstd(ux, ddof=1),
            (vy - np.nanmean(vy)) / np.nanstd(vy, ddof=1))


def scatter_panel(ax, model, r, dx_style, lim, first_column, color_by=None, show_better=None):
    """color_by: None (markers by diagnosis) or (column in the scores table, cmap, norm): one marker
    shape, coloured by that numeric column (e.g. eeg_pvss_diff)."""
    s = r["summary"]
    sc = r["scores"]
    ux, vy = standardised_scores(r)
    ax.set_facecolor("none")
    T = THEME
    ax.grid(True, color=T["grid"], lw=0.35, alpha=0.8)
    ax.set_axisbelow(True)
    # Axes drawn as arrows along the left and bottom edges (higher score = arrow direction); no box.
    axis_col = T["zero"]                      # dark grey: axis arrows and the "Better" label
    for side, spine in ax.spines.items():
        spine.set_color(axis_col)
        spine.set_linewidth(0.9)
        spine.set_visible(side in ("left", "bottom"))
    arrow_kw = dict(color=axis_col, markersize=4.5, clip_on=False, zorder=6)
    ax.plot(1, 0, marker=">", transform=ax.transAxes, **arrow_kw)        # x: higher Entropy score
    ax.plot(0, 1, marker="^", transform=ax.transAxes, **arrow_kw)        # y: higher Mental Health score
    if (better_is_up() if show_better is None else show_better) and first_column:
        # "Better" directly above the y arrowhead, on the leftmost panel only (well clear of the key
        # line above the scatter row), horizontal, in the arrows' dark grey.
        ax.annotate("Better", xy=(0, 1), xycoords="axes fraction", xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, color=axis_col, annotation_clip=False, zorder=6)

    # Visual guide: least-squares line of the plotted (standardised) scores with its 95% confidence
    # band for the mean (intercept and slope uncertainty), so the band never pinches to a point.
    # The out-of-bag bootstrap CI of r, which also covers the variability of fitting the weights
    # and choosing lambda, is reported in the stats box.
    cvd = "cv_out_of_fold_r" in s.index
    r_line = s["cv_out_of_fold_r"] if cvd else s["canonical_r"]
    lo = s["oob_r_ci_low"] if cvd else np.nan
    hi = s["oob_r_ci_high"] if cvd else np.nan
    xs = np.linspace(-lim, lim, 200)
    ok = np.isfinite(ux) & np.isfinite(vy)
    if ok.sum() >= 4:
        xo, yo = ux[ok], vy[ok]
        n_ok = len(xo)
        b1, b0 = np.polyfit(xo, yo, 1)
        resid_sd = np.sqrt(np.sum((yo - (b0 + b1 * xo)) ** 2) / (n_ok - 2))
        se = resid_sd * np.sqrt(1 / n_ok + (xs - xo.mean()) ** 2 / np.sum((xo - xo.mean()) ** 2))
        half = t_dist.ppf(0.975, n_ok - 2) * se
        fit = b0 + b1 * xs
        # Opaque light grey, the same in every panel (also survives viewers that flatten transparency).
        # A model that does not pass the nested-CV permutation test (p >= WEAK_P) has no demonstrated
        # out-of-sample relationship, so its guide line is dashed grey; slope direction is not to be read.
        pv = float(s["cv_nested_permutation_p"]) if "cv_nested_permutation_p" in s.index else np.nan
        weak = bool(cvd and np.isfinite(pv) and pv >= WEAK_P)
        ax.fill_between(xs, fit - half, fit + half, color=T["ci"], lw=0, zorder=1, alpha=0.45 if weak else 1.0)
        ax.plot(xs, fit, color="#9ca3af" if weak else T["reg"], lw=REG_LINE_WIDTH, zorder=3,
                ls=(0, (4, 2)) if weak else "-")
    add_data_ellipse(ax, ux, vy, color=T["ellipse"])
    if color_by is not None:
        col, cmap_c, norm_c = color_by
        vals = sc[col].to_numpy(float)
        order = np.argsort(np.abs(vals - np.nanmedian(vals)))        # the most unusual values drawn last
        ax.scatter(ux[order], vy[order], c=vals[order], cmap=cmap_c, norm=norm_c, s=40 * MARKER_SCALE * 1.15,
                   marker="o", alpha=0.92, lw=0.3, edgecolor=T["marker_edge"], zorder=4)
    else:
        for d, (c, mk, _) in dx_style.items():
            m = sc["diagnosis"].astype(str).to_numpy() == d
            if m.any():
                ax.scatter(ux[m], vy[m], s=marker_area(mk) * MARKER_SCALE, color=c, marker=mk,
                           alpha=0.88, lw=0.25, edgecolor=T["marker_edge"], zorder=4)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$\bf{Entropy}$ canonical score" + "\n" + ("(z, cross-validated)" if cvd else "(z, in-sample)"),
                  fontsize=8, labelpad=2)
    if not first_column:
        ax.tick_params(labelleft=False)
    ax.tick_params(labelsize=8)
    n_perm = int(s["n_permutations"])
    # Two short lines above the panel, right-aligned (the full set is in model_summary.csv):
    # cross-validated r with its out-of-bag 95% CI, and the nested-CV permutation p with N.
    if cvd:
        short = (f"CV r = {r_line:.2f} [{lo:.2f}, {hi:.2f}]\n"
                 f"p {fmt_p(s['cv_nested_permutation_p'], n_perm)}, N = {int(s['N'])}")
    else:
        short = (f"r = {s['canonical_r']:.2f} (in-sample)\n"
                 f"p {fmt_p(s['permutation_p'], n_perm)}, N = {int(s['N'])}")
    if ANNOTATION_BOXES:
        ax.text(1.0, 1.0, short, transform=ax.transAxes, va="bottom", ha="right", fontsize=8,
                linespacing=1.2, color=T["label"], clip_on=False, zorder=6)


def figure_cv_forest(res, out, title):
    """Signed cross-validated r (mean over CV repeats) with its out-of-bag 95% CI, one row per model, on
    one axis, so models are compared on numbers instead of slope directions. Filled markers: nested-CV permutation p < RCCA_WEAK_P
    (default 0.05); open grey markers: not significant."""
    T = THEME
    models = [m for m in MODEL_ORDER if m in res]
    if not models:
        return
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN * 0.62, 0.5 + 0.42 * len(models)))
    for i, m in enumerate(models):
        sm = res[m]["summary"]
        if "cv_out_of_fold_r" not in sm.index:
            continue
        r_, lo, hi = float(sm["cv_out_of_fold_r"]), float(sm["oob_r_ci_low"]), float(sm["oob_r_ci_high"])
        pv = float(sm["cv_nested_permutation_p"])
        sig = np.isfinite(pv) and pv < WEAK_P
        col = T["reg"] if sig else "#9ca3af"
        y = len(models) - 1 - i
        ax.plot([lo, hi], [y, y], color=col, lw=1.6, solid_capstyle="round", zorder=2)
        ax.plot(r_, y, "o", ms=6, mfc=col if sig else "white", mec=col, mew=1.3, zorder=3)
        n_perm = int(sm["n_permutations"])
        ax.text(1.02, y, f"{r_:+.2f} [{lo:+.2f}, {hi:+.2f}]   p {fmt_p(sm['cv_nested_permutation_p'], n_perm)}",
                transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=7.5, color=T["label"])
    ax.axvline(0, color="#374151", lw=0.8, zorder=1)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([MODELS[m]["label"] + (" (primary)" if m == PRIMARY_MODEL else "") for m in models][::-1],
                       fontsize=8)
    ax.set_ylim(-0.6, len(models) - 0.4)
    ax.set_xlabel("Cross-validated r (out-of-fold, mean over CV repeats; bars: out-of-bag 95% CI)", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color=T["grid"], lw=0.35)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=8.5, loc="left")
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out, f"fig1d_cv_forest.{ext}"), dpi=FIG_DPI, bbox_inches="tight",
                    pad_inches=0.05)
    plt.close(fig)


def better_is_up(res=None, models=None):
    """True when a higher clinical canonical score means better mental health for every plotted model.
    Needs every measure scored higher = better (AMI and WSAS reversed). Under the clinical-sum
    orientation that holds by construction; otherwise (entropy orientation) it holds only if the
    clinical loadings of every model in `res` sum positive."""
    if set(REVERSED_PREFIXES) != {"ami_", "wsas_"}:
        return False
    if ORIENTATION == "clinical":
        return True
    if not res:
        return False
    for m in (models or list(res)):
        ld = res[m]["loadings"].query("block == 'Clinical'")["loading"].to_numpy(float)
        if not np.nansum(ld) > 0:
            return False
    return True


def bold_mathtext_rc():
    """Make $\\bf{...}$ in axis labels use the bold weight of the figure's own font."""
    from matplotlib import font_manager
    try:
        path = font_manager.findfont(font_manager.FontProperties(family=plt.rcParams["font.family"]))
        name = font_manager.FontProperties(fname=path).get_name()
    except Exception:
        return {}
    return {"mathtext.fontset": "custom", "mathtext.rm": name, "mathtext.bf": f"{name}:bold",
            "mathtext.it": f"{name}:italic", "mathtext.sf": name, "mathtext.tt": name, "mathtext.cal": name}


def figure_main(res, maps, out, title, scale="absolute"):
    """scale="absolute": shared -1..+1 colour scale with one colour bar under the maps.
    scale="permap": each map on its own range (see permap_scale) with its own colour bar."""
    with plt.rc_context({**THEME["rc"], **bold_mathtext_rc()}):
        _figure_main(res, maps, out, title, scale)


def figure_scatter_extra(res, out, title):
    """fig1c_variates_by_<covariate>: the Figure 1 scatter row on its own, with markers coloured by
    the first extra covariate (default eeg_pvss_diff) instead of by diagnosis; one colour bar below."""
    shown = DISPLAY_COVARIATES or EXTRA_COVARIATES
    if not shown:
        return
    col = shown[0]
    if not all(col in r["scores"].columns for r in res.values()):
        log(f"fig1c skipped: {col} is not in the stored scores (fitted before it was added); refit to draw it.")
        return
    with plt.rc_context({**THEME["rc"], **bold_mathtext_rc()}):
        _figure_scatter_extra(res, out, title, col)


def _figure_scatter_extra(res, out, title, col):
    T = THEME
    models = [m for m in MODEL_ORDER if m in res]
    if FIG1_MODELS:
        wanted = set(FIG1_MODELS)
        models = [m for m in models if m in wanted] or models
    n = len(models)
    vals = np.concatenate([res[m]["scores"][col].to_numpy(float) for m in models])
    vmin, vmax = np.nanmin(vals), np.nanmax(vals)
    if vmax <= vmin:
        vmax = vmin + 1
    norm_c = plt.Normalize(vmin, vmax)
    cmap_c = plt.get_cmap("viridis")
    W = FIG_WIDTH_IN
    fig = plt.figure(figsize=(W, 4))
    fig.canvas.draw()
    L, R, gap = 0.5, 0.06, 0.08
    pw = (W - L - R - (n - 1) * gap) / n
    sup = title + "\n" + f"Canonical variates, markers coloured by {EXTRA_COVARIATE_LABEL} ({col})" + (
        f"\n{analysis_note()}" if analysis_note() else "")
    sup_h = _text_size_in(fig, sup, 9)[1]
    y = 0.05
    y_sup = y; y += sup_h + 0.12
    y_key = y; y += 0.24
    labels_h = max(_text_size_in(fig, MODELS[m]["label"], 8.5)[1] for m in models)
    y += labels_h + 0.06
    y += 0.30                                          # two stats lines above the panels
    y_sc = y; y += pw
    y += 0.44                                          # x tick labels and the two-line x title
    y_cb = y; y += 0.55
    H = y
    fig.set_size_inches(W, H)

    def box(x, ytop, w, h):
        return [x / W, 1 - (ytop + h) / H, w / W, h / H]

    lim = max(3.2, max(np.nanmax(np.abs(np.r_[standardised_scores(res[m])])) for m in models) * 1.08)
    axes = []
    for i, m in enumerate(models):
        x0 = L + i * (pw + gap)
        ax = fig.add_axes(box(x0, y_sc, pw, pw), sharey=axes[0] if axes else None)
        scatter_panel(ax, m, res[m], {}, lim, first_column=(i == 0), color_by=(col, cmap_c, norm_c),
                      show_better=better_is_up(res, models))
        ax.tick_params(length=2.5, pad=1.5, labelsize=FIG1_TICK_FONT)
        lab = MODELS[m]["label"] + (" (primary)" if m == PRIMARY_MODEL else "")
        fig.text((x0 + pw / 2) / W, 1 - (y_sc - 0.36) / H, lab, ha="center", va="bottom", fontsize=8.5)
        axes.append(ax)
    axes[0].set_ylabel(r"$\bf{Mental\ Health}$ canonical score" + "\n(z, cross-validated)", fontsize=8, labelpad=2)
    x_mid = (L + (L + n * pw + (n - 1) * gap)) / 2 / W
    key_handles = [Line2D([0], [0], color=T["ellipse"], ls="--", lw=1.0, label="95% data ellipse"),
                   Patch(facecolor=T["ci"], label="95% confidence band of the fitted line"),
                   Line2D([0], [0], color=T["reg"], lw=REG_LINE_WIDTH, label="Least-squares line (slope = CV r)")]
    fig.legend(handles=key_handles, loc="upper center", ncol=3, fontsize=8, frameon=False,
               bbox_to_anchor=(x_mid, 1 - y_key / H), columnspacing=1.2, handlelength=1.8, handletextpad=0.4,
               borderaxespad=0, borderpad=0)
    cw = min(2.6, W * 0.4)
    cax = fig.add_axes(box((W - cw) / 2 + (L - R) / 2, y_cb + 0.06, cw, 0.08))
    sm = plt.cm.ScalarMappable(norm=norm_c, cmap=cmap_c)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=FIG1_TICK_FONT, length=2, pad=1.5)
    cb.outline.set_linewidth(0.5)
    cb.set_label(f"{EXTRA_COVARIATE_LABEL} ({col})", fontsize=8, labelpad=1)
    fig.suptitle(sup, fontsize=9, y=1 - y_sup / H, va="top")
    for ext in ("png", "svg"):
        stem = f"fig1c_variates_by_{col}"
        kw = dict(transparent=True) if T["bg"] is None else dict(facecolor=T["bg"])
        fig.savefig(os.path.join(out, f"{stem}.{ext}"), bbox_inches="tight", pad_inches=0.03, **kw)
    plt.close(fig)


def _text_size_in(fig, text, size, **kw):
    """(width, height) in inches of a piece of text at `size` points, in this figure's font."""
    t = fig.text(0, 0, text, fontsize=size, **kw)
    bb = t.get_window_extent(fig.canvas.get_renderer())
    t.remove()
    return bb.width / fig.dpi, bb.height / fig.dpi


def _wrap(text, width):
    import textwrap
    return "\n".join(textwrap.wrap(text, width)) if len(text) > width else text


def _wrap_dx(text, width):
    """Wrap a long diagnosis label before its code, e.g. 'Alcohol abuse & ...' / '(F10; F39, n=8)'."""
    if len(text) <= width:
        return text
    i = text.rfind(" (F")
    if i <= 0:
        return _wrap(text, width)
    return _wrap(text[:i], width) + "\n" + text[i + 1:]


def _figure_main(res, maps, out, title, scale):
    """Figure 1 laid out at the print width FIG_WIDTH_IN (default 183 mm), so every font size and
    the dpi are true at print size. Rows: maps | colour bar(s) | key | scatter | diagnosis legend |
    clinical-loading bars | hatching note. Positions are worked out in inches, top to bottom."""
    T = THEME
    models = [m for m in MODEL_ORDER if m in res]
    if FIG1_MODELS:
        wanted = set(FIG1_MODELS)
        models = [m for m in models if m in wanted] or models
    n = len(models)
    clin = res[models[0]]["loadings"].query("block == 'Clinical'")["variable"].tolist()
    dx_style = diagnosis_styles(res)
    W = FIG_WIDTH_IN
    fig = plt.figure(figsize=(W, 12))                  # height is set once the layout is known
    fig.canvas.draw()

    # ---- horizontal layout (inches) ----
    bar_lab_w = max(_text_size_in(fig, var_label(v), 8)[0] for v in clin)
    L = max(0.46, bar_lab_w + 0.1)                     # room for the bar labels / scatter y title
    R, gap = 0.06, 0.08
    pw = (W - L - R - (n - 1) * gap) / n               # panel width
    xs_left = [L + i * (pw + gap) for i in range(n)]

    # ---- texts that set heights ----
    sup = (title + ("  ·  per-map colour scales" if scale == "permap" else "")
           + "\n" + _wrap(f"Sign: {orientation_label([str(c) for c in clin])}", 115)
           + (f"\n{analysis_note()}" if analysis_note() else ""))
    sup_h = _text_size_in(fig, sup, 9)[1]
    labels = {m: _wrap(MODELS[m]["label"] + (" (primary)" if m == PRIMARY_MODEL else ""), 22) for m in models}
    map_title_h = max(_text_size_in(fig, lab, 8.5)[1] for lab in labels.values())
    # Diagnosis legend: as many columns as fit within the page width; its height is measured.
    dx_handles = [Line2D([0], [0], marker=mk, color="none", markerfacecolor=c, markeredgecolor=T["marker_edge"],
                         markersize=np.sqrt(marker_area(mk) / 40) * 6.5, label=_wrap_dx(lab, 52))
                  for c, mk, lab in dx_style.values()]
    dx_kw = dict(fontsize=8, frameon=False, title="Diagnosis", title_fontsize=8, columnspacing=1.0,
                 handletextpad=0.3, labelspacing=0.3, borderaxespad=0, borderpad=0, handlelength=1.2)
    rend = fig.canvas.get_renderer()
    for dx_ncol in range(min(len(dx_handles), 4), 0, -1):
        lg = fig.legend(handles=dx_handles, ncol=dx_ncol, loc="upper center", **dx_kw)
        bb = lg.get_window_extent(rend)
        lg.remove()
        if bb.width / fig.dpi <= W - 0.1 or dx_ncol == 1:
            break
    leg_h = bb.height / fig.dpi

    # ---- vertical layout, top down (inches from the top) ----
    y = 0.05
    y_sup = y; y += sup_h + 0.12
    y += map_title_h + 0.04
    map_h = pw * 0.92
    y_map = y; y += map_h
    cbar_h = 0.50 if scale == "permap" else 0.52
    y_cbar = y; y += cbar_h
    y_key = y; y += 0.24
    y += 0.30                                          # two stats lines above the scatter panels
    y_sc = y; y += pw
    y += 0.44                                          # x tick labels and the two-line x title
    y_leg = y; y += leg_h + 0.18
    bar_h = 0.17 * len(clin) + 0.12
    y_bar = y; y += bar_h + 0.42
    H_core = y
    fig.set_size_inches(W, H_core + 0.6)
    H = fig.get_figheight()

    def box(x, ytop, w, h):                            # inches (from the top) -> figure fraction
        return [x / W, 1 - (ytop + h) / H, w / W, h / H]

    lim = max(3.2, max(np.nanmax(np.abs(np.r_[standardised_scores(res[m])])) for m in models) * 1.08)
    topo_axes, scatter_axes, bar_axes, ns_models = [], [], [], []
    for i, m in enumerate(models):
        x0 = xs_left[i]
        if maps.ok:
            ax = fig.add_axes(box(x0, y_map, pw, map_h))
            if scale == "permap":
                vals = [v for v, _ in maps.electrode_values(m, res[m]["loadings"]).values()]
                cmap_m, norm_m, kind = permap_scale(vals)
                maps.draw(ax, m, res[m]["loadings"], cmap=cmap_m, norm=norm_m)
                cax = fig.add_axes(box(x0 + pw * 0.14, y_cbar + 0.06, pw * 0.72, 0.07))
                sm_m = plt.cm.ScalarMappable(norm=norm_m, cmap=cmap_m)
                sm_m.set_array([])
                ticks = ([norm_m.vmin, 0.0, norm_m.vmax] if kind == "mixed"
                         else np.linspace(norm_m.vmin, norm_m.vmax, 3))
                cb_m = fig.colorbar(sm_m, cax=cax, orientation="horizontal", ticks=ticks)
                cb_m.ax.set_xticklabels([f"{t:.2f}" for t in ticks], fontsize=FIG1_TICK_FONT)
                cb_m.ax.tick_params(length=2, pad=1.5)
                cb_m.outline.set_linewidth(0.5)
                cb_m.set_label("Loading", fontsize=8, labelpad=1)
            else:
                maps.draw(ax, m, res[m]["loadings"])
            ax.set_title(labels[m], fontsize=8.5, pad=3)
            topo_axes.append(ax)
        ax2 = fig.add_axes(box(x0, y_sc, pw, pw), sharey=scatter_axes[0] if scatter_axes else None)
        scatter_panel(ax2, m, res[m], dx_style, lim, first_column=(i == 0), show_better=better_is_up(res, models))
        ax2.tick_params(length=2.5, pad=1.5, labelsize=FIG1_TICK_FONT)
        scatter_axes.append(ax2)
        if not maps.ok:
            ax2.set_title(labels[m], fontsize=8.5)

        # clinical-loading bars
        ax3 = fig.add_axes(box(x0, y_bar, pw, bar_h), sharey=bar_axes[0] if bar_axes else None)
        Lm = res[m]["loadings"].query("block == 'Clinical'").set_index("variable").reindex(clin)
        vals = Lm["loading"].to_numpy(float)
        ypos = np.arange(len(clin))
        p_cv, sig = cv_significance(res[m]["summary"])
        faces = [TOPO_CMAP(TOPO_NORM(v)) if np.isfinite(v) else "none" for v in vals]
        if not sig:      # not significant: paler fill (towards the scale's zero colour) plus hatching
            faces = [_paler(f, 0.45, T["fade_to"]) if f != "none" else f for f in faces]
        ax3.barh(ypos, vals, height=0.68, color=faces, edgecolor=T["bar_edge"], lw=0.4, zorder=2)
        if not sig:
            hatch_overlay(ax3, ypos, np.nan_to_num(vals), 0.68, T["bar_edge"])
            ns_models.append(f"{MODELS[m]['label']}, p = {p_cv:.2f}")
        for yy, lo_, hi_ in zip(ypos, Lm["ci_low"].to_numpy(float), Lm["ci_high"].to_numpy(float)):
            _errbars(ax3, None, yy, lo_, hi_, T["err"], horizontal=True, lw=0.8, zorder=3, halo=T["err_halo"])
        ax3.axvline(0, color=T["zero"], lw=0.7, zorder=1)
        ax3.set_xlim(-1.05, 1.05)
        ax3.set_xticks([-1, 0, 1])
        ax3.set_xticklabels(["−1", "0", "1"])
        ax3.set_xticks([-0.5, 0.5], minor=True)
        ax3.tick_params(which="minor", length=1.5)
        ax3.set_ylim(len(clin) - 0.5, -0.5)               # first variable at the top
        ax3.grid(axis="x", which="both", color=T["bar_grid"], lw=0.4, zorder=0)
        ax3.set_facecolor("none")
        for spine in ax3.spines.values():
            spine.set_color(T["spine"])
            spine.set_linewidth(0.6)
        ax3.tick_params(axis="x", labelsize=FIG1_TICK_FONT, length=2.5, pad=1.5)
        ax3.tick_params(axis="y", labelsize=8, length=2.5, pad=1.5)
        ax3.set_xlabel("Clinical loading (r)", fontsize=8, labelpad=2)
        if i == 0:
            ax3.set_yticks(ypos)
            ax3.set_yticklabels([var_label(v) for v in clin], fontsize=8)
        else:
            ax3.tick_params(labelleft=False)
        bar_axes.append(ax3)

    # shared colour bar (absolute scale): one horizontal bar centred under the maps
    if topo_axes and scale != "permap":
        sm = plt.cm.ScalarMappable(norm=TOPO_NORM, cmap=TOPO_CMAP)
        sm.set_array([])
        cw = min(2.6, W * 0.4)
        cax = fig.add_axes(box((W - cw) / 2, y_cbar + 0.08, cw, 0.08))
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[-1, -0.5, 0, 0.5, 1])
        cb.ax.set_xticklabels(["−1", "−0.5", "0", "0.5", "1"])
        cb.ax.tick_params(labelsize=FIG1_TICK_FONT, length=2, pad=1.5)
        cb.outline.set_linewidth(0.5)
        cb.set_label("Canonical loading (r)", fontsize=8, labelpad=1)

    # The scatter row shares one y axis: a single (two-line) title on the leftmost panel.
    scatter_axes[0].set_ylabel(r"$\bf{Mental\ Health}$ canonical score" + "\n(z, cross-validated)",
                               fontsize=8, labelpad=2)
    bar_axes[0].tick_params(labelleft=True)

    x_mid = (xs_left[0] + xs_left[-1] + pw) / 2 / W
    # key for the scatter panels, one line above the scatter row
    key_handles = [Line2D([0], [0], color=T["ellipse"], ls="--", lw=1.0, label="95% data ellipse"),
                   Patch(facecolor=T["ci"], label="95% confidence band of the fitted line"),
                   Line2D([0], [0], color=T["reg"], lw=REG_LINE_WIDTH, label="Least-squares line (slope = CV r)")]
    fig.legend(handles=key_handles, loc="upper center", ncol=3, fontsize=8, frameon=False,
               bbox_to_anchor=(x_mid, 1 - y_key / H), columnspacing=1.2, handlelength=1.8, handletextpad=0.4,
               borderaxespad=0, borderpad=0)
    # diagnosis legend under the scatter row
    fig.legend(handles=dx_handles, loc="upper center", ncol=dx_ncol, bbox_to_anchor=(x_mid, 1 - y_leg / H), **dx_kw)
    fig.suptitle(sup, fontsize=9, y=1 - y_sup / H, va="top")
    # hatching key under the bar row, only when a model is hatched (wrapped to the page width)
    if ns_models:
        with plt.rc_context({"hatch.linewidth": 0.6}):
            note = _wrap(f"Cross-validated r not significant (nested permutation p ≥ {SIG_ALPHA:g}; "
                         + "; ".join(ns_models) + "): loadings not interpretable", 105)
            ns_patch = Patch(facecolor="#e5e7eb", edgecolor="#6b7280", hatch=NS_HATCH, lw=0.5, label=note)
            fig.legend(handles=[ns_patch], loc="upper center", fontsize=8, frameon=False,
                       bbox_to_anchor=(x_mid, 1 - (y_bar + bar_h + 0.40) / H), handlelength=2.0,
                       handleheight=1.2, borderaxespad=0, borderpad=0)
    for ext in ("png", "svg"):
        stem = "fig1_topography_and_variates" + ("_permap" if scale == "permap" else "")
        kw = dict(transparent=True) if T["bg"] is None else dict(facecolor=T["bg"])
        fig.savefig(os.path.join(out, f"{stem}.{ext}"), bbox_inches="tight", pad_inches=0.03, **kw)
    plt.close(fig)


# Clinical-loading bars of a model whose cross-validated r is not significant are drawn paler and
# hatched (Figures 1 and 2): such a model's solution is unstable, so its loadings are not interpretable.
# The test is the nested-CV permutation p (non-nested if nested CV was off) at RCCA_SIG_ALPHA.
SIG_ALPHA = float(_env("RCCA_SIG_ALPHA", "0.05"))
NS_HATCH = "//////"


def cv_significance(summary):
    """(p, significant) for a model's cross-validated r."""
    p = summary.get("cv_nested_permutation_p", np.nan)
    if not np.isfinite(p):
        p = summary.get("cv_permutation_p", np.nan)
    return float(p), bool(np.isfinite(p) and p < SIG_ALPHA)


def _paler(color, amount=0.5, towards=(1.0, 1.0, 1.0)):
    c = np.array(to_rgb(color))
    return tuple(c + (np.asarray(towards, float) - c) * amount)


def hatch_overlay(ax, y, vals, height, color, zorder=2.5):
    """Thin diagonal hatching over existing bars, in `color` (no outline of its own)."""
    with plt.rc_context({"hatch.linewidth": 0.6}):
        ax.barh(y, vals, height=height, facecolor="none", edgecolor=color, lw=0, hatch=NS_HATCH,
                zorder=zorder)


def _errbars(ax, x, y, lo, hi, color, horizontal=False, **kw):
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return
    lw = kw.get("lw", 1.0)
    pe = None
    if kw.get("halo"):                       # thin outline so the line shows on dark bars too
        import matplotlib.patheffects as path_effects
        pe = [path_effects.Stroke(linewidth=lw + 1.4, foreground=kw["halo"]), path_effects.Normal()]
    xs, ys = ([lo, hi], [y, y]) if horizontal else ([x, x], [lo, hi])
    ax.plot(xs, ys, color=color, lw=lw, zorder=kw.get("zorder", 3), path_effects=pe)


def figure_clinical(res, out, title):
    models = [m for m in MODEL_ORDER if m in res]
    clin = res[models[0]]["loadings"].query("block == 'Clinical'")["variable"].tolist()
    q, n = len(clin), len(models)
    W = FIG_WIDTH_IN
    fig, ax = plt.subplots(figsize=(W, 0.15 * q * n + 2.3))
    height = 0.8 / n
    for i, m in enumerate(models):
        L = res[m]["loadings"].query("block == 'Clinical'").set_index("variable")
        y = np.arange(q) - 0.4 + height * (i + 0.5)
        vals = L.loc[clin, "loading"].to_numpy(float)
        p_cv, sig = cv_significance(res[m]["summary"])
        label = MODELS[m]["label"] + (" (primary)" if m == PRIMARY_MODEL else "")
        if not sig:
            label += f"  (CV r n.s., p = {p_cv:.2f})"
        with plt.rc_context({"hatch.linewidth": 0.6}):
            ax.barh(y, vals, height=height * 0.92, color=MODELS[m]["color"] if sig else _paler(MODELS[m]["color"], 0.55),
                    alpha=0.88, label=label, zorder=2, hatch=None if sig else NS_HATCH,
                    edgecolor="none" if sig else MODELS[m]["color"], lw=0)
        for yy, (_, row) in zip(y, L.loc[clin].iterrows()):
            _errbars(ax, None, yy, row.ci_low, row.ci_high, "#111827", horizontal=True, lw=0.8)
    ax.set_yticks(np.arange(q))
    ax.set_yticklabels([var_label(v) for v in clin], fontsize=8.5)
    ax.tick_params(labelsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color="#374151", lw=0.8)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("Canonical loading (r)  ·  bars: full sample, lines: out-of-bag bootstrap 95% CI", fontsize=8.5)
    ax.grid(axis="x", color="#d7dce3", lw=0.4)
    ax.set_axisbelow(True)
    for i in range(1, q):
        ax.axhline(i - 0.5, color="#eceff3", lw=0.6, zorder=0)
    with plt.rc_context({"hatch.linewidth": 0.6}):
        ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2,
                  columnspacing=1.0, handlelength=1.6, handletextpad=0.4)
    if not all(cv_significance(res[m]["summary"])[1] for m in models):
        fig.canvas.draw()
        leg_box = ax.get_legend().get_window_extent(fig.canvas.get_renderer()).transformed(ax.transAxes.inverted())
        with plt.rc_context({"hatch.linewidth": 0.6}):
            ns_patch = Patch(facecolor="#e5e7eb", edgecolor="#6b7280", hatch=NS_HATCH, lw=0.5,
                             label=f"Hatched: cross-validated r not significant (nested permutation p ≥ {SIG_ALPHA:g});\n"
                                   "loadings not interpretable")
            ax.add_artist(ax.get_legend())
            ax.legend(handles=[ns_patch], fontsize=8, frameon=False, loc="upper center",
                      bbox_to_anchor=(0.5, leg_box.y0 - 0.01), handlelength=2.2, handleheight=1.3)
    clin_names = next(iter(res.values()))["loadings"].query("block == 'Clinical'")["variable"].astype(str).tolist()
    ax.set_title(title + "\n" + _wrap(f"Clinical loadings (variate oriented so {orientation_label(clin_names)})", 100),
                 fontsize=9)
    fig.subplots_adjust(left=0.16, right=0.98)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out, f"fig2_clinical_loadings.{ext}"), dpi=FIG_DPI,
                    bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def _boot_weighted_mean(boot_eeg, names, chans, weights):
    idx = [list(names).index(c) for c in chans if c in names]
    if not idx:
        return np.full(len(boot_eeg), np.nan)
    B = boot_eeg[:, idx]
    w = np.array([weights.get(electrode_number(names[i]), 1.0) for i in idx])
    W = np.where(np.isfinite(B), w, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nansum(np.nan_to_num(B) * W, 1) / W.sum(1)


def figure_eeg(res, maps, region_cols, out, title):
    models = [m for m in MODEL_ORDER if m in res]
    regions = [r for r in (maps.regions or region_cols)]
    has_ch = "CHANNELS" in res
    W = FIG_WIDTH_IN
    # Panel A on top (legend underneath); panel B, the all-channels model, split over two rows of
    # region groups so the 96 channel numbers stay legible at print width.
    fig = plt.figure(figsize=(W, 8.4 if has_ch else 4.4))
    if has_ch:
        gs0 = GridSpec(2, 1, figure=fig, height_ratios=[1.2, 2.0], hspace=0.62)
        gsB = gs0[1].subgridspec(2, 1, hspace=0.42)
        ax = fig.add_subplot(gs0[0])
    else:
        ax = fig.add_subplot(GridSpec(1, 1, figure=fig)[0])

    groups = ["level"] + regions
    offs = dict(zip(models, np.linspace(-0.3, 0.3, len(models)) if len(models) > 1 else [0.0]))
    for gi in range(len(groups)):
        if gi % 2 == 1:
            ax.axvspan(gi - 0.5, gi + 0.5, color="#f3f5f8", zorder=0)

    ch_weights = maps.weights
    ch_by_region = {}
    if has_ch:
        names = list(res["CHANNELS"]["boot"]["eeg_names"])
        for c in names:
            reg = maps.membership.get(electrode_number(c), "unassigned")
            ch_by_region.setdefault(reg, []).append(c)

    def boot_ci(arr):
        arr = arr[np.isfinite(arr)]
        return (np.percentile(arr, 2.5), np.percentile(arr, 97.5)) if len(arr) > 10 else (np.nan, np.nan)

    rng = np.random.default_rng(7)
    for m in models:
        L = res[m]["loadings"]
        eeg = L[L.block == "EEG"].set_index("variable")
        col, mk = MODELS[m]["color"], MODELS[m]["marker"]
        o = offs[m]
        if m == "GLOBAL":
            row = eeg.loc["global_entropy"]
            _errbars(ax, o, None, row.ci_low, row.ci_high, col)
            ax.scatter(o, row.loading, marker=mk, s=34, color=col, edgecolor="white", lw=0.5, zorder=5)
        else:
            row = L[L.block == "Level_crossloading"].iloc[0]
            _errbars(ax, o, None, row.ci_low, row.ci_high, col, lw=0.8)
            ax.scatter(o, row.loading, marker=mk, s=30, facecolor="white", edgecolor=col, lw=1.1, zorder=5)
        for gi, reg in enumerate(regions, start=1):
            x = gi + o
            if m in ("REGIONS", "REGION_SD"):
                var = reg + {"REGIONS": "", "REGION_SD": "_sd"}[m]
                if var in eeg.index:
                    row = eeg.loc[var]
                    _errbars(ax, x, None, row.ci_low, row.ci_high, col)
                    ax.scatter(x, row.loading, marker=mk, s=34, color=col, edgecolor="white", lw=0.5, zorder=5)
            elif m == "CHANNELS":
                chans = [c for c in ch_by_region.get(reg, []) if c in eeg.index]
                if not chans:
                    continue
                v = eeg.loc[chans, "loading"].to_numpy(float)
                jit = rng.uniform(-0.055, 0.055, len(v))
                ax.scatter(x + jit, v, s=5, color=maps.region_colors.get(reg, "#94a3b8"), alpha=0.55,
                           lw=0, zorder=3)
                w = np.array([ch_weights.get(electrode_number(c), 1.0) for c in chans])
                ok = np.isfinite(v)
                wmean = np.sum(v[ok] * w[ok]) / np.sum(w[ok]) if ok.any() else np.nan
                lo, hi = boot_ci(_boot_weighted_mean(res[m]["boot"]["eeg"], res[m]["boot"]["eeg_names"],
                                                     chans, ch_weights))
                _errbars(ax, x, None, lo, hi, col)
                ax.scatter(x, wmean, marker="D", s=26, color=col, edgecolor="white", lw=0.5, zorder=5)
                ax.scatter(x, np.nanmean(v), marker="_", s=90, color=col, lw=1.3, zorder=5)
    ax.axhline(0, color="#374151", lw=0.8)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(["Level\n(global entropy)"] + [_wrap(region_label(r), 14) for r in regions], fontsize=8)
    for t, reg in zip(ax.get_xticklabels()[1:], regions):
        t.set_color(maps.region_colors.get(reg, "#111827"))
        t.set_fontweight("bold")
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("Canonical loading (r)", fontsize=8)
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.tick_params(labelsize=8, length=2.5, pad=1.5)
    ax.grid(axis="y", color="#d7dce3", lw=0.4)
    ax.set_axisbelow(True)
    handles = [Line2D([0], [0], marker=MODELS[m]["marker"], color="none", markerfacecolor=MODELS[m]["color"],
                      markeredgecolor="white", markersize=6,
                      label=MODELS[m]["label"] + (" (primary)" if m == PRIMARY_MODEL else "")) for m in models]
    handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#475569",
                          markersize=5.5, label="Level cross-loading: r(global entropy, model's EEG variate)"))
    if has_ch:
        handles += [Line2D([0], [0], marker="o", color="none", markerfacecolor="#94a3b8", alpha=0.6,
                           markersize=3.5, label="Individual channels (colour = region)"),
                    Line2D([0], [0], marker="_", color=MODELS["CHANNELS"]["color"], lw=0, markersize=9,
                           label="Channel mean (unweighted)")]
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2),
              ncol=2, columnspacing=1.0, handletextpad=0.3, labelspacing=0.3, borderaxespad=0)
    ax.set_title(_wrap("A. EEG loadings by region. Channel diamonds = stability-weighted mean of the region's "
                       "channel loadings (as the regional means were built); lines = out-of-bag bootstrap 95% CI",
                       118), fontsize=8.5, loc="left")

    if has_ch:
        L = res["CHANNELS"]["loadings"]
        eeg = L[L.block == "EEG"].set_index("variable")
        order = [r for r in regions if r in ch_by_region] + [r for r in ch_by_region if r not in regions]
        reg_L = res["REGIONS"]["loadings"].query("block == 'EEG'").set_index("variable") if "REGIONS" in res else None
        sd_L = (res["REGION_SD"]["loadings"].query("block == 'EEG'").set_index("variable")
                if "REGION_SD" in res else None)
        # split the region groups (in order) over two rows, as evenly as possible by channel count
        sizes = [len(ch_by_region[r]) + 2 for r in order]
        cut = min(range(1, len(order)) if len(order) > 1 else [1],
                  key=lambda k: max(sum(sizes[:k]), sum(sizes[k:])))
        rows = [order[:cut], order[cut:]] if len(order) > 1 else [order]
        span = max(sum(sizes[:cut]), sum(sizes[cut:])) - 1
        ax2 = None
        for ri, row_regions in enumerate(rows):
            ax2 = fig.add_subplot(gsB[ri], sharey=ax2)
            x, ticks, labels = 0.0, [], []
            for reg in row_regions:
                chans = sorted(ch_by_region[reg], key=lambda c: int(electrode_number(c) or 10 ** 6))
                start = x
                rc = maps.region_colors.get(reg, "#94a3b8")
                for c in chans:
                    row = eeg.loc[c]
                    rel = maps.rel_weight.get(electrode_number(c), 1.0)
                    _errbars(ax2, x, None, row.ci_low, row.ci_high, "#cbd2db", lw=0.7, zorder=2)
                    ax2.plot([x, x], [0, row.loading], color=rc, lw=0.8, alpha=0.35 + 0.65 * rel, zorder=3)
                    ax2.scatter(x, row.loading, s=7, color=rc, alpha=0.35 + 0.65 * rel, lw=0, zorder=4)
                    ticks.append(x)
                    labels.append(electrode_number(c) or c)
                    x += 1
                end = x - 1
                ax2.axvspan(start - 0.5, end + 0.5, color=rc, alpha=0.06, zorder=0)
                v = eeg.loc[chans, "loading"].to_numpy(float)
                w = np.array([ch_weights.get(electrode_number(c), 1.0) for c in chans])
                ok = np.isfinite(v)
                if ok.any():
                    ax2.plot([start - 0.4, end + 0.4], [np.sum(v[ok] * w[ok]) / np.sum(w[ok])] * 2, color=rc,
                             lw=1.8, zorder=5)
                if reg_L is not None and reg in reg_L.index:
                    ax2.plot([start - 0.4, end + 0.4], [reg_L.loc[reg, "loading"]] * 2,
                             color=MODELS["REGIONS"]["color"], lw=1.1, ls="--", zorder=5)
                if sd_L is not None and f"{reg}_sd" in sd_L.index:
                    ax2.plot([start - 0.4, end + 0.4], [sd_L.loc[f"{reg}_sd", "loading"]] * 2,
                             color=MODELS["REGION_SD"]["color"], lw=1.1, ls="-.", zorder=5)
                ax2.text((start + end) / 2, 1.01, region_label(reg) if reg != "unassigned" else "Not clustered",
                         transform=ax2.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color=rc,
                         fontweight="bold", clip_on=False)
                x += 2
            ax2.axhline(0, color="#374151", lw=0.7)
            ax2.set_xticks(ticks)
            ax2.set_xticklabels(labels, fontsize=8, rotation=90)
            ax2.tick_params(axis="x", length=1.5, pad=1)
            ax2.tick_params(axis="y", labelsize=8, length=2.5, pad=1.5)
            ax2.set_xlim(-1, span)                     # same channel spacing in both rows
            ax2.set_ylim(-1.05, 1.05)
            ax2.set_yticks([-1, -0.5, 0, 0.5, 1])
            ax2.set_ylabel("Canonical loading (r)", fontsize=8)
            ax2.grid(axis="y", color="#d7dce3", lw=0.4)
            ax2.set_axisbelow(True)
            if ri == 0:
                ax2.set_title(_wrap("B. All-channels model, channels grouped by cluster region "
                                    "(paler = lower stability weight)", 118), fontsize=8.5, loc="left", pad=14)
        ax2.set_xlabel("Channel (grouped by cluster region)", fontsize=8)
        h2 = [Line2D([0], [0], color="#475569", lw=1.8, label="Channels model: weighted mean of region's channels"),
              Line2D([0], [0], color=MODELS["REGIONS"]["color"], lw=1.1, ls="--", label="Regions model loading"),
              Line2D([0], [0], color="#cbd2db", lw=1.5, label="Out-of-bag bootstrap 95% CI (channel)")]
        if sd_L is not None:
            h2.insert(2, Line2D([0], [0], color=MODELS["REGION_SD"]["color"], lw=1.1, ls="-.",
                                label="Regional SD model loading"))
        ax2.legend(handles=h2, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3),
                   ncol=2, columnspacing=1.0, handlelength=2.0, handletextpad=0.4, labelspacing=0.3,
                   borderaxespad=0)
    fig.suptitle(title, fontsize=9, y=0.995)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.93 if has_ch else 0.85, bottom=0.08 if has_ch else 0.3)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out, f"fig3_eeg_loadings.{ext}"), dpi=FIG_DPI,
                    bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# Full score range of each survey total, used as the y limits in sample_clinical_demographics.
SCORE_RANGES = {"dars_total": (17, 85), "pvss_total": (9, 189), "ami_total": (0, 72),
                "who5_total": (0, 25), "wsas_total": (0, 40)}


def _dx_pie_label(c):
    if c == "unknown":
        return "Unknown (not recorded)"
    name = diag_name(c)
    return f"{name} ({c})" if name != c else c


def figure_sample(clinical_set, exclusion, out):
    """sample_clinical_demographics: everyone with usable EEG after this exclusion set (the sample the
    regions were clustered on), whether or not they entered the rCCA models.
    Row 1: a, diagnoses (pie, colours as in Figure 1; unknown = not recorded); b, sex assigned at birth, with c, a 5-year-bin age histogram beneath it.
    Row 2: d, the survey totals in their original scoring (not sign-reversed), one panel per survey on
    the instrument's full score range: half-violin (distribution) + box (median, interquartile range,
    whiskers to 1.5 IQR) + every participant with that survey.
    Also writes sample_clinical_demographics.csv (counts, and per score n / mean / SD / median / IQR / range)."""
    ds = Dataset(clinical_set, exclusion, verbose=False)
    d = ds.eeg_sample
    n = len(d)
    W = FIG_WIDTH_IN
    rows = []

    # ---- diagnoses ----
    codes = d[DIAG_COL].astype("string").fillna("unknown").map(_norm_code)
    codes = codes.where(~codes.str.lower().isin(["unknown", "nan", "na", "none"]), "unknown")
    counts = codes.value_counts()
    order = {k: i for i, k in enumerate(DIAG_STYLE)}
    dx = sorted(counts.index, key=lambda c: (order.get(c, len(order)), c))
    dx_col = [DIAG_STYLE.get(c, DIAG_STYLE["unknown"])[0] for c in dx]
    for c in dx:
        k = int(counts[c])
        rows.append(dict(section="diagnosis", category=_dx_pie_label(c), n=k, percent=round(100 * k / n, 1)))
    # ---- sex ----
    sx = d[SEX_COL].map(lambda v: SEX_LABELS.get(int(v), str(v)) if pd.notna(v) else "Not recorded")
    sx_counts = sx.value_counts()
    sx_order = [SEX_LABELS[k] for k in sorted(SEX_LABELS) if SEX_LABELS[k] in sx_counts.index]
    sx_order += [c for c in sx_counts.index if c not in sx_order]
    for c in sx_order:
        rows.append(dict(section="sex assigned at birth", category=c, n=int(sx_counts[c]),
                         percent=round(100 * sx_counts[c] / n, 1)))
    age = d[AGE_COL].astype(float)
    rows.append(dict(section="age", category="years", n=int(age.notna().sum()), mean=age.mean(), sd=age.std(),
                     median=age.median(), min=age.min(), max=age.max()))

    # ---- clinical scores, original direction ----
    clin = []
    for c in ds.raw_score_cols:                            # raw totals, the instrument's own scoring
        v = d[c].astype(float).dropna().to_numpy()
        worse = c.startswith(("ami_", "wsas_"))            # apathy, functional impairment
        clin.append((c, LABELS.get(c, c), v, "higher = worse" if worse else "higher = better"))
        q1, med, q3 = np.percentile(v, [25, 50, 75]) if len(v) else (np.nan,) * 3
        rows.append(dict(section="survey total (original scoring)", category=LABELS.get(c, c), n=len(v),
                         mean=v.mean() if len(v) else np.nan, sd=v.std(ddof=1) if len(v) > 1 else np.nan,
                         median=med, q1=q1, q3=q3, min=v.min() if len(v) else np.nan,
                         max=v.max() if len(v) else np.nan, direction="higher = worse" if worse else "higher = better"))
    write_table(pd.DataFrame(rows).round(2), out, "sample_clinical_demographics", always=True)

    # ---- layout (inches, top down) ----
    per_row = min(5, len(clin))
    n_rows_c = int(np.ceil(len(clin) / per_row))
    fig = plt.figure(figsize=(W, 1.0))
    fig.canvas.draw()
    sex_d, R = 1.85, 0.8                         # sex pie diameter; diagnosis pie radius (inches)
    gap_lab = 0.28                               # pie edge to the start of a label

    # Diagnosis labels sit beside the pie, joined to their slice by a line. Labels wrap to fit the
    # space left of the sex pie.
    fr = np.array([counts[c] for c in dx], float) / n
    mids = 90 - 360 * (np.cumsum(fr) - fr / 2)  # clockwise from 12 o'clock, as drawn
    right = np.cos(np.deg2rad(mids)) >= 0
    full = [_dx_pie_label(c) for c in dx]
    widths = (60, 48, 40, 34, 30, 26, 22, 18)
    side_opts = {}                               # per side: wrap width -> (labels, sizes, widest)
    for side in (True, False):
        for w_ in widths:
            labs_s = {i: _wrap_dx(full[i], w_) for i in range(len(dx)) if right[i] == side}
            sz_s = {i: _text_size_in(fig, t, 8) for i, t in labs_s.items()}
            side_opts[(side, w_)] = (labs_s, sz_s, max([v[0] for v in sz_s.values()] or [0.0]))
    best = None                                  # widest wrapping (fewest lines) that fits
    for wl in widths:
        for wr in widths:
            lw_, rw_ = side_opts[(False, wl)][2], side_opts[(True, wr)][2]
            if 0.05 + lw_ + 2 * (gap_lab + R) + rw_ + 0.3 + sex_d <= W - 0.12:
                n_lines = sum(t.count("\n") for t in {**side_opts[(False, wl)][0],
                                                      **side_opts[(True, wr)][0]}.values())
                if best is None or n_lines < best[0]:
                    best = (n_lines, wl, wr)
    wl, wr = (best[1], best[2]) if best else (widths[-1], widths[-1])
    labs_d = {**side_opts[(False, wl)][0], **side_opts[(True, wr)][0]}
    size_d = {**side_opts[(False, wl)][1], **side_opts[(True, wr)][1]}
    labs = [labs_d[i] for i in range(len(dx))]
    sizes = [size_d[i] for i in range(len(dx))]
    cx = 0.05 + side_opts[(False, wl)][2] + gap_lab + R

    def spread(idx, cy):
        """Label centres (inches) near each slice's height, pushed apart so labels never overlap."""
        if not idx:
            return {}
        hs = {i: sizes[i][1] + 0.05 for i in idx}
        want = {i: cy + 1.18 * R * np.sin(np.deg2rad(mids[i])) for i in idx}
        order_ = sorted(idx, key=lambda i: -want[i])
        pos = {}
        for j, i in enumerate(order_):
            pos[i] = want[i] if j == 0 else min(want[i], pos[order_[j - 1]] - (hs[order_[j - 1]] + hs[i]) / 2)
        low = min(pos[i] - hs[i] / 2 for i in idx)       # keep inside the row: shift up if needed
        if low < 0.02:
            for i in idx:
                pos[i] += 0.02 - low
        return pos

    idx_r = [i for i in range(len(dx)) if right[i]]
    idx_l = [i for i in range(len(dx)) if not right[i]]
    tot_h = max(sum(sizes[i][1] + 0.05 for i in grp) for grp in (idx_r, idx_l) if grp)
    row1_h = max(2 * R * 1.3, tot_h + 0.1, sex_d)
    cy = row1_h / 2
    pos = {**spread(idx_r, cy), **spread(idx_l, cy)}
    row1_h = max(row1_h, max(pos[i] + sizes[i][1] / 2 for i in pos) + 0.02)

    top = 0.42
    panel_h, row_gap = 1.75, 0.75
    H = top + row1_h + 0.7 + n_rows_c * (panel_h + row_gap) - 0.3
    fig.set_size_inches(W, H)

    def box(x, ytop, w, h):
        return [x / W, 1 - (ytop + h) / H, w / W, h / H]

    wedge_kw = dict(edgecolor="white", linewidth=0.8)
    # Diagnoses: an axes in inch units over the label area, pie at (cx, cy)
    wa = W - sex_d - 0.35
    axA = fig.add_axes(box(0.0, top, wa, row1_h))
    axA.pie([counts[c] for c in dx], colors=dx_col, startangle=90, counterclock=False, wedgeprops=wedge_kw,
            center=(cx, cy), radius=R, frame=False)
    axA.set_xlim(0, wa)
    axA.set_ylim(0, row1_h)
    axA.set_aspect("equal")
    axA.axis("off")
    for i, c in enumerate(dx):
        a_ = np.deg2rad(mids[i])
        x0, y0 = cx + R * np.cos(a_), cy + R * np.sin(a_)                  # on the slice's edge
        x1, y1 = cx + 1.08 * R * np.cos(a_), cy + 1.08 * R * np.sin(a_)    # just outside
        xt = cx + (R + gap_lab) * (1 if right[i] else -1)
        yt = pos[i]
        axA.plot([x0, x1, xt - 0.04 * (1 if right[i] else -1)], [y0, y1, yt], color="#6b7280", lw=0.6,
                 solid_capstyle="round", clip_on=False)
        axA.text(xt, yt, labs[i], ha="left" if right[i] else "right", va="center", fontsize=8,
                 linespacing=1.15)
    # Sex
    sx_cols = ["#475569", "#b6bfcc", "#e5e7eb", "#94a3b8"][:len(sx_order)]
    xB = W - sex_d - 0.1
    pie_d = 1.2                                          # sex pie is smaller so the age histogram fits beneath it
    pie_x = xB + (sex_d - pie_d) / 2
    axB = fig.add_axes(box(pie_x, top, pie_d, pie_d))
    wedges, _ = axB.pie([sx_counts[c] for c in sx_order], colors=sx_cols, startangle=90, counterclock=False,
                        wedgeprops=wedge_kw, radius=1.0)
    for w_, c, colr in zip(wedges, sx_order, sx_cols):
        ang = np.deg2rad((w_.theta1 + w_.theta2) / 2)
        k = int(sx_counts[c])
        dark = np.mean(to_rgb(colr)) < 0.5
        axB.text(0.58 * np.cos(ang), 0.58 * np.sin(ang), f"{c}\n{100 * k / n:.0f}%", ha="center",
                 va="center", fontsize=7.5, color="white" if dark else "#111827")
    axB.set_xlim(-1.02, 1.02)
    axB.set_ylim(-1.02, 1.02)
    axB.set_aspect("equal")

    # c. age histogram under the sex pie (5-year bins); the rows and panels a and d keep their positions
    from matplotlib.ticker import MaxNLocator
    age_v = age.dropna().to_numpy()
    hist_top = top + pie_d + 0.2
    letter_c_y = hist_top - 0.04
    if len(age_v):
        axH = fig.add_axes(box(xB + 0.3, hist_top + 0.1, sex_d - 0.4, max(0.45, top + row1_h - hist_top - 0.1)))
        lo_b = 5 * np.floor(age_v.min() / 5)
        hi_b = 5 * np.ceil((age_v.max() + 1e-9) / 5)
        edges = np.arange(lo_b, hi_b + 5, 5)
        axH.hist(age_v, bins=edges, color="#cbd5e1", edgecolor="#64748b", linewidth=0.6)
        axH.set_xlabel("Age (years)", fontsize=8, labelpad=2)
        axH.set_ylabel("n", fontsize=8, labelpad=2)
        axH.tick_params(labelsize=7, length=2.5, pad=1.5)
        axH.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=3))
        axH.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        axH.grid(axis="y", color="#e5e7eb", lw=0.5)
        axH.set_axisbelow(True)
        for side in ("top", "right"):
            axH.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axH.spines[side].set_color("#6b7280")
            axH.spines[side].set_linewidth(0.6)

    # C. clinical scores
    yC = top + row1_h + 0.7
    left, gap = 0.5, 0.42
    pw = (W - left - 0.1 - (per_row - 1) * gap) / per_row
    rng = np.random.default_rng(11)
    for i, (c, lab, v, direction) in enumerate(clin):
        r_, k_ = divmod(i, per_row)
        ax = fig.add_axes(box(left + k_ * (pw + gap), yC + r_ * (panel_h + row_gap), pw, panel_h))
        if len(v) > 2:                                 # half-violin on the left, box in the middle, points right
            vp = ax.violinplot(v, positions=[0], widths=0.9, showextrema=False)
            for b in vp["bodies"]:
                path = b.get_paths()[0]
                path.vertices[:, 0] = np.minimum(path.vertices[:, 0], -0.02)
                b.set_facecolor("#cbd5e1")
                b.set_edgecolor("#64748b")
                b.set_linewidth(0.6)
                b.set_alpha(0.95)
        ax.boxplot(v, positions=[0.07], widths=0.1, patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor="white", edgecolor="#334155", linewidth=0.8),
                   medianprops=dict(color="#111827", linewidth=1.3),
                   whiskerprops=dict(color="#334155", linewidth=0.8), capprops=dict(color="#334155", linewidth=0.8))
        ax.scatter(0.28 + rng.uniform(-0.08, 0.08, len(v)), v, s=4, color="#475569", alpha=0.55, lw=0, zorder=3,
                   clip_on=False)
        ax.set_xlim(-0.5, 0.42)
        ax.set_xticks([])
        if c in SCORE_RANGES:                          # the survey's full score range
            lo, hi = SCORE_RANGES[c]
            if len(v) and (v.min() < lo or v.max() > hi):
                log(f"WARNING: {lab} has scores outside its range {lo}-{hi} "
                    f"(observed {v.min():g}-{v.max():g}); the axis is widened to show them.")
                lo, hi = min(lo, v.min()), max(hi, v.max())
            ax.set_ylim(lo, hi)
            span = hi - lo
            for parts in (4, 5, 6):                    # evenly spaced ticks that include both ends
                if span % parts == 0:
                    ax.set_yticks(np.linspace(lo, hi, parts + 1))
                    break
        elif len(v):
            span = (v.max() - v.min()) or 1.0
            ax.set_ylim(v.min() - 0.06 * span, v.max() + 0.06 * span)
        ax.set_title(f"{lab}\n({direction})", fontsize=8, pad=3)
        ax.set_xlabel(f"n = {len(v)}", fontsize=8, labelpad=3, color="#4b5563")
        ax.tick_params(axis="y", labelsize=8, length=2.5, pad=1.5)
        ax.grid(axis="y", color="#e5e7eb", lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#6b7280")
            ax.spines[side].set_linewidth(0.6)
        if k_ == 0:
            ax.set_ylabel("Score", fontsize=8, labelpad=2)

    # panel letters
    for letter, x_in, y_in in (("a", 0.02, top - 0.08), ("b", xB - 0.05, top - 0.08),
                              *((("c", xB - 0.05, letter_c_y),) if len(age_v) else ()), ("d", 0.02, yC - 0.42)):
        fig.text(x_in / W, 1 - y_in / H, letter, fontsize=10, fontweight="bold", ha="left", va="top")
    a_m, a_s = age.mean(), age.std()
    n_age = int(age.notna().sum())
    fig.text(0.5, 1 - 0.05 / H, f"Participants with usable EEG (clustering sample), {CONDITION} · {exclusion}\n"
             f"N = {n}; age {a_m:.1f} ± {a_s:.1f} years (range {age.min():.0f}-{age.max():.0f}"
             + (f"; n = {n_age} with age" if n_age < n else "") + ")",
             fontsize=9, ha="center", va="top")
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out, f"sample_clinical_demographics.{ext}"), dpi=FIG_DPI, bbox_inches="tight",
                    pad_inches=0.03)
    plt.close(fig)


def model_comparison(res, same_sample, out):
    """
    Paired comparisons on nested CV |r|. Because every model used the same participants, folds
    and permutation shuffles, the null distribution of (A - B) under permutation captures how
    much of a difference dimensionality and ridge selection alone produce.
      p_dimensionality_calibrated   share of permutations with (A - B)_null >= (A - B)_observed
      repeat_win_fraction           share of the CV repeats in which A beat B
    Holm correction across the comparisons that could be run.
    """
    col_obs, col_null = "cv_nested_abs_test_r", "cv_nested_abs_test_r"
    if not NESTED:
        col_obs, col_null = "cv_mean_abs_test_r", "cv_mean_abs_test_r"
    rows = []
    for a, b, q in COMPARISONS:
        if a not in res or b not in res:
            continue
        sa, sb = res[a]["summary"], res[b]["summary"]
        oa, ob = sa[col_obs], sb[col_obs]
        pa = res[a]["perm"].set_index("permutation")[col_null]
        pb = res[b]["perm"].set_index("permutation")[col_null]
        nd = (pa - pb).dropna().to_numpy()
        diff = oa - ob
        p = (np.sum(nd >= diff) + 1) / (len(nd) + 1) if len(nd) else np.nan
        fa, fb = res[a]["folds"], res[b]["folds"]
        fcol = "test_r_nested" if NESTED else "test_r_selected_lambda"
        ra, rb = fa.groupby("repeat")[fcol].mean(), fb.groupby("repeat")[fcol].mean()
        win = float(np.mean((ra - rb).dropna() > 0)) if len(ra) else np.nan
        rows.append(dict(model_A=a, model_B=b, question=q, cv_r_A=oa, cv_r_B=ob, difference=diff,
                         excess_over_null_A=oa - pa.mean(), excess_over_null_B=ob - pb.mean(),
                         excess_difference=(oa - pa.mean()) - (ob - pb.mean()),
                         null_difference_mean=float(np.mean(nd)) if len(nd) else np.nan,
                         null_difference_p95=float(np.percentile(nd, 95)) if len(nd) else np.nan,
                         p_dimensionality_calibrated=p, repeat_win_fraction=win,
                         n_shared_permutations=len(nd), same_sample=same_sample))
    tab = pd.DataFrame(rows)
    if len(tab):
        # Holm correction across the comparisons.
        ps = tab["p_dimensionality_calibrated"].to_numpy(float)
        order = np.argsort(ps)
        m = len(ps)
        holm = np.empty(m)
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, (m - rank) * ps[i])
            holm[i] = min(1.0, running)
        tab["p_holm"] = holm
    write_table(tab, out, "model_comparison", always=True)
    if len(tab):
        log("\nMODEL COMPARISON (nested CV |r|)")
        log(tab[["model_A", "model_B", "cv_r_A", "cv_r_B", "difference", "excess_difference",
                 "p_dimensionality_calibrated", "p_holm", "repeat_win_fraction"]].round(4).to_string(index=False))
    return tab


def combine_leave_one_out(clinical_set, exclusion, models):
    """leave_one_clinical_out_all_models.csv in the clinical-set folder: one row per left-out variable,
    the held-out r of each EEG model side by side, then each model's change from the full set."""
    parts = []
    for m in models:
        f = os.path.join(out_dir_for(clinical_set, exclusion, m), "leave_one_clinical_out.csv")
        if os.path.isfile(f):
            parts.append(pd.read_csv(f))
    if not parts:
        return
    t = pd.concat(parts, ignore_index=True)
    order = list(dict.fromkeys(t["left_out"]))
    wide = t.pivot(index="left_out", columns="model", values="held_out_r")
    change = t.pivot(index="left_out", columns="model", values="change_vs_all").add_prefix("change_")
    cols = [m for m in models if m in wide.columns]
    table = wide[cols].add_prefix("held_out_r_").join(change[[f"change_{m}" for m in cols]]).reindex(order)
    path = os.path.join(os.path.dirname(out_dir_for(clinical_set, exclusion)), "leave_one_clinical_out_all_models.csv")
    table.reset_index().round(4).to_csv(path, index=False)
    log(f"Leave-one-clinical-variable-out, all models: {path}")


def figure_covariate_influence(clinical_set, exclusion, models, out, title):
    """covariate_influence_all_models.csv (clinical-set folder) and fig4_covariate_influence:
    a, the change in held-out r when each covariate is left out of the adjustment (bars = EEG models,
    whiskers = SD across CV repeats); b, how similar the clinical loadings stay without it."""
    parts = []
    for m in models:
        f = os.path.join(out_dir_for(clinical_set, exclusion, m), "covariate_influence.csv")
        if os.path.isfile(f):
            parts.append(pd.read_csv(f))
    if not parts:
        return
    t = pd.concat(parts, ignore_index=True)
    t.round(4).to_csv(os.path.join(os.path.dirname(out_dir_for(clinical_set, exclusion)),
                                   "covariate_influence_all_models.csv"), index=False)
    if FIGURE_SET == "minimal":
        return
    d = t[t["left_out"] != "none (full adjustment)"]
    covs = list(dict.fromkeys(d["left_out"]))
    ms = [m for m in models if m in set(d["model"])]
    if not covs or not ms:
        return
    with plt.rc_context(THEME["rc"]):
        W = FIG_WIDTH_IN
        H = 0.6 + 0.32 * len(covs) * max(1.0, len(ms) / 3) + 1.3
        fig, (axa, axb) = plt.subplots(1, 2, figsize=(W, H), gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.1))
        fig.subplots_adjust(left=0.2, right=0.98)
        bh = 0.8 / len(ms)
        for i, m in enumerate(ms):
            dm = d[d["model"] == m].set_index("left_out").reindex(covs)
            y = np.arange(len(covs)) - 0.4 + bh * (i + 0.5)
            col = MODELS.get(m, {}).get("color", "#64748b")
            lab = MODELS.get(m, {}).get("label", m) + (" (primary)" if m == PRIMARY_MODEL else "")
            axa.barh(y, dm["change_vs_full"], height=bh * 0.9, color=col, alpha=0.88, label=lab, zorder=2)
            axa.errorbar(dm["change_vs_full"], y, xerr=dm["change_sd_repeats"], fmt="none", ecolor="#1f2937",
                         elinewidth=0.7, capsize=1.5, zorder=3)
            axb.barh(y, dm["clinical_loading_similarity"], height=bh * 0.9, color=col, alpha=0.88, zorder=2)
        for ax in (axa, axb):
            ax.set_yticks(np.arange(len(covs)))
            ax.set_ylim(len(covs) - 0.5, -0.5)
            ax.tick_params(labelsize=FIG1_TICK_FONT, length=2.5, pad=1.5)
            ax.grid(axis="x", color="#e5e7eb", lw=0.5, zorder=0)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for i in range(1, len(covs)):
                ax.axhline(i - 0.5, color="#eef0f3", lw=0.6, zorder=0)
        short = {"age (with age² and age × sex)": "Age (+ age², age × sex)",
                 "sex (with age × sex)": "Sex (+ age × sex)", "age²": "Age²", "age × sex": "Age × sex",
                 "diagnosis": "Diagnosis"}
        axa.set_yticklabels([short.get(c, c) for c in covs], fontsize=8)
        axb.set_yticklabels([])
        axa.axvline(0, color="#374151", lw=0.8, zorder=1)
        lim = max(0.02, float(np.nanmax(np.abs(d["change_vs_full"]) + d["change_sd_repeats"].fillna(0))) * 1.15)
        axa.set_xlim(-lim, lim)
        from matplotlib.ticker import MaxNLocator
        axa.xaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
        axa.set_xlim(-lim, lim)
        axa.set_xlabel("Change in held-out r when left out of the adjustment", fontsize=8)
        axa.text(0.99, 1.01, "stronger without it →", transform=axa.transAxes, ha="right", va="bottom",
                 fontsize=7, color="#4b5563")
        axa.text(0.08, 1.01, "← weaker without it", transform=axa.transAxes, ha="left", va="bottom",
                 fontsize=7, color="#4b5563")
        smin = float(np.nanmin(d["clinical_loading_similarity"])) if d["clinical_loading_similarity"].notna().any() else 0.0
        axb.set_xlim(max(0.0, min(0.9, np.floor((smin - 0.02) * 20) / 20)), 1.005)
        axb.set_xlabel("Clinical loading similarity |r|\n(1 = same pattern; axis zoomed)", fontsize=8)
        axa.set_title("a", loc="left", fontsize=10, fontweight="bold")
        axb.set_title("b", loc="left", fontsize=10, fontweight="bold")
        full = t[t["left_out"] == "none (full adjustment)"].set_index("model")["held_out_r"]
        ref = "; ".join(f"{MODELS.get(m, {}).get('short', m)} {full[m]:.2f}" for m in ms if m in full.index)
        fig.legend(*axa.get_legend_handles_labels(), loc="upper center", ncol=min(4, len(ms)), fontsize=8,
                   frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=1.2, columnspacing=1.0)
        note = analysis_note()
        fig.suptitle(f"{title}\nEach covariate left out of the adjustment in turn\n"
                     f"Held-out r with full adjustment: {ref}" + (f"\n{_wrap(note, 105)}" if note else ""),
                     fontsize=8.5, y=1.0, va="bottom")
        for ext in ("png", "svg"):
            fig.savefig(os.path.join(out, f"fig4_covariate_influence.{ext}"), dpi=FIG_DPI, bbox_inches="tight",
                        pad_inches=0.03)
        plt.close(fig)


def check_orientation(res):
    """Log each model's orientation and signed out-of-fold r. Mirroring (a, b) -> (-a, -b) never changes
    the sign of r, so a negative value means the model did not generalise; it is reported, not hidden."""
    log(f"Orientation: {orientation_label()}")
    for m in [m for m in MODEL_ORDER if m in res]:
        s_, ld = res[m]["summary"], res[m]["loadings"]
        ex = ld.query("block == 'EEG'")["loading"].to_numpy(float)
        cl = ld.query("block == 'Clinical'")["loading"].to_numpy(float)
        r_ = float(s_["cv_out_of_fold_r"]) if "cv_out_of_fold_r" in s_.index else float("nan")
        sd_ = float(s_["cv_out_of_fold_r_sd"]) if "cv_out_of_fold_r_sd" in s_.index else float("nan")
        dsc = float(s_["oof_discordant_fold_share"]) if "oof_discordant_fold_share" in s_.index else float("nan")
        flag = "  <-- NEGATIVE out-of-fold r (no generalisation; not a sign-convention issue)" if r_ < 0 else ""
        log(f"  {m}: out-of-fold r = {r_:+.3f} (SD over repeats {sd_:.3f}; {100 * dsc:.0f}% discordant folds); EEG loading sum {np.nansum(ex):+.2f}; "
            f"clinical loading sum {np.nansum(cl):+.2f}{flag}")


def run_figures(clinical_set, exclusion):
    out = out_dir_for(clinical_set, exclusion)
    os.makedirs(out, exist_ok=True)
    res = load_model_results(clinical_set, exclusion)
    if not res:
        raise FileNotFoundError("No fitted models found; run the fit stage first.")
    same = check_samples(res)
    region_cols = sorted({v for r in res.values() for v in r["loadings"]["variable"]
                          if re.fullmatch(r"region_\d+", str(v))}, key=region_key)
    maps = MapContext(region_cols)
    title = f"{CONDITION} · {clinical_set} · {exclusion}"
    minimal = FIGURE_SET == "minimal"
    check_orientation(res)
    combine_leave_one_out(clinical_set, exclusion, [m for m in MODEL_ORDER if m in res])
    figure_covariate_influence(clinical_set, exclusion, [m for m in MODEL_ORDER if m in res], out, title)
    if not minimal:
        write_table(pd.concat([r["summary"].to_frame().T for r in res.values()], ignore_index=True),
                    out, "all_models_summary")
        figure_regions(maps, out, f"Entropy regions, {CONDITION} ({len(maps.regions)} regions)")
    if maps.membership_csv and not minimal:
        import shutil
        for ext in ("png", "svg"):
            src = os.path.join(os.path.dirname(maps.membership_csv), f"fig0b_region_overlap.{ext}")
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(out, f"fig0b_region_overlap.{ext}"))
    if TOPO_SCALE in ("absolute", "both") and not minimal:
        figure_main(res, maps, out, title, scale="absolute")
    if TOPO_SCALE in ("permap", "both") or minimal:
        figure_main(res, maps, out, title, scale="permap")
    figure_scatter_extra(res, out, title)
    figure_cv_forest(res, out, title)
    if not minimal:
        figure_clinical(res, out, title)
        figure_eeg(res, maps, region_cols, out, title)
    if minimal:
        log(f"Figures written to {out} (minimal set: Figure 1 per-map and fig1c)")
        return
    model_comparison(res, same, out)
    try:
        figure_sample(clinical_set, exclusion, out)
    except Exception as e:                           # the sample figure must never block the others
        log(f"WARNING: sample_clinical_demographics not drawn ({type(e).__name__}: {e})")
    log(f"Figures written to {out}")


# =============================================================================
# REGION OVERLAP ("WATERCOLOUR" REGIONS)
# =============================================================================

def _boundary_stat(resid, same):
    """Mean distance-adjusted dissimilarity across borders minus within regions."""
    return float(resid[~same].mean() - resid[same].mean())


def region_overlap(mod, cond_dir, maps):
    """
    Quantify how crisp the regions are and whether they are distinct beyond spatial smoothness.
    Uses the clustering script's own distance and linkage on the matrix it clustered; no clinical data.

      Soft membership   Subject bootstraps re-run the clustering; each bootstrap cluster is matched
                        to an original region (Hungarian matching on shared channels), giving every
                        electrode a probability of belonging to each region.
                        Core electrode: stays in its OWN region with probability >= CORE_THRESHOLD.
                        An electrode can be stable (always grouped with the same mates) yet not core,
                        if its whole region is absorbed into a neighbouring one in most bootstraps.
                        Membership entropy: 0 = fully committed, 1 = spread evenly over all regions.
      Consensus / PAC   Consensus = share of bootstraps in which two electrodes share a cluster.
                        PAC = share of electrode pairs with consensus inside PAC_BAND (ambiguous).
                        Lower PAC = crisper borders (Senbabaoglu et al., 2014).
      Boundary test     Held out, to avoid circularity (the clustering chose its borders to make
                        within-region pairs similar, so testing them on the same data would always
                        "succeed"). Repeatedly split the participants in half: define regions on one
                        half; in the other half, adjust pairwise dissimilarity (the clustering distance)
                        for physical electrode distance (2-D cap layout, binned) and compare pairs
                        across vs within those regions. Null: the half-A region map rotated about the
                        head centre (and randomly mirrored), which keeps region sizes, shapes and
                        contiguity. Effect and null are averaged over splits. Positive effect = borders
                        found in one half separate the other half more than distance alone predicts.
    Writes region_soft_membership.csv, region_overlap_summary.csv and fig0b_region_overlap.png/.svg.
    """
    zfile = os.path.join(cond_dir, "eeg_zscored_matrix_participant_normalised.csv")
    if not os.path.isfile(zfile):
        zfile = os.path.join(cond_dir, "eeg_zscored_matrix.csv")
    dfile = os.path.join(cond_dir, "channel_distance_matrix.csv")
    if not (os.path.isfile(zfile) and os.path.isfile(dfile)):
        log("Region overlap skipped: clustering matrices not found.")
        return
    zt = pd.read_csv(zfile, index_col=0)
    chans = [str(c) for c in zt.index]
    z = zt.to_numpy(float)
    Dmat = pd.read_csv(dfile, index_col=0)
    Dmat.index, Dmat.columns = [str(c) for c in Dmat.index], [str(c) for c in Dmat.columns]
    D = Dmat.loc[chans, chans].to_numpy(float)
    mem = pd.read_csv(os.path.join(cond_dir, "channel_region_membership.csv"))
    reg_of = dict(zip(mem["channel"].astype(str), mem["region"].astype(str)))
    regions = sorted(set(reg_of.values()), key=region_key)
    k = len(regions)
    orig = np.array([regions.index(reg_of[c]) for c in chans])
    n_ch, n_sub = z.shape
    method = mod.LINKAGE_METHOD
    log(f"[overlap] {n_ch} channels, {n_sub} participants, k = {k}, {OVERLAP_N_BOOT} bootstraps, "
        f"linkage {method}, distance {mod.DISTANCE_METRIC}")

    # ---- bootstrap: consensus + matched membership ----
    rng = np.random.default_rng(SEED + 77)
    consensus = np.zeros((n_ch, n_ch))
    counts = np.zeros((n_ch, k))
    used = 0
    for _ in range(OVERLAP_N_BOOT):
        idx = rng.integers(0, n_sub, n_sub)
        try:
            Db, _ = mod._distance_core(z[:, idx])
            lab = fcluster(linkage(squareform(mod._fill_undefined(Db), checks=False), method=method),
                           t=k, criterion="maxclust") - 1
        except Exception:
            continue
        consensus += lab[:, None] == lab[None, :]
        cont = np.zeros((k, k))
        np.add.at(cont, (orig, lab), 1)
        rr, cc = linear_sum_assignment(-cont)
        to_region = np.full(k, -1)
        to_region[cc] = rr
        mapped = to_region[lab]
        ok = mapped >= 0
        counts[np.flatnonzero(ok), mapped[ok]] += 1
        used += 1
    if used == 0:
        log("Region overlap skipped: no usable bootstrap.")
        return
    consensus /= used
    P = counts / counts.sum(1, keepdims=True)
    pmax = P.max(1)
    p_own = P[np.arange(n_ch), orig]
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.nansum(np.where(P > 0, P * np.log(P), 0.0), 1) / np.log(k)
    core = p_own >= CORE_THRESHOLD

    iu = np.triu_indices(n_ch, 1)
    cvals = consensus[iu]
    same_orig = (orig[:, None] == orig[None, :])[iu]
    ambiguous = (cvals > PAC_BAND[0]) & (cvals < PAC_BAND[1])
    pac = float(np.mean(ambiguous))
    pac_within = float(np.mean(ambiguous[same_orig])) if same_orig.any() else np.nan     # pairs in the same region
    pac_across = float(np.mean(ambiguous[~same_orig])) if (~same_orig).any() else np.nan  # pairs in different regions
    n_within, n_across = int(same_orig.sum()), int((~same_orig).sum())

    soft = pd.DataFrame({"channel": chans, "region": [regions[i] for i in orig]})
    for j, r in enumerate(regions):
        soft[f"p_{r}"] = P[:, j]
    soft["p_own_region"] = p_own
    soft["max_probability"] = pmax
    soft["most_likely_region"] = [regions[i] for i in P.argmax(1)]
    soft["membership_entropy"] = H
    soft["core"] = core
    soft.to_csv(os.path.join(cond_dir, "region_soft_membership.csv"), index=False)

    # ---- boundary test: held-out halves, distance-adjusted dissimilarity, rotation null ----
    boundary = dict(effect=np.nan, effect_sd=np.nan, p=np.nan, n_pairs=0, n_splits=0)
    phys = None
    if maps.ok:
        coords = maps.geom["coords"]
        have = np.array([c in coords for c in chans])
        if have.sum() >= 10 and n_sub >= 20:
            sel = np.flatnonzero(have)
            xy = np.array([coords[chans[i]][:2] for i in sel])
            cx, cy, R = maps.geom["cx"], maps.geom["cy"], maps.geom["head_r"]
            sub_iu = np.triu_indices(len(sel), 1)
            phys = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))[sub_iu] / R
            edges = np.unique(np.quantile(phys, np.linspace(0, 1, 16)))
            b = np.clip(np.searchsorted(edges, phys, side="right") - 1, 0, len(edges) - 2)
            nbin = len(edges) - 1

            def adjusted(dis):
                bm = np.array([dis[b == i].mean() if np.any(b == i) else np.nan for i in range(nbin)])
                return dis - bm[b]

            def same_pairs(lab):
                return (lab[:, None] == lab[None, :])[sub_iu]

            # Rotated/mirrored nearest-electrode lookups, shared by every split.
            tree = cKDTree(xy)
            rel = xy - [cx, cy]
            rng = np.random.default_rng(SEED + 78)
            rot_idx = np.empty((OVERLAP_N_ROT, len(sel)), int)
            for t in range(OVERLAP_N_ROT):
                th = rng.uniform(0, 2 * np.pi)
                q = rel.copy()
                if rng.random() < 0.5:
                    q[:, 0] = -q[:, 0]
                rot = q @ np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]).T + [cx, cy]
                rot_idx[t] = tree.query(rot)[1]

            obs_list, sd_list, null_sum, used_splits = [], [], np.zeros(OVERLAP_N_ROT), 0
            for _ in range(OVERLAP_N_SPLIT):
                perm = rng.permutation(n_sub)
                A, B = perm[: n_sub // 2], perm[n_sub // 2:]
                try:
                    DA, _ = mod._distance_core(z[:, A])
                    labA = fcluster(linkage(squareform(mod._fill_undefined(DA), checks=False), method=method),
                                    t=k, criterion="maxclust")[sel]
                    DB, _ = mod._distance_core(z[:, B])
                    resid = adjusted(mod._fill_undefined(DB)[np.ix_(sel, sel)][sub_iu])
                except Exception:
                    continue
                obs_list.append(_boundary_stat(resid, same_pairs(labA)))
                sd_list.append(resid.std(ddof=1))
                for t in range(OVERLAP_N_ROT):
                    null_sum[t] += _boundary_stat(resid, same_pairs(labA[rot_idx[t]]))
                used_splits += 1
            if used_splits:
                obs, null = float(np.mean(obs_list)), null_sum / used_splits
                boundary = dict(effect=obs, effect_sd=obs / float(np.mean(sd_list)),
                                p=(np.sum(null >= obs) + 1) / (OVERLAP_N_ROT + 1),
                                n_pairs=len(phys), n_splits=used_splits,
                                null_mean=float(null.mean()), null_p95=float(np.percentile(null, 95)))
            # Panel C is descriptive: full-sample dissimilarity and the actual regions.
            phys_plot = dict(phys=phys, dis=D[np.ix_(sel, sel)][sub_iu], same=same_pairs(orig[sel]),
                             edges=edges, b=b)

    summary = [
        ("n_channels", n_ch, ""), ("k", k, ""), ("bootstraps_used", used, ""),
        ("PAC", pac, f"share of electrode pairs with consensus in ({PAC_BAND[0]}, {PAC_BAND[1]}); lower = crisper"),
        ("PAC_within_region", pac_within, f"the same, over the {n_within} pairs in the same original region"),
        ("PAC_across_regions", pac_across, f"the same, over the {n_across} pairs in different original regions"),
        ("mean_consensus_within_region", float(cvals[same_orig].mean()), ""),
        ("mean_consensus_between_regions", float(cvals[~same_orig].mean()), ""),
        ("share_core_electrodes", float(core.mean()), f"probability of staying in own region >= {CORE_THRESHOLD}"),
        ("mean_membership_entropy", float(H.mean()), "0 = committed to one region, 1 = spread evenly"),
        ("share_reassigned", float(np.mean(P.argmax(1) != orig)), "most likely region differs from the original"),
        ("boundary_effect", boundary["effect"],
         "held-out distance-adjusted dissimilarity: across minus within regions (mean over splits)"),
        ("boundary_effect_sd_units", boundary["effect_sd"], "the same, in SDs of the adjusted dissimilarity"),
        ("boundary_p_rotation", boundary["p"],
         f"{OVERLAP_N_ROT} rotations/mirrorings of the region map, averaged over {boundary['n_splits']} split-halves"),
    ]
    destinations = {}
    for j, r in enumerate(regions):
        m = orig == j
        mean_p = P[m].mean(0)
        dest = int(mean_p.argmax())
        destinations[r] = (regions[dest], float(mean_p[dest]))
        summary += [(f"{r}_share_core", float(core[m].mean()), ""),
                    (f"{r}_mean_p_own_region", float(p_own[m].mean()), "how often its electrodes stay in it"),
                    (f"{r}_main_destination", regions[dest] if dest != j else "itself",
                     f"region its electrodes most often join ({mean_p[dest]:.2f})")]
    pd.DataFrame(summary, columns=["measure", "value", "note"]).to_csv(
        os.path.join(cond_dir, "region_overlap_summary.csv"), index=False)
    log(f"[overlap] PAC = {pac:.3f} (within regions {pac_within:.3f}, across regions {pac_across:.3f}; "
        f"window {PAC_BAND[0]:.2f}-{PAC_BAND[1]:.2f}); core electrodes = {core.mean():.0%}; mean membership entropy = {H.mean():.2f}; "
        f"boundary effect = {boundary['effect_sd']:.2f} SD (rotation p = {boundary['p']:.4f})")

    # ---- figure ----
    if not maps.ok:
        return
    # Print width FIG_WIDTH_IN: A (map, legends to its right) on top; B and C side by side underneath,
    # each with its key and summary below the plot.
    W, H = FIG_WIDTH_IN, 8.15
    fig = plt.figure(figsize=(W, H))
    hw = 3.5
    ax = fig.add_axes([0.0, 1 - (0.55 + hw) / H, hw / W, hw / H])
    # Panel A: the same regions map as fig0_regions_stability (colour = region, fill opacity =
    # stability), with each region's core-electrode count added to its legend entry.
    stab, chance = load_stability(maps.membership_csv)
    core_set = {electrode_number(c) for c, f in zip(chans, core) if f and electrode_number(c) is not None}
    draw_region_stability_map(ax, maps, stab, chance, core=core_set)
    extra = {}
    for j, r in enumerate(regions):
        dest, pd_ = destinations[r]
        extra[r] = (f"{int(core[orig == j].sum())}/{int((orig == j).sum())} core"
                    + ("" if dest == r else f", mostly joins {region_label(dest)} ({pd_:.0%})"))
    legA = fig.legend(handles=region_legend_handles(maps, stab, extra), loc="upper left",
                      bbox_to_anchor=((hw + 0.1) / W, 1 - 0.9 / H), fontsize=8, frameon=False, title="Regions",
                      title_fontsize=8.5, alignment="left", borderaxespad=0, handletextpad=0.3, labelspacing=0.5)
    if stab:                                   # stability key directly under the regions legend
        fig.canvas.draw()
        y0 = legA.get_window_extent(fig.canvas.get_renderer()).y0 / fig.dpi
        bottom, _ = stability_colorbar(fig, chance, hw + 0.1, y0 - 0.2)
        core_outline_legend(fig, hw + 0.1, bottom - 0.2)
    fig.text(0.01, 1 - 0.32 / H, f"A. Regions ({CONDITION}): colour = region, fill opacity = clustering stability "
                                 f"(core = stays in its own region in ≥ {CORE_THRESHOLD:.0%} of bootstraps)",
             fontsize=8.5, ha="left", va="top")

    pw, ph, ytop = 2.75, 1.95, 0.55 + hw + 0.3      # B and C: width, height, top (inches from the top)
    ax2 = fig.add_axes([0.62 / W, 1 - (ytop + ph) / H, pw / W, ph / H])
    bins = np.linspace(0, 1, 41)
    ax2.axvspan(*PAC_BAND, color="#fde68a", alpha=0.35, lw=0, zorder=0,
                label=f"ambiguous window ({PAC_BAND[0]:.2f}–{PAC_BAND[1]:.2f})")
    ax2.hist([cvals[same_orig], cvals[~same_orig]], bins=bins, stacked=True,
             color=["#334155", "#cbd5e1"], label=[f"pairs within a region (n = {n_within})",
                                                  f"pairs across regions (n = {n_across})"], zorder=2)
    ax2.set_yscale("log")
    ax2.set_xlabel("Consensus (share of bootstraps\nin the same cluster)", fontsize=8)
    ax2.set_ylabel("Electrode pairs (log)", fontsize=8)
    ax2.tick_params(labelsize=8, length=2.5, pad=1.5)
    ax2.grid(axis="y", color="#e5e7eb", lw=0.4)
    # Key and PAC summary sit under the plot, so they never cover bars.
    legB = ax2.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(-0.2, -0.3), borderaxespad=0,
                      handlelength=1.4, handletextpad=0.4, labelspacing=0.3)
    if ANNOTATION_BOXES:
        fig.canvas.draw()
        yB = legB.get_window_extent(fig.canvas.get_renderer()).transformed(ax2.transAxes.inverted()).y0
        ax2.text(-0.18, yB - 0.08,
                 f"PAC, consensus {PAC_BAND[0]:.2f}–{PAC_BAND[1]:.2f}: all pairs {pac:.2f}\n"
                 f"within a region {pac_within:.2f}, across regions {pac_across:.2f}",
                 transform=ax2.transAxes, ha="left", va="top", fontsize=8, color="#1f2937", linespacing=1.3,
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffbeb", edgecolor="#f3d27a", lw=0.7))
    ax2.set_title("B. Border crispness: crisp regions\nput pairs near 0 or 1", fontsize=8.5, loc="left")

    ax3 = fig.add_axes([(0.62 + pw + 0.95) / W, 1 - (ytop + ph) / H, pw / W, ph / H])
    if phys is not None:
        pp = phys_plot
        ax3.scatter(pp["phys"][~pp["same"]], pp["dis"][~pp["same"]], s=1.5, color="#c2410c", alpha=0.18, lw=0)
        ax3.scatter(pp["phys"][pp["same"]], pp["dis"][pp["same"]], s=1.5, color="#1f4e79", alpha=0.25, lw=0)
        mids = (pp["edges"][:-1] + pp["edges"][1:]) / 2
        for flag, col, lab in ((True, "#1f4e79", "within a region"), (False, "#c2410c", "across regions")):
            m = [np.mean(pp["dis"][(pp["b"] == i) & (pp["same"] == flag)]) if np.any((pp["b"] == i) & (pp["same"] == flag))
                 else np.nan for i in range(len(mids))]
            ax3.plot(mids, m, color=col, lw=1.5, label=lab)
        ax3.set_xlabel("Electrode distance on the cap\n(fraction of head radius)", fontsize=8)
        ax3.set_ylabel("Entropy dissimilarity\n(clustering distance)", fontsize=8)
        ax3.tick_params(labelsize=8, length=2.5, pad=1.5)
        ax3.grid(color="#e5e7eb", lw=0.4)
        legC = ax3.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(-0.25, -0.3),
                          borderaxespad=0, handlelength=1.4, handletextpad=0.4, labelspacing=0.3)
        if ANNOTATION_BOXES:
            fig.canvas.draw()
            yC = legC.get_window_extent(fig.canvas.get_renderer()).transformed(ax3.transAxes.inverted()).y0
            ax3.text(-0.23, yC - 0.08, f"Held-out border effect at matched distance: {boundary['effect_sd']:.2f} SD\n"
                                       f"rotation p {fmt_p(boundary['p'], OVERLAP_N_ROT)}  "
                                       f"({boundary['n_splits']} split-halves)",
                     transform=ax3.transAxes, ha="left", va="top", fontsize=8, linespacing=1.3,
                     bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#c8ced8", alpha=0.9, lw=0.6))
    else:
        ax3.axis("off")
    ax3.set_title("C. Are regions distinct beyond distance?\n(points: full sample; test: held-out halves)",
                  fontsize=8.5, loc="left")
    fig.text(0.5, 1 - 0.05 / H, f"Region overlap: graded borders vs distinct regions ({CONDITION}, k = {k})",
             fontsize=9, ha="center", va="top")
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(cond_dir, f"fig0b_region_overlap.{ext}"), dpi=FIG_DPI, bbox_inches="tight",
                    pad_inches=0.03)
    plt.close(fig)
    log(f"Region overlap figure written to {cond_dir}")


# =============================================================================
# CLUSTER STAGE
# =============================================================================

def run_cluster():
    """
    Define the regions by running find_eeg_regions_stability.py (its own logic, unchanged) on the
    long-format entropy file for this condition, then draw the regions-only stability map. Outputs
    land in <cluster output>/<condition>/, which is where the fit stage reads the regions from.
    """
    import ast
    here = os.path.dirname(os.path.abspath(__file__))
    script = _env("RCCA_CLUSTER_SCRIPT", os.path.join(here, "find_eeg_regions_stability.py"))
    out_root = _env("RCCA_CLUSTER_OUTPUT_DIR", os.path.join(OUTPUT_DIR, "clustering"))
    infile = _env("RCCA_CLUSTER_INPUT_FILE", FILE_EEG_LONG)
    for path, what in ((script, "clustering script"), (infile, "clustering input (long-format entropy)")):
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(f"{what} not found: {path!r}")
    os.environ.update(EEG_CLUSTER_INPUT_FILE=infile, EEG_CLUSTER_OUTPUT_DIR=out_root,
                      EEG_CLUSTER_HEAD_SVG=HEAD_SVG or "", EEG_CLUSTER_CONDITIONS=CONDITION)
    log("=" * 78)
    log(f"CLUSTER  condition={CONDITION}\n  input  = {infile}\n  script = {script}\n  output = {out_root}")
    log("=" * 78)
    spec = importlib.util.spec_from_file_location("eeg_region_clustering", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Participants excluded from the rCCA are excluded from the clustering too, so the regions are
    # defined on the same people. Default: RCCA_CLUSTER_EXCLUSION_SET, or the first exclusion set in the
    # study config; "none" keeps everyone; RCCA_CLUSTER_EXCLUDE_IDS gives an explicit list.
    ex_set = _env("RCCA_CLUSTER_EXCLUSION_SET", DEFAULT_EXCLUSION)
    explicit = _env("RCCA_CLUSTER_EXCLUDE_IDS")
    if explicit:
        exclude = [x.strip() for x in explicit.replace(";", ",").split(",") if x.strip()]
    elif ex_set.lower() == "none":
        exclude = []
    elif ex_set in EXCLUSION_SETS:
        exclude = EXCLUSION_SETS[ex_set]
    else:
        raise ValueError(f"Unknown RCCA_CLUSTER_EXCLUSION_SET {ex_set!r}; use one of {list(EXCLUSION_SETS)} or 'none'")
    exclude = set(norm_id(pd.Series(exclude)).dropna().tolist())
    if exclude:
        load_original = mod.load_entropy_table

        def load_without_excluded(path):
            df = load_original(path)
            ids = norm_id(df[mod.COL_ID])
            drop = ids.isin(exclude).to_numpy()
            dropped = sorted(df.loc[drop, mod.COL_ID].astype(str).unique().tolist())
            log(f"[cluster] Excluding participant(s) {sorted(exclude)} before clustering: "
                f"{int(drop.sum())} rows removed ({dropped if dropped else 'none of these IDs were in the file'}); "
                f"{df.loc[~drop, mod.COL_ID].nunique()} participants remain for clustering.")
            if not dropped:
                log("[cluster] WARNING: no excluded ID matched the entropy file; check the ID format.")
            return df.loc[~drop].reset_index(drop=True)
        mod.load_entropy_table = load_without_excluded
    else:
        log("[cluster] No participants excluded before clustering.")
    # Optional overrides of the clustering script's settings, e.g. for a quick test:
    #   RCCA_CLUSTER_OVERRIDES="N_STABILITY_BOOT=20;N_RECORDING_REPS=10"
    for item in filter(None, (x.strip() for x in _env("RCCA_CLUSTER_OVERRIDES").split(";"))):
        name, value = (t.strip() for t in item.split("=", 1))
        if not hasattr(mod, name):
            raise AttributeError(f"Clustering script has no setting {name!r}")
        setattr(mod, name, ast.literal_eval(value))
        log(f"  override {name} = {value}")
    mod.main()
    cond_dir = os.path.join(out_root, CONDITION)
    maps = MapContext(membership_csv=os.path.join(cond_dir, "channel_region_membership.csv"),
                      weights_csv=os.path.join(cond_dir, "channel_region_weights.csv"))
    region_overlap(mod, cond_dir, maps)          # first: it writes the core electrodes that fig0 shows
    figure_regions(maps, cond_dir, f"Entropy regions, {CONDITION} ({len(maps.regions)} regions)")


def run_overlap_only():
    """Redo the region-overlap analysis and redraw the cluster figures (fig0b_region_overlap,
    fig0_regions_stability, electrode_region_map) on an existing clustering folder
    (RCCA_EXISTING_CLUSTER_DIR, the <clustering>/<condition> folder). The regions are not recomputed."""
    here = os.path.dirname(os.path.abspath(__file__))
    script = _env("RCCA_CLUSTER_SCRIPT", os.path.join(here, "find_eeg_regions_stability.py"))
    cond_dir = _env("RCCA_EXISTING_CLUSTER_DIR")
    if not cond_dir or not os.path.isfile(os.path.join(cond_dir, "channel_region_membership.csv")):
        raise FileNotFoundError(f"RCCA_EXISTING_CLUSTER_DIR must point to a clustering output folder; got {cond_dir!r}")
    spec = importlib.util.spec_from_file_location("eeg_region_clustering", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)                      # loads settings and helpers only; clustering is not run
    log(f"OVERLAP only, on {cond_dir}")
    maps = MapContext(membership_csv=os.path.join(cond_dir, "channel_region_membership.csv"),
                      weights_csv=os.path.join(cond_dir, "channel_region_weights.csv"))
    region_overlap(mod, cond_dir, maps)
    figure_regions(maps, cond_dir, f"Entropy regions, {CONDITION} ({len(maps.regions)} regions)")
    # Also redraw the numbered electrode map with the current style.
    if hasattr(mod, "redraw_region_map_only"):
        if HEAD_SVG:
            mod.HEAD_SVG = HEAD_SVG
        mod.redraw_region_map_only(os.path.join(cond_dir, "channel_region_membership.csv"))


# =============================================================================
# CHECK STAGE
# =============================================================================

def run_check(clinical_set, exclusion):
    log(f"CHECK  condition={CONDITION}  models={DESIGN_MODELS}  clinical={clinical_set}  exclusion={exclusion}")
    ds = Dataset(clinical_set, exclusion)
    log(f"Regions: {ds.region_cols}")
    if ds.ch_cols:
        cov = ds.channel_coverage()
        log(f"Channels: {len(ds.ch_cols)}; coverage min {cov.coverage.min():.1%}, "
            f"{int((cov.coverage < 0.5).sum())} below 50%")
    maps = MapContext(ds.region_cols)
    if maps.membership:
        log(f"Membership: {len(maps.membership)} electrodes in {len(maps.regions)} regions")
        if ds.ch_cols:
            data_e = {electrode_number(c) for c in ds.ch_cols}
            log(f"  channels without a region: {sorted(data_e - set(maps.membership), key=lambda s: int(s or 0))}")
    if maps.ok:
        coords = set(maps.geom["coords"])
        log(f"SVG electrodes: {len(coords)}; membership matched: {len(set(maps.membership) & coords)}")
        if ds.ch_cols:
            data_e = {electrode_number(c) for c in ds.ch_cols}
            log(f"  channels matched to SVG: {len(data_e & coords)} / {len(data_e)}")
    log("Diagnosis levels: " + ", ".join(f"{k} (n={v})" for k, v in
                                          ds.df[DIAG_COL].astype(str).value_counts().sort_index().items()))
    if ADJUST_DIAGNOSIS:
        log(f"Diagnosis in the adjustment ({DIAGNOSIS_CODING}): " + ", ".join(
            f"{k} (n={v})" for k, v in pd.Series(ds.cov['diag']).value_counts().sort_index().items()))
    log("Check complete.")


# =============================================================================
# MAIN
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default=_env("RCCA_STAGE", "fit"), choices=["cluster", "overlap", "check", "fit", "figures", "all"])
    ap.add_argument("--model", default=_env("RCCA_MODEL", PRIMARY_MODEL))
    ap.add_argument("--clinical-set", default=_env("RCCA_CLINICAL_SET", "TOTAL_FIVE"))
    ap.add_argument("--exclusion", default=_env("RCCA_EXCLUSION_SET", DEFAULT_EXCLUSION),
                    help=f"exclusion set from the study config (default {DEFAULT_EXCLUSION})")
    args = ap.parse_args()
    model = args.model.upper()
    if args.stage == "cluster":
        run_cluster()
    elif args.stage == "overlap":
        run_overlap_only()
    elif args.stage == "check":
        run_check(args.clinical_set, args.exclusion)
    elif args.stage == "fit":
        if model not in MODELS:
            raise ValueError(f"Unknown model {model}")
        run_fit(model, args.clinical_set, args.exclusion)
    elif args.stage == "figures":
        run_figures(args.clinical_set, args.exclusion)
    else:
        for m in DESIGN_MODELS:
            run_fit(m, args.clinical_set, args.exclusion)
        run_figures(args.clinical_set, args.exclusion)


if __name__ == "__main__":
    main()
