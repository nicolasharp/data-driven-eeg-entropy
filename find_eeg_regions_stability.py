"""
Data-driven entropy regions: hierarchical clustering of EEG channels
====================================================================

Groups the channels of a resting-state EEG cap into regions by agglomerative hierarchical clustering
of their channel-wise Shannon entropy across participants, and checks how stable and reproducible
those regions are. Uses no clinical, demographic or diagnostic information.

Usage (paths can also be set in the USER SETTINGS block below):

    EEG_CLUSTER_INPUT_FILE=entropy_long.csv EEG_CLUSTER_OUTPUT_DIR=out/ \
    EEG_CLUSTER_HEAD_SVG=head.svg python find_eeg_regions_stability.py

It is normally run through eeg_rcca_engine.py --stage cluster, which also excludes participants and
adds the region-overlap analysis. See README.md.

Input: a single long-format CSV with columns

    subjectID, Condition, Recording, Channel, Entropy

Missing values are neither imputed nor excluded. Each channel pair's
distance is computed from the subjects where both channels were observed,
and the clustering runs on that distance matrix directly.

Condition is coded 0 = eyes closed, 1 = eyes open. Files that contain only
one condition and files that contain both are handled the same way: the
script discovers which conditions are present and runs the pipeline once
per condition, writing each condition's results to its own subfolder.

Steps (per condition):
    1. Load and validate the long-format entropy table
    2. Average across recordings within subject x channel (NaN omitted)
    3. Z-score each channel across the subjects where it was observed
    4. Optional within-participant adjustment (PARTICIPANT_NORMALIZATION, default off)
    5. Channel distances from pairwise-complete observations (DISTANCE_METRIC)
    6. Hierarchical clustering (LINKAGE_METHOD) + dendrogram; flat clusters at N_CLUSTERS
    7. Diagnostics of the regions, all blind to clinical data: silhouette, subject-bootstrap
       and recording-based stability, k sweep, normalisation and metric comparisons
    8. Per-subject regional entropy from RAW entropy (and from channel z-scores), plus
       level/deviation scores
    9. Evaluation of whether global entropy should enter the next analysis
   10. Head topography map of the electrodes

Use in a clinical prediction analysis: the regions are defined on all participants in this
file, without any clinical information. That cannot leak the outcome, but the regions and the
channel z-score parameters are fit on the whole sample, not inside any cross-validation fold
of the later analysis. Say so when reporting out-of-sample performance.

Outputs, under OUTPUT_DIR/<condition label>/:
  Data
    subject_channel_entropy.csv          recording-averaged observed entropy (wide)
    subject_channel_recording_counts.csv how many recordings backed each cell
    missingness_report.csv               per-channel and per-subject missingness
    eeg_zscored_matrix.csv / .npy        channel z-scores (channels x subjects)
    eeg_zscored_matrix_participant_normalised.csv  only when PARTICIPANT_NORMALIZATION != 'none'
  Clustering
    channel_pair_overlap.csv             subjects shared by each channel pair
    channel_distance_matrix.csv          the distances the clustering used
    dendrogram.png                       dendrogram with the cut for N_CLUSTERS
    channel_region_membership.csv        which channels belong to which region
  Diagnostics of the regions
    channel_cluster_confidence.csv       per-channel silhouette, subject-bootstrap and recording stability
    cluster_confidence_summary.csv       the same, summarised per region, with the chance level
    recording_stability_summary.csv      ARI of the recording split-half / leave-one-out solutions
    global_factor_diagnostic.csv         share of channel covariance in one shared (global) factor
    k_sweep.csv, k_sweep.png             reproducibility for every k in K_RANGE
    normalization_comparison.csv         participant normalisations compared at the current k
    metric_comparison.csv                distance metric x linkage configurations at the current k
    metric_agreement.csv                 pairwise ARI between those configurations' regions
    metric_comparison_membership.csv     each channel's region under every configuration
    normalization_comparison/, metric_comparison/  per-configuration k_sweep.csv files
  Per-subject scores
    subject_regional_entropy.csv         regional + global entropy (raw entropy; weighted if WEIGHT_BY set)
    subject_regional_entropy_unweighted.csv  only when WEIGHT_BY != 'none'
    subject_regional_entropy_z.csv       regional + overall means of channel z-scores (not affected by
                                         which channels survived for a subject)
    subject_region_channel_counts.csv    observed channels behind each average
    subject_regional_deviation.csv       overall level + each region's deviation from it (raw entropy)
    subject_regional_deviation_z.csv     the same on channel z-scores
  Should global entropy be used next?
    eeg_variable_collinearity.csv        R-squared / VIF with and without global
    global_entropy_evaluation.csv        redundancy, test-retest reliability and the recommendation
  Maps
    electrode_region_map.png / .svg      numbered electrode map on the scalp

Plus, when more than one condition is processed, at OUTPUT_DIR/:
    subject_regional_entropy_all_conditions.csv   long-ish combined table
    channel_region_membership_all_conditions.csv  membership per condition
"""

# %% IMPORTS
import os
import re
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.figure
import matplotlib.text


def _env(name, default=""):
    value = os.environ.get(name)
    return default if value is None or str(value).strip() == "" else str(value).strip()


# ---- Figure style --------------------------------------------------------------------------------
# Font: RCCA_FONT (default Arial). If it is not installed, the first available of Liberation Sans /
# Arimo (metrically identical to Arial), Helvetica, DejaVu Sans is used, and the log says which.
# Every text in every figure is at least RCCA_MIN_FONT points (default 6; most text is drawn at 8),
# except axis tick labels, which are at least RCCA_MIN_TICK_FONT points (default 5); PNGs are saved at
# RCCA_FIG_DPI (default 300 dpi); SVGs are vector. (Same settings as eeg_rcca_engine.py.)
FIG_FONT = _env("RCCA_FONT", "Arial")
MIN_FONT = float(_env("RCCA_MIN_FONT", "6"))
MIN_TICK_FONT = float(_env("RCCA_MIN_TICK_FONT", "5"))
FIG_DPI = int(_env("RCCA_FIG_DPI", "300"))
FIG_WIDTH_IN = float(_env("RCCA_FIG_WIDTH_MM", "183")) / 25.4    # maximum printed width (default 183 mm)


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
        try:                                              # check the saved width (PNG; the SVG shares its layout)
            if str(fname).lower().endswith(".png") and os.path.isfile(str(fname)):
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
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster, cophenet
from scipy.spatial.distance import squareform

# =============================================================================
# %% USER SETTINGS
# =============================================================================

# Set from the environment (as the rCCA engine does), or fill in the empty strings here.
INPUT_FILE = os.environ.get("EEG_CLUSTER_INPUT_FILE") or ""     # long-format entropy CSV
OUTPUT_DIR = os.environ.get("EEG_CLUSTER_OUTPUT_DIR") or ""     # results folder

# Base SVG of the head for the electrode map. Electrode groups must be id="elec-1", id="elec-2" and
# so on, each holding a <circle>. Leave empty to skip the map. Further options are in the
# "Head topography map" block.
HEAD_SVG = os.environ.get("EEG_CLUSTER_HEAD_SVG") or ""

N_CLUSTERS = 4

# Which conditions to process.
#   'all'    process every condition found in the file, one run each
#   1        eyes open only
#   0        eyes closed only
#   [0, 1]   an explicit list
CONDITIONS = os.environ.get("EEG_CLUSTER_CONDITIONS") or 'all'

# Each condition is clustered separately, so region numbering is NOT comparable across conditions.

# Expected number of channels. Set to None to skip the completeness check.
EXPECTED_N_CHANNELS = 96

# Warn when a subject x channel mean is built from fewer recordings than this.
# None means "warn on anything below the maximum seen in that condition".
MIN_RECORDINGS = None

# -----------------------------------------------------------------------------
# Missing data handling
# -----------------------------------------------------------------------------
# Nothing is imputed and nothing is excluded. Each channel pair's distance is
# computed from the subjects where both channels were observed, and the
# clustering runs on that distance matrix directly.

# How channel-to-channel distance is computed from the shared subjects.
#   'euclidean_scaled'  squared differences over the shared subjects, rescaled
#                       by N / n_shared so that pairs observed in few subjects
#                       are on the same footing as pairs observed in many.
#                       This is what Ward's method expects. With no missing
#                       data it is the plain Euclidean distance between the
#                       channels' z-score profiles.
#   'correlation'       1 - Pearson r over the shared subjects. Naturally
#                       normalised by overlap, but pair it with 'average' or
#                       'complete' linkage rather than 'ward'.
DISTANCE_METRIC = 'euclidean_scaled'

LINKAGE_METHOD = 'ward'      # 'ward' | 'average' | 'complete'

# Pairs sharing fewer subjects than this are reported, not removed. Treat it
# as a reliability readout for the dendrogram, not a filter.
MIN_PAIR_OVERLAP = 10

# -----------------------------------------------------------------------------
# Cluster confidence and channel weighting
# -----------------------------------------------------------------------------
# Two per-channel confidence measures, both written to channel_cluster_confidence.csv:
#   silhouette  (b - a) / max(a, b) from the distance matrix: a = mean distance to
#               the channel's own region, b = mean distance to the nearest other
#               region. +1 = sits squarely in its region, 0 = on the border,
#               negative = closer to another region.
#   stability   bootstrap over SUBJECTS: recompute the distances and the linkage on
#               resampled subjects (the channel z-scores are not re-estimated) and
#               record how often the channel is grouped with the channels it was
#               grouped with originally (label-invariant). NOT chance-corrected: with
#               random grouping it would still be about the chance level reported in
#               cluster_confidence_summary.csv (roughly 1/k for equal-sized regions).
COMPUTE_CLUSTER_CONFIDENCE = True
N_STABILITY_BOOT = 200          # 0 skips the bootstrap (silhouette is still computed)
STABILITY_SEED   = 2026

# Recording-based stability: how well does the group solution reproduce when the
# RECORDINGS change but the subjects stay the same? (The subject bootstrap above
# does the opposite.) Each replicate rebuilds the subject x channel means from a
# subset of each subject's recordings, re-runs the full clustering, and compares
# it with the solution from all recordings.
#   'split_half'      each subject's recordings are split into two halves; each
#                     half is clustered independently. Reports agreement between
#                     the halves and each half's agreement with the full solution.
#                     Only subjects with >= 2 recordings take part. Halves use fewer
#                     recordings than the full solution, so they are noisier than it.
#   'leave_one_out'   one random recording per subject (with >= 2) is dropped. Uses
#                     nearly all the data, so it is the optimistic bound.
# Agreement is the adjusted Rand index (0 = chance level, 1 = identical partitions),
# plus a per-channel stability, as for the subject bootstrap.
# Runs only when COMPUTE_CLUSTER_CONFIDENCE is True.
RECORDING_STABILITY_MODES = ['split_half', 'leave_one_out']   # [] switches it off
N_RECORDING_REPS = 100
RECORDING_SEED   = 2027

# -----------------------------------------------------------------------------
# Within-participant normalisation before clustering
# -----------------------------------------------------------------------------
# Order of operations for the clustering input: (1) every channel is z-scored across
# participants, then (2) each participant's values are adjusted ACROSS
# channels, as set here, to deal with a shared global factor (each person's overall
# entropy level moving all channels together).
#   'none'     clustering on channel z-scores only
#   'center'   subtract each participant's mean over channels. NOTE: this leaves EUCLIDEAN
#              distances exactly unchanged (the same constant is subtracted from both
#              channels of every pair), so with DISTANCE_METRIC = 'euclidean_scaled' it has no
#              effect on the clustering. It matters only with DISTANCE_METRIC = 'correlation'.
#   'zscore'   also divide by the participant's SD over channels. Changes the distances, but
#              discards topographic contrast and amplifies noise in people with flat topographies.
#   'regress'  global signal regression: each channel is regressed on the participants' level
#              (mean z over channels), allowing a different loading per channel, and the
#              residuals are re-standardised. This is the option that removes a global factor
#              with unequal loadings under Euclidean distance. Caveat: the level is built from
#              the channels themselves, so it contains the signal of large regions. Regressing
#              it out can strip real regional variance and induce negative correlations
#              between large and small regions. Treat it as a sensitivity analysis.
# Affects ONLY the distances used to cluster. subject_regional_entropy.csv is still built
# from raw entropy. Participants with fewer than PARTICIPANT_NORM_MIN_CHANNELS observed
# channels are left out of the clustering (their level cannot be estimated reliably),
# not out of the regional outputs.
#
# Chosen setting: 'center' (design decision: regions are defined on each participant's
# topography relative to their own overall level). With the primary Euclidean distance this
# gives exactly the same distances as 'none', because Euclidean distances between channels only
# use within-participant differences, so each participant's level already drops out. Setting it
# explicitly records the decision, and it makes the correlation-distance configurations in the
# metric comparison use centered data too, where centering does change the result.
PARTICIPANT_NORMALIZATION = 'center'
PARTICIPANT_NORM_MIN_CHANNELS = 10
# Run the reproducibility checks at the current N_CLUSTERS under none / center / zscore / regress and
# write normalization_comparison.csv, to choose among them BEFORE looking at clinical data.
# Independent of K_SWEEP. Skipped when regions are reused from another condition.
COMPARE_PARTICIPANT_NORMALIZATION = True

# -----------------------------------------------------------------------------
# Sensitivity of the regions to the distance metric and linkage
# -----------------------------------------------------------------------------
# Re-clusters at the current N_CLUSTERS under each configuration below, plus the one set by
# DISTANCE_METRIC / LINKAGE_METHOD (the primary), and compares them. Ward needs Euclidean
# geometry, so correlation distance is paired with average or complete linkage. Advisory only.
#   Agreement   adjusted Rand index (ARI) between each configuration and the primary, and the
#               share of channels in the same region after matching region labels optimally.
#   Reproducibility  the same silhouette / subject-bootstrap / split-half / leave-one-out
#               measures as the k sweep, computed separately for each configuration.
# If every configuration agrees with the primary at ARI >= METRIC_AGREE_THRESHOLD the regions
# are robust to how similarity is defined. The threshold is a rule of thumb, not a test; set
# it before looking. Disagreement is itself informative: the structure is fragile.
COMPARE_METRICS = True
METRIC_COMPARISON_CONFIGS = [('euclidean_scaled', 'ward'),
                             ('correlation', 'average'),
                             ('correlation', 'complete')]
METRIC_AGREE_THRESHOLD = 0.7

# -----------------------------------------------------------------------------
# Choosing the number of regions (k sweep)
# -----------------------------------------------------------------------------
# Re-runs the reproducibility checks above for every k in K_RANGE, using the SAME
# resamples for all k so the k values can be compared pair by pair. Advisory only:
# N_CLUSTERS is never changed automatically. Prespecify the rule before looking.
#   Eligibility   a k is eligible only if its smallest region has >= MIN_REGION_SIZE channels.
#   Criterion     split-half agreement between the two halves of each subject's recordings
#                 (adjusted Rand index). Needs subjects with >= 2 recordings; if there are too
#                 few, the subject-bootstrap ARI is used instead.
#   Peak          the best eligible k counts as a clear peak only if, against every other
#                 eligible k, it wins in at least K_PEAK_WIN_FRACTION of the paired replicates
#                 (ties count half) AND its mean ARI is higher by at least K_MIN_ARI_GAIN, so a
#                 consistent but trivial difference does not count. Otherwise the sweep reports
#                 that reproducibility is flat and the choice of k is arbitrary on these grounds.
#   Caveat        stability favours coarse partitions, because a coarse cut of a stable tree is
#                 itself stable. A peak at small k means finer splits are less reproducible, not
#                 that fewer regions are the truth. Use the lower end of K_RANGE to set the
#                 fewest regions that are scientifically useful, before looking.
# Silhouette is shown alongside but is not part of the rule: it describes how well the
# clusters fit the same data they were built from, not whether they reproduce.
K_SWEEP = True
K_RANGE = (2, 8)
MIN_REGION_SIZE = 5
K_PEAK_WIN_FRACTION = 0.90
K_MIN_ARI_GAIN = 0.05

# Weight channels by confidence when averaging into regional entropy.
#   'none'        plain mean of observed channels
#   'silhouette'  weight = silhouette, floored at WEIGHT_FLOOR
#   'stability'   weight = bootstrap stability, floored at WEIGHT_FLOOR
# Weights are derived from the same entropy data that is being averaged, so they
# emphasise channels that are typical of their region in THIS sample. No clinical
# variable is involved. When weighting is on, the unweighted version is also saved.
# global_entropy is never weighted (it stays the plain mean of all observed channels).
WEIGHT_BY    = 'stability'
WEIGHT_FLOOR = 0.0              # stability is already bounded in [0, 1]

# Collinearity of the regional and global entropy columns (R-squared and VIF).
REPORT_COLLINEARITY = True

# -----------------------------------------------------------------------------
# Should global entropy enter the next analysis?
# -----------------------------------------------------------------------------
# Uses no clinical data. Three questions, each with a prespecified threshold:
#   1. Is global redundant with the regions? R-squared of global on the regions
#      >= GLOBAL_REDUNDANT_R2 means global is (nearly) a weighted average of them, so
#      entering it next to the regions adds collinearity, not information.
#   2. Are the regions redundant with global? Every region's R-squared on global
#      >= REGIONS_REDUNDANT_R2 means the regional split carries little beyond each
#      person's overall level.
#   3. Is the regional detail measurable? Test-retest reliability across recordings
#      (split-half correlation across subjects, Spearman-Brown corrected, averaged over
#      N_RECORDING_REPS random splits) of the overall level and of each region's
#      deviation from it. A deviation below MIN_RELIABILITY is mostly noise and
#      cannot predict much.
# Fixed rule, in this order:
#   no reliable deviation                    -> global (overall level) as primary, regions exploratory
#   regions redundant, some deviation reliable -> overall level + reliable deviations (k - 1 at most)
#   regions redundant, reliability unknown   -> global as primary
#   global redundant                         -> regions without global (or level + deviations)
#   otherwise                                -> global adds information; it can sit next to the regions
# Mean silhouette at or below 0.25 is added as a caution: no substantial cluster structure.
EVALUATE_GLOBAL = True
GLOBAL_REDUNDANT_R2  = 0.90
REGIONS_REDUNDANT_R2 = 0.90
MIN_RELIABILITY      = 0.70

# -----------------------------------------------------------------------------
# Head topography map
# -----------------------------------------------------------------------------
# Renders a static top-view head with every electrode numbered, one per condition,
# next to that condition's other outputs. The path itself is HEAD_SVG, in the paths block.
DRAW_HEAD_MAP = True

HEAD_CANVAS_SIZE = 700       # must match the canvas size used to build the SVG
SAVE_HEAD_SVG    = True      # also write a vector copy for figure work
# Numbered group region map (electrode_region_map.png): electrode size and label size.
# Circles are enlarged by this factor but never beyond 46% of the closest electrode spacing, so they
# cannot overlap. Labels are bold and sized to fit a two-digit number inside the circle.
REGION_MAP_ELECTRODE_SCALE = 1.9
ELECTRODE_MAP_COLOR        = "#4b5563"  # every clustered electrode in electrode_region_map: dark grey
REGION_MAP_LABEL_FILL      = 0.67      # share of the circle's width a two-digit label fills (lower = more padding)
REGION_MAP_LABEL_FONTSIZE  = None      # None = automatic from the circle size; or a number in points

# Outline electrodes observed in fewer than this fraction of subjects, so a
# region that is really a coverage artefact is visible on the map.
SPARSE_CHANNEL_THRESHOLD = 0.5

# Human-readable names for the condition codes, used in folder names,
# plot titles and the combined output tables.
CONDITION_LABELS = {1: 'EO', 0: 'EC'}

# Column names in the input CSV
COL_ID        = 'subjectID'
COL_CONDITION = 'Condition'
COL_RECORDING = 'Recording'
COL_CHANNEL   = 'Channel'
COL_ENTROPY   = 'Entropy'


# =============================================================================
# %% HELPERS
# =============================================================================

def channel_sort_key(channel):
    """Sort channels numerically when they are numbers, alphabetically if not."""
    try:
        return (0, float(channel), '')
    except (TypeError, ValueError):
        return (1, 0.0, str(channel))


def normalise_channel(value):
    """'7', 7, 7.0 all become '7'. Non-numeric labels are kept as text."""
    try:
        as_float = float(value)
    except (TypeError, ValueError):
        return str(value).strip()
    if np.isnan(as_float):
        return np.nan
    if as_float.is_integer():
        return str(int(as_float))
    return str(as_float)


def normalise_condition(value):
    """Map 1/1.0/'1'/'EO'/True to 1 and 0/'0'/'EC'/False to 0 where possible."""
    text = str(value).strip().upper()
    if text in ('1', '1.0', 'TRUE', 'EO', 'EYES OPEN', 'EYES_OPEN', 'OPEN'):
        return 1
    if text in ('0', '0.0', 'FALSE', 'EC', 'EYES CLOSED', 'EYES_CLOSED', 'CLOSED'):
        return 0
    try:
        as_float = float(value)
        return int(as_float) if as_float.is_integer() else as_float
    except (TypeError, ValueError):
        return text


def region_sort_key(region):
    """'region_2' before 'region_10'."""
    digits = re.sub(r'\D', '', str(region))
    return (int(digits) if digits else 0, str(region))


def iter_regions(membership):
    """(region, channels) in natural region order."""
    for region in sorted(membership['region'].unique(), key=region_sort_key):
        yield region, membership.loc[membership['region'] == region, 'channel'].tolist()


def condition_label(condition):
    """Folder-safe label for a condition code."""
    return CONDITION_LABELS.get(condition, f'condition_{condition}')


# =============================================================================
# %% LOAD AND VALIDATE
# =============================================================================

def load_entropy_table(path):
    df = pd.read_csv(path)
    print(f"Loaded {path}")
    print(f"  Raw shape: {df.shape}")
    print(f"  Columns:   {df.columns.tolist()}")

    required = [COL_ID, COL_CONDITION, COL_RECORDING, COL_CHANNEL, COL_ENTROPY]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Input file is missing required columns: {missing}. "
            f"Expected {required}, found {df.columns.tolist()}."
        )

    df = df[required].copy()
    df[COL_ID]        = df[COL_ID].astype(str).str.strip()
    df[COL_CHANNEL]   = df[COL_CHANNEL].map(normalise_channel)
    df[COL_CONDITION] = df[COL_CONDITION].map(normalise_condition)
    df[COL_ENTROPY]   = pd.to_numeric(df[COL_ENTROPY], errors='coerce')

    n_bad_channel = df[COL_CHANNEL].isna().sum()
    if n_bad_channel:
        print(f"  Dropping {n_bad_channel} rows with an unreadable Channel value.")
        df = df[df[COL_CHANNEL].notna()].copy()

    n_nan_entropy = df[COL_ENTROPY].isna().sum()
    if n_nan_entropy:
        print(f"  {n_nan_entropy} rows have a non-numeric or missing Entropy "
              f"value. These are omitted from the averages, not treated as 0.")

    print(f"  Subjects:   {df[COL_ID].nunique()}")
    print(f"  Channels:   {df[COL_CHANNEL].nunique()}")
    print(f"  Recordings: {df[COL_RECORDING].nunique()} distinct labels")
    counts = df[COL_CONDITION].value_counts().sort_index()
    print("  Conditions present:")
    for value, n in counts.items():
        print(f"    {value} ({condition_label(value)}): {n} rows, "
              f"{df.loc[df[COL_CONDITION] == value, COL_ID].nunique()} subjects")

    duplicated = df.duplicated(
        subset=[COL_ID, COL_CONDITION, COL_RECORDING, COL_CHANNEL], keep=False
    )
    if duplicated.any():
        print(f"\n  Warning: {duplicated.sum()} rows share the same "
              f"subject/condition/recording/channel key. They will be averaged "
              f"together. First few:")
        print(df[duplicated].head(10).to_string(index=False))

    return df


def resolve_conditions(df, setting):
    """Turn the CONDITIONS setting into an ordered list of codes to process."""
    present = sorted(df[COL_CONDITION].dropna().unique().tolist(),
                     key=channel_sort_key)

    if isinstance(setting, str) and setting.lower() == 'all':
        requested = present
    elif isinstance(setting, (list, tuple, set)):
        requested = [normalise_condition(c) for c in setting]
    else:
        requested = [normalise_condition(setting)]

    absent = [c for c in requested if c not in present]
    if absent:
        raise ValueError(
            f"Requested condition(s) {absent} are not in the file. "
            f"Conditions present: {present}."
        )

    ordered = [c for c in present if c in requested]
    print(f"\nConditions to process: "
          f"{[f'{c} ({condition_label(c)})' for c in ordered]}")
    return ordered


# =============================================================================
# %% RESHAPE: LONG TO SUBJECT x CHANNEL
# =============================================================================

def build_subject_matrix(df_cond, label):
    """Average across recordings within subject x channel, then pivot to wide."""
    print(f"\n[{label}] Averaging across recordings "
          f"({len(df_cond)} rows in).")

    subject_means_long = (
        df_cond
        .groupby([COL_ID, COL_CHANNEL], dropna=False)[COL_ENTROPY]
        .mean()                      # skipna=True, consistent with MATLAB nanmean
        .reset_index()
    )

    # Coverage diagnostic: how many recordings actually fed each mean?
    rec_counts = (
        df_cond[df_cond[COL_ENTROPY].notna()]
        .groupby([COL_ID, COL_CHANNEL])[COL_RECORDING]
        .nunique()
        .reset_index(name='N_Recordings')
    )
    if not rec_counts.empty:
        max_rec = int(rec_counts['N_Recordings'].max())
        threshold = max_rec if MIN_RECORDINGS is None else MIN_RECORDINGS
        low_n = rec_counts[rec_counts['N_Recordings'] < threshold]
        print(f"[{label}] Recordings per subject x channel: "
              f"max {max_rec}, min {int(rec_counts['N_Recordings'].min())}.")
        if not low_n.empty:
            print(f"[{label}] Warning: {len(low_n)} subject x channel means "
                  f"built from fewer than {threshold} recordings. "
                  f"First 10:")
            print(low_n.head(10).to_string(index=False))

    wide = subject_means_long.pivot(
        index=COL_ID, columns=COL_CHANNEL, values=COL_ENTROPY
    )
    wide = wide[sorted(wide.columns, key=channel_sort_key)]
    wide.columns = [str(c) for c in wide.columns]
    wide.index.name = COL_ID
    wide = wide.sort_index()

    # Coverage as a matrix aligned to `wide`, for masking and reporting.
    coverage = (
        rec_counts.pivot(index=COL_ID, columns=COL_CHANNEL, values='N_Recordings')
        if not rec_counts.empty else pd.DataFrame(index=wide.index)
    )
    coverage.columns = [str(c) for c in coverage.columns]
    coverage = coverage.reindex(index=wide.index, columns=wide.columns).fillna(0)

    print(f"[{label}] Subject x channel matrix: {wide.shape}")

    if EXPECTED_N_CHANNELS is not None:
        expected = [str(c) for c in range(1, EXPECTED_N_CHANNELS + 1)]
        missing = [c for c in expected if c not in wide.columns]
        extra   = [c for c in wide.columns if c not in expected]
        if missing:
            print(f"[{label}] Warning: channels absent from the data: {missing}")
        if extra:
            print(f"[{label}] Note: channels outside 1..{EXPECTED_N_CHANNELS}: "
                  f"{extra}")
        if not missing and not extra:
            print(f"[{label}] All {EXPECTED_N_CHANNELS} channels present.")

    return wide, coverage


def report_missingness(wide, label, out_dir):
    """
    Describe what is missing. Nothing is dropped here except channels with
    too few observations to define any distance at all, which is arithmetic
    rather than a policy choice.
    """
    report = pd.concat([
        pd.DataFrame({
            'unit': 'channel',
            'name': wide.columns,
            'n_observed': wide.notna().sum().values,
            'n_total': wide.shape[0],
        }),
        pd.DataFrame({
            'unit': 'subject',
            'name': wide.index,
            'n_observed': wide.notna().sum(axis=1).values,
            'n_total': wide.shape[1],
        }),
    ], ignore_index=True)
    report['frac_missing'] = 1 - report['n_observed'] / report['n_total']
    report.to_csv(out_dir / 'missingness_report.csv', index=False)

    n_missing = int(wide.isna().sum().sum())
    print(f"[{label}] Missing cells: {n_missing} of {wide.size} "
          f"({n_missing / wide.size:.1%}). None will be filled.")
    if n_missing:
        worst_chan = (1 - wide.notna().mean(axis=0)).sort_values(ascending=False)
        worst_subj = (1 - wide.notna().mean(axis=1)).sort_values(ascending=False)
        top_chan = worst_chan[worst_chan > 0].head(5)
        top_subj = worst_subj[worst_subj > 0].head(5)
        if len(top_chan):
            print(f"[{label}] Most incomplete channels: "
                  + ", ".join(f"{c} ({f:.0%})" for c, f in top_chan.items()))
        if len(top_subj):
            print(f"[{label}] Most incomplete subjects: "
                  + ", ".join(f"{s} ({f:.0%})" for s, f in top_subj.items()))

    # A channel needs at least 2 observed subjects to have any variance, and
    # z-scoring needs a non-zero SD. These cannot enter a distance at all.
    n_obs = wide.notna().sum(axis=0)
    sd = wide.std(axis=0)
    unusable = wide.columns[(n_obs < 2) | (sd.isna()) | (sd < 1e-12)].tolist()
    if unusable:
        print(f"[{label}] {len(unusable)} channel(s) have fewer than 2 observed "
              f"subjects or no variance, so no distance can be computed for "
              f"them. Excluded from clustering only, still present in "
              f"subject_channel_entropy.csv: {unusable}")
        wide_for_clustering = wide.drop(columns=unusable)
    else:
        wide_for_clustering = wide

    if wide_for_clustering.shape[1] < 2:
        raise ValueError(
            f"[{label}] Fewer than 2 usable channels. Nothing to cluster."
        )
    return wide_for_clustering, unusable


def zscore_channels(wide, label):
    """
    Z-score each channel across the subjects where it was observed.

    NaNs are preserved. Each channel's mean and SD come from its own observed
    values, so a channel measured in 30 subjects is standardised on those 30
    and no value is invented for the rest.
    """
    matrix = wide.values.T.astype(float)             # channels x subjects
    mean = np.nanmean(matrix, axis=1, keepdims=True)
    sd   = np.nanstd(matrix, axis=1, keepdims=True)
    zscored = (matrix - mean) / sd

    obs = np.isfinite(zscored)
    print(f"[{label}] Z-scored matrix: {zscored.shape} (channels x subjects), "
          f"{int(obs.sum())} observed values, {int((~obs).sum())} still missing.")
    print(f"[{label}]   observations per channel: min {int(obs.sum(axis=1).min())}, "
          f"median {int(np.median(obs.sum(axis=1)))}, "
          f"max {int(obs.sum(axis=1).max())}")
    return zscored


def _distance_core(zscored):
    """Pairwise-complete channel distances. Returns (D with NaN where n_shared < 2, n_shared)."""
    observed = np.isfinite(zscored)
    M = observed.astype(float)
    A = np.where(observed, zscored, 0.0)
    n_shared = M @ M.T
    n_subjects = zscored.shape[1]

    Sxy = A @ A.T
    Sxx = (A ** 2) @ M.T
    Syy = M @ (A ** 2).T

    with np.errstate(divide='ignore', invalid='ignore'):
        if DISTANCE_METRIC == 'euclidean_scaled':
            d2 = (Sxx + Syy - 2 * Sxy) * (n_subjects / n_shared)
            D = np.sqrt(np.maximum(d2, 0.0))
        elif DISTANCE_METRIC == 'correlation':
            mean_x = (A @ M.T) / n_shared
            mean_y = (M @ A.T) / n_shared
            cov   = Sxy / n_shared - mean_x * mean_y
            var_x = Sxx / n_shared - mean_x ** 2
            var_y = Syy / n_shared - mean_y ** 2
            r = cov / np.sqrt(np.maximum(var_x, 0) * np.maximum(var_y, 0))
            D = 1.0 - np.clip(r, -1.0, 1.0)
        else:
            raise ValueError(
                f"Unknown DISTANCE_METRIC: '{DISTANCE_METRIC}'. Must be "
                f"'euclidean_scaled' or 'correlation'."
            )

    D = np.where(n_shared < 2, np.nan, D)
    np.fill_diagonal(D, 0.0)
    D = (D + D.T) / 2.0
    return D, n_shared


def pairwise_distance_matrix(zscored, channel_names, label, out_dir):
    """
    Channel-to-channel distances from pairwise-complete observations.

    For each pair, only subjects with both channels observed contribute. The
    Euclidean option rescales by N / n_shared so a pair measured in 20
    subjects is comparable to a pair measured in 45, which is what keeps the
    linkage from preferring whichever pairs happen to overlap least.
    """
    n_subjects = zscored.shape[1]
    D, n_shared = _distance_core(zscored)

    # Overlap diagnostics
    iu = np.triu_indices_from(n_shared, k=1)
    overlaps = n_shared[iu]
    print(f"[{label}] Pairwise overlap: min {int(overlaps.min())}, "
          f"median {int(np.median(overlaps))}, max {int(overlaps.max())} "
          f"subjects (of {n_subjects}).")
    thin = int((overlaps < MIN_PAIR_OVERLAP).sum())
    if thin:
        print(f"[{label}] Warning: {thin} of {len(overlaps)} channel pairs "
              f"({thin / len(overlaps):.1%}) share fewer than "
              f"{MIN_PAIR_OVERLAP} subjects. Their distances are noisy.")

    pd.DataFrame(n_shared.astype(int), index=channel_names,
                 columns=channel_names).to_csv(
        out_dir / 'channel_pair_overlap.csv')

    undefined = np.isnan(D)
    n_undefined = int(undefined[iu].sum())
    if n_undefined:
        substitute = np.nanmedian(D[iu])
        print(f"[{label}] Warning: {n_undefined} pair(s) share fewer than 2 "
              f"subjects, so no distance exists for them. Substituting the "
              f"median distance ({substitute:.3f}) so the linkage can run. "
              f"Those channels' placement is not supported by data. See "
              f"channel_pair_overlap.csv.")
        D = np.where(undefined, substitute, D)
        np.fill_diagonal(D, 0.0)

    pd.DataFrame(D, index=channel_names, columns=channel_names).to_csv(
        out_dir / 'channel_distance_matrix.csv')

    return D


def annotate_membership(membership, wide, label):
    """Add per-channel coverage so sparse channels are visible in the table."""
    n_obs = wide.notna().sum(axis=0)
    membership = membership.copy()
    membership['n_subjects_observed'] = membership['channel'].map(n_obs)
    membership['frac_missing'] = 1 - membership['n_subjects_observed'] / wide.shape[0]
    sparse = membership[membership['frac_missing'] > 0.5]
    if len(sparse):
        print(f"[{label}] Caution: {len(sparse)} channel(s) were observed in "
              f"fewer than half the subjects, so their region assignment "
              f"rests on thin evidence: "
              + ", ".join(f"{r.channel} -> {r.region} "
                          f"({r.n_subjects_observed} subjects)"
                          for r in sparse.itertuples()))
    return membership


def cluster_channels(D, channel_names, n_clusters, label, out_dir):
    """Linkage on the precomputed distance matrix, dendrogram, flat clusters."""
    if n_clusters < 2:
        raise ValueError("N_CLUSTERS must be at least 2.")
    if n_clusters > len(channel_names):
        raise ValueError(
            f"N_CLUSTERS ({n_clusters}) exceeds the number of channels "
            f"({len(channel_names)})."
        )

    print(f"[{label}] Running {LINKAGE_METHOD} linkage on the "
          f"{DISTANCE_METRIC} distance matrix.")
    condensed = squareform(D, checks=False)
    Z = linkage(condensed, method=LINKAGE_METHOD)

    # With pairwise-complete distances the matrix is not guaranteed to be
    # embeddable in Euclidean space, which can produce a non-monotonic
    # dendrogram. Rare unless overlap is very thin, but worth knowing about.
    inversions = int((np.diff(Z[:, 2]) < -1e-9).sum())
    if inversions:
        print(f"[{label}] Warning: {inversions} inversion(s) in the linkage "
              f"heights. The pairwise-complete distances are mildly "
              f"non-Euclidean, usually a sign of thin overlap. Consider "
              f"DISTANCE_METRIC='correlation' with LINKAGE_METHOD='average'.")

    coph, _ = cophenet(Z, condensed)
    print(f"[{label}] Cophenetic correlation: {coph:.3f} "
          f"(how faithfully the tree represents the distances).")

    # Drawn sideways (channels down the page) so all channel labels stay at 8 pt within the
    # print width (FIG_WIDTH_IN); the figure is tall instead (about 0.12 in per channel).
    n_leaves = len(channel_names)
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, max(4.0, 0.12 * n_leaves + 1.3)))
    dendrogram(
        Z,
        labels=channel_names,
        orientation='left',
        leaf_font_size=8,
        color_threshold=0,
        ax=ax,
    )
    ax.set_title(f"{LINKAGE_METHOD.capitalize()} linkage dendrogram, "
                 f"EEG channels ({label})", fontsize=9)
    ax.set_ylabel("Channel", fontsize=8)
    ax.set_xlabel(f"{LINKAGE_METHOD.capitalize()} distance", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    # Draw the cut BETWEEN the merge that would leave n_clusters - 1 clusters and the
    # one just below it, so the line never lies on a merge bar.
    upper = Z[-(n_clusters - 1), 2]
    lower = Z[-n_clusters, 2] if n_clusters <= len(Z) else 0.0
    ax.axvline(
        x=(upper + lower) / 2.0,
        color='red', linestyle='--', linewidth=1.2,
        label=f'Cut for {n_clusters} clusters',
    )
    ax.legend(fontsize=8, loc='upper left')
    plt.tight_layout()
    plt.savefig(out_dir / 'dendrogram.png', dpi=FIG_DPI)
    plt.close(fig)
    print(f"[{label}] Dendrogram saved. Inspect it and revisit N_CLUSTERS "
          f"(currently {n_clusters}).")

    labels = fcluster(Z, t=n_clusters, criterion='maxclust')
    membership = pd.DataFrame({
        'channel': channel_names,
        'region':  [f'region_{c}' for c in labels],
    })
    membership = membership.sort_values(
        by=['region', 'channel'],
        key=lambda s: s.map(channel_sort_key) if s.name == 'channel' else s,
    ).reset_index(drop=True)

    print(f"[{label}] Cluster assignments (N={n_clusters}):")
    for region, region_channels in iter_regions(membership):
        print(f"    {region} ({len(region_channels)} channels): {region_channels}")

    return membership


# =============================================================================
# %% PARTICIPANT NORMALISATION AND GLOBAL FACTOR
# =============================================================================

def normalize_participants(zscored, mode=None, min_channels=None):
    """
    Normalise each participant (column) ACROSS channels. `zscored` is channels x subjects and has
    already been standardised per channel across subjects. NaNs are respected. Returns a copy
    (or the input unchanged for 'none').
    """
    mode = PARTICIPANT_NORMALIZATION if mode is None else mode
    if mode == 'none':
        return zscored
    if mode not in ('center', 'zscore', 'regress'):
        raise ValueError(f"Unknown PARTICIPANT_NORMALIZATION '{mode}'. "
                         f"Use 'none', 'center', 'zscore' or 'regress'.")
    min_channels = PARTICIPANT_NORM_MIN_CHANNELS if min_channels is None else min_channels
    n_obs = np.isfinite(zscored).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        level = np.nanmean(zscored, axis=0)                 # each participant's mean over channels
        if mode == 'regress':
            level = np.where(n_obs >= min_channels, level, np.nan)
            lv = level - np.nanmean(level)
            out = np.full_like(zscored, np.nan)
            for i in range(zscored.shape[0]):
                m = np.isfinite(zscored[i]) & np.isfinite(lv)
                if m.sum() < 3 or np.var(lv[m]) < 1e-12:
                    continue
                beta = np.cov(lv[m], zscored[i, m])[0, 1] / np.var(lv[m], ddof=1)
                resid = zscored[i, m] - beta * lv[m]
                sd = resid.std()
                if sd > 1e-12:
                    out[i, m] = (resid - resid.mean()) / sd     # re-standardise the channel
            return out
        out = zscored - level[None, :]
        if mode == 'zscore':
            sd = np.nanstd(out, axis=0, keepdims=True)
            out = out / np.where(sd > 1e-12, sd, np.nan)
    out[:, n_obs < min_channels] = np.nan
    return out


def _pairwise_corr(z):
    """Pairwise-complete channel x channel correlation of a channels x subjects matrix."""
    obs = np.isfinite(z)
    M = obs.astype(float)
    A = np.where(obs, z, 0.0)
    n = M @ M.T
    with np.errstate(invalid='ignore', divide='ignore'):
        mx, my = (A @ M.T) / n, (M @ A.T) / n
        cov = (A @ A.T) / n - mx * my
        vx = ((A ** 2) @ M.T) / n - mx ** 2
        vy = (M @ (A ** 2).T) / n - my ** 2
        r = cov / np.sqrt(np.maximum(vx, 0) * np.maximum(vy, 0))
    r = np.where(n < 3, 0.0, np.clip(np.nan_to_num(r, nan=0.0), -1, 1))
    np.fill_diagonal(r, 1.0)
    return r


def global_factor_diagnostic(z_plain, z_norm, mode, label, out_dir):
    """
    Share of channel covariance carried by the first principal component, before and (if a
    participant normalisation is on) after it. A large first component means one factor shared
    by all channels, typically each person's overall entropy level, dominates the structure.
    """
    items = [('channel_zscore_only', z_plain)]
    if mode != 'none':
        items.append((f'plus_participant_{mode}', z_norm))
    rows = []
    for name, z in items:
        r = _pairwise_corr(z)
        ev = np.sort(np.linalg.eigvalsh(r))[::-1]
        iu = np.triu_indices_from(r, k=1)
        rows.append({'matrix': name, 'n_channels': r.shape[0], 'pc1_share': ev[0] / r.shape[0],
                     'pc2_share': ev[1] / r.shape[0], 'mean_pairwise_r': float(r[iu].mean())})
    tab = pd.DataFrame(rows)
    tab.to_csv(out_dir / 'global_factor_diagnostic.csv', index=False)
    base = tab.iloc[0]
    verdict = ('one shared factor dominates, so removing each participant\'s level is worth testing'
               if base.pc1_share > 0.5 else
               'a substantial shared factor, worth testing a participant normalisation'
               if base.pc1_share > 0.25 else 'no dominant shared factor')
    print(f"[{label}] Global factor: PC1 explains {base.pc1_share:.1%} of channel covariance "
          f"(mean pairwise r = {base.mean_pairwise_r:.3f}): {verdict}. Rule of thumb, not a test.")
    if len(tab) > 1:
        after = tab.iloc[1]
        print(f"[{label}]   after '{mode}': PC1 {after.pc1_share:.1%}, mean pairwise r {after.mean_pairwise_r:.3f}.")
        if mode == 'center' and DISTANCE_METRIC == 'euclidean_scaled':
            print(f"[{label}]   Note: 'center' changes these correlations but NOT the Euclidean distances "
                  f"the clustering uses, so it has no effect on the regions with DISTANCE_METRIC = "
                  f"'euclidean_scaled'.")
    return tab


def weighted_channel_mean(source, channels, weights=None):
    """Observed-channel mean; zero total weight yields NaN, never a fallback mean."""
    vals = source.reindex(columns=channels)
    if weights is None:
        return vals.mean(axis=1)
    w = weights.reindex(channels)
    if w.isna().any() or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError('Every regional channel needs a finite nonnegative weight.')
    den = vals.notna().mul(w, axis=1).sum(axis=1)
    return vals.mul(w, axis=1).sum(axis=1).div(den.where(den > 0))


def regional_deviation(source, membership, label, what, weights=None):
    """
    Per-subject overall level (mean over that subject's observed clustered channels) and each
    region's deviation from it: weighted regional mean minus UNWEIGHTED level.
    Only unweighted deviations obey a channel-count-weighted zero-sum identity;
    weighted deviations about an unweighted level need not be rank deficient. Level and
    deviations are NOT uncorrelated by construction: a region whose values vary more across
    subjects than the others will have a deviation that tracks the level. The largest |r| is
    printed so you can check. `source` is subjects x channels (raw entropy, or channel z-scores).
    """
    avail = set(source.columns)
    chans = [c for c in membership['channel'] if c in avail]
    level = source[chans].mean(axis=1)
    out = pd.DataFrame(index=source.index)
    out.index.name = COL_ID
    out['level'] = level
    for region, region_channels in iter_regions(membership):
        ch = [c for c in region_channels if c in avail]
        out[f'{region}_dev'] = weighted_channel_mean(source, ch, weights) - level if ch else np.nan
    dev_cols = [c for c in out.columns if c.endswith('_dev')]
    worst = max((abs(out['level'].corr(out[c])) for c in dev_cols), default=np.nan)
    print(f"[{label}] Deviation scores ({what}): largest |r| between level and a deviation = {worst:.2f}.")
    return out.reset_index()


def compare_participant_normalization(zscored, channel_names, df_cond, current_k, label, out_dir):
    """Reproducibility at the current k under each participant normalisation. Advisory."""
    global PARTICIPANT_NORMALIZATION, K_RANGE
    saved = (PARTICIPANT_NORMALIZATION, K_RANGE)
    rows = []
    try:
        for mode in ('none', 'center', 'zscore', 'regress'):
            PARTICIPANT_NORMALIZATION, K_RANGE = mode, (current_k, current_k)
            zn = normalize_participants(zscored, mode)
            D_m, _ = _distance_core(zn)
            sub = out_dir / 'normalization_comparison' / mode
            sub.mkdir(parents=True, exist_ok=True)
            tab = k_sweep(D_m, zn, channel_names, df_cond, current_k, f'{label}:{mode}', sub,
                          verbose=False, make_figure=False)
            r = tab.iloc[0].to_dict()
            r['participant_normalization'] = mode
            rows.append(r)
    finally:
        PARTICIPANT_NORMALIZATION, K_RANGE = saved
    cols = ['participant_normalization', 'min_region_size', 'mean_silhouette', 'boot_ari_mean',
            'split_half_ari_mean', 'leave_one_out_ari_mean']
    res = pd.DataFrame(rows)
    res = res[[c for c in cols if c in res.columns]]
    res.to_csv(out_dir / 'normalization_comparison.csv', index=False)
    print(f"[{label}] Participant normalisation compared at k = {current_k} "
          f"(ARI: 0 = chance, 1 = identical; normalization_comparison.csv):")
    print(res.round(3).to_string(index=False))
    if DISTANCE_METRIC == 'euclidean_scaled':
        print(f"[{label}]   'center' equals 'none' by construction under DISTANCE_METRIC = "
              f"'euclidean_scaled'. The informative contrasts are 'zscore' and 'regress'.")
    print(f"[{label}]   Prefer a mode only if it clearly improves split-half and leave-one-out "
          f"agreement, and decide before looking at clinical data. Current setting: "
          f"'{PARTICIPANT_NORMALIZATION}'.")
    return res


# =============================================================================
# %% METRIC / LINKAGE COMPARISON
# =============================================================================

def _match_labels(ref, lab):
    """Relabel `lab` to agree with `ref` as much as possible (Hungarian matching on the
    contingency table). Returns (relabelled array, fraction of channels in the same region)."""
    from scipy.optimize import linear_sum_assignment
    ru, ri = np.unique(ref, return_inverse=True)
    lu, li = np.unique(lab, return_inverse=True)
    cont = np.zeros((len(ru), len(lu)))
    np.add.at(cont, (ri, li), 1)
    rr, cc = linear_sum_assignment(-cont)
    mapping = {lu[c]: ru[r] for r, c in zip(rr, cc)}
    new = np.array([mapping.get(v, -1) for v in lab])
    return new, float(np.mean(new == ref))


def compare_metrics(zscored, channel_names, df_cond, current_k, label, out_dir):
    """Cluster under several distance metric / linkage configurations and compare them."""
    global DISTANCE_METRIC, LINKAGE_METHOD, K_RANGE
    primary = (DISTANCE_METRIC, LINKAGE_METHOD)
    configs = [primary] + [tuple(c) for c in METRIC_COMPARISON_CONFIGS if tuple(c) != primary]
    saved = (DISTANCE_METRIC, LINKAGE_METHOD, K_RANGE)
    labels, rows = {}, []
    try:
        for metric, method in configs:
            DISTANCE_METRIC, LINKAGE_METHOD, K_RANGE = metric, method, (current_k, current_k)
            name = f"{metric} + {method}"
            D_c, _ = _distance_core(zscored)
            Df = _fill_undefined(D_c.copy())
            condensed = squareform(Df, checks=False)
            Zc = linkage(condensed, method=method)
            lab = fcluster(Zc, t=current_k, criterion='maxclust')
            labels[name] = lab
            coph, _ = cophenet(Zc, condensed)
            sub = out_dir / 'metric_comparison' / f"{metric}_{method}"
            sub.mkdir(parents=True, exist_ok=True)
            tab = k_sweep(D_c, zscored, channel_names, df_cond, current_k, f"{label}:{name}", sub,
                          verbose=False, make_figure=False)
            r = tab.iloc[0]
            rows.append({'configuration': name, 'is_primary': (metric, method) == primary,
                         'region_sizes': ' '.join(str(int(v)) for v in np.sort(np.bincount(lab)[1:])[::-1]),
                         'min_region_size': int(r['min_region_size']),
                         'cophenetic_corr': float(coph), 'mean_silhouette': float(r['mean_silhouette']),
                         'boot_ari_mean': r.get('boot_ari_mean', np.nan),
                         'split_half_ari_mean': r.get('split_half_ari_mean', np.nan),
                         'leave_one_out_ari_mean': r.get('leave_one_out_ari_mean', np.nan)})
    finally:
        DISTANCE_METRIC, LINKAGE_METHOD, K_RANGE = saved

    names = list(labels)
    ref = labels[names[0]]
    matched = {names[0]: ref}
    for r_ in rows:
        n_ = r_['configuration']
        matched[n_], same = _match_labels(ref, labels[n_])
        r_['ari_vs_primary'] = _adjusted_rand(ref, labels[n_])
        r_['pct_channels_same_region_as_primary'] = 100.0 * same
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / 'metric_comparison.csv', index=False)

    agree = pd.DataFrame([[_adjusted_rand(labels[a], labels[b]) for b in names] for a in names],
                         index=names, columns=names)
    agree.to_csv(out_dir / 'metric_agreement.csv')
    mem = pd.DataFrame({'channel': list(channel_names)})
    for n_ in names:
        mem[n_] = [f'region_{v}' for v in matched[n_]]
    mem['all_configurations_agree'] = mem[names].nunique(axis=1) == 1
    mem.to_csv(out_dir / 'metric_comparison_membership.csv', index=False)

    show = res[['configuration', 'region_sizes', 'cophenetic_corr', 'mean_silhouette', 'boot_ari_mean',
                'split_half_ari_mean', 'leave_one_out_ari_mean', 'ari_vs_primary',
                'pct_channels_same_region_as_primary']].copy()
    show['configuration'] = [('* ' if p else '  ') + c for c, p in zip(res['configuration'], res['is_primary'])]
    print(f"[{label}] Metric / linkage comparison at k = {current_k} (* = primary; "
          f"reproducibility as ARI, 0 = chance, 1 = identical):")
    print(show.round(3).to_string(index=False))
    others = res[~res['is_primary']]
    if len(others):
        low = others[others['ari_vs_primary'] < METRIC_AGREE_THRESHOLD]
        if low.empty:
            print(f"[{label}] Every configuration agrees with the primary at ARI >= "
                  f"{METRIC_AGREE_THRESHOLD}: the regions are robust to the metric and linkage. "
                  f"{int(mem['all_configurations_agree'].sum())} of {len(mem)} channels get the same "
                  f"region under all of them.")
        else:
            print(f"[{label}] Regions are NOT robust to the metric and linkage: "
                  + "; ".join(f"{c} agrees at ARI {a:.2f}" for c, a in
                              zip(low['configuration'], low['ari_vs_primary']))
                  + f" (threshold {METRIC_AGREE_THRESHOLD}). The structure is fragile on these grounds.")
    return res


# =============================================================================
# %% CLUSTER CONFIDENCE
# =============================================================================

def _fill_undefined(D):
    """Same substitution the main pipeline uses for pairs with no shared subjects."""
    iu = np.triu_indices_from(D, k=1)
    undefined = np.isnan(D)
    if undefined[iu].any():
        D = np.where(undefined, np.nanmedian(D[iu]), D)
        np.fill_diagonal(D, 0.0)
    return D


def silhouette_verdict(value):
    """Kaufman & Rousseeuw (1990) interpretation bands for the mean silhouette."""
    if value > 0.70:
        return 'strong structure'
    if value > 0.50:
        return 'reasonable structure'
    if value > 0.25:
        return 'weak structure, could be artificial'
    return 'no substantial structure'


def channel_silhouette(D, region_of):
    """Per-channel silhouette from a distance matrix. region_of: array of region labels."""
    n = len(region_of)
    regions = sorted(set(region_of))
    sil = np.zeros(n)
    nearest = np.empty(n, dtype=object)
    for i in range(n):
        own = region_of == region_of[i]
        own_other = own.copy()
        own_other[i] = False
        if own_other.sum() == 0:               # singleton region: silhouette is 0 by convention
            sil[i], nearest[i] = 0.0, None
            continue
        a = D[i, own_other].mean()
        others = {r: D[i, region_of == r].mean() for r in regions if r != region_of[i]}
        near = min(others, key=others.get)
        b = others[near]
        sil[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
        nearest[i] = near
    return sil, nearest


def bootstrap_stability(zscored, region_of, n_clusters, n_boot, seed, label):
    """
    Subject-bootstrap stability of each channel's grouping.

    Each resample draws subjects with replacement, recomputes distances, re-runs the
    linkage and cuts into n_clusters. A channel's stability is the mean, over resamples,
    of the share of its ORIGINAL region-mates that land in the same resampled cluster.
    This does not depend on how the resampled clusters happen to be numbered.
    """
    rng = np.random.default_rng(seed)
    n_ch, n_sub = zscored.shape
    same_orig = region_of[:, None] == region_of[None, :]
    np.fill_diagonal(same_orig, False)
    mates = same_orig.sum(axis=1)
    acc = np.zeros(n_ch)
    done = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n_sub, n_sub)
        Db, _ = _distance_core(zscored[:, idx])
        try:
            Db = _fill_undefined(Db)
            Zb = linkage(squareform(Db, checks=False), method=LINKAGE_METHOD)
            lab = fcluster(Zb, t=n_clusters, criterion='maxclust')
        except Exception:
            continue
        same_b = lab[:, None] == lab[None, :]
        acc += np.where(mates > 0, (same_b & same_orig).sum(axis=1) / np.maximum(mates, 1), np.nan)
        done += 1
    if done == 0:
        return np.full(n_ch, np.nan)
    print(f"[{label}] Bootstrap stability: {done} of {n_boot} resamples usable.")
    return acc / done


def _adjusted_rand(a, b):
    """Adjusted Rand index between two label vectors (0 = chance, 1 = identical)."""
    a, b = np.asarray(a), np.asarray(b)
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    cont = np.zeros((ia.max() + 1, ib.max() + 1))
    np.add.at(cont, (ia, ib), 1)
    c2 = lambda x: x * (x - 1) / 2.0
    sum_ij, sum_a, sum_b = c2(cont).sum(), c2(cont.sum(axis=1)).sum(), c2(cont.sum(axis=0)).sum()
    total = c2(len(a))
    expected = sum_a * sum_b / total if total > 0 else 0.0
    max_idx = 0.5 * (sum_a + sum_b)
    return 1.0 if max_idx == expected else float((sum_ij - expected) / (max_idx - expected))


def _recording_subset_linkage(R, codes, n_subj, keep):
    """
    Linkage on channels using only the recordings flagged in `keep`.
    R: (subject-recording rows x channels) with NaN where unobserved; codes: subject index per row.
    Returns the linkage matrix, or None if the subset cannot be clustered.
    """
    obs = np.isfinite(R[keep])
    sums = np.zeros((n_subj, R.shape[1]))
    cnt = np.zeros((n_subj, R.shape[1]))
    np.add.at(sums, codes[keep], np.where(obs, R[keep], 0.0))
    np.add.at(cnt, codes[keep], obs.astype(float))
    with np.errstate(invalid='ignore', divide='ignore'):
        wide = np.where(cnt > 0, sums / cnt, np.nan)
    wide = wide[cnt.sum(axis=1) > 0]                      # subjects with any data in this subset
    if wide.shape[0] < 3:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        z = (wide - np.nanmean(wide, axis=0, keepdims=True)) / np.nanstd(wide, axis=0, keepdims=True)
    z[~np.isfinite(z)] = np.nan
    try:
        Db, _ = _distance_core(normalize_participants(z.T))
        Db = _fill_undefined(Db)
        return linkage(squareform(Db, checks=False), method=LINKAGE_METHOD)
    except Exception:
        return None


def _cluster_recording_subset(R, codes, n_subj, keep, n_clusters):
    """Cluster labels per channel from a recording subset, or None."""
    Zb = _recording_subset_linkage(R, codes, n_subj, keep)
    return None if Zb is None else fcluster(Zb, t=n_clusters, criterion='maxclust')


def _recording_table(df_cond, channel_names):
    """(subject-recording rows x channels) array, subject code per row, n subjects, row index lists."""
    channel_names = list(channel_names)
    d = df_cond[df_cond[COL_ENTROPY].notna() & df_cond[COL_CHANNEL].isin(channel_names)]
    tab = d.pivot_table(index=[COL_ID, COL_RECORDING], columns=COL_CHANNEL,
                        values=COL_ENTROPY, aggfunc='mean').reindex(columns=channel_names)
    codes, uniq = pd.factorize(tab.index.get_level_values(0))
    rows = [np.where(codes == k)[0] for k in range(len(uniq))]
    return tab.to_numpy(float), codes, len(uniq), rows


def recording_stability(df_cond, channel_names, membership, label, out_dir):
    """
    Recording-based stability of the group solution (see RECORDING_STABILITY_MODES).
    Returns a DataFrame indexed by channel with one stability column per mode, and writes
    recording_stability_summary.csv.
    """
    channel_names = list(channel_names)
    R, codes, n_subj, rows_by_subj = _recording_table(df_cond, channel_names)
    multi = [r for r in rows_by_subj if len(r) >= 2]
    rec_counts = np.array([len(r) for r in rows_by_subj])
    print(f"[{label}] Recording stability: {n_subj} subjects, recordings per subject "
          f"min {rec_counts.min()}, median {int(np.median(rec_counts))}, max {rec_counts.max()}; "
          f"{len(multi)} subjects have >= 2 recordings.")
    if len(multi) < 10:
        print(f"[{label}] Fewer than 10 subjects with >= 2 recordings. Recording stability skipped.")
        return None

    reg_map = dict(zip(membership['channel'], membership['region']))
    full = np.array([reg_map[c] for c in channel_names], dtype=object)
    n_clusters = len(set(full))
    same_orig = full[:, None] == full[None, :]
    np.fill_diagonal(same_orig, False)
    mates = same_orig.sum(axis=1)

    def mate_share(lab):
        same_b = lab[:, None] == lab[None, :]
        return np.where(mates > 0, (same_b & same_orig).sum(axis=1) / np.maximum(mates, 1), np.nan)

    rng = np.random.default_rng(RECORDING_SEED)
    out = pd.DataFrame(index=pd.Index(channel_names, name='channel'))
    summary = []

    for mode in RECORDING_STABILITY_MODES:
        if mode not in ('split_half', 'leave_one_out'):
            raise ValueError(f"Unknown RECORDING_STABILITY_MODES entry '{mode}'.")
        acc, n_used = np.zeros(len(channel_names)), 0
        ari_full, ari_halves = [], []
        for _ in range(N_RECORDING_REPS):
            if mode == 'split_half':
                keep_a = np.zeros(len(R), bool)
                keep_b = np.zeros(len(R), bool)
                for idx in multi:
                    p = rng.permutation(idx)
                    h = (len(p) + 1) // 2
                    keep_a[p[:h]], keep_b[p[h:]] = True, True
                lab_a = _cluster_recording_subset(R, codes, n_subj, keep_a, n_clusters)
                lab_b = _cluster_recording_subset(R, codes, n_subj, keep_b, n_clusters)
                if lab_a is None or lab_b is None:
                    continue
                ari_halves.append(_adjusted_rand(lab_a, lab_b))
                for lab in (lab_a, lab_b):
                    ari_full.append(_adjusted_rand(lab, full))
                acc += 0.5 * (mate_share(lab_a) + mate_share(lab_b))
            else:
                keep = np.ones(len(R), bool)
                for idx in multi:
                    keep[rng.choice(idx)] = False
                lab = _cluster_recording_subset(R, codes, n_subj, keep, n_clusters)
                if lab is None:
                    continue
                ari_full.append(_adjusted_rand(lab, full))
                acc += mate_share(lab)
            n_used += 1
        if n_used == 0:
            print(f"[{label}] Recording stability ({mode}): no usable replicate.")
            continue
        out[f'recording_stability_{mode}'] = acc / n_used
        row = {'mode': mode, 'n_reps_usable': n_used, 'n_subjects_used': len(multi) if mode == 'split_half' else n_subj,
               'ari_vs_full_mean': float(np.mean(ari_full)),
               'ari_vs_full_p2.5': float(np.percentile(ari_full, 2.5)),
               'ari_vs_full_p97.5': float(np.percentile(ari_full, 97.5))}
        txt = (f"[{label}] Recording stability ({mode}, {n_used} reps): agreement with the full "
               f"solution, ARI mean {row['ari_vs_full_mean']:.3f} "
               f"(95% {row['ari_vs_full_p2.5']:.3f} to {row['ari_vs_full_p97.5']:.3f})")
        if ari_halves:
            row.update({'ari_half_vs_half_mean': float(np.mean(ari_halves)),
                        'ari_half_vs_half_p2.5': float(np.percentile(ari_halves, 2.5)),
                        'ari_half_vs_half_p97.5': float(np.percentile(ari_halves, 97.5))})
            txt += (f"; the two halves vs each other, ARI mean {row['ari_half_vs_half_mean']:.3f} "
                    f"(95% {row['ari_half_vs_half_p2.5']:.3f} to {row['ari_half_vs_half_p97.5']:.3f})")
        print(txt + ". ARI: 0 = chance, 1 = identical.")
        summary.append(row)

    if summary:
        pd.DataFrame(summary).to_csv(out_dir / 'recording_stability_summary.csv', index=False)
    return out if out.shape[1] else None


def _pct(x, q):
    return float(np.percentile(x, q)) if len(x) else np.nan


def _k_axes(ax, ylabel, title):
    """Shared styling for the k-sweep panels at print width: 8 pt text, legend under the panel."""
    ax.set_xlabel('Number of regions (k)', fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.set_title(title, fontsize=8.5)
    ax.tick_params(labelsize=8, length=2.5, pad=1.5)
    ax.grid(True, color='#e0e0e0', linewidth=0.6)
    ax.legend(fontsize=8, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.36), borderaxespad=0,
              handlelength=1.6, handletextpad=0.4, labelspacing=0.3)


def k_sweep(D, zscored, channel_names, df_cond, current_k, label, out_dir, verbose=True, make_figure=True):
    """
    Reproducibility of the clustering for every k in K_RANGE (see the settings block).
    Writes k_sweep.csv and k_sweep.png, prints a verdict, returns the table.
    """
    ks = [k for k in range(K_RANGE[0], K_RANGE[1] + 1) if 2 <= k < len(channel_names)]
    Df = _fill_undefined(D.copy())
    Zfull = linkage(squareform(Df, checks=False), method=LINKAGE_METHOD)
    full = {k: fcluster(Zfull, t=k, criterion='maxclust') for k in ks}
    rows = {k: {'k': k} for k in ks}

    for k in ks:
        sizes = np.bincount(full[k])[1:]
        sil, _ = channel_silhouette(Df, full[k])
        rows[k].update({'min_region_size': int(sizes.min()), 'largest_region_size': int(sizes.max()),
                        'meets_min_size': bool(sizes.min() >= MIN_REGION_SIZE),
                        'mean_silhouette': float(np.mean(sil))})

    # subject bootstrap, one linkage per resample, cut at every k
    boot = None
    if N_STABILITY_BOOT and N_STABILITY_BOOT > 0:
        rng = np.random.default_rng(STABILITY_SEED + 11)
        n_sub = zscored.shape[1]
        boot = np.full((N_STABILITY_BOOT, len(ks)), np.nan)
        for b in range(N_STABILITY_BOOT):
            Db, _ = _distance_core(zscored[:, rng.integers(0, n_sub, n_sub)])
            try:
                Zb = linkage(squareform(_fill_undefined(Db), checks=False), method=LINKAGE_METHOD)
            except Exception:
                continue
            for j, k in enumerate(ks):
                boot[b, j] = _adjusted_rand(fcluster(Zb, t=k, criterion='maxclust'), full[k])

    # recording split-half and leave-one-out, one linkage per replicate, cut at every k
    half = half_full = loo = None
    R, codes, n_subj, rows_by_subj = _recording_table(df_cond, channel_names)
    multi = [r for r in rows_by_subj if len(r) >= 2]
    if RECORDING_STABILITY_MODES and len(multi) >= 10:
        rng = np.random.default_rng(RECORDING_SEED + 11)
        half = np.full((N_RECORDING_REPS, len(ks)), np.nan)
        half_full = np.full((N_RECORDING_REPS, len(ks)), np.nan)
        loo = np.full((N_RECORDING_REPS, len(ks)), np.nan)
        for rep_i in range(N_RECORDING_REPS):
            if 'split_half' in RECORDING_STABILITY_MODES:
                ka, kb = np.zeros(len(R), bool), np.zeros(len(R), bool)
                for idx in multi:
                    p = rng.permutation(idx)
                    h = (len(p) + 1) // 2
                    ka[p[:h]], kb[p[h:]] = True, True
                Za = _recording_subset_linkage(R, codes, n_subj, ka)
                Zb_ = _recording_subset_linkage(R, codes, n_subj, kb)
                if Za is not None and Zb_ is not None:
                    for j, k in enumerate(ks):
                        la, lb = (fcluster(Za, t=k, criterion='maxclust'),
                                  fcluster(Zb_, t=k, criterion='maxclust'))
                        half[rep_i, j] = _adjusted_rand(la, lb)
                        half_full[rep_i, j] = 0.5 * (_adjusted_rand(la, full[k]) + _adjusted_rand(lb, full[k]))
            if 'leave_one_out' in RECORDING_STABILITY_MODES:
                keep = np.ones(len(R), bool)
                for idx in multi:
                    keep[rng.choice(idx)] = False
                Zl = _recording_subset_linkage(R, codes, n_subj, keep)
                if Zl is not None:
                    for j, k in enumerate(ks):
                        loo[rep_i, j] = _adjusted_rand(fcluster(Zl, t=k, criterion='maxclust'), full[k])
    elif RECORDING_STABILITY_MODES:
        print(f"[{label}] k sweep: fewer than 10 subjects with >= 2 recordings, recording-based checks skipped.")

    def put(name, arr):
        if arr is None or np.all(np.isnan(arr)):
            return
        for j, k in enumerate(ks):
            col = arr[:, j][np.isfinite(arr[:, j])]
            rows[k][f'{name}_mean'] = float(col.mean()) if len(col) else np.nan
            rows[k][f'{name}_p2.5'] = _pct(col, 2.5)
            rows[k][f'{name}_p97.5'] = _pct(col, 97.5)

    put('boot_ari', boot)
    put('split_half_ari', half)
    put('split_half_ari_vs_full', half_full)
    put('leave_one_out_ari', loo)

    # ---- prespecified selection rule ----
    if half is not None and not np.all(np.isnan(half)):
        prim, prim_name = half, 'split-half ARI (half vs half)'
    elif boot is not None:
        prim, prim_name = boot, 'subject-bootstrap ARI'
        print(f"[{label}] k sweep: using the subject-bootstrap ARI as the criterion because split-half "
              f"was not available.")
    else:
        prim, prim_name = None, None
    eligible = [j for j, k in enumerate(ks) if rows[k]['meets_min_size']]
    verdict, best_k = None, None
    if prim is None:
        verdict = 'No resampling criterion was available, so no k can be recommended.'
    elif not eligible:
        verdict = (f'No k in {K_RANGE[0]}..{K_RANGE[1]} has every region at >= {MIN_REGION_SIZE} channels, '
                   f'so no k can be recommended.')
    else:
        means = {j: np.nanmean(prim[:, j]) for j in eligible}
        jb = max(means, key=means.get)
        best_k = ks[jb]
        win, gain = {}, {}
        for j in eligible:
            if j == jb:
                continue
            ok = np.isfinite(prim[:, jb]) & np.isfinite(prim[:, j])
            win[ks[j]] = float(np.mean((prim[ok, jb] > prim[ok, j]) + 0.5 * (prim[ok, jb] == prim[ok, j])))
            gain[ks[j]] = float(np.mean(prim[ok, jb] - prim[ok, j]))
        for k in ks:
            rows[k]['win_fraction_of_best'] = win.get(k, np.nan)
            rows[k]['mean_gain_of_best'] = gain.get(k, np.nan)
        weak = sorted(k for k in win if win[k] < K_PEAK_WIN_FRACTION or gain[k] < K_MIN_ARI_GAIN)
        if not win:
            verdict = f'Only k = {best_k} is eligible.'
        elif not weak:
            verdict = (f'Clear peak at k = {best_k}: against every other eligible k it wins in at least '
                       f'{K_PEAK_WIN_FRACTION:.0%} of paired replicates and by at least {K_MIN_ARI_GAIN} '
                       f'ARI on average ({prim_name}).')
        else:
            verdict = (f'No clear peak. k = {best_k} has the highest mean {prim_name} but does not clearly '
                       f'beat k = {weak} (needs a win in {K_PEAK_WIN_FRACTION:.0%} of paired replicates and '
                       f'a mean gain of {K_MIN_ARI_GAIN}). Reproducibility is flat across these k, so on '
                       f'these grounds the choice of k is arbitrary.')

    tab = pd.DataFrame([rows[k] for k in ks])
    tab['is_current_N_CLUSTERS'] = tab['k'] == current_k
    tab['recommended'] = tab['k'] == best_k if (verdict or '').startswith('Clear peak') else False
    tab.to_csv(out_dir / 'k_sweep.csv', index=False)
    if not make_figure and not verbose:
        return tab

    cols = [c for c in ['k', 'min_region_size', 'meets_min_size', 'mean_silhouette', 'boot_ari_mean',
                        'split_half_ari_mean', 'leave_one_out_ari_mean', 'win_fraction_of_best', 'mean_gain_of_best'] if c in tab]
    print(f"[{label}] k sweep (min region size {MIN_REGION_SIZE}, criterion: {prim_name}):")
    print(tab[cols].round(3).to_string(index=False))
    print(f"[{label}] {verdict}")
    if current_k in ks:
        print(f"[{label}] Current N_CLUSTERS = {current_k}. k_sweep does not change it; set N_CLUSTERS yourself.")

    if not make_figure:
        return tab

    # ---- figure ----
    fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH_IN, 3.6))
    x = np.array(ks)
    ok_mask = tab['meets_min_size'].to_numpy()

    def panel(ax, series, title, ylabel):
        for name, colr, lab in series:
            if f'{name}_mean' not in tab:
                continue
            m = tab[f'{name}_mean'].to_numpy(float)
            ax.fill_between(x, tab[f'{name}_p2.5'].to_numpy(float), tab[f'{name}_p97.5'].to_numpy(float),
                            color=colr, alpha=0.15, linewidth=0)
            ax.plot(x, m, color=colr, linewidth=1.2, label=lab)
            ax.scatter(x[ok_mask], m[ok_mask], color=colr, s=14, zorder=3)
            ax.scatter(x[~ok_mask], m[~ok_mask], facecolor='white', edgecolor=colr, s=14, zorder=3)
        ax.axvline(current_k, color='red', linestyle='--', linewidth=1, label=f'current N_CLUSTERS = {current_k}')
        if best_k is not None and verdict.startswith('Clear peak'):
            ax.axvline(best_k, color='#2e7d32', linestyle=':', linewidth=1.2, label=f'peak k = {best_k}')
        ax.set_xticks(ks)
        _k_axes(ax, ylabel, title)

    ax0 = axes[0]
    sil_m = tab['mean_silhouette'].to_numpy(float)
    ax0.plot(x, sil_m, color='#1f4e79', linewidth=1.2, label='mean silhouette')
    ax0.scatter(x[ok_mask], sil_m[ok_mask], color='#1f4e79', s=14, zorder=3)
    ax0.scatter(x[~ok_mask], sil_m[~ok_mask], facecolor='white', edgecolor='#1f4e79', s=14, zorder=3)
    ax0.axvline(current_k, color='red', linestyle='--', linewidth=1, label=f'current N_CLUSTERS = {current_k}')
    ax0.axhline(0, color='#90a4ae', linewidth=0.8)
    ax0.set_xticks(ks)
    _k_axes(ax0, 'Mean silhouette', 'Silhouette\n(not used in the rule)')
    panel(axes[1], [('boot_ari', '#8e44ad', 'subject bootstrap')], 'Subject-bootstrap agreement\nwith full solution', 'Adjusted Rand index')
    panel(axes[2], [('split_half_ari', '#d35400', 'split-half: half vs half'),
                    ('leave_one_out_ari', '#16a085', 'leave-one-out vs full')],
          'Recording-based\nagreement', 'Adjusted Rand index')
    for ax in axes[1:]:
        ax.set_ylim(min(-0.05, ax.get_ylim()[0]), 1.02)
    fig.suptitle(f"Choosing k ({label}). Hollow markers: smallest region has fewer than {MIN_REGION_SIZE} channels.\n"
                 f"Bands: 2.5th to 97.5th percentile over replicates.", fontsize=9, y=0.99)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.74, bottom=0.42, wspace=0.42)
    fig.savefig(out_dir / 'k_sweep.png', dpi=FIG_DPI, bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)
    print(f"[{label}] Saved {out_dir / 'k_sweep.png'}")
    return tab


def cluster_confidence(D, zscored, channel_names, membership, label, out_dir, rec_stab=None):
    """Silhouette + bootstrap stability per channel. Writes two CSVs, returns the channel table."""
    reg_map = dict(zip(membership['channel'], membership['region']))
    region_of = np.array([reg_map[c] for c in channel_names], dtype=object)
    Df = _fill_undefined(D.copy())
    sil, nearest = channel_silhouette(Df, region_of)

    stab = np.full(len(channel_names), np.nan)
    if N_STABILITY_BOOT and N_STABILITY_BOOT > 0:
        stab = bootstrap_stability(zscored, region_of, len(set(region_of)),
                                   N_STABILITY_BOOT, STABILITY_SEED, label)

    conf = pd.DataFrame({'channel': channel_names, 'region': region_of,
                         'silhouette': sil, 'nearest_other_region': nearest,
                         'stability': stab})
    rec_cols = []
    if rec_stab is not None:
        conf = conf.merge(rec_stab.reset_index(), on='channel', how='left')
        rec_cols = list(rec_stab.columns)
    conf = conf.sort_values(['region', 'channel'],
                            key=lambda c: c.map(channel_sort_key) if c.name == 'channel' else c
                            ).reset_index(drop=True)
    conf.to_csv(out_dir / 'channel_cluster_confidence.csv', index=False)

    summ = conf.groupby('region').agg(
        n_channels=('channel', 'size'),
        mean_silhouette=('silhouette', 'mean'), min_silhouette=('silhouette', 'min'),
        n_negative_silhouette=('silhouette', lambda v: int((v < 0).sum())),
        mean_stability=('stability', 'mean'), min_stability=('stability', 'min')).reset_index()
    for c in rec_cols:
        summ[f'mean_{c}'] = conf.groupby('region')[c].mean().reindex(summ['region']).values
    # Expected stability if channels were assigned at random to regions of these sizes:
    # the probability that a given other channel shares the channel's region.
    sizes = conf['region'].value_counts().to_numpy(float)
    n_ch = sizes.sum()
    summ['chance_stability'] = float((sizes * (sizes - 1)).sum() / (n_ch * (n_ch - 1))) if n_ch > 1 else np.nan
    summ['_order'] = summ['region'].map(region_sort_key)
    summ = summ.sort_values('_order').drop(columns='_order').reset_index(drop=True)
    summ.to_csv(out_dir / 'cluster_confidence_summary.csv', index=False)

    overall = float(np.mean(sil))
    print(f"[{label}] Cluster confidence: mean silhouette {overall:.3f} "
          f"({silhouette_verdict(overall)}).")
    print(f"[{label}]   Stability values are not chance-corrected. Random grouping into regions "
          f"of these sizes would give about {summ['chance_stability'].iloc[0]:.2f}.")
    for r in summ.itertuples():
        stab_txt = '' if np.isnan(r.mean_stability) else f", mean stability {r.mean_stability:.2f}"
        for c in rec_cols:
            stab_txt += f", {c.replace('recording_stability_', 'rec. ')} {getattr(r, 'mean_' + c):.2f}"
        print(f"    {r.region}: {r.n_channels} ch, mean silhouette {r.mean_silhouette:.3f}"
              f" (min {r.min_silhouette:.3f}, {r.n_negative_silhouette} negative){stab_txt}")
    return conf


def channel_weights(conf, label):
    """Series of weights indexed by channel, or None when WEIGHT_BY == 'none'."""
    if WEIGHT_BY == 'none':
        return None
    if conf is None:
        raise ValueError("WEIGHT_BY needs COMPUTE_CLUSTER_CONFIDENCE = True.")
    if WEIGHT_BY == 'silhouette':
        w = conf['silhouette'].clip(lower=WEIGHT_FLOOR, upper=1.0)
    elif WEIGHT_BY == 'stability':
        if conf['stability'].isna().all():
            raise ValueError("WEIGHT_BY = 'stability' needs N_STABILITY_BOOT > 0.")
        w = conf['stability'].clip(lower=WEIGHT_FLOOR, upper=1.0)
        if w.isna().any():
            raise ValueError('Missing bootstrap stability: cannot assign maximum confidence.')
    else:
        raise ValueError(f"Unknown WEIGHT_BY '{WEIGHT_BY}'. Use 'none', 'silhouette' or 'stability'.")
    print(f"[{label}] Regional entropy will be weighted by {WEIGHT_BY} "
          f"(floor {WEIGHT_FLOOR}); weights range {w.min():.2f} to {w.max():.2f}.")
    return pd.Series(w.values, index=conf['channel'].values)


# =============================================================================
# %% REGIONAL AVERAGES
# =============================================================================

def regional_entropy(observed, membership, label, weights=None):
    """
    Per-subject mean entropy within each region, plus a global mean.

    Computed from observed values only. A subject missing three channels in
    region 2 gets the mean of the channels they do have there, and the
    companion counts table records how many that was.
    """
    source = observed
    out = pd.DataFrame(index=source.index)
    out.index.name = COL_ID
    counts = pd.DataFrame(index=source.index)
    counts.index.name = COL_ID

    available = set(source.columns)
    for region, region_channels in iter_regions(membership):
        channels = [c for c in region_channels if c in available]
        skipped  = [c for c in region_channels if c not in available]
        if skipped:
            print(f"[{label}] {region}: {len(skipped)} channel(s) from the "
                  f"region definition are absent here and were skipped: "
                  f"{skipped}")
        if not channels:
            print(f"[{label}] Warning: {region} has no usable channels. "
                  f"Column will be NaN.")
            out[region] = np.nan
            counts[region] = 0
            continue
        out[region] = weighted_channel_mean(source, channels, weights)
        w = pd.Series(1.0, index=channels) if weights is None else weights.reindex(channels)
        present_w = source[channels].notna().mul(w, axis=1)
        sum_w = present_w.sum(axis=1)
        sum_w2 = present_w.pow(2).sum(axis=1)
        counts[f'{region}_weight_sum'] = sum_w
        counts[f'{region}_n_eff'] = sum_w.pow(2).div(sum_w2.where(sum_w2 > 0))
        counts[region] = observed.reindex(
            index=source.index, columns=channels).notna().sum(axis=1)

    out['global_entropy'] = source.mean(axis=1)
    counts['total'] = observed.reindex(index=source.index).notna().sum(axis=1)

    empty_regions = (counts[[r for r, _ in iter_regions(membership)]] == 0).any(axis=1)
    if empty_regions.any():
        print(f"[{label}] Note: {int(empty_regions.sum())} subject(s) have no "
              f"observed channels in at least one region, so that region is "
              f"NaN for them. See subject_region_channel_counts.csv.")

    return out.reset_index(), counts.reset_index()



def report_collinearity(regions, counts, label, out_dir):
    """
    R-squared and VIF of every EEG column (each region, plus global) regressed on the others,
    using subjects with all columns observed. Also regresses global on the regions and compares
    the coefficients with each region's share of the observed channels: global_entropy is the
    mean over ALL observed channels, so it is (nearly) a channel-count-weighted average of the
    regional means.
    """
    reg_cols = [c for c in regions.columns if c.startswith('region_')]
    cols = reg_cols + ['global_entropy']
    d = regions[cols].dropna()
    if len(d) < len(cols) + 2:
        print(f"[{label}] Collinearity: too few complete subjects ({len(d)}), skipped.")
        return
    X = d.to_numpy(float)

    def r2_on_others(j):
        y = X[:, j]
        A = np.column_stack([np.ones(len(X)), np.delete(X, j, axis=1)])
        beta = np.linalg.lstsq(A, y, rcond=None)[0]
        ss_res = float(((y - A @ beta) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    rows = []
    for j, c in enumerate(cols):
        r2 = r2_on_others(j)
        vif = np.inf if (not np.isfinite(r2) or r2 >= 1 - 1e-9) else 1.0 / (1.0 - r2)
        rows.append({'variable': c, 'r_squared_on_others': r2, 'vif': vif})
    tab = pd.DataFrame(rows)

    # global on regions only
    jg = cols.index('global_entropy')
    A = np.column_stack([np.ones(len(X)), X[:, :jg]])
    beta = np.linalg.lstsq(A, X[:, jg], rcond=None)[0]
    ss_res = float(((X[:, jg] - A @ beta) ** 2).sum())
    r2_g = 1 - ss_res / float(((X[:, jg] - X[:, jg].mean()) ** 2).sum())
    vif_g = np.inf if r2_g >= 1 - 1e-9 else 1.0 / (1.0 - r2_g)

    share = {r: float((counts[r] / counts['total'].replace(0, np.nan)).mean()) for r in reg_cols}
    tab['global_on_regions_coef'] = [beta[1 + reg_cols.index(c)] if c in reg_cols else np.nan for c in cols]
    tab['mean_channel_share'] = [share.get(c, np.nan) for c in cols]
    tab['n_complete_subjects'] = len(d)
    tab.loc[tab['variable'] == 'global_entropy', 'r_squared_on_regions_only'] = r2_g

    # VIF among the regions alone, i.e. what remains once global is left out of the model
    Xr = X[:, :jg]
    for j, c in enumerate(reg_cols):
        if len(reg_cols) < 2:
            break
        y = Xr[:, j]
        A_ = np.column_stack([np.ones(len(Xr)), np.delete(Xr, j, axis=1)])
        b_ = np.linalg.lstsq(A_, y, rcond=None)[0]
        r2_ = 1 - float(((y - A_ @ b_) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())
        tab.loc[tab['variable'] == c, 'vif_regions_only'] = (
            np.inf if r2_ >= 1 - 1e-9 else 1.0 / (1.0 - r2_))
    tab.to_csv(out_dir / 'eeg_variable_collinearity.csv', index=False)

    fmt = lambda v: 'n/a' if not np.isfinite(v) and not np.isinf(v) else ('inf' if np.isinf(v) else f'{v:.1f}')
    print(f"[{label}] Collinearity ({len(d)} subjects with every column observed):")
    for r in tab.itertuples():
        extra = (f"   VIF among regions only = {fmt(getattr(r, 'vif_regions_only', np.nan))}"
                 if r.variable != 'global_entropy' and 'vif_regions_only' in tab else '')
        print(f"    {r.variable:<16s} R2 on others = {r.r_squared_on_others:.4f}   "
              f"VIF with global = {fmt(r.vif)}{extra}")
    print(f"[{label}]   global_entropy on the regions alone: R2 = {r2_g:.4f}, VIF = {fmt(vif_g)}")
    covered = sum(share.values())
    print(f"[{label}]   Regions cover {covered:.1%} of the channels behind global_entropy on average. "
          f"Coefficients of global on the regions vs channel share:")
    for r in reg_cols:
        print(f"      {r}: coefficient {beta[1 + reg_cols.index(r)]:.3f}  vs  share {share[r]:.3f}")
    if r2_g > 0.95:
        print(f"[{label}]   Global is almost entirely explained by the regions. It adds little "
              f"independent information as a model variable.")


def regional_zmeans(zsubj, membership, weights=None):
    """
    Regional means of CHANNEL Z-SCORES per subject, plus the overall mean ('global_z').
    Because every channel is first put on its own across-subject scale, a subject's regional
    value is less affected by channel-specific baselines when channels are missing (unlike raw means,
    where losing a channel with a high baseline lowers the regional mean). The z-score means
    and SDs come from the whole sample, not from cross-validation training folds.
    `zsubj` is subjects x channels.
    """
    out = pd.DataFrame(index=zsubj.index)
    out.index.name = COL_ID
    avail = set(zsubj.columns)
    for region, region_channels in iter_regions(membership):
        ch = [c for c in region_channels if c in avail]
        out[f'{region}_z'] = weighted_channel_mean(zsubj, ch, weights) if ch else np.nan
    out['global_z'] = zsubj[[c for c in membership['channel'] if c in avail]].mean(axis=1)
    return out.reset_index()


def _r2(y, X):
    A = np.column_stack([np.ones(len(y)), X])
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1 - float(((y - A @ b) ** 2).sum()) / ss_tot if ss_tot > 0 else np.nan


def evaluate_global_entropy(regions, df_cond, wide_columns, membership, mean_silhouette, label, out_dir, weights=None):
    """
    Should global entropy enter the next analysis? See the EVALUATE_GLOBAL settings block.
    Uses no clinical data. Writes global_entropy_evaluation.csv and prints a recommendation.
    """
    reg_cols = [c for c in regions.columns if c.startswith('region_')]
    d = regions[reg_cols + ['global_entropy']].dropna()
    rows = []
    if len(d) < len(reg_cols) + 3:
        print(f"[{label}] Global evaluation: too few complete subjects ({len(d)}), skipped.")
        return None
    g = d['global_entropy'].to_numpy(float)
    Xr = d[reg_cols].to_numpy(float)

    r2_global_on_regions = _r2(g, Xr)
    rows.append({'check': 'R2 of global on the regions', 'variable': 'global_entropy',
                 'value': r2_global_on_regions, 'threshold': GLOBAL_REDUNDANT_R2})
    r2_regions_on_global = {}
    for j, c in enumerate(reg_cols):
        r2_regions_on_global[c] = _r2(Xr[:, j], g[:, None])
        rows.append({'check': 'R2 of region on global', 'variable': c,
                     'value': r2_regions_on_global[c], 'threshold': REGIONS_REDUNDANT_R2})

    # ---- test-retest reliability across recordings ----
    cols_all = [c for c in wide_columns]
    R, codes, n_subj, rows_by_subj = _recording_table(df_cond, cols_all)
    multi = [r for r in rows_by_subj if len(r) >= 2]
    col_idx = {c: i for i, c in enumerate(cols_all)}
    reg_idx = {r: [col_idx[c] for c in ch if c in col_idx] for r, ch in iter_regions(membership)}
    clustered_idx = [col_idx[c] for c in membership['channel'] if c in col_idx]
    rel = {}
    if len(multi) >= 10 and N_RECORDING_REPS > 0:
        rng = np.random.default_rng(RECORDING_SEED + 23)
        names = (['global_entropy', 'level'] + list(reg_idx) + [f'{r}_dev' for r in reg_idx])
        corr = {n: [] for n in names}

        def scores(keep):
            obs = np.isfinite(R[keep])
            sums = np.zeros((n_subj, R.shape[1]))
            cnt = np.zeros((n_subj, R.shape[1]))
            np.add.at(sums, codes[keep], np.where(obs, R[keep], 0.0))
            np.add.at(cnt, codes[keep], obs.astype(float))
            with np.errstate(invalid='ignore', divide='ignore'):
                W = np.where(cnt > 0, sums / cnt, np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                out = {'global_entropy': np.nanmean(W, axis=1),
                       'level': np.nanmean(W[:, clustered_idx], axis=1)}
                for r, idx in reg_idx.items():
                    out[r] = weighted_channel_mean(pd.DataFrame(W, columns=cols_all),
                                                   [cols_all[j] for j in idx], weights).to_numpy()
                    out[f'{r}_dev'] = out[r] - out['level']
            return out

        for _ in range(N_RECORDING_REPS):
            ka, kb = np.zeros(len(R), bool), np.zeros(len(R), bool)
            for idx in multi:
                p = rng.permutation(idx)
                h = (len(p) + 1) // 2
                ka[p[:h]], kb[p[h:]] = True, True
            sa, sb = scores(ka), scores(kb)
            for n in names:
                ok = np.isfinite(sa[n]) & np.isfinite(sb[n])
                if ok.sum() > 3 and np.std(sa[n][ok]) > 0 and np.std(sb[n][ok]) > 0:
                    corr[n].append(np.corrcoef(sa[n][ok], sb[n][ok])[0, 1])
        for n in names:
            if corr[n]:
                rr = float(np.mean(corr[n]))
                rel[n] = (2 * rr / (1 + rr)) if rr > -1 else np.nan       # Spearman-Brown, full length
                rows.append({'check': 'test-retest reliability (Spearman-Brown)', 'variable': n,
                             'value': rel[n], 'threshold': MIN_RELIABILITY,
                             'half_vs_half_r': rr, 'n_subjects': len(multi)})
    else:
        print(f"[{label}] Global evaluation: fewer than 10 subjects with >= 2 recordings, "
              f"reliability not estimated.")

    # ---- fixed decision rule ----
    global_redundant = r2_global_on_regions >= GLOBAL_REDUNDANT_R2
    regions_redundant = all(v >= REGIONS_REDUNDANT_R2 for v in r2_regions_on_global.values())
    dev_rel = {r: rel.get(f'{r}_dev', np.nan) for r in reg_idx}
    reliable_devs = [r for r, v in dev_rel.items() if np.isfinite(v) and v >= MIN_RELIABILITY]
    have_rel = any(np.isfinite(v) for v in dev_rel.values())

    drop_note = ('Deviations weighted by channel counts sum to zero, so enter at most k - 1 of them '
                 '(leave one region out).')
    if have_rel and not reliable_devs:
        rec = ('GLOBAL (or the overall level) AS THE PRIMARY EEG PREDICTOR; regions exploratory. No '
               'region deviates from the overall level reliably across recordings, so the regional '
               'detail is mostly noise.')
    elif regions_redundant and reliable_devs:
        rec = ('LEVEL + DEVIATIONS. Every regional mean is dominated by the overall level, so regional '
               'means entered as they are (with or without global) would be nearly collinear. But '
               f'some regional deviations are reliable ({reliable_devs}), so the regional detail is '
               'small but measurable: use the overall level plus those deviations '
               f'(subject_regional_deviation*.csv). {drop_note}')
    elif regions_redundant:
        rec = ('GLOBAL (or the overall level) AS THE PRIMARY EEG PREDICTOR; regions exploratory. '
               'Every region is largely explained by global, and the reliability of the regional '
               'detail could not be estimated.')
    elif global_redundant:
        rec = ('REGIONS WITHOUT GLOBAL in the same model. Global is (nearly) a weighted average of '
               'the regions, so adding it adds collinearity, not information. If the overall level '
               'matters to the question, use level + deviations instead (subject_regional_deviation*.csv), '
               f'or report global as a supplementary variable. {drop_note} Regional deviations reliable '
               f'across recordings: {reliable_devs or "none tested"}.')
    else:
        rec = ('Global carries information the regions do not. It can be entered next to them; '
               'check the VIFs in eeg_variable_collinearity.csv.')
    if mean_silhouette is not None and mean_silhouette <= 0.25:
        rec += (f' CAUTION: mean silhouette {mean_silhouette:.3f} indicates no substantial cluster '
                f'structure, so the regional split itself is weakly supported.')

    tab = pd.DataFrame(rows)
    tab['passes'] = tab['value'] >= tab['threshold']
    tab = pd.concat([tab, pd.DataFrame([{'check': 'RECOMMENDATION', 'variable': '', 'value': np.nan,
                                         'threshold': np.nan, 'passes': np.nan,
                                         'recommendation': rec}])], ignore_index=True)
    tab.to_csv(out_dir / 'global_entropy_evaluation.csv', index=False)

    print(f"[{label}] Should global entropy enter the next analysis? (no clinical data used)")
    print(f"    R2 of global on the regions: {r2_global_on_regions:.4f} "
          f"(redundant if >= {GLOBAL_REDUNDANT_R2})")
    for c, v in r2_regions_on_global.items():
        print(f"    R2 of {c} on global: {v:.4f} (redundant if >= {REGIONS_REDUNDANT_R2})")
    if rel:
        print(f"    Test-retest reliability across recordings (Spearman-Brown, {len(multi)} subjects; "
              f"needs >= {MIN_RELIABILITY}):")
        for n, v in rel.items():
            print(f"      {n:<16s} {v:.3f}")
    print(f"[{label}]   Recommendation: {rec}")
    return tab


# =============================================================================
# %% HEAD TOPOGRAPHY MAP
# =============================================================================
# One static map of the electrodes on the scalp; fig0_regions_stability (rCCA engine) shows the regions.

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")


def _normalise_elec_id(value):
    """'x42', ' 42 ', 42 all become '42', matching the clustering channel ids."""
    text = str(value).strip()
    if text.startswith('x') and text[1:].isdigit():
        text = text[1:]
    return text


def _draw_head(ax, root, canvas_size):
    """Draw head outline, ears, nose and the polar grid. Returns head radius."""
    from matplotlib.patches import Circle, Ellipse, Polygon

    head_fill, head_stroke = "#f4f5f7", "#b0b8c4"
    grid_color, nose_fill  = "#d8dde5", "#eceef2"
    cx = cy = canvas_size / 2

    for elem in root.iter():
        tag = elem.tag.replace(f"{{{SVG_NS}}}", "")
        if tag == "ellipse" and "ear" in elem.get("id", ""):
            ax.add_patch(Ellipse(
                (float(elem.get("cx")), float(elem.get("cy"))),
                width=float(elem.get("rx")) * 2,
                height=float(elem.get("ry")) * 2,
                facecolor=nose_fill, edgecolor=head_stroke,
                linewidth=1.5, zorder=2))
        elif tag == "path" and "nose" in elem.get("id", ""):
            pts = re.findall(r"[-\d.]+,[-\d.]+", elem.get("d", ""))
            if pts:
                ax.add_patch(Polygon(
                    [tuple(map(float, p.split(","))) for p in pts],
                    closed=True, facecolor=nose_fill, edgecolor=head_stroke,
                    linewidth=1.5, zorder=3))

    head_r = canvas_size / 2 - 60
    for elem in root.iter(f"{{{SVG_NS}}}circle"):
        if float(elem.get("r", 0)) > canvas_size * 0.3:
            head_r = float(elem.get("r"))
            ax.add_patch(Circle((cx, cy), radius=head_r, facecolor=head_fill,
                                edgecolor=head_stroke, linewidth=1.5, zorder=3))
            break

    for frac in (0.25, 0.50, 0.75):
        ax.add_patch(Circle((cx, cy), radius=head_r * frac, fill=False,
                            edgecolor=grid_color, linewidth=1,
                            linestyle=(0, (3, 4)), zorder=4))
    for angle_deg in (0, 90):
        angle = np.radians(angle_deg)
        ax.plot([cx - head_r * np.cos(angle), cx + head_r * np.cos(angle)],
                [cy - head_r * np.sin(angle), cy + head_r * np.sin(angle)],
                color=grid_color, linewidth=1, linestyle=(0, (3, 4)), zorder=4)
    return head_r


def render_region_map(membership, excluded, label, out_dir, n_subjects):
    """
    Static top view of the scalp with every electrode numbered and drawn dark grey
    (ELECTRODE_MAP_COLOR); fig0_regions_stability shows the regions themselves.

    Channels excluded from clustering are drawn in light grey, and channels observed
    in fewer than SPARSE_CHANNEL_THRESHOLD of subjects get a dashed outline,
    so a region that is really a coverage artefact is visible at a glance
    rather than buried in the membership CSV.
    """
    from matplotlib.patches import Circle

    if not DRAW_HEAD_MAP:
        return
    if not HEAD_SVG:
        print(f"[{label}] HEAD_SVG is not set, skipping the topography map.")
        return
    svg_path = Path(HEAD_SVG)
    if not svg_path.exists():
        print(f"[{label}] Base SVG not found at {HEAD_SVG}, skipping the "
              f"topography map. Clustering outputs are unaffected.")
        return

    base_svg = svg_path.read_text(encoding='utf-8')
    root = ET.fromstring(base_svg)

    channel_region = {
        _normalise_elec_id(r.channel): r.region
        for r in membership.itertuples()
    }
    sparse = set()
    if 'frac_missing' in membership.columns:
        sparse = {
            _normalise_elec_id(r.channel) for r in membership.itertuples()
            if r.frac_missing >= SPARSE_CHANNEL_THRESHOLD
        }
    excluded_ids = {_normalise_elec_id(c) for c in excluded}

    grey = "#c3c8d2"

    canvas = HEAD_CANVAS_SIZE
    fig, ax = plt.subplots(figsize=(canvas / 100, canvas / 100), dpi=100)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.set_xlim(0, canvas)
    ax.set_ylim(0, canvas)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.invert_yaxis()
    _draw_head(ax, root, canvas)

    electrodes = []
    for elem in root.iter(f"{{{SVG_NS}}}g"):
        gid = elem.get("id", "")
        if not gid.startswith("elec-"):
            continue
        circles = elem.findall(f"{{{SVG_NS}}}circle")
        if not circles:
            continue
        main = min(circles, key=lambda c: float(c.get("r", 0)))
        electrodes.append((gid, float(main.get("cx")), float(main.get("cy")), float(main.get("r"))))

    # Enlarged circles, capped so neighbours never overlap.
    pos = np.array([(x, y) for _, x, y, _ in electrodes], float)
    if len(pos) > 1:
        d = np.sqrt(((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1))
        np.fill_diagonal(d, np.inf)
        r_cap = 0.46 * float(d.min())
    else:
        r_cap = np.inf
    # 1 canvas unit = 0.72 pt (figure is canvas/100 inches at 100 dpi); a bold two-digit label is
    # about 1.25 x its font size wide, so the label fills REGION_MAP_LABEL_FILL of the circle's width.
    radii = [min(er * REGION_MAP_ELECTRODE_SCALE, r_cap) for *_, er in electrodes]
    label_fs = (REGION_MAP_LABEL_FONTSIZE if REGION_MAP_LABEL_FONTSIZE
                else max(5.0, REGION_MAP_LABEL_FILL * 2 * min(radii) * 0.72 / 1.25)) if radii else 6

    matched, unmatched, svg_colors = 0, [], {}
    for (gid, ecx, ecy, _), er in zip(electrodes, radii):
        elec_id = _normalise_elec_id(gid[len("elec-"):])
        region  = channel_region.get(elec_id)
        color   = ELECTRODE_MAP_COLOR if region else grey   # one colour for every clustered electrode
        if region:
            matched += 1
            svg_colors[elec_id] = color
        else:
            unmatched.append(elec_id)

        is_sparse = elec_id in sparse
        ax.add_patch(Circle(
            (ecx, ecy), radius=er, facecolor=color,
            edgecolor="#1c2b3f" if is_sparse else "#5a6a82",
            linewidth=2.2 if is_sparse else 1.1,
            linestyle=(0, (2, 1.5)) if is_sparse else '-',
            zorder=6))
        ax.text(ecx, ecy, elec_id, color="white", fontsize=label_fs, ha="center",
                va="center", fontweight="bold", zorder=7, clip_on=True)

    print(f"[{label}] Topography map: {matched} electrode(s) drawn dark grey, "
          f"{len(unmatched)} not in the membership table.")
    if unmatched:
        in_data = [c for c in unmatched if c in excluded_ids]
        if in_data:
            print(f"[{label}]   {len(in_data)} of those were excluded from "
                  f"clustering and are drawn grey: {in_data[:10]}")
        absent = [c for c in unmatched if c not in excluded_ids]
        if absent:
            print(f"[{label}]   {len(absent)} are on the cap but absent from "
                  f"the data file: {absent[:10]}")

    # Electrodes are all one colour, so the legend lists only the special cases (if any).
    handles = []
    if unmatched:
        handles.append(plt.Line2D([0], [0], marker='o', color='none',
                                  markersize=9, markerfacecolor=grey,
                                  markeredgecolor="#5a6a82",
                                  label='Not clustered'))
    if sparse:
        handles.append(plt.Line2D(
            [0], [0], marker='o', color='none', markersize=9,
            markerfacecolor='white', markeredgecolor="#1c2b3f",
            markeredgewidth=2.0,
            label=f'Observed in <{SPARSE_CHANNEL_THRESHOLD:.0%} of subjects'))
    if handles:
        ax.legend(handles=handles, loc='lower right', fontsize=8.5, framealpha=0.7,
                  facecolor="#f4f5f7", edgecolor="#b0b8c4", labelcolor="#3a4f6a",
                  markerscale=1.35)

    ax.text(canvas / 2, 12,
            f"Electrode numbers, {label}, n = {n_subjects} subjects",
            color="#3a4f6a", fontsize=11, fontweight='bold',
            ha='center', va='top', zorder=10)

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    png_path = out_dir / 'electrode_region_map.png'
    plt.savefig(png_path, bbox_inches='tight', pad_inches=0,
                facecolor=fig.get_facecolor(), dpi=150)
    plt.close(fig)
    print(f"[{label}] Saved {png_path}")

    if SAVE_HEAD_SVG:
        svg_out = colorize_svg(base_svg, svg_colors)
        (out_dir / 'electrode_region_map.svg').write_text(svg_out,
                                                          encoding='utf-8')
        print(f"[{label}] Saved {out_dir / 'electrode_region_map.svg'}")


def colorize_svg(base_svg_str, channel_colors):
    """Return the base SVG with electrode fills set to their region colour."""
    root = ET.fromstring(base_svg_str)
    for label, color in channel_colors.items():
        group = root.find(f".//*[@id='elec-{str(label).replace(' ', '_')}']")
        if group is None:
            continue
        for circ in group.findall(f"{{{SVG_NS}}}circle"):
            r = float(circ.get("r", 0))
            if circ.get("fill", "none") == "none" and r > 10:
                circ.set("stroke", color)      # glow halo
            else:
                circ.set("fill", color)        # main disc
                circ.set("stroke", "none")
    return ET.tostring(root, encoding='unicode', xml_declaration=False)


# =============================================================================
# %% PER-CONDITION PIPELINE
# =============================================================================

def run_condition(df, condition, out_root):
    label = condition_label(condition)
    out_dir = out_root / label
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print(f"CONDITION {condition} ({label})")
    print("=" * 70)

    df_cond = df[df[COL_CONDITION] == condition].copy()
    wide, coverage = build_subject_matrix(df_cond, label)
    wide.to_csv(out_dir / 'subject_channel_entropy.csv')
    coverage.to_csv(out_dir / 'subject_channel_recording_counts.csv')

    wide_clust, unusable = report_missingness(wide, label, out_dir)
    channel_names = np.array(list(wide_clust.columns))

    zscored = zscore_channels(wide_clust, label)
    zscored_df = pd.DataFrame(
        zscored, index=channel_names, columns=wide_clust.index.tolist()
    )
    zscored_df.index.name = 'channel'
    zscored_df.to_csv(out_dir / 'eeg_zscored_matrix.csv')
    np.save(out_dir / 'eeg_zscored_matrix.npy', zscored)

    # Optional within-participant normalisation, applied AFTER the channel z-scoring.
    zscored_norm = normalize_participants(zscored)
    if PARTICIPANT_NORMALIZATION != 'none':
        n_left_out = int((~np.isfinite(zscored_norm).any(axis=0)).sum()
                         - (~np.isfinite(zscored).any(axis=0)).sum())
        print(f"[{label}] Participant normalisation '{PARTICIPANT_NORMALIZATION}' applied before "
              f"clustering; {n_left_out} participant(s) with fewer than "
              f"{PARTICIPANT_NORM_MIN_CHANNELS} observed channels left out of the clustering only.")
        pd.DataFrame(zscored_norm, index=channel_names, columns=wide_clust.index.tolist()).rename_axis(
            'channel').to_csv(out_dir / 'eeg_zscored_matrix_participant_normalised.csv')
    global_factor_diagnostic(zscored, zscored_norm, PARTICIPANT_NORMALIZATION, label, out_dir)

    D = pairwise_distance_matrix(zscored_norm, channel_names, label, out_dir)

    membership = cluster_channels(D, channel_names, N_CLUSTERS, label, out_dir)
    membership = annotate_membership(membership, wide_clust, label)
    membership.to_csv(out_dir / 'channel_region_membership.csv', index=False)

    conf = None
    if COMPUTE_CLUSTER_CONFIDENCE:
        rec_stab = None
        if RECORDING_STABILITY_MODES:
            rec_stab = recording_stability(df_cond, channel_names, membership, label, out_dir)
        conf = cluster_confidence(D, zscored_norm, channel_names, membership, label, out_dir,
                                  rec_stab=rec_stab)
    n_regions = membership['region'].nunique()
    if K_SWEEP:
        k_sweep(D, zscored_norm, channel_names, df_cond, n_regions, label, out_dir)
    if COMPARE_PARTICIPANT_NORMALIZATION:
        compare_participant_normalization(zscored, channel_names, df_cond, n_regions, label, out_dir)
    if COMPARE_METRICS:
        compare_metrics(zscored_norm, channel_names, df_cond, n_regions, label, out_dir)
    weights = channel_weights(conf, label)

    regions, counts = regional_entropy(wide, membership, label, weights=weights)
    regions.to_csv(out_dir / 'subject_regional_entropy.csv', index=False)
    counts.to_csv(out_dir / 'subject_region_channel_counts.csv', index=False)
    if weights is not None:
        plain, _ = regional_entropy(wide, membership, label, weights=None)
        plain.to_csv(out_dir / 'subject_regional_entropy_unweighted.csv', index=False)
        for r in [c for c in regions.columns if c.startswith('region_')]:
            ok = regions[r].notna() & plain[r].notna()
            if ok.sum() > 2:
                print(f"[{label}]   weighted vs unweighted {r}: r = "
                      f"{np.corrcoef(regions.loc[ok, r], plain.loc[ok, r])[0, 1]:.4f}")

    if REPORT_COLLINEARITY:
        report_collinearity(regions, counts, label, out_dir)

    regional_zmeans(zscored_df.T, membership, weights=weights).to_csv(
        out_dir / 'subject_regional_entropy_z.csv', index=False)
    regional_deviation(wide, membership, label, 'raw entropy', weights=weights).to_csv(
        out_dir / 'subject_regional_deviation.csv', index=False)
    regional_deviation(zscored_df.T, membership, label, 'channel z-scores', weights=weights).to_csv(
        out_dir / 'subject_regional_deviation_z.csv', index=False)

    if weights is not None:
        regional_deviation(wide, membership, label, 'unweighted raw entropy').to_csv(
            out_dir / 'subject_regional_deviation_unweighted.csv', index=False)
        regional_deviation(zscored_df.T, membership, label, 'unweighted channel z-scores').to_csv(
            out_dir / 'subject_regional_deviation_z_unweighted.csv', index=False)
        regional_zmeans(zscored_df.T, membership).to_csv(
            out_dir / 'subject_regional_entropy_z_unweighted.csv', index=False)
        weights.rename('weight').rename_axis('channel').reset_index().to_csv(
            out_dir / 'channel_region_weights.csv', index=False)

    if EVALUATE_GLOBAL:
        mean_sil = float(conf['silhouette'].mean()) if conf is not None else None
        evaluate_global_entropy(regions, df_cond, list(wide.columns), membership, mean_sil,
                                label, out_dir, weights=weights)

    render_region_map(membership, unusable, label, out_dir, wide.shape[0])

    print(f"[{label}] Regional entropy saved: {regions.shape}")
    print(regions.head().to_string(index=False))

    return membership, regions


# =============================================================================
# %% MAIN
# =============================================================================

def redraw_region_map_only(membership_csv):
    """Redraw electrode_region_map from an existing channel_region_membership.csv (no clustering).
    Used with EEG_CLUSTER_REDRAW_MAP=<path to that CSV>; output goes next to the CSV."""
    csv = Path(membership_csv)
    membership = pd.read_csv(csv, dtype={'channel': str})
    label = os.environ.get("EEG_CONDITION") or csv.parent.name
    n_subjects = 0
    subj = csv.parent / 'subject_regional_entropy.csv'
    if subj.exists():
        n_subjects = len(pd.read_csv(subj))
    render_region_map(membership, [], label, csv.parent, n_subjects)


def main():
    if os.environ.get("EEG_CLUSTER_REDRAW_MAP"):
        redraw_region_map_only(os.environ["EEG_CLUSTER_REDRAW_MAP"])
        return
    if not INPUT_FILE or not OUTPUT_DIR:
        raise ValueError("Set EEG_CLUSTER_INPUT_FILE and EEG_CLUSTER_OUTPUT_DIR (or INPUT_FILE and "
                         "OUTPUT_DIR in the USER SETTINGS block).")

    in_path  = Path(INPUT_FILE)
    out_root = Path(OUTPUT_DIR)
    out_root.mkdir(parents=True, exist_ok=True)

    df = load_entropy_table(in_path)
    conditions = resolve_conditions(df, CONDITIONS)

    all_regions = []
    all_membership = []
    for condition in conditions:
        membership, regions = run_condition(df, condition, out_root)
        regions.insert(1, COL_CONDITION, condition)
        regions.insert(2, 'condition_label', condition_label(condition))
        all_regions.append(regions)

        tagged = membership.copy()
        tagged.insert(0, COL_CONDITION, condition)
        tagged.insert(1, 'condition_label', condition_label(condition))
        all_membership.append(tagged)

    if len(all_regions) > 1:
        combined = pd.concat(all_regions, ignore_index=True)
        combined.to_csv(
            out_root / 'subject_regional_entropy_all_conditions.csv',
            index=False,
        )
        pd.concat(all_membership, ignore_index=True).to_csv(
            out_root / 'channel_region_membership_all_conditions.csv',
            index=False,
        )
        print("\nCombined across-condition tables written to the output root.")

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print(f"  Output root:   {out_root}")
    print(f"  Conditions:    "
          f"{[f'{c} ({condition_label(c)})' for c in conditions]}")
    print(f"  N_CLUSTERS:    {N_CLUSTERS}")
    print(f"  Distance:      {DISTANCE_METRIC}, pairwise-complete")
    print(f"  Linkage:       {LINKAGE_METHOD}")
    print("  Missing data:  nothing imputed; channels with < 2 observed subjects or no variance "
          "are left out of the clustering only" + ("" if PARTICIPANT_NORMALIZATION == 'none' else
          f"; participants with < {PARTICIPANT_NORM_MIN_CHANNELS} channels left out of the clustering only"))
    print(f"  Head map:      {'on' if DRAW_HEAD_MAP and HEAD_SVG else 'off'}")
    print(f"  Confidence:    {'on' if COMPUTE_CLUSTER_CONFIDENCE else 'off'}"
          f" (bootstrap {N_STABILITY_BOOT}); channel weighting: {WEIGHT_BY}")
    print(f"  Participant normalisation: {PARTICIPANT_NORMALIZATION}")
    print(f"  Metric comparison: {'on' if COMPARE_METRICS else 'off'}")
    print(f"  k sweep:       {'on' if K_SWEEP else 'off'} (k {K_RANGE[0]}..{K_RANGE[1]}, "
          f"min region size {MIN_REGION_SIZE})")
    print(f"  Global evaluation: {'on' if EVALUATE_GLOBAL else 'off'}")
    print("=" * 70)
    print("\nNext steps: (1) check k_sweep.png / k_sweep.csv and the normalisation and metric "
          f"comparisons before settling N_CLUSTERS (= {N_CLUSTERS}); (2) read the recommendation in "
          "global_entropy_evaluation.csv before deciding whether global entropy enters the next "
          "analysis. Fix both choices before looking at clinical data.")


if __name__ == '__main__':
    main()