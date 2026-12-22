"""CONFIGURATION

Every folder and setting used by the stage scripts. Change values here rather
than in the scripts.
"""

from pathlib import Path


# FOLDERS

# Main image folder. Each series inside it has a pillar and an mbp folder.
#ROOT_DIR = Path(r"G:\Training Datasets\Test")
ROOT_DIR = Path(r"G:\Training Datasets\Pup")

# Crops, manifest.csv and labels.csv (stages 1 and 2)
#CROPS_DIR = Path(r"G:\Training Datasets\Test\Crops")
CROPS_DIR = Path(r"G:\Training Datasets\Pup\Crops")

# The trained model: saved by stage 3, used by stage 4
MODEL_DIR = Path(r"G:\Training Datasets\Modelv4D")

# Scores, counts and check images (stage 4)
#RESULTS_DIR = Path(r"G:\Training Datasets\Test\Results")
RESULTS_DIR = Path(r"G:\Training Datasets\Pup\Results")

# Pillar positions (stage 0), one folder per series
PILLAR_DETECT_DIR = RESULTS_DIR / "pillar_detection"


# PILLAR DETECTION

# Names of the folders holding the pillar and myelin images
PILLAR_DIRNAME = "pillar"
MBP_DIRNAME = "mbp"

# Smallest and largest pillar, in pixels. Change these for a new magnification.
PILLAR_MIN_DIAMETER_PX = 35
PILLAR_MAX_DIAMETER_PX = 50

# How stretched a pillar may look (0 = circle, near 1 = line)
PILLAR_MAX_ECCENTRICITY = 0.5

# Evening out brightness between slices
PILLAR_BG_PERCENTILE  = 50.0   # brightness treated as background
PILLAR_REF_PERCENTILE = 99.9   # brightness treated as fully bright
PILLAR_MIN_SCALE      = 1.0    # stops nearly empty slices being over-brightened

# Ignoring large bright debris. Set the area to 1.0 to turn this off.
PILLAR_DEBRIS_SEED_PERCENTILE = 99.0     # only pixels this bright can be debris
PILLAR_DEBRIS_MIN_AREA_FRAC   = 0.00005  # smallest debris, as a fraction of the image
PILLAR_DEBRIS_DILATE_PX       = 15       # widen debris to cover its glow

# A slice is used if it shows at least this fraction of the pillars on the best
# slice, and at least this many pillars
PILLAR_SLICE_USABLE_FRAC = 0.3
PILLAR_SLICE_MIN_COUNT   = 5

# Checking for signal at inferred sites. They are kept either way.
PILLAR_VOTE_THRESH       = 0.3    # how bright a slice must be there to count
PILLAR_MIN_VOTE_FRACTION = 0.25   # fraction of slices that must count

# Save the check image and the focus stack
WRITE_PILLAR_QC_OVERLAY = True
WRITE_PILLAR_FOCUS_STACK = True


# PIL_UTIL

# File types to flatten, and folders to leave alone
PILLAR_FLATTEN_EXTENSIONS = (".png",)
PILLAR_FLATTEN_EXCLUDE_DIRNAMES = ("")


# SITES

# detected     a pillar was seen at this grid position
# inferred     nothing was seen, but the grid says a pillar belongs there
# off_lattice  something was seen away from the grid

# How far a pillar may be from its grid position, as a fraction of the spacing
OFF_LATTICE_FRAC       = 0.35

# Not used by stages 0 to 4: changing these three has no effect on them
INCLUDE_INFERRED_SITES = True
EDGE_MARGIN_FRAC       = 0.5
INCLUDE_OFF_LATTICE_SITES = True

# Sites the main percentages are out of: "detected" or "all".
# Both sets of counts are always saved.
PRIMARY_DENOMINATOR = "all"


# CUTTING CROPS

CONTEXT_PITCHES = 2.5    # crop width, in pillar spacings
OUT_SIZE        = 224    # crop size given to the model, in pixels
PILLAR_R_FRAC   = 0.15   # pillar radius, as a fraction of the spacing
SLIDE_AT_EDGES  = True   # move the crop inwards at the image edge


# SLICES

Z_SMOOTH = 1             # average with this many slices either side (0 = none)
Z_RANGE  = None          # slices to use, for example (5, 45). None = all


# CHOOSING CROPS TO LABEL

PILLARS_PER_SERIES = 40  # pillars per series
SLICES_PER_PILLAR  = 6   # slices per pillar, spread evenly
SAMPLE_SEED        = 0   # change for a different random sample


# TRAINING

# Pretrained model to start from
BACKBONE      = "google/vit-base-patch16-224-in21k"
#BACKBONE      = "facebook/convnext-tiny-224"
#BACKBONE      = "microsoft/resnet-18"
#BACKBONE      = "facebook/dinov2-small"

NUM_LABELS    = 4            # wrap classes 0 to 3
EPOCHS        = 8            # times to go through the training crops
BATCH_SIZE    = 16           # lower this if the GPU runs out of memory
LEARNING_RATE = 3e-5         # how much the model changes at each step
HOLDOUT_FRAC  = 0.2          # fraction kept aside for testing
GROUP_KEY     = "series"     # keep whole groups together: "series" or "site_id"
CLASS_WEIGHTS = True         # make mistakes on rare classes count more
TRAIN_SEED    = 42           # change for a different random split


# SCORING

# How slices are combined into one score. Used by 4 SCORE only; 4B SCORE uses
# maxmip unless --agg is given.
AGG_RULE        = "max"       # max, consec2, consec3, meanprob or q90
INFER_BATCH     = 32          # crops scored at once
WRITE_QC_OVERLAY = True       # save an image with each pillar's score


# CLASS NAMES

CLASS_NAMES = {0: "none", 1: "partial_lt50", 2: "mostly", 3: "full"}
