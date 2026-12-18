# Myelination pipeline

## What this program is for

In the lab, brain cells called **oligodendrocytes** are grown on a plate covered in thousands of tiny vertical posts, called **micropillars**. The pillars act like fake nerve fibres. The cells wrap a fatty coating called **myelin** around them, just as they would around real nerve fibres. The myelin is stained with a fluorescent marker for **MBP** (myelin basic protein), so it glows under the microscope.

The question we want answered is: **how well is each pillar wrapped?** Doing that by eye for thousands of pillars is slow and subjective, so this program does it automatically.

`Myelination.py` is a single Python file that does the whole job. Starting from the microscope's own files, it:

1. **Unpacks the microscope files** into ordinary image files, one per layer and per colour channel.
2. **Finds every pillar** in the images and works out the regular grid they sit on.
3. **Cuts out a small picture of each pillar**, so a person can mark how well it is wrapped.
4. **Teaches a computer model** to give the same marks a person would (this is the machine-learning part).
5. **Uses the model to mark every pillar** in every image and counts the results.
6. **Counts cell nuclei** (the cell centres) using a separate tool called StarDist, which runs inside the image program Fiji.

You control everything from one settings window, so you don't need to edit any code. It can also run from the command line using settings you saved earlier.

---

## Contents

1. [Before you start: a few key ideas](#1-before-you-start-a-few-key-ideas)
2. [What you need to install](#2-what-you-need-to-install)
3. [Starting the program](#3-starting-the-program)
4. [How the steps fit together](#4-how-the-steps-fit-together)
5. [Where files go and how they are named](#5-where-files-go-and-how-they-are-named)
6. [The settings window](#6-the-settings-window)
   - [Buttons along the bottom](#61-buttons-along-the-bottom)
   - [Run tab](#62-run-tab)
   - [Paths tab](#63-paths-tab)
   - [Pillar detection tab](#64-pillar-detection-tab)
   - [Sites & crops tab](#65-sites--crops-tab)
   - [Training tab](#66-training-tab)
   - [Scoring tab](#67-scoring-tab)
   - [Nuclei tab](#68-nuclei-tab)
7. [Each step explained](#7-each-step-explained)
   - [A. Unpacking the LIF files](#a-unpacking-the-lif-files)
   - [0. Finding the pillars](#0-finding-the-pillars)
   - [1. Cutting out crops](#1-cutting-out-crops)
   - [2. The labelling window](#2-the-labelling-window)
   - [3. Training a model from scratch](#3-training-a-model-from-scratch)
   - [3B. Continuing to train an existing model](#3b-continuing-to-train-an-existing-model)
   - [4. Scoring](#4-scoring)
   - [N. Counting nuclei](#n-counting-nuclei)
8. [Checks before a run](#8-checks-before-a-run)
9. [Running from the command line](#9-running-from-the-command-line)
10. [Every output file](#10-every-output-file)
11. [Common jobs, step by step](#11-common-jobs-step-by-step)
12. [When something goes wrong](#12-when-something-goes-wrong)
13. [Turning it into a double-click app](#13-turning-it-into-a-double-click-app)
14. [Glossary](#14-glossary)

---

## 1. Before you start: a few key ideas

You'll meet these words throughout. There is a fuller [glossary](#14-glossary) at the end.

**Z-stack and slices.** A confocal microscope takes pictures at many depths, like slicing a loaf of bread from top to bottom. Each picture is a **slice**, and the whole pile is a **z-stack** ("z" is the up-and-down direction). A myelin wrap can be sharp on some slices and blurry on others, so the program looks at every slice.

**Channels.** Each stain is imaged separately. There are three:

- **pillar**: shows the pillars themselves
- **mbp**: shows the myelin
- **nuclei**: shows the cell centres

**Series.** One field of view, meaning one place on the plate that the microscope imaged. A single `.lif` file usually holds many series.

**The wrap score.** Every pillar gets one of four marks, called **classes**:

| Class | Name | Meaning |
|---|---|---|
| 0 | none | not wrapped at all |
| 1 | partial_lt50 | wrapped, but less than half way round |
| 2 | mostly | at least half way round, with a gap still visible |
| 3 | full | a complete ring |

The classes are in order: 3 is better than 2, which is better than 1. That matters later, because mistaking a 3 for a 0 is a much worse error than mistaking a 3 for a 2.

**Lattice and pitch.** The pillars sit on a regular grid, like the holes in a pegboard. The program calls this grid the **lattice**. The distance from one pillar to the next is the **pitch**, measured in pixels. Knowing the grid lets the program guess where a pillar *should* be, even when it can't see it clearly.

**Site.** A place on the grid where a pillar is, or should be. There are three kinds:

- **detected**: a pillar was actually seen there
- **inferred**: nothing was seen, but the grid says a pillar belongs there, so it is filled in
- **off-lattice**: something pillar-shaped was seen *between* grid points (usually dirt or a mistake)

**Crop.** A small square picture cut out around one pillar. These are what you label and what the model looks at.

**Model, training and labels.** The "model" is a computer program that learns from examples, like a student learning from a marked answer sheet. You show it crops you have already marked (your **labels**), and it adjusts itself until its marks match yours. That process is **training**. Once trained, the model can mark new crops on its own, which is **scoring**.

---

## 2. What you need to install

| What | Needed for | How to install |
|---|---|---|
| Python 3.9 or newer | everything | from python.org |
| numpy, Pillow, scipy, scikit-image (standard maths and image libraries) | everything | `pip install numpy pillow scipy scikit-image` |
| tkinter (Python's built-in window toolkit) | the settings window, the channel dialog, the labelling window | comes with the normal Windows and macOS Python installers |
| readlif (reads Leica microscope files) | step A, unpacking the LIF files | `pip install readlif` |
| torch, transformers, accelerate (the machine-learning libraries) | steps 3 and 3B (training) and step 4 (scoring) | `pip install torch transformers accelerate`. To use a graphics card (GPU), install the GPU ("CUDA") version of torch; see the note below. |
| Fiji, with the **StarDist** and **CSBDeep** add-ons switched on | step N, counting nuclei | In Fiji: *Help › Update… › Manage update sites*, tick both, press Apply, then restart Fiji |

**You don't need everything to use part of the program.** The big libraries are only loaded by the steps that need them. For example, you can find pillars without installing torch at all.

**About GPUs.** Training and scoring are much faster on an NVIDIA graphics card (GPU). A plain `pip install torch` on Windows often installs a version that *cannot* use the GPU, so the program quietly runs on the slower main processor (CPU) instead. The [app builder](#13-turning-it-into-a-double-click-app) asks which version you want and sorts this out for you.

---

## 3. Starting the program

Open a terminal in the folder that holds `Myelination.py` and type:

```
python Myelination.py
```

This opens the **settings window**. Choose what you want to do, then press **Run**. The window closes and progress messages appear in the terminal (the "console"). When the run finishes, the console waits for you to press Enter before closing, so you can read the messages.

**Your settings are remembered.** They are saved in a file called **`wrap_pipeline_settings.json`**, next to the script (or next to `Myelination.exe` if you use the [app version](#13-turning-it-into-a-double-click-app)). They are saved whenever you press **Run** or **Save settings**, and loaded again next time. Any setting missing from that file uses its default value, and anything in the file the program doesn't recognise is ignored.

To run without opening the window, see [Running from the command line](#9-running-from-the-command-line).

---

## 4. How the steps fit together

The program is a chain of steps. Each step saves its results as files, and the next step reads those files.

```
 .lif files (straight from the microscope)
     │
     ▼
 A  Unpack ──────► Root/<lif>/<series>/{nuclei, mbp, pillar}/*.png  (+ calibration.json)
     │
     ▼
 0  Find pillars ─► Results/pillar_detection/<lif>/<series>/<stack>_coords.json
     │
     ├── TRAIN mode ──► 1 Crops ─► 2 Label ─► 3 Train  or  3B Continue training ─► (4 Score)
     │
     ├── SCORE mode ──► 4 Score ─► Results/per_series_counts.csv, directory_summary.csv, …
     │
     └── NEITHER   ──► (no myelin steps)

 N  Count nuclei (optional, any mode, always last) ─► Results/nuclei/nuclei_summary.csv
```

**Train mode** is for teaching a model: you cut crops, label them, and train. **Score mode** is for using a model you already have to mark new images. **Neither** skips the myelin steps entirely, which is handy if you only want to unpack files, find pillars or count nuclei.

A few rules:

- **Steps always run in the order shown.** Ticked steps run and unticked ones are skipped.
- **You can pick up part-way.** Because every step saves its results to disk, you don't have to redo finished steps. For example, once the files are unpacked and the pillars found, untick those two steps next time. Or untick cropping to go straight back into labelling.
- **If a step fails, the run stops there.** The console says why and lists the steps that didn't run.
- **Nuclei counting always runs last**, so a problem with Fiji can never stop you getting the myelin results.

---

## 5. Where files go and how they are named

### What the program expects inside the Root folder

The **Root folder** is the main folder for your images. Step A creates this layout automatically. If you make the PNG images some other way, copy the same layout:

```
Root/
  <lif name>/
    <series name>/
      calibration.json          (the size of one pixel in microns, written by step A)
      nuclei/  <series>_c0_cyan_z0_t0.png, …_z1_t0.png, …
      mbp/     <series>_c1_cyan_z1_t0.png, …
      pillar/  <series>_c2_yellow_z0_t0.png, …
```

The rules the program follows:

- **Folders are found by name, however deep they are** inside Root. Every folder called `pillar` (or whatever you set as *Pillar folder name*) is used to find pillars. Every `mbp` folder is used for crops and scoring. Every `nuclei` folder is used for counting nuclei. Upper and lower case don't matter.
- **The series name** is the path from Root to the folder that holds `pillar/`, `mbp/` and `nuclei/`. For example: `MyExperiment/Region 3`.
- **Every slice's filename must say which slice it is**, using `_z` followed by a number and then `_` or `.`. For example, `_z7_` means slice 7. Files without this are ignored, and the console tells you how many it skipped.
- **Take out the slice number and you get the name of the stack.** For example, `Region 3_c2_yellow_z7_t0.png` belongs to the stack `Region 3_c2_yellow_t0`. One folder can hold several stacks, for example several timepoints (the `_t` part).
- **Matching pillar and myelin images.** The pillar images and the myelin images of the same place need to be paired up. The program does this by also removing the channel part (`_c<number>_<colour>`) from both names. For example, `…_c2_yellow_t0` and `…_c1_cyan_t0` both become `…_t0`, so they belong together. A pillar stack with no matching myelin stack is skipped, with a message.

---

## 6. The settings window

The window has a **Run** tab, six tabs of settings, and a row of buttons along the bottom.

### Kinds of box in the window

| Box | How it works |
|---|---|
| Text box with a **…** button | A folder (or, on the Nuclei tab, a file). Type the path, or press **…** to browse for it. |
| Tick box | On or off. |
| Drop-down list (fixed) | Pick one of the options listed. |
| Drop-down list (editable) | Pick from the list, or type your own (only used for *Backbone*). |
| Short text box | A number or a short piece of text. If a number box holds something that isn't a number, you'll see an **Invalid value** message naming the box when you press Run or Save. |

The grey text to the right of each box is a short reminder of what it does.

### 6.1 Buttons along the bottom

| Button | What it does |
|---|---|
| **Reset to defaults** | Asks you to confirm, then puts every box on every tab back to its starting value, including the ticks and the mode on the Run tab. Your list of LIF files is kept. Nothing is saved until you press Save settings or Run. |
| **Save settings** | Checks every box holds a sensible value, saves everything to `wrap_pipeline_settings.json`, and shows a message to confirm. It doesn't run anything. |
| **Run ▶** | Checks every box, then runs the [checks before a run](#8-checks-before-a-run). **Errors** are listed and stop the run. **Warnings** are listed and you're asked *Run anyway?*. If you go ahead, your settings are saved, the window closes, and the program runs in the console. |
| **Quit** | Closes the window without saving or running anything. |

### 6.2 Run tab

This tab decides **which steps run**. Each numbered tick box is one step.

#### Mode (the round buttons at the top)

| Option | What happens |
|---|---|
| **Train a model** | Switches on the *Train* section below. The run does whichever of cropping, labelling and training you tick. |
| **Score with a trained model** | Switches on the *Score* section. The run marks every series using the model in the Model folder. |
| **Neither (only the stages below)** | No myelin steps. Only A, 0 and N run, whichever are ticked. Use this to only unpack files, only find pillars, or only count nuclei. |

The section that doesn't match the mode is greyed out, and its ticks are ignored.

#### "Every mode" section

| Control | What it does |
|---|---|
| **A. Extract LIF files into the Root folder** | Runs [step A](#a-unpacking-the-lif-files) on the files in the list below. The list is greyed out when this is unticked. |
| LIF file list | The `.lif` files to unpack. Click to select one; hold Ctrl or Shift and click to select several. |
| **Add .lif…** | Opens a file browser. The files you choose are added to the list (skipping any already there), and box A is ticked for you. |
| **Remove** | Removes the selected files from the list. |
| **Clear** | Empties the list. |
| **0. Detect pillars (writes Results/pillar_detection)** | Runs [step 0](#0-finding-the-pillars) on every pillar folder in Root. |
| **N. Count nuclei: MIP of every nuclei stack, then StarDist in Fiji** | Runs [nuclei counting](#n-counting-nuclei) as the very last step. Its settings are on the Nuclei tab. |

#### "Train" section (Train mode only)

| Control | What it does |
|---|---|
| **1. Make crops for labelling** | Runs [step 1](#1-cutting-out-crops): cuts out pillar pictures and writes a list of them, `manifest.csv`, into the Crops folder. |
| ↳ **every site (sample still sets the order)** | Cut out every pillar, not just a sample of *Sites sampled per series*. The sample still comes first in the list, so you label those first. |
| ↳ **every z-slice** | Use every slice in the Z range, instead of *Slices per site* slices spread evenly through the stack. |
| **2. Label crops (resumes at the first unlabelled crop)** | Opens the [labelling window](#2-the-labelling-window). If training is ticked, it starts once you close this window. |
| **3. Train:** | Trains a model. Choose the kind with the two round buttons beside it: |
| ↳ **fresh from the backbone** | [Train from scratch](#3-training-a-model-from-scratch): starts from a general-purpose image model (the *Backbone*, on the Training tab) and saves the result to the Model folder. |
| ↳ **continue from the parent model (Paths tab)** | [Keep training an existing model](#3b-continuing-to-train-an-existing-model): starts from the *Parent model* and saves to the Model folder. |
| **4. Then score every series with the new model** | After training, runs [scoring](#4-scoring) with the model just saved. Skipped if *Continue: evaluate only* is ticked, because then no new model is saved. |

#### "Score" section (Score mode only)

There are no controls here. It just confirms that step 4 will mark every series in Root using the model in the Model folder. The scoring options are on the Scoring tab.

The grey line at the bottom of the tab gives the name of the settings file and reminds you that progress appears in the console.

### 6.3 Paths tab

This tab tells the program where your folders are.

| Box | Default | What it is |
|---|---|---|
| **Root folder** | `G:\Training Datasets\Pup` | Where unpacked images go. Finding pillars, cropping, scoring and counting nuclei all read from here. |
| **Results folder** | `G:\Training Datasets\Pup\Results` | Where pillar-finding results, scoring spreadsheets, check images and nuclei counts go. |
| **Crops folder** | `G:\Training Datasets\Pup\Crops` | Train mode: the cut-out pictures, `manifest.csv`, your labels (`labels.csv`) and `preproc.json`. When continuing training, this is the **new** batch of crops. |
| **Model folder** | `G:\Training Datasets\Modelv4D` | Train mode: where the new model is **saved** (anything already there is overwritten). Score mode: the model that is **used**. |
| **Parent model** | empty | Continue training only: the already-trained model to start from. It must be a different folder from the Model folder. |
| **Old crops (replay)** | empty | Continue training only, optional: the crops (with their `labels.csv`) that the parent model was originally trained on. Mixing them back in stops the model forgetting what it learned before. |
| **Put Crops and Results inside Root** (button) | – | Sets Crops to `<Root>\Crops` and Results to `<Root>\Results`. Asks you for Root first if it's empty. |

### 6.4 Pillar detection tab

These settings control [step 0, finding the pillars](#0-finding-the-pillars). Sizes are in pixels of the pillar images. You usually only need to change these if you image at a different magnification or the pillars aren't being found well.

| Box | Default | What it does |
|---|---|---|
| **Pillar folder name** | `pillar` | The name of the folders holding pillar images. |
| **MBP folder name** | `mbp` | The name of the folders holding myelin images (used by cropping and scoring). |
| **Min pillar diameter (px)** | 35 | The smallest blob that counts as a pillar. Odd shapes are measured as the diameter of a circle with the same area. This is also the distance used to decide that blobs on different slices are the same pillar. |
| **Max pillar diameter (px)** | 50 | The largest blob that counts as a pillar. Bigger blobs are usually two pillars merged together, or dirt. |
| **Max eccentricity** | 0.5 | How stretched-out a blob may be. 0 is a perfect circle and values near 1 are long and thin. Blobs above this are rejected, because pillars are round. |
| **Background percentile** | 50 | Used to even out brightness between slices. A *percentile* is a ranking: the 50th percentile is the middle brightness of the slice. That level is treated as "background" (zero). |
| **Bright reference percentile** | 99.9 | The brightness that counts as "fully bright" (one). Only the brightest 0.1% of pixels are above it. |
| **Min normalisation scale** | 1.0 | Stops very dim, nearly empty slices from being brightened too much. These evened-out images are used for the inferred-site vote, the check image and the focus stack. Finding the blobs themselves uses a different method (Otsu's threshold, explained in [step 0](#0-finding-the-pillars)). |
| **Debris seed percentile** | 99.0 | Pixels brighter than this (the brightest 1%) are where the program starts looking for large bright debris, such as whole cells or dust. |
| **Debris min area (frame frac)** | 0.00005 | A connected bright patch covering at least this fraction of the image is treated as debris and ignored. Set it to 1.0 to switch debris removal off. |
| **Debris dilation (px)** | 15 | Grows each debris patch by this many pixels, to cover the glow around it. |
| **Usable slice fraction** | 0.3 | A slice is only used if it finds at least this fraction of the pillars found on the best slice… |
| **Usable slice min blobs** | 5 | …and at least this many pillars. This throws out blurry slices at the top and bottom of the stack. If no slice passes, all of them are used. |
| **Inferred-site vote threshold** | 0.3 | For each grid site where no pillar was seen: a slice "votes" for that site if the area around it is brighter than this (on the evened-out scale). |
| **Inferred-site min vote fraction** | 0.25 | If at least this fraction of the usable slices vote for an inferred site, it is marked as having "local evidence". This only sets the `has_local_evidence` flag in `coords.json` (and draws a smaller circle on the check image). Inferred sites are kept either way. |
| **Off-lattice residual (x pitch)** | 0.35 | A blob further than this many pitches from the nearest grid point is called "off-lattice". The same distance is used when fitting the grid and for the size of the voting area. |
| **Edge sites: max fraction cut off** | 0.5 | Pillars at the edge of the image are partly cut off. A site with more than this fraction of its pillar outside the image is dropped. One cut off by less is kept and marked `clipped`. |
| **Grid extent** | `detections` | How far the grid is filled in. `detections`: only over the rows and columns where pillars were found. `image`: across the whole image. |
| **Grid padding (cells)** | 0 | Extra rows and columns added around the found pillars (in *detections* mode). |
| **Extend grid to clipped edges** | on | In *detections* mode, keeps adding rows and columns at the edges while their pillars would be partly cut off by the image border. This reaches the edge of the image without adding sites in empty parts of the plate. |
| **Keep off-lattice blobs as sites** | off | Keep off-lattice blobs as extra sites (of type `off_lattice`) instead of throwing them away. |
| **Lattice refine iterations** | 3 | How many rounds of fine-tuning the grid gets. Each round re-fits the grid spacing and position using only the pillars that sit close to it. |
| **Max pitch drift per step** | 0.25 | A fine-tuning round that changes the grid spacing by more than this fraction (25%) is rejected and fine-tuning stops, as such a big jump means something went wrong. |
| **Write QC overlay** | on | Save a check image, `<stack>_qc.png` ("QC" means quality control). See the [outputs of step 0](#0-finding-the-pillars). |
| **Write focus stack** | on | Save `<stack>_focus_stack.png`. |

*Pillar radius (x pitch)* on the Sites & crops tab also affects this step, because it sets the size of the circle used for edge clipping and the grid mask.

### 6.5 Sites & crops tab

These settings decide which sites are used and how each crop is cut out. Both cropping and scoring use them.

| Box | Default | What it does |
|---|---|---|
| **Include inferred sites** | on | Use grid sites where no pillar was seen but the grid says one belongs. |
| **Include off-lattice sites** | on | Use off-lattice sites. These only exist if *Keep off-lattice blobs as sites* was on when pillars were found. |
| **Headline denominator** | `all` | Which sites the main percentages are worked out over: `all` sites, or only `detected` ones. (The *denominator* is the bottom of the fraction.) Both sets of counts are always saved. |
| **Crop size (pitches)** | 2.5 | The width of each square crop, measured in pitches. At 2.5, each crop shows the target pillar plus parts of its neighbours. |
| **Model input size (px)** | 224 | Every crop is resized to this many pixels square. It must suit the backbone; 224 is standard. |
| **Pillar radius (x pitch)** | 0.15 | The size of the pillar circles drawn into each crop (and used when finding pillars), as a fraction of the pitch. |
| **Slide window in at edges** | on | Near the image border, the crop window slides inward so it stays full-sized, rather than being cut short. The pillar being scored is then off-centre, which is fine because it is marked. |
| **Z smoothing (+-N slices)** | 1 | Before cropping or scoring, each myelin slice is averaged with up to this many slices above and below it. This reduces graininess (noise). 0 = use each slice as it is. |
| **Z range** | blank | Which slices to use, by the slice number in the filename, inclusive. Blank = all, or `lo:hi`, e.g. `5:45`. Note that myelin stacks lose their first and last slice when unpacked. |
| **Sites sampled per series** | 40 | Cropping only: how many sites to cut out per series. The sample is chosen fairly across the three site types (detected / inferred / off-lattice). 0 = every site. |
| **Slices per site** | 6 | Cropping only: how many slices per site, spread evenly through the Z range so the blurry, harder-to-judge top and bottom are included too. 0 = every slice. |
| **Sampling seed** | 0 | The starting number for the random sample. The same seed with the same settings always gives the same crops, so results can be repeated. |

**The model remembers how its crops were cut.** *Crop size*, *Model input size*, *Pillar radius*, *Slide window in at edges* and *Z smoothing* are saved in a small file, `preproc.json`, next to the crops, and copied into the model folder when it is trained. **Scoring uses the model's saved values, not this tab's.** That way a model always sees images cut exactly the way it was trained on. This tab's values are only used if the model has no `preproc.json`, and the console warns you when that happens.

### 6.6 Training tab

These settings control how the model learns. The defaults are sensible starting points.

| Box | Default | What it does |
|---|---|---|
| **Backbone** | `google/vit-base-patch16-224-in21k` | The ready-made image model that training starts from. It has already learned general things about pictures (edges, shapes, textures) from millions of everyday photos. We only teach it the last step: telling the four wrap classes apart. The default is a "Vision Transformer" (ViT). The list also offers ConvNeXt-tiny, ResNet-18 and DINOv2-small, and you can type the name of any image model from the Hugging Face website. It is downloaded the first time you use it. |
| **Epochs** | 8 | How many times training goes through all your labelled crops (fresh training). |
| **Batch size** | 16 | How many crops the model looks at in one go (both kinds of training). Lower it if you get an "out of memory" error on the GPU. |
| **Learning rate** | 3e-5 | How big a step the model takes each time it corrects itself (fresh training). Too big and it overshoots; too small and it learns slowly. 3e-5 means 0.00003. |
| **Hold-out fraction** | 0.2 | The fraction of your labelled data kept aside as a test (20%). The model never trains on it, so it shows how well the model copes with images it hasn't seen. |
| **Split by** | `series` | What gets kept aside together. `series` (recommended): whole fields of view go into either the training set or the test set, so the test uses places the model has never seen. `site_id`: individual pillars are split up instead. If you have labelled only one series, it falls back to `site_id`, with a warning that the test scores will look better than they really are. |
| **Class-weighted loss** | on | If one class is rare (say, few half-wrapped pillars), the model could ignore it and still score well overall. This makes mistakes on rare classes count for more. |
| **Training seed** | 42 | The starting number for the random parts of training, so a run can be repeated exactly. |
| **Continue: epochs** | 3 | Epochs when continuing to train an existing model. |
| **Continue: learning rate** | 1e-5 | Learning rate when continuing training. It is deliberately smaller than for fresh training, so the model adjusts gently rather than overwriting what it already knows. |
| **Continue: freeze first N blocks** | 0 | Locks the first N layers of the model so only the later ones change. This also helps stop it forgetting. It works on ViT-style backbones; others print a note and skip it. |
| **Continue: early stopping** | on | Stops training if the test score hasn't improved for 2 epochs in a row. |
| **Continue: evaluate only** | off | Tests the parent model on the new (and old) crops and stops, without training or saving anything. Use it to see whether retraining is needed at all. |
| **Continue: allow crop-geometry mismatch** | off | Carry on even if some crops were cut with different settings from the parent model's. Normally this stops the run, because the model would be shown a different kind of picture. |

### 6.7 Scoring tab

| Box | Default | What it does |
|---|---|---|
| **Aggregation rule** | `maxmip` | Each pillar gets a mark on every slice. This rule decides how those marks become one final mark per pillar (see the table below). It is used for the main counts and the check image. Every rule's answer is still saved in `per_pillar/*.csv`, and the counts under the other rules go in `per_series_counts.csv`. |
| **Inference batch size** | 32 | How many crops are scored at once. Lower it if you run out of memory. |
| **Device** | `auto` | `auto` uses the GPU (graphics card) if one is available, otherwise the CPU. `cuda` (GPU) or `cpu` forces one. This applies to training too. |
| **Write QC overlays** | on | Save `qc/<series>.png`: the image with a coloured ring round each pillar showing its mark. |
| **MIP pass** | on | After scoring each slice, also score one combined picture per pillar (see [the MIP pass](#the-mip-pass)). |
| **MIP projection** | `max` | How the slices are combined into one picture. `max`: keep the brightest value at each pixel across the slices. `topk`: average the *k* brightest values, which is less fooled by one unusually bright slice. |
| **MIP top-k** | 2 | The *k* used by `topk`. |
| **MIP dulling** | `match` | A combined picture is brighter than any single slice, but the model learned from single slices. This setting tones the combined picture back down. `match`: make its brightness spread match an average single slice. `gamma`: darken it using *MIP gamma*. `scale`: multiply it by *MIP scale*. `none`: leave it alone. |
| **MIP gamma** | 1.6 | Used by `gamma` dulling; above 1 darkens. |
| **MIP scale** | 0.7 | Used by `scale` dulling; 0.7 means 70% as bright. |
| **MIP shared normalisation** | off | Even out the brightness of all slices in a series together before combining, instead of each slice on its own. Uses a second copy of the images in memory. |
| **MIP QC images per series** | 12 | Save up to this many side-by-side pictures per series, for pillars whose mark went up because of the combined picture: the best single slice on the left, the combined picture on the right. 0 = none. Use them to check the combined picture isn't fooling the model. |

**Aggregation rules: turning per-slice marks into one mark**

| Rule | A pillar's final mark is… |
|---|---|
| `max` | the highest mark it got on any single slice. Simple, but one wrong slice can push it up. |
| `consec2` | the highest mark it got (or beat) on at least 2 slices in a row. This ignores a one-slice mistake. |
| `consec3` | the same, but 3 slices in a row. |
| `meanprob` | the class the model was most confident about, averaged over all slices. |
| `q90` | the 90th-percentile mark, rounded down: roughly the highest mark, ignoring the top 10% of slices. |
| `maxmip` | the higher of `max` and the mark from the combined (MIP) picture. With the MIP pass off, this is the same as `max`. |

### 6.8 Nuclei tab

| Box | Default | What it does |
|---|---|---|
| **Fiji** | empty | Where Fiji is: the Fiji program file (`ImageJ-win64.exe` on Windows), or the `Fiji.app` folder, in which case the program finds the file inside it. **…** opens a file browser. |
| **Nuclei folder name** | `nuclei` | The name of the folders holding nuclei images. |
| **Remake existing MIPs** | off | Off: a combined nuclei picture already on disk is reused if it is newer than all its slices. On: every one is rebuilt. |
| **StarDist probability threshold** | 0.7 | How sure StarDist must be (0 to 1) before it counts something as a nucleus. Lower finds more nuclei, but also more false ones. |
| **Min equivalent diameter (um)** | 5.0 | Objects smaller than this, in microns, are rejected. 0 = no size filter. |
| **Filter dark-centred objects** | on | Reject objects whose middle is dimmer than the rest. These are usually hollow rings rather than real nuclei. |
| **Min centre / object brightness** | 0.9 | For that filter: the brightness of the central part of the object (an oval covering 30% of its box), divided by the brightness of the whole object, must be at least this. |
| **Fallback pixel size (um)** | 0 | The pixel size to use for series without a `calibration.json` file, for example ones unpacked before that file existed. 0 = none: those series are skipped when a size filter is set. |

---

## 7. Each step explained

### A. Unpacking the LIF files

**Reads:** the `.lif` files listed on the Run tab. **Writes:** `Root/<lif name>/<series>/<role>/*.png` and `Root/<lif name>/<series>/calibration.json`.

A `.lif` file is Leica's own format, holding many z-stacks in many colours. This step turns it into ordinary PNG image files.

1. Each LIF file is opened, and every series inside it is processed.
2. **You confirm which channel is which.** The order of colours isn't always the same between experiments, so the program never guesses. The first time it meets a particular set of channels, a window opens called *Confirm channel assignment – <series>*. For each channel it shows:
   - a small preview of the middle slice, brightened so you can see it
   - the channel number and the dye name stored by the microscope
   - a drop-down to choose what the channel is: **nuclei**, **mbp**, **pillar** or **skip** (ignore it). The suggestion is channel 0 = nuclei, 1 = mbp, 2 = pillar, but check it every time.

   Press **Confirm mapping**. Closing the window also confirms whatever is selected. Your answer is reused for every later series with the same channels during this run, and a different set of channels gets its own window.
3. Every slice (every depth, every timepoint) of each chosen channel is saved as a PNG called `<series>_c<channel>_<colour>_z<z>_t<t>.png`:
   - **Each slice is brightened on its own**: its darkest pixel becomes black and its brightest becomes full brightness. (This means you can't compare raw brightness between slices afterwards.)
   - Pillar images are saved in yellow and all others in cyan, just so they're easy to tell apart by eye.
   - **Myelin stacks lose their first and last slice** (when there are more than 2 slices).
4. The size of one pixel, in microns, is read from the LIF file and saved to `calibration.json` for nuclei counting. A series without this information prints a warning.

If one LIF file fails, its error is printed and the others carry on. The step only fails if none could be unpacked. Characters that aren't allowed in filenames (`<>:"/\|?*`) are replaced with `_` in file and series names.

### 0. Finding the pillars

**Reads:** every pillar folder in Root. **Writes:** `Results/pillar_detection/<series>/`.

For each pillar stack:

1. **Loads every slice.** Any slice of a different size from the first is skipped. Each pixel's brightness is taken as the brightest of its red, green and blue values, so the yellow colour doesn't make it look dimmer.
2. **Hides debris**: large, very bright patches such as whole cells or dust, using the *Debris* settings.
3. **Finds round, pillar-sized blobs** on each slice. It uses **Otsu's threshold**, a standard method that automatically picks a brightness cut-off splitting the image into "bright things" and "background". Blobs of the wrong size or shape are thrown out. Pillars sometimes look dark rather than bright, so each slice is also tried with its brightness **flipped**. Whichever version finds more pillars is kept, and the flipped slices are listed.
4. **Throws out blurry slices**, using *Usable slice fraction / min blobs*.
5. **Merges sightings of the same pillar.** One pillar shows up on many slices, slightly shifted each time. Sightings close together are treated as one pillar. This has to happen before the next step, or the near-duplicates would make the pillars look much closer together than they are.
6. **Fits the grid.** It works out the spacing (pitch) and position of the grid in the left-right and up-down directions, then fine-tunes it. The grid is assumed to be straight, not rotated. At least 6 pillars are needed; with fewer, or if the fit looks wrong, the stack keeps just the pillars it found, with no grid.
7. **Fills in the grid.** Every grid point within the grid's extent becomes a site:
   - **detected**: a pillar was found there
   - **inferred**: no pillar was found, so its position comes from the grid
   - **off-lattice**: a blob away from every grid point, thrown away unless *Keep off-lattice blobs as sites* is on

   Filling in the gaps means the total number of pillars doesn't depend on how well each one was spotted. That matters, because the totals are used to work out percentages.
8. **Saves the results** and prints a summary for each stack, with warnings. It warns when over 10% of the blobs were off-lattice, or over half the grid had to be filled in. In either case, look at the check image to see whether the grid fits properly.

**Files saved for each stack**

| File | What's in it |
|---|---|
| `<stack>_coords.json` | Every site: where it is, its grid row and column, its type, size, the slice where it's sharpest, whether it's cut off by the edge, and the local-evidence flag. Also the grid details, which slices were used, thrown out or flipped, and every setting used. Cropping and scoring read this file. |
| `<stack>_mask.png` | White circles where pillars were found on the usable slices. |
| `<stack>_grid_mask.png` | White circles at every grid site (only when a grid was fitted). |
| `<stack>_qc.png` | **The check image.** All the slices stacked into one picture, with circles: **red** = detected, **yellow** = inferred (a smaller circle means no local evidence), **blue** = off-lattice kept as a site. **Grey crosses** = off-lattice blobs that were thrown away. Look at a few of these to make sure the grid fits. |
| `<stack>_focus_stack.png` | All the slices stacked into one picture, with each pillar shown from the slice where it was sharpest. |

### 1. Cutting out crops

**Reads:** the results of step 0 and the matching myelin stacks. **Writes:** into the Crops folder.

1. Each pillar stack is paired with its myelin stack. The series name becomes `<series>/<position key>`.
2. **Sites are chosen.** By default this is a random sample of *Sites sampled per series*, taken fairly across the three site types, and following the *Include …* options. With **every site**, all sites are chosen, but the sample is put first.
3. **Slices are chosen.** By default *Slices per site* slices, spread evenly through the Z range. With **every z-slice**, all slices in the range.
4. **Each crop is made.** For each chosen slice, the myelin image is smoothed (Z smoothing), brightened so it uses the full range, and cut out around each site. The crop is a colour picture, but its three colours each carry a different piece of information:
   - **red** = the myelin signal
   - **green** = a circle at every pillar position in the window, so the model knows where the pillars are
   - **blue** = a small dot on the pillar being scored, so the model knows which pillar the mark is for

   The window is *Crop size* × pitch wide, resized to *Model input size*.

**Files saved**

| File | What's in it |
|---|---|
| `<series>/s<site>_z<n>.png` | One crop. `<n>` is the slice's position in the stack; the real slice number is in the manifest's `slice_key` column. |
| `manifest.csv` | A spreadsheet listing every crop: `filepath, series, site_id, source, priority, slice_idx, slice_key, x, y`. It's in labelling order, with the fair sample (priority 0) first. |
| `sites/<series>.csv` | Every site in the series: number, position, type, grid row/column, size. |
| `preproc.json` | How the crops were cut; copied into the model at training. |

New crops replace old crops with the same name. Your labels (`labels.csv`) are never touched by this step. If more than 5,000 crops are made, the console warns you: nobody needs to label that many, so label in manifest order and stop once more labels stop helping.

### 2. The labelling window

**Reads:** `Crops/manifest.csv` (and `labels.csv`, if you've labelled before). **Writes:** `Crops/labels.csv`.

This is where you give the model its examples. The window shows one crop at a time, enlarged to 720 × 720 pixels, in manifest order. It opens at the **first crop you haven't labelled yet**, so you can stop and come back whenever you like. Every label is saved the moment you press a key, so nothing is lost if you close the window.

**The four classes**

| Key | Class | Meaning |
|---|---|---|
| **0** | none | not wrapped |
| **1** | partial_lt50 | somewhat wrapped (less than half way round) |
| **2** | mostly | at least half way round, with a gap visible |
| **3** | full | a complete ring |

**Keys**

| Key | What it does |
|---|---|
| **0 1 2 3** | Label the crop and move to the next. |
| **→ / ←** | Next / previous crop, without labelling. Use ← to go back and change a label. |
| **u** | Undo your last label and jump back to that crop. Press again to keep going back. |
| **v** | Switch view: *cyan* → *mbp* → *raw*. |
| **+** (or **=**, keypad +) / **−** (or keypad −) | Brighten / darken faint myelin (from 0.4 to 4.0, starting at 1.6). |
| **] / [** | More / less yellow filling in the pillar circles (from 0 to 0.9, starting at 0.10). |
| **. / ,** | Stronger / weaker yellow pillar outlines (from 0 to 1, starting at 0.55). |
| **q**, or closing the window | Save and quit. Training starts next, if ticked. |

The brightness and colour controls only change what you see on screen. The crop files themselves are never changed, so they can't affect the training.

**Views**

| View | What it shows |
|---|---|
| **cyan** | Myelin in cyan, pillar circles in see-through yellow, and a white outline round the pillar you are marking. |
| **mbp** | Myelin on its own in cyan, with a white circle round the pillar you are marking. Use this to judge the wrap without the overlays getting in the way. |
| **raw** | The crop exactly as the model sees it: red = myelin, green = pillars, blue = target dot. |

**The status line** shows where you are in the list, how many you've labelled, the series, site number, site type (when it isn't *detected*), slice, the current label, and the display settings. The two lines below it list the classes and the keys. After the last crop the window says *Done – press q to quit*, and the console prints how many crops you gave each class.

`labels.csv` columns: `filepath, label, series, site_id, source, slice_key`.

### 3. Training a model from scratch

**Reads:** `Crops/labels.csv` and the crops. **Writes:** the Model folder.

1. Any label whose crop file has gone missing is dropped. The number of crops per class is printed, with a warning for any class with fewer than 20 examples (the model won't be reliable for it).
2. **Your labelled crops are split into a training set and a test set**, using *Split by* and *Hold-out fraction*. Both sets must have something in them.
3. **The backbone is loaded and taught the four classes.** It is given a new final layer that outputs the four classes, and then trained:
   - Each training crop is randomly rotated (by 90°, 180° or 270°) and/or mirrored, in all 8 possible combinations. A wrap looks the same whichever way up it is, so this gives the model more variety for free without changing the answer.
   - Mistakes on rare classes can be made to count for more (*Class-weighted loss*).
   - The learning rate starts small and ramps up over the first 10% of training ("warm-up"). On a GPU, a faster, lower-precision number format is used.
4. **After every epoch the model is tested** on the test set and a snapshot (a **checkpoint**) is saved; the 2 most recent are kept. At the end, the snapshot with the best **quadratic weighted kappa (QWK)** is kept as the final model (see the table below).
5. The final scores and the **confusion matrix** (explained below) are printed and saved.

**How good is the model? The scores explained**

| Score | What it means |
|---|---|
| `accuracy` | The fraction of test crops given exactly the right class. |
| `adjacent_acc` | The fraction within one class of the right answer (e.g. a 2 marked as 1 or 3 still counts). |
| `mae` | Mean absolute error: on average, how many classes out the model is. 0 is perfect. |
| `qwk` | Quadratic weighted kappa: a measure of agreement for marks that are in order. It goes from 0 (no better than guessing) to 1 (perfect agreement), and punishes big mistakes much more than small ones. Being two classes out costs four times as much as being one class out. This is the score used to pick the best snapshot. |

**Outputs:** the model files (`config.json`, the learned weights, and the image settings), `preproc.json`, `confusion_matrix.csv`, and `checkpoint-*` folders. The **confusion matrix** is a table: each row is the true class and each column is the class the model gave. The diagonal shows correct answers; everything else shows which classes get mixed up.

### 3B. Continuing to train an existing model

**Reads:** the Parent model, `Crops/labels.csv` (the **new** crops), and optionally `Old crops/labels.csv`. **Writes:** the Model folder.

Use this when you have a model that already works and a new batch of images (say, a new experiment) that it should also handle. It is quicker than starting from scratch. The risk is that the model **forgets** what it learned before while learning the new batch, so this step has several safeguards.

1. **Loads both sets of crops.** Series names are tagged `new:` or `old:` so they can't get mixed up. Without an old set, a warning explains that nothing then protects against forgetting.
2. **Checks the new crops were cut the same way** as the parent model's (crop size, input size, pillar radius and edge sliding). If not, the run stops, unless *Continue: allow crop-geometry mismatch* is on.
3. **Splits each set** into training and test parts on its own series, and trains on both training parts together.
4. Locks the first layers, if *Continue: freeze first N blocks* is set.
5. **Tests the parent model on each test set ("Before").** With *Continue: evaluate only*, it stops here.
6. **Trains** with the *Continue:* learning rate and epochs (and early stopping, if on), then **tests again ("After")** on each set.
7. **Prints the QWK before → after** for each set. If the old set's score dropped by more than 0.02, it warns that the model is forgetting, and suggests a smaller learning rate, fewer epochs, or freezing 6 blocks.

**Outputs:** the model files, `preproc.json` (from the new crops, otherwise the parent's), `confusion_matrix_new.csv`, `confusion_matrix_old.csv`, and `train_manifest.json`, a record of the parent model, crop sets, sizes, class counts, settings, and before/after scores.

After continuing training, re-score **every** series with the new model before comparing experiments. Counts from the old and new models aren't directly comparable.

### 4. Scoring

**Reads:** the Model folder, the results of step 0, and the myelin stacks. **Writes:** into the Results folder.

This is where the trained model does the work. For each series:

1. Builds the list of sites (following the *Include …* options) and picks the slices in the Z range.
2. For every slice: smooths and brightens it, cuts out every site using the **model's** saved crop settings, and asks the model how likely each of the 4 classes is for each site.
3. Takes the most likely class for each site on each slice, then combines the slices into one mark per pillar with **every** aggregation rule.
4. Runs the MIP pass, if it's on.
5. Saves the spreadsheets and the check image, and prints the main counts.

It **warns** you when:
- the MIP pass raised more than 10% of pillars (check the pictures in `qc/mips/<series>/`)
- `max`/`maxmip` and `consec2` disagree on more than 10% of pillars (probably mistakes on single slices)

#### The MIP pass

**MIP** stands for **maximum intensity projection**: squashing a stack of slices into one picture by keeping the brightest value at each pixel.

Why it's needed: a wrap can be tilted, so one part of the ring is sharp on one slice and another part on a different slice. No single slice then shows the whole ring, and the pillar would be under-marked. For each site, the MIP pass:

1. takes the slices where the site got a mark above 0
2. squashes their crops into one picture (*MIP projection*)
3. tones its brightness back down to single-slice levels (*MIP dulling*), because the model was trained on single slices and could be fooled by extra brightness
4. scores that one picture

Sites that got 0 on every slice aren't squashed. The `maxmip` rule takes whichever is higher: the best single-slice mark, or the MIP mark. So the MIP pass can only raise a mark, never lower it.

**Outputs:** see [Results folder](#results-folder).

### N. Counting nuclei

**Reads:** every nuclei folder in Root, plus each series' `calibration.json`. **Writes:** `Results/nuclei/`.

This counts the cell nuclei in each field of view, using **StarDist**, a ready-trained tool for spotting nuclei, which runs inside the image program **Fiji**.

1. **Each nuclei stack is squashed into one picture** (a MIP, as above) and saved as an 8-bit TIFF image, `Results/nuclei/<series>/<stack>_MIP.tif`. One already on disk is reused if it's newer than all its slices, unless *Remake existing MIPs* is on.
2. **The pixel size** comes from `calibration.json`, or else from *Fallback pixel size*. If there's neither and a size filter is set, that stack is skipped and marked in the summary. With the size filter at 0, sizes are left in pixels.
3. **Fiji is started once, for all the pictures**, with an automatically written script (a "macro"), `_count_nuclei.ijm`. For each picture, the macro:
   - opens it and sets its pixel size
   - runs StarDist (model *Versatile (fluorescent nuclei)*: brightness normalised between the 1st and 99.8th percentiles, overlap threshold 0.4, ignoring objects within 2 pixels of the edge) at your probability threshold
   - saves every outline it found (the "regions of interest", or **ROIs**) before filtering
   - rejects objects that are too small or dark in the middle, recording measurements of each object
   - saves the filtered outlines and a count

   Fiji closes itself when it's done. These are the same StarDist settings and filters as the older `LIF_Nuclei_Count_ExcludeHollow_5um` macros, but run on the pipeline's MIPs instead of directly on the LIF file.
4. **The counts are collected** into `nuclei_summary.csv`, and a table is printed.

Close any open Fiji window before running. If the macro hits an error, Fiji stays open showing the error message. Read it, then close Fiji, and the program marks the remaining stacks as *not counted*. Running again retries them, reusing the MIPs already made.

The counts can differ slightly from running the old macros straight on the `.lif` file. That's because step A brightens each slice separately.

---

## 8. Checks before a run

When you press **Run ▶** (or run from the command line), the program checks your plan first, so you don't find a problem halfway through a long run.

**Errors** (the run won't start until you fix them):

| Message | What it means |
|---|---|
| Root folder is empty / Results folder is empty | Fill them in on the Paths tab. |
| Z range '…' must be blank or lo:hi | The Z range is typed wrongly; use e.g. `5:45`. |
| LIF extraction is ticked but no .lif files were added | Add some files, or untick A. |
| Root folder does not exist | Only checked when step A is off. |
| Crops folder is empty / Model folder (output) is empty | Train mode needs both. |
| Continue training needs a parent model folder containing a trained model | The Parent model folder has no `config.json`, so there's no model in it. |
| Parent model and output model folders must differ | Otherwise the parent would be overwritten. |
| Old crops folder has no labels.csv | The old crop set hasn't been labelled. |
| Scoring needs a trained model in the Model folder | Score mode, but the Model folder has no `config.json`. |
| Nuclei count: Fiji path is empty / Fiji not found / no Fiji launcher in … | Fix the Fiji box on the Nuclei tab. |
| Nuclei StarDist probability must be between 0 and 1 / … zero or greater | A value on the Nuclei tab is out of range. |

**Warnings** (you're asked *Run anyway?*):

- Pillar finding is off, and `Results/pillar_detection` doesn't exist yet.
- Cropping is off, and there's no `manifest.csv` in the Crops folder.
- A model already exists in the Model folder and will be overwritten.
- Rule `maxmip` is chosen but the MIP pass is off, so the counts will be the same as `max`.
- No StarDist add-on was found in the chosen Fiji.

---

## 9. Running from the command line

You can skip the window and run with saved settings, which is useful for long scoring runs on another computer.

```
python Myelination.py [--headless] [--mode train|score|none] [--nuclei] [--settings FILE]
```

| Option | What it does |
|---|---|
| *(nothing)* | Opens the settings window as normal. |
| `--headless` | No window: runs straight away with your saved settings. Warnings are printed, and errors stop the run. |
| `--mode train\|score\|none` | Uses this mode for this run, instead of the saved one. |
| `--nuclei` | Also counts nuclei this time. It can only switch N on; to switch it off, untick it in the window and save. |
| `--settings FILE` | Uses a different settings file instead of `wrap_pipeline_settings.json`. Handy for keeping separate setups for different experiments. |

Examples:

```
python Myelination.py --headless --mode score                  score with saved settings
python Myelination.py --headless --mode none --nuclei          count nuclei only
python Myelination.py --settings cohort2.json                   open the window with another settings file
```

**Exit codes** (a number the program gives back when it finishes, useful in scripts): 0 = finished fine, 1 = a step failed, 2 = the checks before the run found errors.

**Two steps still open windows, even in headless mode.** Step A asks you to confirm channels, and labelling needs you to press keys. Untick them for runs nobody is watching. If tkinter isn't installed at all, the program runs headless automatically, and those two steps stop with an error.

---

## 10. Every output file

### Root folder

```
<lif>/<series>/calibration.json
<lif>/<series>/{nuclei,mbp,pillar}/<series>_c<ch>_<colour>_z<z>_t<t>.png
```

### Crops folder

```
manifest.csv             list of crops, in labelling order
labels.csv               your labels
preproc.json             how the crops were cut
sites/<series>.csv       all sites in each series
<series>/s####_z###.png  the crops
```

### Model folder

```
config.json, model weights, preprocessor_config.json   the model itself
preproc.json                                           how its training crops were cut
confusion_matrix.csv                                   from training from scratch
confusion_matrix_new.csv, confusion_matrix_old.csv     from continued training
train_manifest.json                                    from continued training
checkpoint-*/                                          per-epoch snapshots (safe to delete)
```

### Results folder

```
pillar_detection/<series>/<stack>_coords.json, _mask.png, _grid_mask.png, _qc.png, _focus_stack.png

sites/<series>.csv             every site used for scoring
per_slice/<series>.csv         one row per site per slice
per_pillar/<series>.csv        one row per site (the final marks)
per_stack_counts.csv           class counts on each slice
per_series_counts.csv          everything, per series
directory_summary.csv          the main results table, with a TOTAL row (start here)
qc/<series>.png                scoring check image
qc/mips/<series>/site####_slice<a>_mip<b>.png   the MIP raised a site from class a to b

nuclei/nuclei_summary.csv
nuclei/<series>/<stack>_MIP.tif
nuclei/<series>/<stack>_unfiltered_ROIs.zip, _unfiltered_outlines.png
nuclei/<series>/<stack>_filtered_ROIs.zip,   _filtered_outlines.png
nuclei/<series>/<stack>_detection_measurements.csv
nuclei/<series>/<stack>_count.csv
nuclei/_count_nuclei.ijm, _fiji_jobs.tsv, _fiji_done.txt   (working files used during the Fiji run)
```

**What's in the scoring spreadsheets**

| File | Columns |
|---|---|
| `per_slice/<series>.csv` | `site_id, source, slice_idx, slice_key, pred` (the class on that slice), `p0–p3` (how likely each class was) |
| `per_pillar/<series>.csv` | `site_id, x, y, source, grid_i, grid_j, n_slices`, `agg_<rule>` (the final mark under each rule), `mip_class`, `n_mip_slices` (how many slices went into the MIP), `mip_conf`, `mip_upgraded` (whether the MIP raised the mark), `mean_conf` (how confident the model was on average) |
| `per_stack_counts.csv` | for each series and slice: `det_class_0–3` (counts over detected sites), `all_class_0–3` (counts over all sites) |
| `per_series_counts.csv` | site counts by type, `lattice_ok` (whether the grid fit is trusted), `pitch_px`, slices, rule, denominator, MIP settings, `n_mip_scored`, `n_mip_upgraded`, the main counts `class_<k>_<name>` and percentages `pct_class_<k>`, `det_class_*`, `all_class_*`, and `alt_<rule>_class_*` for every other rule |
| `directory_summary.csv` | The most important columns of `per_series_counts.csv`, one row per series plus a `TOTAL` row |

**The scoring check image** (`qc/<series>.png`): the last slice in the Z range, with a ring round each pillar coloured by its final mark under the chosen rule. **Grey** = 0, **blue** = 1, **amber** = 2, **green** = 3. Thin rings are detected sites; thick rings are inferred or off-lattice.

**`nuclei_summary.csv` columns:** `series, stack, status` (counted / skipped: no pixel size / not counted / unreadable count file), `n_slices_in_mip, initial_detections, below_min_diameter, dark_centre, total_rejected, retained_nuclei, pixel_width_um, pixel_height_um, calibration` (where the pixel size came from), the four filter settings, and `mip`. The two reject columns can overlap, because one object can be both too small and dark-centred. **`retained_nuclei` is the final count.**

**`<stack>_detection_measurements.csv` columns** (one row per object StarDist found): `Detection, X_pixels, Y_pixels, Area_um2, Equivalent_diameter_um, Object_mean, Centre_mean, Centre_ratio, Too_small, Dark_centre, Rejected`.

---

## 11. Common jobs, step by step

**Making your first model, starting from LIF files**
1. Paths tab: set Root. Press *Put Crops and Results inside Root*, then set the Model folder.
2. Run tab: choose **Train a model**. Tick A (and add the LIF files), 0, 1, 2 and 3 (fresh). Press **Run**.
3. Confirm the channels when asked. Look at a few `pillar_detection/…_qc.png` images to check the pillars were found properly, then label crops in the window that opens. Close it to start training.

**Labelling more and retraining from scratch:** Train mode, with A and 0 unticked (they're already done). Tick 1 with *every site* on, then 2 and 3. Labelling picks up where you stopped. Cutting crops again doesn't touch your labels.

**Scoring new data:** Score mode. Tick A and 0 for new LIF files, or neither if they've already been unpacked and had pillars found. Set the Model folder to your trained model and press **Run**. Then open `directory_summary.csv`.

**Updating a model for a new batch of images:** Train mode, with 3 set to *continue*. Set the Parent model, a **new** Model folder, the new batch's Crops folder, and the parent's crops as *Old crops (replay)*. Tick *Continue: evaluate only* first, to see how the existing model does. Only train if its score on the new crops is poor.

**Counting nuclei only:** mode **Neither**. Tick N (plus A if the files aren't unpacked yet), set the Fiji path on the Nuclei tab, and press **Run**. From the command line: `python Myelination.py --headless --mode none --nuclei`.

---

## 12. When something goes wrong

| Problem | What to do |
|---|---|
| *no 'pillar' folders found* / *no 'nuclei' folders found* | Check the Root folder and the folder-name settings. Folders are found however deep they are, but the names must match. |
| *no pillar-detection output for series …* | Run step 0, or check that the Results folder is the same one step 0 saved into. |
| *no matching mbp stack for …* | The pillar and myelin filenames don't match up once `_c<N>_<colour>` and `_z<n>` are removed. Check the names, e.g. a different `_t` timepoint or a renamed series. |
| *(ignored N file(s) with no recognisable z-index token)* | These files don't have `_z<number>` followed by `_` or `.` in their name. |
| *too few raw candidates to fit a lattice* | Fewer than 6 pillars were found. Compare the pillar diameter settings with `<stack>_mask.png`, and check the debris settings. |
| Lots of inferred or off-lattice sites | Open `<stack>_qc.png`. Try adjusting the diameters, *Max eccentricity* or *Off-lattice residual*. |
| *… crops were cut with different geometry* | Cut the new crops again with the parent model's crop settings, or tick *Continue: allow crop-geometry mismatch*. |
| *Classes [...] have <20 examples* | Label more crops of those classes, e.g. with *every site* on, so later crops in the list add variety. |
| Out of memory during training or scoring | Lower *Batch size* / *Inference batch size*, or turn off *MIP shared normalisation*. |
| *training/scoring needs torch and transformers* | `pip install torch transformers accelerate`. |
| *LIF extraction needs readlif* | `pip install readlif`. |
| Fiji opens and stops on an error | Usually StarDist or CSBDeep isn't switched on. Turn on both update sites and restart Fiji, then close Fiji and run again; the MIPs are reused. |
| *skipped: no pixel size* in the nuclei summary | Unpack that LIF file again (which writes `calibration.json`), or set *Fallback pixel size (um)*. |
| The labelling window ignores key presses | Click on it once, so it's the active window. |
| Training or scoring is very slow | You may have the CPU-only version of torch. See [the note about GPUs](#2-what-you-need-to-install). |

---

## 13. Turning it into a double-click app

`build_app.bat` sets everything up for you. It finds or installs Python, installs every library into a private folder (`python_env`), and builds `Myelination.exe`, a program you can double-click. You don't need to install anything by hand first.

### Building `Myelination.exe`

1. Put `build_app.bat` in the same folder as `Myelination.py` and **double-click it**. You need an internet connection and about 10 GB of free disk space.
2. It works through five steps, printing each one:

   | Step | What happens |
   |---|---|
   | 1. Python | Looks for Python 3.12, 3.13, 3.11, 3.10 or 3.14 (with tkinter), in that order. If there's none, it offers to install Python 3.12 using *winget* (Windows' built-in installer); otherwise it points you to python.org. |
   | 2. Environment | Creates the `python_env` folder next to the script. This is a private copy of Python just for this app, so your other Python setups, including Anaconda, aren't touched. Later runs reuse it. |
   | 3. PyTorch | Asks whether you want the **GPU** or **CPU-only** version. If the computer has an NVIDIA graphics card, GPU is the default (chosen automatically after 30 seconds). The GPU version still works on computers without a GPU, it's just bigger. The CPU version is smaller but can never use a GPU. |
   | 4. Libraries | Installs numpy, Pillow, scipy, scikit-image, readlif, transformers, accelerate and PyInstaller (the tool that builds the `.exe`), checks they all load, and prints their versions. |
   | 5. Build | Builds `dist\Myelination\Myelination.exe`, and copies in your `wrap_pipeline_settings.json` if you have one. |

3. The first run takes 15–40 minutes, mostly downloading PyTorch. Later runs only rebuild the app. Keep the **whole `dist\Myelination` folder together**, because the `.exe` needs the `_internal` folder beside it. You can copy the folder anywhere and make a desktop shortcut to `Myelination.exe`.

| Command | What it does |
|---|---|
| `build_app.bat` | Install anything missing, then build. |
| `build_app.bat setup` | Install the libraries only, without building the `.exe`. `Run_Myelination.bat` then uses them. |
| `build_app.bat clean` | Delete `python_env`, reinstall everything from scratch (newest versions), then build. |

**Settings at the top of `build_app.bat`**
- `TORCH_CUDA`: which GPU version of PyTorch to install: `cu126` for older NVIDIA drivers, `cu128` (the default), or `cu130` for the newest. (CUDA is NVIDIA's system for running calculations on its graphics cards.)
- `PACKAGES`: the other libraries. To lock a library to a version you know works, write the version in, e.g. `transformers==X.Y.Z`, then run `build_app.bat clean`.

### Double-click launcher (without the `.exe`)

`Run_Myelination.bat`, in the same folder as `Myelination.py`, opens the settings window just like `python Myelination.py`. It uses `python_env` if `build_app.bat` has made one (`build_app.bat setup` is enough); otherwise it uses whatever Python is installed. For a desktop icon, right-click it and choose *Send to* › *Desktop (create shortcut)*. Unlike the `.exe`, it always runs your latest `Myelination.py`.

### How the app version behaves

- It opens the same settings window, with a console window next to it showing progress.
- Settings are saved in `wrap_pipeline_settings.json` **next to `Myelination.exe`**.
- The command-line options work the same way: `Myelination.exe --headless --mode none --nuclei`.
- Backbone models are still downloaded from Hugging Face the first time you use a new one, then kept in your user folder. Models you've trained, in your Model folder, don't need downloading.
- Fiji isn't included; nuclei counting uses the Fiji set on the Nuclei tab, as before.
- To use a backbone family other than ViT, ConvNeXt, ResNet or DINOv2, add `--collect-submodules transformers.models.<family>` to `build_app.bat` and rebuild.
- The GPU version only uses the GPU on computers with a recent enough NVIDIA driver; otherwise it runs on the CPU. You can also set *Device* to `cpu`.
- **Rebuild after every change to `Myelination.py`.** The `.exe` contains its own copy and doesn't read the `.py` file.
- If the `.exe` closes straight away, open a command prompt in its folder and run `Myelination.exe` from there, so the error message stays on screen.
- `python_env` is only needed for building. Keep it so rebuilds are quick, or delete it to free several GB.

---

## 14. Glossary

| Term | Plain meaning |
|---|---|
| **Aggregation rule** | How a pillar's mark on each slice is turned into one final mark. |
| **Backbone** | A ready-made image model, already trained on millions of everyday photos, that we fine-tune for our task. |
| **Batch** | A group of crops the model processes together in one go. |
| **Channel** | One stain imaged on its own: pillar, mbp (myelin) or nuclei. |
| **Checkpoint** | A saved snapshot of the model partway through training. |
| **Class** | One of the four wrap marks, 0 to 3. |
| **Confusion matrix** | A table of true class (rows) against the model's class (columns), showing which classes get mixed up. |
| **Crop** | A small square picture cut out around one pillar. |
| **CPU / GPU** | The computer's main processor / its graphics card. Training and scoring are much faster on a GPU. |
| **CUDA** | NVIDIA's system for running calculations on its graphics cards. torch needs a "CUDA build" to use a GPU. |
| **Debris** | Large bright objects that aren't pillars, such as whole cells or dust. |
| **Denominator** | The bottom of a fraction: here, the number of pillars a percentage is worked out over. |
| **Eccentricity** | How stretched a shape is: 0 is a perfect circle, close to 1 is a long thin line. |
| **Epoch** | One complete pass of training through all the labelled crops. |
| **Fiji** | A free scientific image-analysis program (a version of ImageJ). |
| **Headless** | Running without any windows, using saved settings. |
| **Hold-out / test set** | Labelled crops kept aside and never trained on, used to check the model on unseen data. |
| **Inferred site** | A grid position where no pillar was seen, filled in because the grid says one belongs there. |
| **Label** | The mark (0–3) you give a crop in the labelling window. |
| **Lattice** | The regular grid the pillars sit on. |
| **Learning rate** | How big a correction the model makes each time it learns from a mistake. |
| **LIF file** | Leica's microscope file format; holds many z-stacks and channels. |
| **MBP** | Myelin basic protein; staining it makes the myelin glow. |
| **MIP** | Maximum intensity projection: squashing a stack of slices into one picture by keeping the brightest value at each pixel. |
| **Model** | The program that learns from your labels and then marks new crops. |
| **Myelin** | The fatty coating oligodendrocytes wrap around nerve fibres (here, around pillars). |
| **Off-lattice** | A blob found between grid points; usually dirt or a mistake. |
| **Otsu's threshold** | A standard method that automatically picks the brightness cut-off between objects and background. |
| **Percentile** | A ranking: the 99th percentile is brighter than 99% of the pixels. |
| **Pitch** | The distance from one pillar to the next, in pixels. |
| **QC** | Quality control: the check images to look at to make sure things worked. |
| **QWK** | Quadratic weighted kappa: an agreement score for ordered marks, from 0 (guessing) to 1 (perfect), punishing big mistakes more. |
| **ROI** | Region of interest: an outline drawn around one object (here, a nucleus) in Fiji. |
| **Series** | One field of view (one place on the plate) inside a LIF file. |
| **Site** | A place on the grid where a pillar is or should be. |
| **Slice** | One picture at one depth in a z-stack. |
| **StarDist** | A ready-trained tool that finds cell nuclei in images. |
| **Training** | Showing the model labelled examples until its marks match yours. |
| **Z-stack** | A pile of slices taken at different depths through the sample. |
