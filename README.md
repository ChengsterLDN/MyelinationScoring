# Myelination app

The Myelination app measures how well myelin has wrapped around micropillars in confocal images. You build it once with `build_app.bat`, then open it by double-clicking `Myelination.exe`. Everything is controlled from one settings window.

This guide covers building the app, every tab and setting, and what each step does.

## Contents

1. [Words used in the app](#1-words-used-in-the-app)
2. [Building the app](#2-building-the-app)
3. [Opening the app](#3-opening-the-app)
4. [Run tab](#4-run-tab)
5. [Paths tab](#5-paths-tab)
6. [Pillar detection tab](#6-pillar-detection-tab)
7. [Sites & crops tab](#7-sites--crops-tab)
8. [Training tab](#8-training-tab)
9. [Scoring tab](#9-scoring-tab)
10. [Quality check tab](#10-quality-check-tab)
11. [Nuclei tab](#11-nuclei-tab)
12. [What to run again after changing a setting](#12-what-to-run-again-after-changing-a-setting)
13. [Windows that open during a run](#13-windows-that-open-during-a-run)
14. [Where the results go](#14-where-the-results-go)
15. [Common jobs](#15-common-jobs)
16. [When something goes wrong](#16-when-something-goes-wrong)

---

## 1. Words used in the app

| Word | Meaning |
|---|---|
| **Slice, stack** | The microscope takes a picture at many depths. Each picture is a slice, and all the slices together are a stack. |
| **Channel** | One stain imaged on its own: `pillar`, `mbp` (myelin) or `nuclei`. |
| **Series** | One field of view. A `.lif` file usually holds several. |
| **Grid, pitch** | The pillars stand on a regular grid, which the app also calls the lattice. The pitch is the distance from one pillar to the next, in pixels. |
| **Site** | A place where a pillar is or should be. *Detected*: a pillar was seen there. *Inferred*: nothing was seen, but the grid says a pillar belongs there. *Off-lattice*: something pillar-shaped was seen away from the grid. |
| **Crop** | A small square picture cut out around one pillar. You label crops, and the model scores them. |
| **Model** | The part that learns from your labels and then scores new crops. |
| **MIP** | Maximum intensity projection: several slices combined into one picture by keeping the brightest value at each pixel. |

Every pillar gets one of four scores, called classes:

| Class | Name in the results | Meaning |
|---|---|---|
| 0 | `none` | Not wrapped |
| 1 | `partial_lt50` | Less than half way round |
| 2 | `mostly` | At least half way round, with a gap still visible |
| 3 | `full` | A complete ring |

---

## 2. Building the app

You need a Windows PC, an internet connection and about 10 GB of free disk space. You do not need to install Python or any libraries first.

1. Put these three files in the same folder:
   - `build_app.bat`
   - `Myelination.py`
   - `Myelination_QA.py`
2. Double-click `build_app.bat`.
3. Answer its questions. It works through five steps:

   | Step | What happens |
   |---|---|
   | 1. Python | Looks for Python 3.10 to 3.14. If there is none, it offers to install Python 3.12 for you. |
   | 2. Private environment | Creates a folder called `python_env`, which holds a copy of Python used only for this app. Other Python setups on the PC are not touched. |
   | 3. PyTorch | Asks for the **GPU** or **CPU-only** version of PyTorch, the machine-learning library. See below. |
   | 4. Other libraries | Installs everything else and checks that it all loads. |
   | 5. Build | Creates the app in `dist\Myelination`. |

4. When it says **Done**, open `dist\Myelination` and double-click `Myelination.exe`.

The first build takes 15 to 40 minutes, most of it downloading. Later builds reuse `python_env` and only take the time of step 5, about 5 to 20 minutes.

### GPU or CPU-only?

- **GPU [G]**: a larger download (2 to 3 GB). It uses an NVIDIA graphics card if the PC has one, and still works on PCs without one. Choose this for training, or for scoring a lot of images.
- **CPU-only [C]**: smaller, but it can never use a graphics card, so training and scoring are much slower.

If you don't answer within 30 seconds, it picks GPU when it finds an NVIDIA card and CPU-only when it doesn't. You do not need to install CUDA (NVIDIA's software for running calculations on the card) separately, but the PC does need an up-to-date NVIDIA driver.

### Moving or sharing the app

Keep the whole `dist\Myelination` folder together, because `Myelination.exe` needs the `_internal` folder beside it. You can copy the folder to another place or another Windows PC. For a desktop icon, right-click `Myelination.exe` and choose *Send to* > *Desktop (create shortcut)*.

Once the app is built, `python_env` is only needed for rebuilding. Keep it to make rebuilds quick, or delete it to free several GB.

### Rebuilding

Rebuild whenever `Myelination.py` or `Myelination_QA.py` changes. The app contains its own copy of both, so it does not notice changes to the files.

**Before you rebuild, save your settings.** Rebuilding replaces the whole `dist\Myelination` folder, including the settings saved inside it. Copy `wrap_pipeline_settings.json` from `dist\Myelination` to the folder that holds `build_app.bat`, and the build will put it back into the new app. For the same reason, don't keep images, models or results in `dist\Myelination`.

### Options for the builder

To use these, open a command prompt in the folder and type the command.

| Command | What it does |
|---|---|
| `build_app.bat` | Installs anything missing, then builds the app. The same as double-clicking it. |
| `build_app.bat clean` | Deletes `python_env`, installs everything again from scratch, then builds. Use it if the libraries seem broken. |
| `build_app.bat setup` | Installs the libraries but does not build the app. |

Two settings near the top of `build_app.bat` can be edited in Notepad:

| Setting | Starting value | What it does |
|---|---|---|
| `TORCH_CUDA` | `cu128` | Which GPU version of PyTorch to install. Use `cu126` for older NVIDIA drivers or `cu130` for the newest. |
| `PACKAGES` | a list of libraries | The other libraries. If a new release of one breaks the app, write the version that worked, for example `transformers==X.Y.Z`, then run `build_app.bat clean`. |

---

## 3. Opening the app

Double-click `Myelination.exe`. Two windows open:

- **The settings window**, where you choose what to do.
- **The console**, a black text window that shows progress, warnings and errors. Keep it open, because closing it stops the app.

When you press **Run**, the settings window closes and the work carries on in the console. When it finishes, press Enter to close it. To do another run, open the app again.

### Buttons along the bottom

| Button | What it does |
|---|---|
| **Reset to defaults** | Puts every setting on every tab back to its starting value, after asking you to confirm. Your list of `.lif` files is kept. Nothing is saved until you press *Save settings* or *Run*. |
| **Save settings** | Saves all the settings without running anything. |
| **Run ▶** | Checks the settings, saves them and starts the run. |
| **Quit** | Closes the window without saving or running. |

Settings are saved in `wrap_pipeline_settings.json`, next to `Myelination.exe`, and loaded the next time you open the app.

### Checks before a run

Pressing **Run** checks your settings first.

- **Errors** must be fixed before the run can start, for example an empty Root folder or a Model folder with no model in it.
- **Warnings** ask *Run anyway?*, for example when a model already in the Model folder is about to be overwritten.

If a step fails during a run, the app stops there. The console says why and lists the steps that did not run. Finished steps are already saved, so you can fix the problem, untick them and carry on.

---

## 4. Run tab

This tab chooses which steps run. Ticked steps always run in this order:

```
A Extract  ->  0 Detect pillars  ->  TRAIN: 1 Crops -> 2 Label -> 3 Train -> 4 Score -> 5 Quality check
                                     SCORE: 4 Score -> 5 Quality check
                                 ->  N Count nuclei
```

### Mode

| Option | When to use it |
|---|---|
| **Train a model** | To label crops and teach a new model. Switches on the *Train* section. |
| **Score with a trained model** (starting choice) | To score images with a model you already have. Switches on the *Score* section. |
| **Neither (only the stages below)** | To only unpack files, find pillars or count nuclei. Only A, 0 and N can run. |

The section that doesn't match the mode is greyed out, and its ticks are ignored.

### Every mode

| Control | Start | What it does |
|---|---|---|
| **A. Extract LIF files into the Root folder** | on | Unpacks the microscope's `.lif` files into ordinary PNG images, one per slice and channel. The app asks you which channel is which. Untick it once your files are unpacked. |
| **File list**, with **Add .lif…**, **Remove**, **Clear** | empty | The `.lif` files to unpack. *Add* opens a file browser and ticks A for you. *Remove* takes out the selected files. *Clear* empties the list. None of these delete the files themselves. |
| **0. Detect pillars** | on | Finds the pillars in every series and works out the grid they stand on. Untick it once you are happy with the detection. |
| **N. Count nuclei** | off | Counts cell nuclei using StarDist in Fiji. It always runs last, so a problem with Fiji can't affect the myelin results. |

### Train

| Control | Start | What it does |
|---|---|---|
| **1. Make crops for labelling** | on | Cuts out pillar pictures for you to label. By default it takes a sample, set on the *Sites & crops* tab. |
| **every site** | off | Cuts out every pillar rather than a sample. The sample still comes first in the labelling order. |
| **every z-slice** | off | Uses every slice rather than a few spread through the stack. Neighbouring slices look almost the same, so this adds a lot of labelling for little new information. |
| **2. Label crops** | on | Opens the [labelling window](#labelling-window). It starts at the first crop you haven't labelled, so you can stop and come back. |
| **3. Train** | on | Teaches the model from your labels, starting when you close the labelling window. |
| **fresh from the backbone** | chosen | Starts a new model from a general-purpose image model (the *Backbone* on the Training tab). |
| **continue from the parent model** | – | Carries on from a model you trained before, set as *Parent model* on the Paths tab. Use it to add a new batch of images. |
| **4. Then score every series with the new model** | off | Scores all the images as soon as training finishes. |
| **5. Quality check** | on | Runs the check after step 4. It does nothing here unless 4 is ticked. |

### Score

| Control | Start | What it does |
|---|---|---|
| **4. Score every series under Root** | on | Scores every pillar in every series with the model in the Model folder. |
| **5. Quality check** | on | You score a small sample by eye, and the app compares your scores with the computer's. To check scores you already have, untick 4 and leave this ticked. |

The quality check waits for someone at the screen. If you are leaving a run overnight with nuclei counting ticked, untick 5, or the nuclei count will not start until the check is done.

---

## 5. Paths tab

Type each path or press **…** to browse. The starting paths are from the original PC, so change them the first time you use the app.

| Setting | Start | What it is |
|---|---|---|
| **Root folder** | `G:\Training Datasets\Pup` | The main image folder. Unpacked images are saved here, and every later step reads from here. |
| **Results folder** | `G:\Training Datasets\Pup\Results` | Where pillar positions, scores, check images and nuclei counts are saved. |
| **Crops folder** | `G:\Training Datasets\Pup\Crops` | Train mode only. Holds the crops and your labels. |
| **Model folder** | `G:\Training Datasets\Modelv4D` | In Train mode, where the new model is saved. In Score mode, the model to use. |
| **Parent model** | empty | Only for continuing training: the model to start from. It must not be the same folder as the Model folder. |
| **Old crops (replay)** | empty | Only for continuing training, and optional: the labelled crops the parent model learned from. Including them helps stop the model forgetting what it already knew. |

**Put Crops and Results inside Root** fills in the Crops and Results folders for you, as `Crops` and `Results` inside the Root folder.

If your PNG images were not unpacked by this app, arrange them the same way: `Root\<file>\<series>\` with `pillar`, `mbp` and `nuclei` folders inside, and the slice number in every filename as `_z` and a number, for example `Region 3_c1_cyan_z7_t0.png`.

---

## 6. Pillar detection tab

These settings control step 0. For each stack, the app:

1. hides large bright debris
2. finds round, pillar-sized blobs on every slice
3. ignores slices where too few pillars were found
4. merges sightings of the same pillar on different slices
5. fits a regular grid to the pillars
6. fills in grid positions where no pillar was seen

You usually only need to change the two diameters, and only if you image at a different magnification. After a run, open a few `_qc.png` check images to see whether the circles sit on the pillars.

**Folder names**

| Setting | Start | What it does |
|---|---|---|
| **Pillar folder name** | `pillar` | The name of the folders holding pillar images. Only change it if yours are called something else. |
| **MBP folder name** | `mbp` | The same, for the myelin images. |

**What counts as a pillar**

| Setting | Start | What it does |
|---|---|---|
| **Min pillar diameter (px)** | 35 | Blobs smaller than this are ignored. Lower it if real pillars are being missed because they look small. Sightings on different slices that are closer together than this are treated as one pillar. |
| **Max pillar diameter (px)** | 50 | Blobs larger than this are ignored. They are usually dirt, or two pillars joined together. |
| **Max eccentricity** | 0.5 | How stretched a blob may be. 0 is a perfect circle and values near 1 are long and thin. Raise it if real pillars look oval. Lower it if streaks are being picked up. |

**Evening out brightness between slices**

These affect the check images and the evidence test for inferred sites. They do not change which blobs are found.

| Setting | Start | What it does |
|---|---|---|
| **Background percentile** | 50 | The brightness treated as background. 50 means the middle brightness of the slice. |
| **Bright reference percentile** | 99.9 | The brightness treated as fully bright. 99.9 means only the brightest 0.1% of pixels are above it. |
| **Min normalisation scale** | 1.0 | Stops an almost empty slice from being brightened until its noise looks like signal. |

**Ignoring debris**

| Setting | Start | What it does |
|---|---|---|
| **Debris seed percentile** | 99.0 | Only pixels at or above this brightness level can be debris. 99 means the brightest 1%. |
| **Debris min area (frame frac)** | 0.00005 | How large a bright patch must be to count as debris, as a fraction of the whole image. The box may show it as `5e-05`. Raise it if real pillars are being hidden as debris. Set it to 1.0 to switch debris removal off. |
| **Debris dilation (px)** | 15 | Widens each debris patch by this much, to cover the glow around it. |

**Which slices to trust**

| Setting | Start | What it does |
|---|---|---|
| **Usable slice fraction** | 0.3 | A slice is used only if it shows at least this fraction of the pillars found on the best slice. This drops blurry slices at the top and bottom of the stack. |
| **Usable slice min blobs** | 5 | A slice must also show at least this many pillars. If no slice passes, all of them are used. |

**Evidence for inferred sites**

These only add a note to each inferred site saying whether there was any sign of a pillar. **Inferred sites are kept either way.** On the check image, a smaller yellow circle means no sign was found.

| Setting | Start | What it does |
|---|---|---|
| **Inferred-site vote threshold** | 0.3 | How bright the area around the site must be, on the evened-out scale, for a slice to count as evidence. |
| **Inferred-site min vote fraction** | 0.25 | The fraction of slices that must count as evidence. |

**Fitting and filling the grid**

| Setting | Start | What it does |
|---|---|---|
| **Off-lattice residual (x pitch)** | 0.35 | How far a blob may be from its grid position, as a fraction of the pitch. Anything further away is off-lattice. |
| **Edge sites: max fraction cut off** | 0.5 | Pillars at the image edge are kept only if no more than this fraction of the pillar is outside the image. |
| **Grid extent** | `detections` | `detections` fills the grid only across the area where pillars were found. `image` fills the whole image, even where nothing was seen. |
| **Grid padding (cells)** | 0 | Adds this many extra rows and columns around the pillars found. Only used with `detections`. |
| **Extend grid to clipped edges** | on | With `detections`, also adds the row or column of pillars that the image edge cuts through. |
| **Keep off-lattice blobs as sites** | off | Keeps off-lattice blobs as extra sites. Left off, they are thrown away. |
| **Lattice refine iterations** | 3 | How many times the grid is adjusted to fit the pillars better. |
| **Max pitch drift per step** | 0.25 | If one adjustment would change the pitch by more than this fraction, it is rejected and adjusting stops. |

**Extra pictures**

| Setting | Start | What it does |
|---|---|---|
| **Write QC overlay** | on | Saves a check image (`_qc.png`) with every site circled: red for detected, yellow for inferred, blue for off-lattice sites that were kept. Grey crosses are off-lattice blobs. |
| **Write focus stack** | on | Saves one combined picture in which each detected pillar is taken from the slice where it was measured best. |

---

## 7. Sites & crops tab

These settings decide which pillars are used and how each crop is cut.

**Which pillars to use** (cropping and scoring)

| Setting | Start | What it does |
|---|---|---|
| **Include inferred sites** | on | Includes pillars that were filled in from the grid. Turning it off can bias the results, because pillars that were hard to see are left out. |
| **Include off-lattice sites** | on | Includes off-lattice sites. There are normally none, unless *Keep off-lattice blobs as sites* was on when pillars were detected. |
| **Headline denominator** | `all` | What the main percentages are out of: `all` sites, or only `detected` ones. Both sets of counts are always saved. |

**How each crop is cut**

| Setting | Start | What it does |
|---|---|---|
| **Crop size (pitches)** | 2.5 | The width of the crop, in pitches. At 2.5 it shows the pillar and parts of its neighbours. |
| **Model input size (px)** | 224 | Every crop is resized to this many pixels across. 224 suits the backbones offered on the Training tab. |
| **Pillar radius (x pitch)** | 0.15 | The size of the pillar circles drawn into each crop to show the model where the pillars are. Pillar detection also uses it to judge how much of an edge pillar is cut off. |
| **Slide window in at edges** | on | Near the image edge, moves the crop inwards so it stays full size. The pillar is then off-centre, but it is still marked. |
| **Z smoothing (+-N slices)** | 1 | Averages each slice with this many slices above and below it, to reduce noise. 0 uses each slice as it is. |

**These five are saved with the model.** When you score, the app uses the values the model was trained with, not the ones on this tab. To change them, make new crops in a new Crops folder and train again.

**Which slices to use**

| Setting | Start | What it does |
|---|---|---|
| **Z range** | blank | Blank uses every slice. Type, for example, `5:45` to use only slices 5 to 45, counting both ends. It applies to cropping and scoring. |

**How many crops to make** (cropping only)

| Setting | Start | What it does |
|---|---|---|
| **Sites sampled per series** | 40 | How many pillars to cut from each series, chosen at random. 0 means every pillar. |
| **Slices per site** | 6 | How many slices to cut for each pillar, spread evenly from the bottom to the top of the range. 0 means every slice. With the starting values, each series gives up to 40 × 6 = 240 crops. |
| **Sampling seed** | 0 | Fixes the random choice. The same number with the same settings gives the same pillars, and a different number gives a different set. |

---

## 8. Training tab

These settings control how the model learns. The starting values are a sensible first try.

**Both kinds of training**

| Setting | Start | What it does |
|---|---|---|
| **Batch size** | 16 | How many crops the model looks at together. Lower it, for example to 8, if you get an "out of memory" error. |
| **Hold-out fraction** | 0.2 | The share of your labelled data kept aside to test the model. 0.2 is one fifth. The model never learns from it. |
| **Split by** | `series` | What is kept aside as a whole. `series` keeps aside whole fields of view, which is the fairer test. `site_id` splits by site number instead, which makes the model look better than it really is. With only one labelled series, the app uses `site_id` and warns you. |
| **Class-weighted loss** | on | Makes mistakes on rare classes count for more, so the model doesn't ignore them. |
| **Training seed** | 42 | Fixes the random parts of training, including which data is kept aside. |

**Fresh training only**

| Setting | Start | What it does |
|---|---|---|
| **Backbone** | `google/vit-base-patch16-224-in21k` | The general-purpose image model to start from. Pick from the list: a vision transformer (the starting choice), ConvNeXt-tiny, ResNet-18 or DINOv2-small. It is downloaded the first time you use it, so you need the internet then. You can type another Hugging Face model, but one from a different family must first be added to `build_app.bat`. |
| **Epochs** | 8 | How many times the model goes through all the training crops. More takes longer and can lead to memorising rather than learning. |
| **Learning rate** | 0.00003 | How much the model changes at each step. The box may show it as `3e-05`. Too high makes training unstable, and too low makes it slow. |

**Continuing training only**

| Setting | Start | What it does |
|---|---|---|
| **Continue: epochs** | 3 | Epochs when continuing. Fewer are needed because the model already knows most of the task. |
| **Continue: learning rate** | 0.00001 | Lower than for fresh training, so the model adjusts gently. Shown as `1e-05`. |
| **Continue: freeze first N blocks** | 0 | Locks the first N layers so they can't change. Try 6 if the model is forgetting its old data. It works on ViT-style backbones, and others skip it with a message. |
| **Continue: early stopping** | on | Stops early if the test score hasn't improved for 2 epochs in a row. |
| **Continue: evaluate only** | off | Tests the parent model on the new crops and stops, without training or saving a model. Use it first, to find out whether you need to retrain at all. |
| **Continue: allow crop-geometry mismatch** | off | Allows crops that were cut with different settings from the parent model's. Leave it off, because the model would be shown a different kind of picture. |

### Reading the training scores

| Score in the console | Meaning |
|---|---|
| `accuracy` | The fraction of test crops given exactly the right class. |
| `adjacent_acc` | The fraction that were right or only one class out. |
| `mae` | How many classes out the model is on average. 0 is perfect. |
| `qwk` | Overall agreement, where big mistakes cost more than small ones. 1 is perfect and 0 is no better than chance. The app keeps the version of the model with the best `qwk`. |

---

## 9. Scoring tab

The model scores each pillar on every slice, giving many scores per pillar. These settings decide how they become one.

**Main settings**

| Setting | Start | What it does |
|---|---|---|
| **Aggregation rule** | `maxmip` | How the scores from all the slices become one score. See the table below. |
| **Inference batch size** | 32 | How many crops are scored together. Lower it if you run out of memory. It does not change the scores in any meaningful way, only the speed. |
| **Device** | `auto` | `auto` uses the graphics card if it can, otherwise the processor. `cuda` forces the graphics card and `cpu` forces the processor. Training uses this too. |
| **Write QC overlays** | on | Saves a picture of each series with a coloured ring round every pillar: grey 0, blue 1, amber 2, green 3. |

| Rule | The pillar's final score is… |
|---|---|
| `max` | the highest score on any slice. One wrong slice can push it up. |
| `maxmip` | the higher of `max` and the score of the combined picture (the MIP). |
| `consec2` | the highest score reached on 2 slices in a row. This ignores one-slice mistakes. |
| `consec3` | the same, for 3 slices in a row. |
| `meanprob` | the class the model was most sure of when averaged over all slices. |
| `q90` | close to the highest score, but ignoring roughly the top 10% of slices. |

Every rule is worked out and saved each time, so you can compare them without scoring again.

**The combined picture (MIP)**

If a wrap is tilted, one slice may show only part of the ring. The app therefore combines the slices where the pillar scored above 0 and scores that picture as well. With `maxmip`, this can raise a pillar's score but never lower it.

| Setting | Start | What it does |
|---|---|---|
| **MIP pass** | on | Turns the combined picture on or off. If it is off, `maxmip` gives the same answer as `max`, and the app warns you. |
| **MIP projection** | `max` | `max` keeps the brightest value at each pixel. `topk` averages the few brightest, so one unusually bright slice matters less. |
| **MIP top-k** | 2 | How many of the brightest values `topk` averages. |
| **MIP dulling** | `match` | Combined pictures come out brighter than the single slices the model learned from, so this tones them down. `match` copies the brightness of an average single slice. `gamma` and `scale` use the next two settings. `none` leaves the picture alone. |
| **MIP gamma** | 1.6 | Only for `gamma`. Above 1 darkens, and higher darkens more. |
| **MIP scale** | 0.7 | Only for `scale`. 0.7 makes the picture 70% as bright. |
| **MIP shared normalisation** | off | Evens out brightness across the whole stack together rather than slice by slice, before combining. |
| **MIP QC images per series** | 12 | Saves up to this many pictures of pillars whose score was raised, with the best single slice on the left and the combined picture on the right. 0 saves none. |

The console warns you if the combined picture raised more than 10% of the pillars in a series. If so, look at those pictures before trusting the counts.

---

## 10. Quality check tab

After scoring, the app picks a random sample of pillars and asks you to score them without seeing the computer's answers. It then compares the two. The check never changes the scoring results.

| Setting | Start | What it does |
|---|---|---|
| **Sample size (% of pillars)** | 1.0 | How much of the scored set you check by eye. |
| **Minimum pillars** | 1 | The fewest pillars to check, used when the percentage gives fewer. **30 or more is recommended.** With only a few pillars, one disagreement can set off the alert, and full agreement proves very little. |
| **Alert level (% different)** | 10.0 | Warns you if you and the computer disagree on this share of the sample or more. Any difference counts, even one class. |
| **Sample number** | 0 | Change it to any other whole number to check a different set of pillars. Keep it the same to go back to the same set. |

---

## 11. Nuclei tab

Nuclei counting needs **Fiji**, a free image-analysis program that is not part of the app. In Fiji, go to *Help > Update… > Manage update sites*, tick **StarDist** and **CSBDeep**, apply the changes and restart Fiji.

The app combines each nuclei stack into one picture, opens Fiji, counts the nuclei and closes Fiji again. Close any Fiji windows you have open before you start.

| Setting | Start | What it does |
|---|---|---|
| **Fiji** | empty | Where Fiji is on your PC: either `ImageJ-win64.exe` or the `Fiji.app` folder. You must fill this in. |
| **Nuclei folder name** | `nuclei` | The name of the folders holding nuclei images. |
| **Remake existing MIPs** | off | Off reuses combined pictures already made, unless the images are newer. On makes them all again. |
| **StarDist probability threshold** | 0.7 | How sure StarDist must be, from 0 to 1, to count something as a nucleus. Lower finds more nuclei but also more false ones. |
| **Min equivalent diameter (um)** | 5.0 | Objects smaller than this, in microns, are not counted. 0 turns the size filter off. |
| **Filter dark-centred objects** | on | Leaves out objects that are darker in the middle, which are usually hollow rings rather than nuclei. |
| **Min centre / object brightness** | 0.9 | Used by that filter. The centre must be at least this bright compared with the whole object, so 0.9 means 90%. Raise it to reject more. |
| **Fallback pixel size (um)** | 0.0 | The size of one pixel in microns, for images with no size saved. The app saves this when it unpacks a `.lif` file, so you can usually leave it at 0. |

---

## 12. What to run again after changing a setting

| You changed | Run again |
|---|---|
| Pillar detection settings | 0, then 4. If you are training, also make new crops in a **new** Crops folder. |
| Which sites are included, or the Z range | 4 (Score mode), or 1 in a **new** Crops folder (Train mode) |
| Crop size, input size, pillar radius, edge sliding or smoothing | 1 in a **new** Crops folder, then 2, 3 and 4 |
| Training settings | 3, then 4 |
| Scoring settings | 4 |
| Quality check settings | 5 |
| Nuclei settings | N |

**Why a new Crops folder?** Labels are matched to crops by filename, and filenames use the site number. If the sites change, the same filename can end up showing a different pillar, and your old label would then be wrong. Making more crops with the same detection and site settings is safe.

---

## 13. Windows that open during a run

### Channel window (step A)

For each new set of channels, the app shows a preview of every channel and asks what it is: **nuclei**, **mbp**, **pillar** or **skip**. It suggests an answer, but check it each time. Press **Confirm mapping** to carry on. Closing the window also accepts whatever is selected.

### Labelling window

It shows one crop at a time, with the pillar to label outlined in white. Each label is saved as soon as you press the key.

| Key | What it does |
|---|---|
| **0 1 2 3** | Give the crop that class and move on |
| **← →** | Previous or next crop |
| **u** | Undo the last label |
| **v** | Change the view: with pillar circles, myelin only, or as the model sees it |
| **+ −** | Brighten or darken faint myelin |
| **[ ]** | Less or more yellow filling in the pillar circles |
| **, .** | Weaker or stronger pillar outlines |
| **q** | Save and close. Training starts next, if it is ticked. |

The brightness and colour keys only change what you see, not the images. Aim for at least 20 examples of every class, because the app warns that the model will be unreliable with fewer.

### Quality check windows

The first window shows one sampled pillar at a time, with every slice in small pictures on the right. The line at the top tells you what to score. The keys are the same as for labelling, plus:

| Key | What it does |
|---|---|
| **↑ ↓**, the mouse wheel, or clicking a small picture | Change slice |
| **m** | Show all the slices combined |
| **Enter** | After the last pillar, compare your scores with the computer's |

You can press **q** to stop part-way. Your scores are kept, and running the check again carries on from there.

If you disagree on too many pillars, a warning appears and a second window opens. It lists the pillars with the biggest disagreements first. For each one it shows your score, the computer's score, the pictures the computer was given and its prediction on every slice. If the results agree, you are asked whether you want to look anyway.

The message also gives a likely range for the disagreement over all the pillars. A wide range means the sample was too small to be sure.

---

## 14. Where the results go

**Open `directory_summary.csv` first.** It has one row per series, with the number and percentage of pillars in each class, and a total at the bottom.

In the Results folder:

| File or folder | What it holds |
|---|---|
| `directory_summary.csv` | The main results |
| `per_series_counts.csv` | The same in more detail, including the counts under every aggregation rule |
| `per_stack_counts.csv` | Class counts on each slice |
| `per_pillar\` | One row per pillar, with its final score under every rule |
| `per_slice\` | The score of every pillar on every slice |
| `sites\` | The position and type of every pillar used |
| `qc\` | Pictures with a coloured ring round each pillar. `qc\mips\` holds the pillars raised by the combined picture. |
| `score_run.json` | A record of how the scoring was done, used by the quality check |
| `pillar_detection\` | Pillar positions (`_coords.json`), check images (`_qc.png`), focus stacks and masks |
| `qa\` | Quality check: your scores, the comparison, a summary, and a picture of each pillar in `qa\review\` |
| `nuclei\` | `nuclei_summary.csv` holds the counts, in the `retained_nuclei` column. The other files show what was counted and what was rejected. |

Scoring again replaces the files in the Results folder. To keep an older set, use a new Results folder or copy the old one first. A new Results folder has no pillar positions in it, so tick step 0 as well.

In the Crops folder, `labels.csv` holds your labels. Back it up, because it is the one file you can't recreate by running the app again.

In the Model folder are the model itself, `preproc.json` (how its crops were cut) and a confusion matrix, which shows which classes the model mixes up. The `checkpoint-` folders are only used during training and can be deleted afterwards.

---

## 15. Common jobs

**Score new images with a model you have**
1. *Paths*: set the Root folder, press **Put Crops and Results inside Root**, and set the Model folder.
2. *Quality check*: set **Minimum pillars** to 30.
3. *Run*: choose **Score with a trained model**. Tick A, add your `.lif` files, and tick 0, 4 and 5.
4. Press **Run**, confirm the channels, and score the sample when asked.
5. Open `directory_summary.csv`.

**Train your first model**
1. *Paths*: set the Root folder, press **Put Crops and Results inside Root**, and choose an empty Model folder.
2. *Run*: choose **Neither**. Tick A and 0, add your `.lif` files and press **Run**.
3. Look at the `_qc.png` images in `Results\pillar_detection` to check the pillars were found.
4. Open the app again and choose **Train a model**. Untick A and 0, and tick 1, 2 and 3 with **fresh from the backbone**. Press **Run**.
5. Label the crops, then press **q** to start training.

**Label more crops later:** choose Train mode and tick only 2 and 3. Labelling picks up where you stopped. If you have labelled every crop, tick 1 with **every site** as well. Training then makes a new model from all your labels, so use a new Model folder if you want to keep the old one.

**Update a model with a new batch of images**
1. *Paths*: set the Parent model, a new Model folder, the Crops folder for the new batch, and the parent's crops as Old crops.
2. Make and label crops from the new batch.
3. Turn on **Continue: evaluate only** and run step 3 with **continue from the parent model**, to see how the old model copes.
4. If it does badly on the new crops, turn that setting off and run step 3 again.
5. Score all your images again with the new model. Scores from different models should not be compared.

**Check scores you already have:** choose Score mode, untick A, 0 and 4, and tick 5.

**Count nuclei only:** choose **Neither**, tick only N, set the Fiji path on the Nuclei tab and press **Run**. Tick A as well if the files are not unpacked yet.

---

## 16. When something goes wrong

**Building**

| Problem | What to do |
|---|---|
| "Myelination_QA.py is not in this folder" | Put `build_app.bat`, `Myelination.py` and `Myelination_QA.py` in the same folder. |
| "No suitable Python" | Let the builder install Python 3.12, or install it from python.org with *Add python.exe to PATH* ticked, then build again. |
| "PyTorch could not be installed" | Check the internet connection. For the GPU version, try `cu126` or `cu130` for `TORCH_CUDA`. |
| Libraries stopped working | Run `build_app.bat clean`. |

**Opening and running**

| Problem | What to do |
|---|---|
| The app closes straight away | Open a command prompt in the app's folder and type `Myelination.exe`. The error then stays on screen. |
| Your settings have gone | They are lost when the app is rebuilt, unless you copied them first. See [Rebuilding](#rebuilding). |
| A change to a `.py` file has no effect | Rebuild the app. |
| Training or scoring is very slow | Look for `Device:` in the console. If it says `cpu` on a PC with an NVIDIA card, rebuild with the GPU option, update the NVIDIA driver, and check that *Device* is `auto`. |
| Out of memory | Lower *Batch size* for training or *Inference batch size* for scoring. |
| A window ignores your key presses | Click on it once. |

**Images and results**

| Problem | What to do |
|---|---|
| "no 'pillar' folders found" | Check the Root folder and the folder name on the Pillar detection tab. |
| "no pillar-detection output for series" | Run step 0, and check that the Results folder is the one it was saved to. |
| "no matching mbp stack" | The pillar and myelin filenames don't match. Apart from the channel and slice, they must be the same. |
| "too few raw candidates to fit a lattice" | Fewer than 6 pillars were found. Check the pillar diameters first, then the debris settings. |
| Many pillars are inferred or off-lattice | Open the `_qc.png` image, then adjust the diameters or *Max eccentricity*. |
| "Classes … have <20 examples" | Label more crops of those classes. |
| Crops "were cut with different geometry" | Make the new crops again using the parent model's settings on the Sites & crops tab. |
| The quality check says the results differ | Look through the pillars in the review window. If the computer is making the same mistake each time, label more examples like those and train again. |

**Nuclei**

| Problem | What to do |
|---|---|
| Fiji stops with an error | Usually StarDist or CSBDeep is not switched on in Fiji. Turn both on, close Fiji and run N again. |
| "skipped: no pixel size" | Unpack the `.lif` file again, or fill in *Fallback pixel size (um)*. |
