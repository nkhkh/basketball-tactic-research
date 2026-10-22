# Using the research workspace

The user chose marimo on 10 October 2026 as the interface for learning, exploring data, and gradually developing the research project.

## Start the notebook

From a terminal in this project folder:

```bash
.venv/bin/marimo edit notebooks/research.py
```

This starts the local editor and opens it in a browser. Keep that terminal running while using the notebook. Press Control+C in that terminal to stop the server. The dataset is already local; do not rerun the importer to start marimo.

The Python file `notebooks/research.py` is the notebook. Marimo presents its functions as editable code cells with outputs below. The code you see and save in the editor is the code in this file.

## The files introduced by this setup

| Part | Purpose |
| --- | --- |
| `.venv/` | Project-local Python environment, based on installed Python 3.11 |
| `pyproject.toml` | Declares the project, direct marimo dependency, and execution settings |
| `requirements.lock.txt` | Records exact installed dependency versions for this setup |
| `notebooks/research.py` | The main interactive research notebook |
| `MARIMO_GUIDE.md` | These starting instructions |

The environment contains marimo and PyTorch 2.14.1, authorized on 11 October 2026. See PYTORCH_GUIDE.md for the model preview and training safeguards.

The existing raw-data folder and documentation stay in place. Import/inspection/audit scripts remain as earlier utilities. The notebook is the main user-facing entry point and does not invoke those utilities.

## First use

1. Open the editor using the command above.
2. Click **Run all** to execute the starter cells.
3. Read the explanation next to each section's code and output.
4. Choose a game. The default is game 114099.
5. Changing the game or window automatically refreshes dependent exploration results after the first run.
6. Examine the event counts, first pick annotation, and its corresponding player-coordinate table.
7. Expand **Original frame dictionary** to compare the original nested record with the readable table.
8. In **5. Explore multiple two-second windows**, select a labeled event or choose **Starting frame** and enter any nonnegative frame index. Previous/Next moves the window by the selected step; a 25-frame step gives a one-second overlap. Changing event/start resets navigation.
9. Use Play/Pause or the viewer's frame slider. Blue markers are home players, red away players, and orange is the ball. Trails follow IDs; jersey numbers label players. Hollow markers indicate extrapolated positions. The table and ball height update without rerunning Python. The quality summary reports incomplete snapshots, absent source frames, lineup changes among complete snapshots, and period boundaries. Missing coordinates are not interpolated; trails break at gaps. All event centers in the window are listed, including overlapping annotations.

Runtime settings keep the first execution manual: `auto_instantiate = false` prevents startup execution in the editor. `on_cell_change = "autorun"` then refreshes dependent exploration cells when controls change. This was changed from lazy mode to make multi-window browsing interactive. Restart an already-running server to load the updated project configuration. Any future training cells must have explicit execution gates. See the official [runtime configuration](https://docs.marimo.io/guides/configuration/runtime_configuration/).

## What each starter section does

- Imports the few Python libraries needed for local file reading and display.
- Locates the existing dataset relative to the notebook file.
- Creates a selector from the game IDs and team names.
- Reads the selected game's metadata and event lists.
- Counts event records for a table.
- Selects the first pick and reads tracking only until its referenced frame is reached.
- Displays player positions, ball position, and the original frame record.
- Reads 51 frame slots spanning two seconds around the chosen annotation or from an entered starting frame. Exposes incomplete frames, source gaps, and lineup changes for preprocessing exploration instead of rejecting these windows. Streaming late windows may take longer because gzip must be read from the start.
- Embeds `notebooks/assets/tracking_viewer.html`, a small browser viewer with no external libraries. Python supplies the window; HTML/JavaScript draws and animates it. This asset is loaded by the notebook, not a separate script to run.

There is no whole-game audit, trajectory tensor construction, training, or automatic download in this notebook. The methodology remains open. We will add sections gradually, with explanations and code walkthroughs.

## Inventory and split exploration

Section **6. How much usable data do we have?** reads the saved all-game two-second half-court audit. It does not rescan tracking on startup or on game/window changes. **Recompute inventory — all ten games** explicitly runs the reusable streaming function in `src/data/window_audit.py`; the output is `outputs/data_inspection/two_second_halfcourt_audit.json`. Read `TWO_SECOND_HALFCOURT_AUDIT.md` there for definitions and interpretation.

The split preview assigns whole games to Training/Validation/Testing and recomputes candidate counts. The default sorted-ID 6/2/2 example is not a frozen split. These controls neither save partitions nor start training. Labeled counts still need a class policy and overlap handling; movement windows are not automatically assigned 'other'. Restart a non-watching presentation server to load the newly added notebook section.

## Presentation view

To show the notebook as an application with code hidden:

```bash
.venv/bin/marimo run notebooks/research.py
```

Application mode executes the notebook to provide its outputs; the editor's startup-execution setting does not apply there. The same local data is required. This is a local application, not a published site. Future training cells should be gated explicitly before we add them to a presentation workflow.

## Recreate the environment if needed

The current environment already exists. For recovery on a machine with Python 3.11:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
```

The pinned versions reflect this installation on macOS with Python 3.11. Recheck dependency compatibility when changing the Python version or platform.

## Valid prepared data

Sections 7–8 now save and browse normalized valid-only samples. Read
DATA_PREPARATION.md for the rules and output structure. Existing exports load
without recomputation. Section 7's run button rebuilds them using section 6's
preview assignments; it does not start model training. Section 8 colors attackers
blue and defenders red and always puts the attacking basket to the left.

## Movement-learning preparation notebook

Keep `notebooks/research.py` for exploration. Open the separate first-trial
notebook with `.venv/bin/marimo edit notebooks/movement_pretraining.py`. It uses
NETS's ten-position input, .12s spacing and H=10 default future velocity targets.
Read MOVEMENT_PRETRAINING.md. Cached data already exist; no rebuild is needed
for browsing. Sections 7–8 now provide gated tensor conversion and an untrained
model preview; section 9 explains the prepared training function. The first five-epoch movement training completed on 22 October 2026.
Section 10 displays its saved results without rerunning training. Read FIRST_TRAINING.md.

Section 11 now embeds a detailed beginner guide to tensors, epochs, batches,
weights, LSTM/Transformer, gradients, loss, optimizers, stopping and metrics.
Section 12 displays the completed 200-epoch run and final Testing comparison,
reading saved files only. Read FULL_TRAINING.md. Opening the notebook or using
Refresh does not restart training or repeat Testing evaluation.

Sections 13–15 add the authorized Validation follow-up: separate attacker,
defender and ball errors; nine saved trajectory plots with a selection control;
worked examples showing actual LSTM and Transformer outputs; seed-repeat and
conditional-continuation results. Section 14 changes one input history or a
defender position artificially to explain the architecture; these are teaching
examples, not new observed plays or claims of causal basketball understanding.
All results are read from saved files. The follow-up does not reevaluate Testing.


Section16 explains the saved epoch-277 frozen encoder. Sections17–18 now display
the completed frozen-feature probe and nearest-neighbor inspection, using saved
outputs only. Read EMBEDDING_PROBE.md for selection, supervision counts, controls,
results and code explanations. Trained pooled features did not outperform
untrained controls; simple coordinate features performed best in this diagnostic.
The expandable explanation defines every new method/metric. No language alignment
was started, and no Testing inference was repeated.


Section19 is the current research progress/interpretation log: completed stages,
what forecasting and the frozen probe establish, the distinction from NETS
classification fine-tuning, and the proposed language-alignment experiment. It
clarifies that reproducing NETS or further classification work is not required
before exploring alignment. This is explanatory documentation only.


Section20 presents one real Training-history example of the proposed alignment
pairs covering all eleven objects. It shows all movement summaries,110 observed
positions,eleven context vectors and explicit name/slot bindings. The full-scene
demo contains11 individual,55 pairwise and1 whole-scene QA targets, with complete
evidence. Every question shares the full eleven-vector input;67 questions reuse
one movement. No LLM, projector or training is run, and no future targets or
Testing examples are used.


Section21 documents the pinned local Qwen3-0.6B setup, actual Apple GPU/interface
checks and the retained small-model arithmetic limitation. Saved results load
without loading the LLM. An explicit Run text-only LLM preview button loads the
local cache for a short question; it never downloads/trains or receives basketball
features. Read LLM_GUIDE.md. Projector code exists as setup scaffolding only;
no alignment connector has been trained.


The section21 LLM preview is stateless: edit the question, keep MPS selected and
click Run text-only LLM preview. Each request loads cached weights and releases
its model reference/unused GPU cache afterward; framework memory may remain.
The notebook server/kernel continues separately and was not installed as a boot
service. The guide records that the user's sum-specific arithmetic wording
produced the correct sum but still an extra sentence; the original failure remains.
