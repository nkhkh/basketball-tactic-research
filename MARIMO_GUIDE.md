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

The environment contains marimo and its dependencies. PyTorch and plotting/data libraries will be selected and added when their corresponding steps are understood and authorized.

The existing raw-data folder and documentation stay in place. Import/inspection/audit scripts remain as earlier utilities. The notebook is the main user-facing entry point and does not invoke those utilities.

## First use

1. Open the editor using the command above.
2. Click **Run all** to execute the starter cells.
3. Read the explanation next to each section's code and output.
4. Choose a game. The default is game 114099.
5. Run the stale cells to refresh dependent results after changing the game.
6. Examine the event counts, first pick annotation, and its corresponding player-coordinate table.
7. Expand **Original frame dictionary** to compare the original nested record with the readable table.

Runtime settings are deliberately manual: `auto_instantiate = false` prevents startup execution in the editor, and `on_cell_change = "lazy"` marks dependent cells stale rather than automatically running them. A stale output means it needs refreshing after an input changed. Run the needed cell or all stale cells to get current results. See the official [runtime configuration](https://docs.marimo.io/guides/configuration/runtime_configuration/).

## What each starter section does

- Imports the few Python libraries needed for local file reading and display.
- Locates the existing dataset relative to the notebook file.
- Creates a selector from the game IDs and team names.
- Reads the selected game's metadata and event lists.
- Counts event records for a table.
- Selects the first pick and reads tracking only until its referenced frame is reached.
- Displays player positions, ball position, and the original frame record.

There is no whole-game audit, trajectory tensor construction, training, or automatic download in this notebook. The methodology remains open. We will add sections gradually, with explanations and code walkthroughs.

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
