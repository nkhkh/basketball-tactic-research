import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium", app_title="Basketball research workspace")


@app.cell
def _():
    # Libraries used here: marimo for the notebook; standard Python for files.
    import marimo as mo
    import gzip
    import json
    from pathlib import Path

    return Path, gzip, json, mo


@app.cell
def _(mo):
    mo.md("""
    # Basketball research workspace

    This notebook is our place to understand the dataset and develop the idea.
    Each section pairs an explanation with readable Python and its result.

    **Start:** click **Run al l** to execute these exploration cells. Execution
    is set to **lazy**: after changing a selection, run the stale cells to update
    their outputs. This notebook reads existing local files.

    The methodology is still evolving. The current notebook explores data;
    representation building, PyTorch, and experiments will be added as we
    understand and agree on each step.
    """)
    return


@app.cell
def _(Path, json, mo):
    # Resolve paths from this notebook, so starting from another folder works.
    project_root = Path(mo.notebook_dir()).parent
    dataset_root = project_root / "data" / "raw" / "skillcorner"
    mo.stop(
        not (dataset_root / "IMPORT_MANIFEST.json").exists(),
        mo.md("Dataset not found. Check the project path and existing import."),
    )
    import_manifest = json.loads(
        (dataset_root / "IMPORT_MANIFEST.json").read_text()
    )
    game_options = {}
    for _folder in sorted((dataset_root / "data" / "matches").iterdir()):
        if _folder.is_dir():
            _info = json.loads(
                (_folder / f"{_folder.name}_game_data.json").read_text()
            )
            _label = (
                f"{_folder.name}: {_info['homeTeam']['teamName']}"
                f" vs {_info['awayTeam']['teamName']}"
            )
            game_options[_label] = _folder.name
    return dataset_root, game_options, import_manifest


@app.cell
def _(game_options, mo):
    _description = mo.md("""
    ## 1. Choose a game

    Every game has three files: game information, event annotations, and
    compressed tracking. The selector returns a game ID used to locate them.
    A JSON object becomes a Python dictionary, accessed using named keys.
    """)
    game_selector = mo.ui.dropdown(
        options=game_options,
        value=next(_label for _label, _id in game_options.items() if _id == "114099"),
        label="Game",
        allow_select_none=False,
        full_width=True,
    )
    mo.vstack([_description, game_selector])
    return (game_selector,)


@app.cell
def _(dataset_root, game_selector, json):
    selected_game = game_selector.value
    game_folder = dataset_root / "data" / "matches" / selected_game
    game_info = json.loads(
        (game_folder / f"{selected_game}_game_data.json").read_text()
    )
    events = json.loads(
        (game_folder / f"{selected_game}_dynamic_events.json").read_text()
    )
    return events, game_folder, game_info, selected_game


@app.cell
def _(events, game_info, mo):
    mo.vstack([
        mo.md(f"""
        ## 2. What activities are recorded?

        **{game_info['homeTeam']['teamName']} vs {game_info['awayTeam']['teamName']}**

        The event file is a dictionary of lists. For example, `events["picks"]`
        is the list of annotated picks. The table counts each list's entries.
        These are raw provider annotations, before selecting training examples.
        """),
        mo.ui.table(
            [{"Event family": _name, "Records": len(_records)}
             for _name, _records in events.items()],
            selection=None,
            page_size=20,
            label="Raw event counts",
        ),
    ])
    return


@app.cell
def _(events, mo):
    mo.stop(not events.get("picks"), mo.md("This game has no pick entries."))
    # [0] selects the first event in the list, not the first player.
    first_pick = events["picks"][0]
    mo.vstack([
        mo.md("""
        ## 3. Connect an event to a frame

        We select the first pick as a simple example. Its `frame` points to
        `frameIdx` in tracking. Player IDs identify the ball handler and screener.
        These fields help us inspect the annotation; they are not model inputs.
        """),
        mo.ui.table([{
            "Event ID": first_pick["id"],
            "Frame": first_pick["frame"],
            "Period": first_pick["period"],
            "Ball handler ID": first_pick["ballhandlerId"],
            "Screener ID": first_pick["screenerId"],
            "Combined handoff/pick": first_pick["handoffPick"],
        }], selection=None),
    ])
    return (first_pick,)


@app.cell
def _(first_pick, game_folder, gzip, json, mo, selected_game):
    # Stream the compressed file. Stop as soon as the referenced frame is found.
    # This does not load or audit the entire game.
    target_frame = None
    with gzip.open(game_folder / f"{selected_game}_tracking_data.jsonl.gz", "rt") as _stream:
        for _line in _stream:
            _record = json.loads(_line)
            if _record["frameIdx"] == first_pick["frame"]:
                target_frame = _record
                break
    mo.stop(target_frame is None, mo.md("The referenced tracking frame was not found."))
    return (target_frame,)


@app.cell
def _(mo, target_frame):
    # Convert nested player records into a readable table for this one frame.
    player_rows = []
    for _team, _key in [("Home", "homePlayers"), ("Away", "awayPlayers")]:
        for _player in target_frame[_key]:
            player_rows.append({
                "Team": _team,
                "Player ID": _player["playerId"],
                "Jersey": _player["jersey"],
                "x (feet)": round(_player["xyz"][0], 3),
                "y (feet)": round(_player["xyz"][1], 3),
                "z (feet)": round(_player["xyz"][2], 3),
                "Speed (ft/s)": round(_player["speed"], 3),
                "Detected": bool(_player["isDetected"]),
            })
    mo.vstack([
        mo.md(f"""
        ## 4. Read one snapshot

        **Frame {target_frame['frameIdx']} · Period {target_frame['period']} ·
        Game clock {target_frame['gameClock']:.2f} seconds remaining**

        Each row is one player's position at this instant. Coordinates are in
        feet with the origin at court center. Player `z` is zero in this release.
        **Detected** distinguishes on-screen detections from extrapolated positions.
        Follow the same `playerId` across successive frames to form a trajectory.
        """),
        mo.ui.table(player_rows, selection=None, page_size=10),
        mo.md(f"**Ball position (feet):** {target_frame['ball'].get('xyz')}"),
        mo.accordion({"Original frame dictionary": mo.json(target_frame)}),
    ])
    return


@app.cell
def _(import_manifest, mo):
    mo.md(f"""
    ## What comes next?

    Once this frame structure is clear, we can follow one player over time,
    examine a complete activity window, and agree on its numerical representation.

    The proposed `[time steps, objects, coordinates]` representation is explained
    in **DATA_REPRESENTATION.md**. It has not been implemented here.

    **Source version:** `{import_manifest['commit']}`.
    The existing importer and audit scripts remain available; this notebook does
    not execute them or download data.
    """)
    return


if __name__ == "__main__":
    app.run()
