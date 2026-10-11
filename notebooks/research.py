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

    **Start:** click **Run all** to execute these exploration cells. Execution
    begins manually in the editor; after the first run, changing a selection
    automatically refreshes its dependent exploration cells. This notebook reads
    existing local files.

    The methodology is still evolving. The notebook explores data and prepares valid normalized windows.
    PyTorch and experiments will be added as we understand and agree on each step.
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
def _(events, first_pick, mo):
    # Include any event family with a single integer frame reference.
    framed_events = [
        {"family": _family, "frame": _event["frame"], "id": _event.get("id"),
         "period": _event.get("period"), "combined": _event.get("handoffPick", False)}
        for _family, _records in events.items() for _event in _records
        if isinstance(_event.get("frame"), int)
    ]
    framed_events.sort(key=lambda e: (e["frame"], e["family"], str(e["id"])))
    _options = {
        f"{e['family']} · frame {e['frame']} · ID {e['id']}" + (" · combined handoff/pick" if e["combined"] else ""): _i
        for _i, e in enumerate(framed_events)
    }
    _default = next(k for k, i in _options.items()
                    if framed_events[i]["family"] == "picks" and framed_events[i]["id"] == first_pick["id"])
    window_mode = mo.ui.radio(["Around a labeled event", "Starting frame"], value="Around a labeled event", inline=True, label="Window selection")
    event_selector = mo.ui.dropdown(_options, value=_default, searchable=True, allow_select_none=False, label="Event", full_width=True)
    manual_start = mo.ui.number(start=0, step=1, value=max(0, first_pick["frame"] - 25), label="Starting frame")
    mo.vstack([
        mo.md("""
        ## 5. Explore multiple two-second windows

        Choose any labeled event, or enter a starting frame to inspect arbitrary movement.
        Overlapping windows are allowed. Event names are provider annotations, not finalized
        training classes. Missing positions remain visible as missing; nothing is interpolated.
        After the initial run, selecting a window automatically refreshes the viewer.
        """), window_mode, event_selector, manual_start,
    ])
    return event_selector, framed_events, manual_start, window_mode


@app.cell
def _(
    event_selector,
    framed_events,
    game_folder,
    gzip,
    json,
    manual_start,
    next_window,
    previous_window,
    selected_game,
    window_mode,
    window_step,
):
    selected_event = framed_events[event_selector.value] if window_mode.value == "Around a labeled event" else None
    _base_start = selected_event["frame"] - 25 if selected_event else int(manual_start.value or 0)
    window_start = max(0, _base_start + (next_window.value - previous_window.value) * window_step.value)
    window_end = window_start + 50
    # Stream only until the requested window ends. Do not load the whole game.
    _found = {}
    with gzip.open(game_folder / f"{selected_game}_tracking_data.jsonl.gz", "rt") as _stream:
        for _line in _stream:
            _frame = json.loads(_line)
            if _frame["frameIdx"] > window_end:
                break
            if _frame["frameIdx"] >= window_start:
                _found[_frame["frameIdx"]] = _frame
    # Empty placeholders expose source gaps/end-of-file without inventing coordinates.
    tracking_window = [
        _found.get(_index, {"frameIdx": _index, "missingFrame": True,
                           "homePlayers": [], "awayPlayers": [], "ball": {}})
        for _index in range(window_start, window_end + 1)
    ]
    window_events = [e for e in framed_events if window_start <= e["frame"] <= window_end]
    return (
        selected_event,
        tracking_window,
        window_end,
        window_events,
        window_start,
    )


@app.cell
def _(
    Path,
    game_info,
    json,
    mo,
    selected_event,
    selected_game,
    tracking_window,
    window_end,
    window_events,
    window_start,
):
    # The viewer follows player IDs, even if a source list changes order.
    _payload = {
        "game": selected_game,
        "eventFrame": selected_event["frame"] if selected_event else None,
        "eventFamily": selected_event["family"] if selected_event else None,
        "events": window_events,
        "home": game_info["homeTeam"]["teamName"],
        "away": game_info["awayTeam"]["teamName"],
        "frames": tracking_window,
    }
    _template = (Path(mo.notebook_dir()) / "assets" / "tracking_viewer.html").read_text()
    # Escape '<' so a data string cannot terminate the JSON script element.
    _viewer = _template.replace("__TRACKING_DATA__", json.dumps(_payload, allow_nan=False).replace("<", "\\u003c"))
    mo.vstack([
        mo.md("""
        ### Selected window

        At 25 fps, 51 snapshots include 50 intervals: exactly two seconds.
        Move the slider or press **Play**. Trails connect each player's x/y positions
        by ID; the orange trail follows the ball. The table shows the current snapshot.
        Hollow markers indicate extrapolated positions. This is a top-down coordinate
        view, not video; ball height is shown separately. Slider/play controls update
        inside the viewer immediately without rereading the tracking file.
        """),
        mo.md(f"**Requested frames: {window_start}–{window_end}**. Annotation table includes every event center in this range; overlapping annotations are retained. No annotation in a window does not prove that no tactic occurred."),
        mo.ui.table(window_events, selection=None, page_size=6) if window_events else mo.md("No supplied event centers in this window."),
        mo.iframe(_viewer, height="980px"),
    ])
    return


@app.cell
def _(event_selector, manual_start, mo, window_mode):
    # Recreate navigation when the event/start/mode changes, resetting the offset.
    _ = (event_selector.value, manual_start.value, window_mode.value)
    window_step = mo.ui.dropdown({"1 frame (0.04 s)": 1, "12 frames (0.48 s)": 12,
                                  "25 frames (1 s)": 25, "50 frames (2 s)": 50},
                                 value="25 frames (1 s)", allow_select_none=False, label="Navigation step")
    previous_window = mo.ui.button(value=0, on_click=lambda value: value + 1, label="← Previous window")
    next_window = mo.ui.button(value=0, on_click=lambda value: value + 1, label="Next window →")
    mo.vstack([window_step, mo.hstack([previous_window, next_window]),
               mo.md("A one-second step gives a one-second overlap. Navigation resets when you change the event or starting frame.")])
    return next_window, previous_window, window_step


@app.cell
def _(dataset_root, mo):
    inventory_path = dataset_root.parents[2] / "outputs" / "data_inspection" / "two_second_halfcourt_audit.json"
    recount_button = mo.ui.run_button(label="Recompute inventory — all ten games")
    mo.vstack([
        mo.md("""
        ## 6. How much usable data do we have?

        The saved inventory applies our current rules to all ten games: complete
        player/ball coordinates, detected or extrapolated accepted, the same ten IDs,
        consecutive frames, one period and possession, and all ten players in the
        offensive half throughout two seconds. Offense is oriented toward negative x.
        **Opening this section reads the saved counts, not the full dataset.**
        Use the button only when you intentionally want to recompute the inventory.
        """), recount_button,
    ])
    return inventory_path, recount_button


@app.cell
def _(Path, dataset_root, inventory_path, json, mo, recount_button):
    if recount_button.value:
        # Keep reusable processing behind the notebook; no separate script to run.
        import sys as _sys
        _root = str(Path(mo.notebook_dir()).parent)
        if _root not in _sys.path:
            _sys.path.insert(0, _root)
        from src.data.window_audit import audit_dataset as _audit_dataset
        with mo.status.spinner(title="Reading all ten tracking files…"):
            _audit_dataset(dataset_root, inventory_path)
    mo.stop(not inventory_path.exists(), mo.md("No saved inventory. Press Recompute inventory above."))
    inventory_report = json.loads(inventory_path.read_text())
    _totals = inventory_report["totals"]
    _picks, _handoffs = (_totals["target_events"][k] for k in ["picks", "handoffs"])
    mo.vstack([
        mo.md(f"""
        **Covered tracking:** {_totals['covered_seconds'] / 60:,.1f} minutes in runs
        long enough for a two-second window.

        | Candidate inventory | Count |
        |---|---:|
        | Windows without shared snapshots (51-frame step) | {_totals['windows_disjoint_samples_stride_51']:,} |
        | Windows stepped by one second (25 frames) | {_totals['windows_stride_25']:,} |
        | Pick-centered windows meeting spatial/continuity rules | {_picks['eligible_event_centered_windows']:,} |
        | Handoff-centered windows meeting spatial/continuity rules | {_handoffs['eligible_event_centered_windows']:,} |
        | Picks without a combined flag or handoff center in the window | {_picks['without_combined_flag_or_other_target_center']:,} |
        | Handoffs without a combined flag or pick center in the window | {_handoffs['without_combined_flag_or_other_target_center']:,} |

        Overlapping windows are **not independent examples**. Event-centered windows
        are counted separately from regularly sampled windows and must not be added
        to them as unique data. “Pick” includes the provider's broader pick category;
        these checks do not establish strict pick-and-roll or label correctness.
        No “other” labels have been assigned. Section 7 saves numerical windows;
        PyTorch tensors and training are not implemented.
        """),
        mo.ui.table([{
            "Game": g["game_id"], "Teams": f"{g['home']} vs {g['away']}",
            "Minutes": round(g["covered_seconds"] / 60, 1),
            "Disjoint windows": g["windows_disjoint_samples_stride_51"],
            "1-second step windows": g["windows_stride_25"],
            "Pick candidates": g["target_events"]["picks"]["without_combined_flag_or_other_target_center"],
            "Handoff candidates": g["target_events"]["handoffs"]["without_combined_flag_or_other_target_center"],
            "Direction check supported": g["direction_supported_by_shots"],
        } for g in inventory_report["games"]], selection=None, page_size=10),
    ])
    return (inventory_report,)


@app.cell
def _(inventory_report, mo):
    _games = inventory_report["games"]
    _options = {f"{g['game_id']}: {g['home']} vs {g['away']}": g["game_id"] for g in _games}
    split_controls = mo.ui.dictionary({
        _label: mo.ui.dropdown(["Training", "Validation", "Testing"],
                               value="Training" if _i < 6 else "Validation" if _i < 8 else "Testing")
        for _i, _label in enumerate(_options)
    })
    mo.vstack([
        mo.md("""
        ### Explore a game-level split

        This initial **6 / 2 / 2** allocation follows sorted game IDs as an example,
        not an optimized or frozen split. Assign each whole game to one partition.
        The table updates to show the available candidate counts. Training learns
        weights; validation guides choices; testing is reserved for final evaluation.
        All overlapping windows from a game stay together. Players/teams may recur
        across games; this evaluates held-out games, not necessarily unseen teams.
        """), split_controls,
    ])
    return (split_controls,)


@app.cell
def _(inventory_report, mo, split_controls):
    _groups = {k: [] for k in ["Training", "Validation", "Testing"]}
    for _game in inventory_report["games"]:
        _label = f"{_game['game_id']}: {_game['home']} vs {_game['away']}"
        _groups[split_controls.value[_label]].append(_game)
    mo.vstack([
        mo.ui.table([{
            "Partition": _partition, "Games": ", ".join(g["game_id"] for g in _members),
            "Game count": len(_members),
            "Disjoint movement windows": sum(g["windows_disjoint_samples_stride_51"] for g in _members),
            "Pick candidates": sum(g["target_events"]["picks"]["without_combined_flag_or_other_target_center"] for g in _members),
            "Handoff candidates": sum(g["target_events"]["handoffs"]["without_combined_flag_or_other_target_center"] for g in _members),
        } for _partition, _members in _groups.items()], selection=None),
        mo.md("This preview does not save a split or start training. Settle class mapping, overlap handling and 'other' sampling before freezing partitions and label budgets. Fit any learned scaling and language alignment only on training games."),
    ])
    return


@app.cell
def _(mo):
    prepare_button = mo.ui.run_button(label="Prepare / rebuild normalized windows and save split")
    mo.vstack([mo.md("""
    ## 7. Prepare valid windows

    This cell reads the saved valid-run audit and exports **51 × 11 × 2** x/y
    samples: five attackers, five defenders, then the ball. IDs are sorted within
    each team and held stable for the entire window. Every player remains in the
    attacking half; the ball must be complete but may cross midcourt.

    A 180° rotation of **all** objects makes the attacking basket always lie at
    negative x. Height and scalar speed do not change. Coordinates remain in feet;
    no means, standard deviations, interpolation or smoothing are fitted.

    The button saves the game assignments from section 6, after checking that all
    three partitions have data. Saved preparation is loaded without recomputing on
    startup. Changing the preview alone does not change the saved split.
    The initial sorted-game 6/2/2 split remains **provisional**.
    """), prepare_button])
    return (prepare_button,)


@app.cell
def _(Path, inventory_report, json, mo, prepare_button, split_controls):
    import sys as _prep_sys
    _prep_root = Path(mo.notebook_dir()).parent
    if str(_prep_root) not in _prep_sys.path:
        _prep_sys.path.insert(0, str(_prep_root))
    from src.data.preparation import prepare_dataset as _prepare, load_viewer_window
    _manifest_path = _prep_root / "data/processed/two_second_v1/manifest.json"
    if prepare_button.value:
        _assignments = {
            g["game_id"]: split_controls.value[f"{g['game_id']}: {g['home']} vs {g['away']}"]
            for g in inventory_report["games"]
        }
        with mo.status.spinner(title="Validating and exporting normalized windows…"):
            _prepare(_prep_root, _assignments)
    mo.stop(not _manifest_path.exists(), mo.md("Press Prepare above to create the local prepared data."))
    prepared_manifest = json.loads(_manifest_path.read_text())
    mo.vstack([
        mo.ui.table([{"Saved partition": p, "Games": ", ".join(g for g, s in prepared_manifest["assignments"].items() if s == p),
                      "Movement windows": c.get("movement", 0), "Pick candidates": c.get("picks", 0),
                      "Handoff candidates": c.get("handoffs", 0)} for p, c in prepared_manifest["counts"].items()], selection=None),
        mo.md("""
        **Split check passed:** zero source games, frames, possessions or event IDs
        shared between partitions. Movement windows use a 51-snapshot step and
        share no snapshots with neighboring movement windows. Event windows can
        overlap each other and movement windows **inside the same partition**;
        the three columns are separate collections, not additive unique samples.

        Pick/handoff candidates retain combined-event and other-target flags;
        they are not finalized class labels. No “other” class is assigned.
        Provider possession metadata supplies offense/defense and orientation;
        this input assumption must be disclosed in experiments.
        """),
    ])
    return load_viewer_window, prepared_manifest


@app.cell
def _(mo, prepared_manifest):
    prepared_game = mo.ui.dropdown(
        {f"{g['game_id']} · {prepared_manifest['assignments'][g['game_id']]}": g['game_id'] for g in prepared_manifest['games']},
        value=next(f"{g['game_id']} · {prepared_manifest['assignments'][g['game_id']]}" for g in prepared_manifest['games'] if g['game_id'] == '114099'),
        label="Prepared game")
    prepared_kind = mo.ui.dropdown({"Disjoint movement windows": "movement", "Pick-centered candidates": "picks", "Handoff-centered candidates": "handoffs"},
                                  value="Disjoint movement windows", label="Window collection")
    mo.vstack([mo.md("""
    ## 8. View only valid, normalized windows

    Select a prepared game and collection. The window selector contains only
    exported windows that passed every spatial and continuity check. Blue now
    means **attackers** and red means **defenders**, regardless of home/away.
    The slider moves through the 51 snapshots of the selected window.
    Section 5 remains useful for comparing these with the original raw data.
    """), mo.hstack([prepared_game, prepared_kind])])
    return prepared_game, prepared_kind


@app.cell
def _(mo, prepared_game, prepared_kind, prepared_manifest):
    _eligible = [w for w in prepared_manifest["windows"] if w["game_id"] == prepared_game.value and w["kind"] == prepared_kind.value]
    mo.stop(not _eligible, mo.md("This game has no prepared windows in that collection."))
    _options = {f"Frames {w['start_frame']}–{w['end_frame']} · P{w['period']} · possession {w['possession_id']}" +
                (f" · event {w['event_id']}" if 'event_id' in w else ''): w for w in _eligible}
    prepared_window = mo.ui.dropdown(_options, value=next(iter(_options)), searchable=True, label=f"Valid window ({len(_eligible):,} available)")
    prepared_window
    return (prepared_window,)


@app.cell
def _(Path, json, load_viewer_window, mo, prepared_manifest, prepared_window):
    _root = Path(mo.notebook_dir()).parent
    _selected = prepared_window.value
    _payload = load_viewer_window(_root, prepared_manifest, _selected)
    _html = (_root / "notebooks/assets/tracking_viewer.html").read_text().replace("__TRACKING_DATA__", json.dumps(_payload).replace("<", "\\u003c"))
    _flags = ""
    if "event_id" in _selected:
        _flags = f"Provider candidate: {_selected['kind']} · combined flag: {_selected['combined']} · other target center inside window: {_selected['other_target_center_in_window']}. No final class assigned."
    mo.vstack([mo.md(f"**Saved partition:** {_selected['partition']} · **Source rotation:** {_selected['xy_rotation_multiplier']:+d} · **Input shape:** `[51, 11, 2]`\n\n{_flags}"),
               mo.iframe(_html, width="100%", height="1100px")])
    return


@app.cell
def _(import_manifest, mo):
    mo.md(f"""
    ## What comes next?

    We can now follow all eleven objects over a two-second window. Next, agree on
    the features, sampling, and learning objective for the LSTM representation.

    The prepared `[51 time steps, 11 objects, 2 coordinates]` representation and
    provisional game split are documented in **DATA_PREPARATION.md**. Class policy,
    future prediction targets and model training remain open.

    **Source version:** `{import_manifest['commit']}`.
    The existing importer and audit scripts remain available; this notebook does
    not execute them or download data.
    """)
    return


if __name__ == "__main__":
    app.run()
