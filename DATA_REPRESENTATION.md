# Understanding the dataset and planning its representation

This is an explanation and revisable representation plan, not processing code. Written for Nadim Khamis on 10 October 2026. The idea and methodology are still being shaped. No new preprocessing, model, or training pipeline was implemented for this document.

## 1. What the dataset describes

The dataset describes basketball at several levels. A game contains teams and rosters. Tracking describes positions at successive instants. Event records describe activities and refer to those instants. We connect these records through IDs and frame references.

| Level | Meaning | Where it is stored |
| --- | --- | --- |
| Game | Which game and teams we are looking at | `GAME_game_data.json` |
| Player | A person with an ID, name, jersey, and team | Game rosters, referenced by tracking and events |
| Frame | A snapshot of tracked positions at one instant | One line of `GAME_tracking_data.jsonl.gz` |
| Trajectory | One object's positions over a sequence of frames | Constructed by following the same player ID or ball |
| Event | An annotated action, such as a pick or handoff | An entry in `GAME_dynamic_events.json` |
| Window | A selected consecutive sequence of frames | Constructed for exploration or training |

`GAME` is a numeric game ID, such as `114099`. A window is our chosen unit of input. It is not a separate raw dataset file that SkillCorner supplies.

The release also contains season aggregates. These summarize events across a season; they cannot replace frame-by-frame positions for learning trajectories. We can set them aside for the initial representation.

## 2. How this looks in Python

JSON objects become Python dictionaries: values are accessed by named keys. JSON arrays become Python lists: ordered collections of records or numbers. The tracking file is JSON Lines, with one independent dictionary on each line. Gzip compresses the text; Python can read it directly.

The following expressions explain the structure. They assume a frame dictionary has already been read and contains tracked players:

```python
frame["frameIdx"]                       # frame number
frame["homePlayers"]                    # list of tracked home players
frame["homePlayers"][0]                 # first record in that list
frame["homePlayers"][0]["playerId"]     # identity of that player
frame["homePlayers"][0]["xyz"]          # that player's position
frame["ball"]["xyz"]                    # ball position
```

Here `[0]` means the first list entry. It does not mean a particular basketball position or a permanent player slot. `playerId` is the reliable identity reference to follow across frames. Dead-time frames can have empty player lists and no ball coordinates, so the expressions above are for understanding a populated frame, not a complete robust reader.

## 3. One real tracking frame

The saved inspection for game `114099` contains this frame:

| Field | Observed value | Meaning |
| --- | --- | --- |
| `frameIdx` | 1842 | Frame number within the source timeline |
| `wallClock` | 73680 | Milliseconds from the video start, or 73.68 seconds |
| `period` | 1 | First period |
| `gameClock` | 593.56 | Seconds remaining in the period |
| `shotClock` | 16.8 | Seconds remaining on the shot clock |

Frame time and game time serve different purposes. Frame numbers progress through the source timeline. The game clock counts down and can stop. For a uniformly sampled movement sequence, use frame timing rather than assuming that game-clock changes measure elapsed time continuously.

At the documented 25 frames per second, neighboring frames are approximately 0.04 seconds apart.

One home-player record at that frame is:

```json
{
  "playerId": 59188,
  "jersey": "23",
  "xyz": [24.97283054461945, 19.139087106299243, 0.0],
  "speed": 6.920521653543271,
  "isDetected": 1,
  "predError": 1.2267906208989483
}
```

Coordinates are in feet, with `(0, 0)` at court center. `x` runs along court length and `y` across court width. This player's horizontal position is approximately `(24.97, 19.14)`. Player `z` is represented as zero; it does not capture the player's jumping or body pose. Ball `z` carries height information.

`speed` is in feet per second. `isDetected` distinguishes a direct on-screen detection from an extrapolated position. `predError` is a provider estimate of positional uncertainty. A structurally complete frame may still contain estimated positions. These quality fields can remain available for inspection and later filtering.

We should not assume that positive raw `x` always means movement toward the attacking basket. Attack direction can change. Units and direction conventions need explicit handling when we decide to normalize sequences.

## 4. From a frame to a trajectory

One frame gives a position. Following the same player ID through several frames gives a trajectory.

An illustrative sequence, not additional measured data:

| Frame | Player ID | x | y |
| --- | --- | --- | --- |
| 100 | 42 | 10.0 | 5.0 |
| 101 | 42 | 10.2 | 5.1 |
| 102 | 42 | 10.4 | 5.2 |

We can derive displacement, velocity, direction, and distances to other objects from successive positions. A basketball input includes all ten player trajectories and the ball together, so we can examine how their relationships change over time.

The first representation can keep coordinates alone. Derived movement and relational features are later options, not requirements to decide now.

## 5. Events connect movement to labels

The event JSON is a dictionary with lists such as `picks`, `handoffs`, `passes`, and `shots`. A pick entry can contain its frame, period, player participants, and possession/chance IDs.

The first pick in game `114099` references frame `1842`, ball handler `28336`, and screener `31700`. Both player IDs appear in the corresponding tracking frame. This allows us to locate the movement surrounding the provider's annotated pick.

Use `(game ID, frame number)` to locate a frame, and check the period as well. Frame numbers and player names alone are not unique references across the entire dataset.

A possession is a span of team control of the ball. A chance is a scoring opportunity within that possession. An offensive rebound can start a new chance while the same possession continues. These groupings help organize windows and avoid treating closely related plays as independent games.

Keep annotation information separate from trajectory inputs. The label is the answer we ask a classifier to learn. The event's named screener or setter is useful for inspecting an example, but selecting model input roles using those target annotations could give the model extra information unavailable in the intended prediction setting.

Coordinate convention note: the saved first pick has event `location` approximately `[-8.69, -2.96]`, while the screener's tracking position at its referenced frame is approximately `[8.78, 2.93]`. This observation is consistent with an orientation transformation, but it does not establish the rule for the whole dataset. Use raw tracking coordinates consistently in the first representation. Verify event-versus-tracking orientation before combining their location fields or normalizing attack direction. This is a representation detail to resolve, not a blocker to reading trajectories.

## 6. Recommended first numerical representation

Choose a short complete window. Five seconds at 25 fps corresponds to 125 samples, with 4.96 seconds between the first and last sampled instants. The existing example uses 62 frames before the event center and 62 after it.

For the initial explanation, keep the objects ordered as:

```text
home player 1 ... home player 5
away player 1 ... away player 5
ball
```

Within each window, assign the five home and five away slots using a recorded, deterministic player-ID mapping, and keep that mapping unchanged across all frames. If the raw lists reorder, look up each ID before placing its coordinates in its slot. Different windows can contain different people. A slot does not represent a fixed role, such as point guard or screener.

Start with the horizontal coordinates `x` and `y`. The shape of one proposed input is:

```text
[125 time steps, 11 objects, 2 coordinates]
```

This is a three-dimensional numerical array. In NumPy or PyTorch, an expression such as `X[0, 0, :]` would select the first object's `(x, y)` position at the first time step. `X[:, 0, :]` would select that object's trajectory throughout the window. These expressions explain a future representation; `X` has not been built yet.

Putting multiple windows together adds an examples dimension:

```text
[number of examples, 125 time steps, 11 objects, 2 coordinates]
```

Adding ball height is a possible next variant. We could use three coordinates for every object, accepting that player `z` is zero, or keep ball height as a separate feature. We should choose based on the experiment rather than add every available field immediately.

An arbitrary within-team order is useful for storing the data, but the model must not assume that a slot always has the same tactical role. A shared player encoder and team-level relational modeling/pooling are possible ways to handle that later. Another option is offensive/defensive grouping after we decide what team-control information is legitimately available as input.

## 7. Keep three parts of each example separate

| Part | Contents | Purpose |
| --- | --- | --- |
| `X`: input | Numerical movement sequence | What the model observes |
| `y`: target | Activity category under our chosen label policy | What the model predicts |
| Metadata | Game/event IDs, frame range, player-slot mapping, units, quality information | Traceability and interpretation |

IDs and jersey numbers identify and explain the sample. They are not continuous numerical measures of basketball behavior. Do not feed their raw integer values into a movement model as if a larger ID implied more of some physical property.

Quality masks can accompany `X` if we later retain incomplete windows. The simplest first pilot can use complete windows and still retain detection/error fields in metadata. Completeness does not guarantee that every position is directly observed.

## 8. Language is a later representation layer

The numerical representation describes movement. A language representation might express the same observations as approach, separation, or a ball transfer hypothesis. Paired movement descriptions are not supplied as training targets in the release.

If we use descriptions for alignment, construct them from the trajectory information available to the model. Separate observed geometry from inferred concepts such as possession. Do not simply insert the event category into the description and then ask the model to recover that category. The format, generation method, and alignment objective remain open.

## 9. Learning and decision sequence

1. Understand one populated frame and its Python dictionary/list structure.
2. Follow one player ID through several frames.
3. Understand the synchronized eleven-object window.
4. Agree on the initial features and slot mapping.
5. Decide how labels, quality rules, and overlapping activities define examples.
6. Only after these choices are understood, implement the agreed numerical representation.
7. Investigate language descriptions and alignment as the research direction develops.

Proposed starting choices are 125-frame complete windows, horizontal coordinates, stable home/away slots, and separate labels/metadata. They have not been implemented or finalized. All raw source files remain unchanged.

## Updated two-second eligibility decision

The user subsequently agreed to complete two-second windows with the same ten players and ball coordinates at every frame, accepting both detected and extrapolated positions. All ten players must remain strictly in the offensive half, within one period and unambiguous possession. This uses 51 snapshots spanning 50 intervals at 25 fps. It supersedes the five-second window as the current inventory choice, without permanently fixing the future model duration.

The streaming audit records the rotation required to make offense attack negative x, using possession `leftHoop` and checked against shooter positions at shot starts. It does not yet save normalized model tensors. Counts and run/event-window manifests are in `outputs/data_inspection/two_second_halfcourt_audit.json`; interpretation is in `TWO_SECOND_HALFCOURT_AUDIT.md` there. Marimo section 6 exposes this inventory and a revisable game-level split preview. Class mapping, other-window sampling, overlapping-label handling, and future-prediction horizon remain open.

## Sources and examples

Field meanings come from the imported provider documentation under `data/raw/skillcorner/docs/data_dictionary/`, specifically `game_data.md`, `tracking_data.md`, `README.md`, `possessions.md`, and `chances.md`. Observed numbers come from the existing `outputs/data_inspection/114099_inspection.json`. The dataset reference remains https://github.com/SkillCorner/opendata-basketball.

## Implemented update — 11 October 2026

The initial 125-frame proposal remains historical. Current preparation exports
51-snapshot two-second x/y samples with stable offense/defense/ball slots and
canonical left attack. See DATA_PREPARATION.md for actual rules and measured
counts; models, label policy and future prediction targets remain open.
