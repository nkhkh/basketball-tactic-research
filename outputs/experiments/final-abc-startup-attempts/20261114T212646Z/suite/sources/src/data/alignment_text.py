"""Draft coordinate-derived QA for the explicitly authorized small pilot."""
import math


NAMES = [f"A{i+1}" for i in range(5)] + [f"D{i+1}" for i in range(5)] + ["Ball"]


def pilot_questions(xy, scene_number, tolerance=.5, dominance=1.5):
    """One individual + two relational records. No future or tactic metadata."""
    if len(xy) != 10 or any(len(frame) != 11 or any(len(p) != 2 or not all(math.isfinite(v) for v in p) for p in frame) for frame in xy):
        raise ValueError("Expected finite [10,11,2] observed positions")
    focus = scene_number % 11
    name = NAMES[focus]
    dx, dy = [xy[-1][focus][k] - xy[0][focus][k] for k in (0, 1)]
    path = sum(math.dist(xy[t][focus], xy[t-1][focus]) for t in range(1, 10))
    if math.hypot(dx, dy) <= tolerance:
        motion = "ended near its starting position"
    elif abs(dx) >= dominance * abs(dy) and abs(dx) > tolerance:
        motion = "moved mainly toward the attacking end" if dx < 0 else "moved mainly away from the attacking end"
    elif abs(dy) >= dominance * abs(dx) and abs(dy) > tolerance:
        motion = "moved mainly toward increasing y" if dy > 0 else "moved mainly toward decreasing y"
    else:
        motion = f"moved toward {'decreasing' if dx < 0 else 'increasing'} x and {'decreasing' if dy < 0 else 'increasing'} y"
    length_text = "less than one foot" if path < 1 else f"about {round(path)} feet"
    result = [{"kind": "individual", "question": f"Describe {name}'s main movement direction and approximate distance traveled.",
               "target": f"{name} {motion}, traveling {length_text}.",
               "fact": motion, "objects": [name], "evidence": {"dx": dx, "dy": dy, "path_feet": path}}]
    # Rotate anonymous slots independently of labels; include both sides and ball.
    a, d = scene_number % 5, 5 + (scene_number + 1) % 5
    player = scene_number % 10
    for kind, i, j in [("opponents", a, d), ("player_ball", player, 10)]:
        start, end = math.dist(xy[0][i], xy[0][j]), math.dist(xy[-1][i], xy[-1][j])
        change = end - start
        fact = "farther apart" if change > tolerance else "closer" if change < -tolerance else "roughly unchanged"
        subject = f"{NAMES[i]} and {'the ball' if j == 10 else NAMES[j]}"
        target = (f"The separation between {subject} was roughly unchanged from start to end."
                  if fact == "roughly unchanged" else f"{subject} were {fact} at the end of the window than at the start.")
        result.append({"kind": kind, "question": f"How did the separation between {NAMES[i]} and {NAMES[j]} change from the start to the end of the observed window?",
                       "target": target, "fact": fact, "objects": [NAMES[i], NAMES[j]],
                       "evidence": {"start_feet": start, "end_feet": end, "change_feet": change}})
    return result
