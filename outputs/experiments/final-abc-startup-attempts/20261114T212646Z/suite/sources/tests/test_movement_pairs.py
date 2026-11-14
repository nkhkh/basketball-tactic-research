"""Checks for sampling/target errors that would silently corrupt training."""
import copy
import unittest

from src.data.movement_pairs import construct_pair


class MovementPairTests(unittest.TestCase):
    def setUp(self):
        self.run = {"period": 1, "off_team_id": 1,
                    "home_player_ids": list(range(5)), "away_player_ids": list(range(5, 10)),
                    "xy_rotation_multiplier": -1}
        self.frames = [
            {"frameIdx": 100 + t, "period": 1,
             "homePlayers": [{"playerId": p, "xyz": [10 + p + t * .08, t * .04, 0], "isDetected": False} for p in range(5)],
             "awayPlayers": [{"playerId": p, "xyz": [10 + p + t * .08, t * .04, 0], "isDetected": True} for p in range(5, 10)],
             "ball": {"xyz": [-2 - t * .04, t * .04, 3], "isDetected": False}}
            for t in range(58)]

    def test_sampling_velocity_rotation_and_ball_half(self):
        pair = construct_pair(self.frames, self.run, 1, 10)
        self.assertEqual(len(pair["input_xy"]), 10)
        self.assertEqual(len(pair["target_velocity"]), 10)
        self.assertEqual(pair["input_xy"][-1][0], [-12.16, -1.08])
        self.assertAlmostEqual(pair["target_velocity"][0][0][0], -2)
        self.assertAlmostEqual(pair["target_velocity"][0][0][1], -1)
        self.assertGreater(pair["future_xy"][0][-1][0], 0)  # Ball may be in the other half.
        for step in range(10):
            previous = pair["input_xy"][-1] if step == 0 else pair["future_xy"][step - 1]
            for obj in range(11):
                for axis in range(2):
                    self.assertAlmostEqual(previous[obj][axis] + .12 * pair["target_velocity"][step][obj][axis], pair["future_xy"][step][obj][axis])

    def test_unsampled_raw_frame_still_checked(self):
        self.frames[28]["ball"] = {}  # Between the final history and first future samples.
        with self.assertRaises(ValueError):
            construct_pair(self.frames, self.run, 1, 10)

    def test_future_lineup_change_rejected(self):
        self.frames[40]["homePlayers"][0]["playerId"] = 1000
        with self.assertRaises(ValueError):
            construct_pair(self.frames, self.run, 1, 10)

    def test_gap_period_wrong_half_and_nonfinite_rejected(self):
        for change in ("gap", "period", "half", "nan"):
            frames = copy.deepcopy(self.frames)
            if change == "gap":
                frames[20]["frameIdx"] += 1
            elif change == "period":
                frames[20]["period"] = 2
            elif change == "half":
                frames[20]["homePlayers"][0]["xyz"][0] = -1
            else:
                frames[20]["ball"]["xyz"][1] = float("nan")
            with self.subTest(change=change), self.assertRaises(ValueError):
                construct_pair(frames, self.run, 1, 10)

    def test_other_team_can_be_offense_and_order_is_stable(self):
        self.run["off_team_id"] = 2
        for frame in self.frames:
            frame["homePlayers"].reverse()
            frame["awayPlayers"].reverse()
        pair = construct_pair(self.frames, self.run, 1, 10)
        self.assertEqual(pair["player_ids"], list(range(5, 10)) + list(range(5)))


if __name__ == "__main__":
    unittest.main()
