"""Offline tests. No model, game, NumPy or network required."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from harness.__main__ import audit
from harness.adapter import Player
from harness.policy import choose, group_rows, Episode, prompts, score_menu


class HarnessTests(unittest.TestCase):
    def test_player_callback(self):
        schema = SimpleNamespace(G=SimpleNamespace(ACT_INDEX=0, TOTAL_FLOOR=1, CUR_ROW=2,
                                 CUR_COL=3, ROOM_TYPE=4, COMBAT_ROUND=5, IN_COMBAT=6))
        rows = [[4, 0, 7, i, 0, 0, 0] for i in range(3)]
        frame = SimpleNamespace(episode_id=1, gvals=[0, 2, 1, 1, 1, 1, 1],
                                actions=SimpleNamespace(tolist=lambda: rows))
        narrator = Mock()
        narrator.narrate.return_value = SimpleNamespace(
            state="S", criteria={"0": "wait", "2": "advance"}, groups=[[0, 1], [2]])
        score = Mock(return_value=[0., 1.])
        player = Player(schema, narrator, set(), lambda f, j, n: "advance", score)
        with patch("harness.adapter.source_keys", return_value=["a" * 64, "a" * 64, None]), \
             patch("harness.adapter.reward_screen", return_value=None):
            self.assertEqual(player.decide(frame).selected, 2)
            score.assert_called_once_with(prompts("S", ["wait", "advance"]))
            player.commit(2)
            player.decide(frame)
            narrator.narrate.assert_called_with(frame, ["advance"])

    def test_replay(self):
        self.assertEqual(audit()["classes"], 4174)

    def test_merge_preserves_targets(self):
        rows = [[4, 0, 7, i, target, 0, 0] for i, target in enumerate([0, 0, 1])]
        self.assertEqual(group_rows(rows, ["a" * 64] * 3), [[0, 1], [2]])
        self.assertEqual(group_rows(rows, [None] * 3), [[0], [1], [2]])
        self.assertEqual(choose([[0, 1], [2]], [.5, .5]).probabilities, (.5, 0., .5))

    def test_prompts_and_logits(self):
        items = ["Wait", "Advance"]
        inputs = prompts("Round 1", items, items)
        self.assertTrue(inputs[0].startswith("Context:\nRound 1\n[Legal actions, alphabetical]\n- Advance\n- Wait"))
        self.assertIn("Proposed answer: Wait", inputs[0])
        self.assertNotIn("executed_row", inputs[0])
        self.assertEqual(score_menu("S", ["Only"], None), [1.0])
        self.assertEqual(score_menu("S", items, lambda p: [999, 999]), [.5, .5])
        for scores in ([float("nan"), 0], [0], [1, 2, 3]):
            with self.assertRaises(ValueError):
                score_menu("S", items, lambda p: scores)

    def test_reward_cycle_and_commit(self):
        ep = Episode()
        menu = dict(key="menu", openers=[1], skips=[])
        pack = dict(key="pack", openers=[], skips=[0])
        for screen, row in [(menu, 1), (pack, 0)]:
            ep.begin("room", 0, False)
            ep.select([[0], [1]], [1 - row, row], screen)
            with self.assertRaises(ValueError):
                ep.commit(1 - row, "wrong")
            ep.commit(row, str(row))
        self.assertEqual(ep.begin("room", 0, False), ("1", "0"))
        selected = ep.select([[0], [1]], [.04, .96], menu)
        self.assertEqual((selected.raw_top, selected.selected, selected.banned), (1, 0, (1,)))
        with self.assertRaises(ValueError):
            ep.begin("other", 0, False)
        ep.commit(0, "confirmed")
        self.assertEqual(ep.begin("other", 0, False), ())

    def test_limits(self):
        ep = Episode()
        for i in range(60):
            ep.begin("same", 1, True)
            ep.select([[0]], [1.])
            ep.commit(0, "wait")
        with self.assertRaisesRegex(RuntimeError, "room_loop"):
            ep.begin("same", 1, True)
        ep.begin("same", 2, True)
        with self.assertRaisesRegex(RuntimeError, "room_loop"):
            ep.begin("same", 2, False)
        ep.steps = 2400
        with self.assertRaisesRegex(RuntimeError, "step_cap"):
            ep.begin("next", 0, False)

    def test_bad_menus(self):
        for groups, probs, bans in [([[0], [0]], [.5, .5], []), ([[0]], [1.], [0]),
                                    ([[0]], [.1], []), ([[0]], [1.], [9])]:
            with self.assertRaises(ValueError):
                choose(groups, probs, bans)


if __name__ == "__main__":
    unittest.main()
