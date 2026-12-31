"""Bridge for caller-provided public frames, narrator, tokenizer and scoring callback."""
from .policy import Episode, group_rows, require, score_menu
from .projection import reward_screen, source_keys


class Player:
    """One instance per episode. No automatic weights, file reads or game calls."""
    def __init__(self, schema, narrator, basic_ids, action_label, score):
        self.schema = schema
        self.narrator = narrator
        self.basic_ids = basic_ids
        self.action_label = action_label
        self.score = score
        self.episode = Episode()
        self.frame = None

    def decide(self, frame):
        s = self.schema
        g = frame.gvals
        room = (frame.episode_id, *(int(g[k]) for k in (
            s.G.ACT_INDEX, s.G.TOTAL_FLOOR, s.G.CUR_ROW, s.G.CUR_COL, s.G.ROOM_TYPE)))
        history = self.episode.begin(room, int(g[s.G.COMBAT_ROUND]), bool(g[s.G.IN_COMBAT]))
        rows = frame.actions.tolist()
        groups = group_rows(rows, source_keys(frame, s, self.basic_ids))
        reward = reward_screen(frame, self.narrator, s)
        if len(rows) == 1:
            probabilities = [1.0]
        else:
            decision = self.narrator.narrate(frame, list(history))
            require([list(g) for g in decision.groups] == groups, "narrator groups")
            require(list(decision.criteria) == [str(g[0]) for g in groups], "representatives")
            probabilities = score_menu(decision.state, list(decision.criteria.values()), self.score)
        choice = self.episode.select(groups, probabilities, reward)
        self.frame = frame
        return choice

    def commit(self, row):
        require(self.frame is not None and self.episode.pending[0].selected == row,
                "unexpected action")
        text = self.action_label(self.frame, row, self.narrator)
        self.episode.commit(row, text)
        self.frame = None


def torch_scorer(tokenizer, backbone, head):
    """Uncached inference with a resident text backbone. Caller owns device and weights."""
    import torch
    from distill import score

    @torch.inference_mode()
    def evaluate(inputs):
        texts = [tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False) for prompt in inputs]
        ids = tokenizer(texts, padding=False, truncation=False)["input_ids"]
        if max(map(len, ids)) > 5120:
            raise RuntimeError("over_limit")
        return score(backbone, head, ids).float().tolist()

    return evaluate
