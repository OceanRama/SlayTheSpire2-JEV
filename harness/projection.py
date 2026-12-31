"""Adapter for locally parsed public SpireAdvisor frames. No host or model imports."""
from __future__ import annotations

import hashlib
import json
import struct
from functools import cache


def _public_refs(frame, index: int, Table) -> tuple:
    return tuple(
        tuple(map(int, r[2:]))
        for r in frame.table(Table.REFS)
        if r[0] == Table.CARDS and r[1] == index
    )


def source_keys(frame, schema, basic_ids):
    """Replace only mergeable source indices with public equivalence digests."""
    Table, CardCol, ActionCol = schema.Table, schema.CardCol, schema.ActionCol
    cards = frame.table(Table.CARDS)
    variables = frame.table(Table.VARS)
    keys = []

    extra_rows = frame.pub_card_row_extra
    card_meta = frame.pub_card_meta
    struct_refs = frame.struct_refs

    def face(index: int, *, ignore_position: bool = False) -> tuple:
        if extra_rows is None or card_meta is None or struct_refs is None:
            msg = "Card equivalence requires the public card and reference trailers"
            raise ValueError(msg)
        card = cards[index]
        start, count = int(card[CardCol.VAR_OFF]), int(card[CardCol.VAR_CNT])
        values = tuple(tuple(map(int, v[2:])) for v in variables[start : start + count])
        extra = tuple(tuple(map(int, x[1:])) for x in extra_rows if x[0] == index)
        metadata = tuple(
            tuple(map(int, x[2:])) for x in card_meta if x[0] == Table.CARDS and x[1] == index
        )
        refs = tuple(
            tuple(map(int, x[2:])) for x in struct_refs if x[0] == Table.CARDS and x[1] == index
        )
        attrs = tuple(
            int(card[c])
            for c in CardCol
            if c not in (CardCol.VAR_OFF, CardCol.LINK_ROW)
            and not (ignore_position and c == CardCol.POS)
        )
        return attrs, values, extra, metadata, refs

    @cache
    def play_face(index: int) -> tuple:
        previews = tuple(
            (face(j), _public_refs(frame, j, Table))
            for j, r in enumerate(cards)
            if r[CardCol.ZONE] == schema.Zone.PREVIEW and r[CardCol.LINK_ROW] == index
        )
        return (
            face(index, ignore_position=True),
            int(cards[index, CardCol.LINK_ROW]),
            previews,
            _public_refs(frame, index, Table),
        )

    hand = {
        (int(r[CardCol.SEAT]), int(r[CardCol.POS])): j
        for j, r in enumerate(cards)
        if r[CardCol.ZONE] == schema.Zone.HAND
    }
    for i, a in enumerate(frame.actions):
        key = tuple(map(int, a))
        src = int(a[ActionCol.SRC_ROW])
        if a[ActionCol.VERB] == schema.Verb.SELECT_CARD and a[ActionCol.SRC_TABLE] == Table.CARDS:
            card = cards[src]
            link = int(card[CardCol.LINK_ROW])
            if card[CardCol.ZONE] == schema.Zone.CHOICE and card[CardCol.POS] == -1 and link >= 0:
                previews = tuple(
                    face(j)
                    for j, r in enumerate(cards)
                    if r[CardCol.ZONE] == schema.Zone.PREVIEW and r[CardCol.LINK_ROW] == src
                )
                # Distinct underlying pile entries, ordered hand/offers and target entities stay
                # distinct.
                key = (
                    *key[: ActionCol.SRC_ROW],
                    (link, face(src), previews),
                    *key[ActionCol.SRC_ROW + 1 :],
                )
        if a[ActionCol.VERB] == schema.Verb.PLAY_CARD and a[ActionCol.SRC_TABLE] == Table.CARDS:
            card = cards[src]
            if (
                card[CardCol.CARD_ID] in basic_ids
                and card[CardCol.ZONE] == schema.Zone.HAND
                and card[CardCol.POS] >= 0
                and card[CardCol.COUNT] == 1
                and card[CardCol.LINK_ROW] == -1
                and card[CardCol.ENCHANT_ID] == 0
                and card[CardCol.AFFLICTION_ID] == 0
            ):
                # Swapping adjacent equal faces leaves the remaining hand order intact.
                # Compare child previews and all public references as well as the VAR slice.
                signature = play_face(src)
                pos = int(card[CardCol.POS])
                seat = int(card[CardCol.SEAT])
                while (seat, pos - 1) in hand and play_face(hand[seat, pos - 1]) == signature:
                    pos -= 1
                key = (*key[: ActionCol.SRC_ROW], (pos, signature), *key[ActionCol.SRC_ROW + 1 :])
        source = key[ActionCol.SRC_ROW]
        if isinstance(source, int):
            keys.append(None)
        else:
            encoded = json.dumps(source, default=int, separators=(",", ":")).encode()
            keys.append(hashlib.sha256(encoded).hexdigest())
    return keys


def _screen_key(frame, s) -> str:
    """Keep episode, room and public tables, ignoring volatile transport counters."""
    payload = bytearray(frame.payload)
    for slot in (s.H.STEP_ID, s.H.AUTO_STEPS, s.H.HOST_US):
        struct.pack_into("<i", payload, s.WORD * slot, 0)
    return hashlib.sha256(payload).hexdigest()


def reward_screen(frame, narrator, s):
    """Find card reward openers and skips outside combat."""
    if frame.kind not in (s.Kind.REWARD, s.Kind.CARD_REWARD) or frame.gvals[s.G.IN_COMBAT]:
        return None
    openers, skips = set(), set()
    for row, action in enumerate(frame.actions):
        verb = action[s.ActionCol.VERB]
        if verb == s.Verb.SKIP and frame.kind == s.Kind.CARD_REWARD:
            skips.add(row)
        if verb != s.Verb.CHOOSE_OPTION or action[s.ActionCol.SRC_TABLE] != s.Table.OPTIONS:
            continue
        option = frame.table(s.Table.OPTIONS)[action[s.ActionCol.SRC_ROW]]
        kind, key = option[s.OptionCol.KIND], int(option[s.OptionCol.KEY_ID])
        if frame.kind == s.Kind.REWARD and kind == s.OptionKind.REWARD_ITEM:
            if narrator.key("enum:RewardType", key) == "Card":
                openers.add(row)
        elif (
            frame.kind == s.Kind.CARD_REWARD
            and kind == s.OptionKind.CARD_REWARD_ALT
            and narrator.key("card_reward_alt", key) == "SKIP"
        ):
            skips.add(row)
    return dict(key=_screen_key(frame, s), openers=sorted(openers), skips=sorted(skips))
