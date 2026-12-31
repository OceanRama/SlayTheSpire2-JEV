"""Training-time shared prefix path, extracted from the local 9B run. See METHOD.md."""
from types import SimpleNamespace


class _BranchState9B:
    """Functional per-layer KV/DeltaNet prefix cache retaining autograd edges."""

    def __init__(self, index: int, count: int) -> None:
        self.state = SimpleNamespace()
        self.layers = {index: self.state}
        self.count = count
        self.continuing = False
        self.kv = None

    def has_previous_state(self, _index: int) -> bool:
        return self.continuing

    def update(self, k, v, _index: int):
        import torch

        if self.continuing:
            assert self.kv is not None
            return tuple(
                torch.cat([p.expand(self.count, -1, -1, -1), s], dim=2)
                for p, s in zip(self.kv, (k, v))
            )
        self.kv = (k, v)
        return self.kv

    def update_conv_state(self, conv, _index: int):
        if not self.continuing:
            self.state.conv_states = conv.expand(self.count, -1, -1)
        return conv

    def update_recurrent_state(self, recurrent, _index: int):
        if not self.continuing:
            self.state.recurrent_states = recurrent.expand(self.count, -1, -1, -1).contiguous()
        return recurrent


def shared_logits_9b(model, row: dict, split: int):
    import torch
    from torch.utils.checkpoint import checkpoint

    core = model.backbone.get_base_model()
    ids = row["input_ids"]
    count = len(ids)
    assert split >= 64 and min(map(len, ids)) > split + 1
    size = (max(map(len, ids)) - split + 31) // 32 * 32
    device = model.device_name
    prefix = core.embed_tokens(torch.tensor([ids[0][:split]], device=device))
    suffix = core.embed_tokens(
        torch.tensor(
            [seq[split:] + [model.tokenizer.pad_token_id] * (size + split - len(seq)) for seq in ids],
            device=device,
        )
    )
    pos = torch.arange(split + size, device=device)
    prefix_pos = pos[:split].view(1, -1)
    suffix_pos = pos[split:].expand(count, -1)
    pre_rot = core.rotary_emb(prefix, prefix_pos.unsqueeze(0).expand(3, -1, -1))
    suf_rot = core.rotary_emb(suffix, suffix_pos.unsqueeze(0).expand(3, -1, -1))
    assert core.config._attn_implementation == "sdpa", core.config._attn_implementation
    causal = (pos[None, :] <= pos[split:, None])[None, None, :, :]
    grad_on = torch.is_grad_enabled()
    for index, layer in enumerate(core.layers):

        def branch(p, s, idx=index, lyr=layer):
            cache = _BranchState9B(idx, count)
            p = lyr.forward(
                p, position_embeddings=pre_rot, position_ids=prefix_pos, past_key_values=cache
            )
            cache.continuing = True
            s = lyr.forward(
                s,
                position_embeddings=suf_rot,
                position_ids=suffix_pos,
                attention_mask=causal if lyr.layer_type == "full_attention" else None,
                past_key_values=cache,
            )
            return p, s

        if grad_on:
            prefix, suffix = checkpoint(branch, prefix, suffix, use_reentrant=False)
        else:
            prefix, suffix = branch(prefix, suffix)
    last = torch.tensor([len(seq) - split - 1 for seq in ids], device=device)
    hidden = core.norm(suffix[torch.arange(count, device=device), last])
    return model.head(hidden.float()).squeeze(-1)
