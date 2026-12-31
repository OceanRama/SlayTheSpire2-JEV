"""9B training core. The caller supplies the Qwen text backbone and local tokens.

Only the optional adapter factory needs peft. This file never downloads a model.
"""
import torch
from ranker import cosine, support


def adapter(core, yes_projection, no_projection):
    from peft import LoraConfig, get_peft_model

    head = torch.nn.Linear(core.config.hidden_size, 1, device=yes_projection.device,
                           dtype=torch.float32)
    with torch.no_grad():
        head.weight.copy_((yes_projection - no_projection).float().reshape(1, -1))
        head.bias.zero_()
    cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0., bias="none",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "in_proj_qkv", "out_proj"])
    model = get_peft_model(core, cfg)
    core.enable_input_require_grads()
    return model, head


def tokenize(prompts, tokenizer):
    texts = [tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False) for prompt in prompts]
    ids = tokenizer(texts, truncation=False, padding=False)["input_ids"]
    if max(map(len, ids)) > 4352:
        raise ValueError("Training decision exceeds budget")
    return ids


def score(model, head, sequences):
    """Simple unpadded reference without the production shared-prefix cache."""
    values = []
    for sequence in sequences:
        ids = torch.tensor([sequence], device=head.weight.device)
        h = model(input_ids=ids, use_cache=False).last_hidden_state[0, -1]
        values.append(head(h.float()).reshape(()))
    return torch.stack(values)


def loss(z, row):
    keep = support(row)
    if z.shape != (len(row["target"]),):
        raise ValueError("Expected one score per class")
    y = z.new_tensor(row["target"], dtype=torch.float32)[keep]
    if row["objective"] == "committed_smith":
        y = y / y.sum()
    logp = z.float()[keep].log_softmax(0)
    return -(y * logp).sum() + .1 * (logp.exp() - y).square().sum()


def backward(row, evaluate, width):
    """evaluate(start, stop) must be deterministic across the two passes."""
    n = len(row["classes"])
    tiles = [(i, min(i + width, n)) for i in range(0, n, width)]
    with torch.no_grad():
        z = torch.cat([evaluate(*t) for t in tiles])
    z.requires_grad_()
    value = loss(z, row) * (row["weight"] / 4)
    gradient, = torch.autograd.grad(value, z)
    for start, stop in tiles:
        evaluate(start, stop).backward(gradient[start:stop])
    return value.item()


def optimizer(model, head, cfg):
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW([{"params": params, "lr": cfg["adapter_lr_max"]},
                              {"params": head.parameters(), "lr": cfg["head_lr_max"]}],
                             weight_decay=cfg["weight_decay"])


def update(opt, cfg, step, group, width=1):
    """group contains four (row, evaluate) pairs. The caller owns tokenization."""
    if len(group) != 4 or width < 1:
        raise ValueError("Expected four decisions and positive tile width")
    opt.zero_grad(set_to_none=True)
    for name, part in zip(("adapter", "head"), opt.param_groups, strict=True):
        part["lr"] = cosine(step, cfg["lr_horizon_exposures"] // 4,
                            cfg[name + "_lr_max"], cfg[name + "_lr_min"])
    total = sum(backward(r, evaluate, width) for r, evaluate in group)
    params = [p for part in opt.param_groups for p in part["params"]]
    torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    opt.step()
    return total
