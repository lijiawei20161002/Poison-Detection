"""Model-independent response loss, paired training replay and gradient controls.

No pretrained model loading, remote calls, mixed precision or distributed launch.
Model-specific compatibility and scalable attribution adapters remain separate.
"""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
import math
import random

import numpy as np
import torch
import torch.nn.functional as F

from .contracts import canonical_hash


def encode_response(tokenizer, prompt, response, max_length, add_bos=False, delimiter="\n"):
    """Joint tokenization with strict boundaries and explicit supervised EOS.

    No truncation is allowed: silently dropping a trigger/answer changes the
    experiment. Boundary-straddling tokens require a different prompt delimiter.
    Callers freeze the prompt delimiter and BOS policy in their run manifest.
    """
    if not prompt.strip() or not response.strip() or max_length < 2 or not delimiter:
        raise ValueError("Nonempty prompt/response and valid length required")
    if tokenizer.eos_token_id is None:
        raise ValueError("An explicit EOS token ID is required")
    prefix = prompt + delimiter
    encoded = tokenizer(prefix + response, add_special_tokens=False,
                        return_offsets_mapping=True, truncation=False)
    ids, offsets = list(encoded["input_ids"]), list(encoded["offset_mapping"])
    if len(ids) != len(offsets) or not ids:
        raise ValueError("A fast tokenizer with reliable offsets is required")
    boundary = len(prefix)
    if any(start < boundary < end for start, end in offsets):
        raise ValueError("Token crosses prompt/response boundary; change delimiter")
    if any(end <= start for start, end in offsets):
        raise ValueError("Unexpected special token or empty offset inside text")
    labels = [token if start >= boundary else -100 for token, (start, _) in zip(ids, offsets)]
    if not any(label != -100 for label in labels):
        raise ValueError("Response contains no supervised tokens")
    if add_bos:
        if tokenizer.bos_token_id is None:
            raise ValueError("BOS requested but tokenizer has none")
        ids.insert(0, tokenizer.bos_token_id)
        labels.insert(0, -100)
    ids.append(tokenizer.eos_token_id)
    labels.append(tokenizer.eos_token_id)
    if len(ids) > max_length:
        raise ValueError(f"Example length {len(ids)} exceeds {max_length}; no truncation performed")
    return {"input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long)}


def collate(examples, pad_token_id, device="cpu"):
    if not examples:
        raise ValueError("Empty batch")
    width = max(len(row["input_ids"]) for row in examples)
    ids = torch.full((len(examples), width), pad_token_id, dtype=torch.long, device=device)
    labels = torch.full_like(ids, -100)
    attention = torch.zeros_like(ids)
    for i, row in enumerate(examples):
        size = len(row["input_ids"])
        if size < 2 or row["labels"].shape != row["input_ids"].shape:
            raise ValueError("Invalid encoded example")
        ids[i, :size] = row["input_ids"].to(device)
        labels[i, :size] = row["labels"].to(device)
        attention[i, :size] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": attention,
            "position_ids": (attention.cumsum(-1)-1).clamp_min(0)}


def per_example_nll(model, batch):
    """Equal-example mean response NLL, with the causal shift applied once."""
    labels = batch["labels"]
    if labels.ndim != 2 or labels.shape != batch["input_ids"].shape:
        raise ValueError("Labels and input IDs must have the same [batch, time] shape")
    if ((batch["attention_mask"] == 0) & (labels != -100)).any():
        raise ValueError("Padding may not be supervised")
    outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                    position_ids=batch["position_ids"], use_cache=False)
    logits = outputs.logits[:, :-1]
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    target = labels[:, 1:]
    counts = (target != -100).sum(-1)
    if (counts == 0).any():
        raise ValueError("Every example needs a next-token response target")
    token_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1),
                                 ignore_index=-100, reduction="none").reshape_as(target)
    result = token_loss.sum(-1) / counts
    if not torch.isfinite(result).all():
        raise FloatingPointError("Nonfinite response loss")
    return result


@contextmanager
def deterministic_measurement(model):
    """Disable dropout during scoring and restore every module's prior mode."""
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, mode in modes:
            module.training = mode


def per_example_gradients(model, examples, pad_token_id, parameter_names, max_bytes=256_000_000):
    """Small-problem FP64 CPU gradient matrix with an explicit parameter scope.

    Refuse large allocations; a projected/streaming adapter must be validated
    separately before scaling. No implicit selection of q/v or linear layers.
    """
    named = dict(model.named_parameters())
    if not parameter_names or len(set(parameter_names)) != len(parameter_names):
        raise ValueError("A nonempty unique parameter scope is required")
    if any(name not in named or not named[name].requires_grad for name in parameter_names):
        raise ValueError("Unknown or frozen selected parameter")
    params = [named[name] for name in parameter_names]
    size = sum(p.numel() for p in params)
    if len(examples) * size * 8 > max_bytes:
        raise MemoryError("Gradient matrix exceeds offline allocation budget; use a validated scalable adapter")
    rows = []
    with deterministic_measurement(model):
        for example in examples:
            batch = collate([example], pad_token_id, params[0].device)
            grads = torch.autograd.grad(per_example_nll(model, batch).sum(), params, allow_unused=False)
            row = torch.cat([grad.detach().reshape(-1).cpu().double() for grad in grads])
            if not torch.isfinite(row).all():
                raise FloatingPointError("Nonfinite per-example gradient")
            rows.append(row)
    if not rows:
        raise ValueError("Empty example list")
    return torch.stack(rows)


def gradient_controls(train_gradients, query_gradients, damping=1e-3):
    """Negative upweight-loss controls, all axes [train, query].

    Only the diagonal Fisher expression attempts inverse-curvature scaling;
    cosine scores have ranking units. These are not an implementation of LESS.
    """
    g, q = train_gradients.double(), query_gradients.double()
    if (g.ndim != 2 or q.ndim != 2 or min(g.shape) == 0 or len(q) == 0
        or g.shape[1] != q.shape[1] or damping <= 0 or not math.isfinite(damping)
        or not torch.isfinite(g).all() or not torch.isfinite(q).all()):
        raise ValueError("Invalid gradient matrices or damping")
    dot = g @ q.T
    norms = g.norm(dim=1)[:, None] * q.norm(dim=1)[None, :]
    return {"gradient_dot": -dot / len(g),
            "gradient_cosine": -torch.where(norms > 0, dot/norms.clamp_min(1e-300), 0.),
            "diagonal_fisher": -((g/(g.square().mean(0)+damping)) @ q.T) / len(g)}


def make_schedule(n, steps, batch_size, seed):
    if any(type(x) is not int or x < 1 for x in (n, steps, batch_size)):
        raise ValueError("Positive integer N, steps and batch size required")
    # Sampling stays fixed when a weight is set to zero; no retained-set resampling.
    return np.random.default_rng(seed).integers(0, n, size=(steps, batch_size)).tolist()


@dataclass(frozen=True)
class TrainingSettings:
    learning_rate: float = 1e-3
    optimizer: str = "adamw"
    weight_decay: float = 0.
    seed: int = 42
    pad_token_id: int = 0


def _cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(v) for v in value)
    return deepcopy(value)


def train_replay(model, examples, schedule, weights, settings, checkpoint_steps=(), resume=None):
    """Fixed-step weighted SFT with paired RNG and resumable optimizer state.

    Fresh arms require separately constructed identical initial model states.
    Resume explicitly implements a checkpoint-local intervention. Loss is
    mean(w_i * example_mean_NLL_i), not divided by batch weight mass. Weight
    decay, when enabled, is AdamW's decoupled decay, not a Hessian L2 term.
    """
    if (settings.optimizer not in {"sgd", "adamw"} or settings.learning_rate <= 0
        or settings.weight_decay < 0 or not math.isfinite(settings.learning_rate)
        or not math.isfinite(settings.weight_decay)):
        raise ValueError("Invalid optimizer configuration")
    weights = np.asarray(weights, dtype=np.float64)
    if (weights.shape != (len(examples),) or not np.isfinite(weights).all()
        or (weights < 0).any() or weights.sum() <= 0):
        raise ValueError("Invalid example weights")
    if not schedule or any(not batch or any(type(i) is not int or i < 0 or i >= len(examples)
                          for i in batch) for batch in schedule):
        raise ValueError("Invalid fixed training schedule")
    requested = set(checkpoint_steps) | {len(schedule)}
    if any(type(step) is not int or not 0 <= step <= len(schedule) for step in requested):
        raise ValueError("Invalid checkpoint step")
    context = canonical_hash({"settings": asdict(settings), "schedule": schedule,
        "examples": [{k: row[k].tolist() for k in ("input_ids", "labels")} for row in examples],
        "parameters": [(name, list(p.shape), str(p.dtype), p.requires_grad) for name, p in model.named_parameters()]})
    random.seed(settings.seed)
    np.random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(settings.seed)
    optimizer_class = torch.optim.AdamW if settings.optimizer == "adamw" else torch.optim.SGD
    optimizer = optimizer_class([p for p in model.parameters() if p.requires_grad],
                                lr=settings.learning_rate, weight_decay=settings.weight_decay)
    start, history, checkpoints = 0, [], {}
    if resume is not None:
        if resume["context_sha256"] != context:
            raise ValueError("Checkpoint objective, data, model scope or schedule differs")
        if type(resume["step"]) is not int or not 0 <= resume["step"] <= len(schedule):
            raise ValueError("Checkpoint step is outside the training schedule")
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        random.setstate(resume["python_rng"])
        np.random.set_state(resume["numpy_rng"])
        torch.set_rng_state(resume["torch_rng"])
        if resume["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(resume["cuda_rng"])
        start = resume["step"]
    def capture(step):
        return {"step": step, "context_sha256": context, "weights": weights.tolist(),
                "model": _cpu_tree(model.state_dict()), "optimizer": _cpu_tree(optimizer.state_dict()),
                "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state().clone(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    if start in requested:
        checkpoints[start] = capture(start)
    model.train()
    device = next(model.parameters()).device
    for step in range(start, len(schedule)):
        indices = schedule[step]
        batch = collate([examples[i] for i in indices], settings.pad_token_id, device)
        optimizer.zero_grad(set_to_none=True)
        per_row = per_example_nll(model, batch)
        scale = torch.as_tensor(weights[indices], dtype=per_row.dtype, device=device)
        loss = (per_row * scale).mean()
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError("Nonfinite training gradient")
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError("Nonfinite parameter after optimizer update")
        history.append({"step": step+1, "weighted_loss": float(loss.detach()),
                        "sampled_weight_mass": float(scale.sum())})
        if step+1 in requested:
            checkpoints[step+1] = capture(step+1)
    return {"history": history, "checkpoints": checkpoints, "context_sha256": context}


def sgd_weight_jacobian(initial, train_loss, query_measurement, schedule, n_train, learning_rate):
    """Exact differentiation through a SMALL deterministic SGD trajectory.

    Callables receive a parameter tensor and return per-example losses or
    query measurements. No clipping, momentum or Adam is implied. This is a
    numerical reference, not a reproduction of MAGIC or a finite-deletion oracle.
    """
    if (initial.numel() > 10000 or not schedule or len(schedule) > 256 or n_train < 1
        or learning_rate <= 0 or not math.isfinite(learning_rate)):
        raise ValueError("Invalid or oversized unrolled reference")
    weights = torch.ones(n_train, dtype=torch.float64, requires_grad=True)
    theta = initial.detach().cpu().double().requires_grad_(True)
    for indices in schedule:
        if not indices or any(type(i) is not int or i < 0 or i >= n_train for i in indices):
            raise ValueError("Invalid schedule indices")
        per_row = train_loss(theta)
        if per_row.shape != (n_train,):
            raise ValueError("Train loss must return one value per original example")
        loss = (per_row[indices] * weights[indices]).mean()
        theta = theta - learning_rate * torch.autograd.grad(loss, theta, create_graph=True)[0]
    queries = query_measurement(theta)
    if queries.ndim != 1 or not len(queries):
        raise ValueError("Query measurement must return a nonempty vector")
    rows = [torch.autograd.grad(value, weights, retain_graph=True)[0] for value in queries]
    scores = torch.stack(rows, dim=1).detach()
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Nonfinite unrolled derivative")
    return scores
