# Copyright 2026 NXP
#
# License: LA_OPT_Online Code Hosting NXP_Software_License
# See the LICENSE for more details.
#
# NXP Proprietary. This software is owned or controlled by NXP and may only be used strictly
# in accordance with the applicable license terms. By expressly accepting
# such terms or by downloading, installing, activating and/or otherwise using
# the software, you are agreeing that you have read, and that you agree to
# comply with and are bound by, such license terms. If you do not agree to be
# bound by the applicable license terms, then you may not retain, install,
# activate or otherwise use the software.

"""LayerNorm -> RMSNorm conversion that makes a sub-graph QuaRot-compatible.

Background
----------
QuaRot / SpinQuant require RMSNorm-style normalisation because the rotation
matrices used to redistribute outliers commute with RMSNorm but not with
LayerNorm's centering step. Many VLM visual towers (CLIP-ViT, Qwen2/3-VL
ViT, Idefics, ...) still use LayerNorm. This module folds the LayerNorm
affine into the next linear and adds a (frozen) recentering linear after
the patch embedding so the residual stream's mean is removed once, in a
QuaRot-friendly way.

The math (per block, residual stream x):
    LayerNorm(x) = (x - mu) / sigma * gamma + beta
                 = RMSNorm(x - mu) * gamma + beta

Folding `gamma` and `beta` into the next Linear ``y = W (x_norm) + b`` gives
    W' = W diag(gamma),  b' = b + W beta
and we replace LayerNorm by RMSNorm. The centring (x - mu) cannot be folded
because it is non-linear in x ; instead we apply it once after the embedding
via a frozen ``(I - 11^T / d)`` matrix multiply, and recenter every output
projection (attention's ``out_proj``, MLP's ``down_proj``) so the residual
stream stays mean-zero throughout the block.

This module is a generalised version of the user-supplied
``lnorm_to_rnorm_generic.py`` script. The original assumed a few things that
do not hold for VLM visual towers; we relax them:

  * the conversion runs on an arbitrary ``target_module`` (e.g.
    ``model.visual``) rather than the top-level model.
  * the "final norm" lookup is data-driven (``final_norm_names``).
  * a trailing single-norm-then-linear pattern (e.g. Qwen3-VL's
    ``visual.merger.norm -> linear_fc1``) is fused in a separate pass.

The conversion is **mathematically exact** when affine LayerNorms appear in
the classic Pre-LN positions (norm -> attn / norm -> mlp) and the output
projections are recentered.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import torch
from torch import nn


# ---------------------------------------------------------------------------
# RMSNorm replacement (matches HF RMSNorm sign convention; the alpha/weight
# initialisation is taken from the original LayerNorm so the output stays
# numerically close before further training).
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """RMSNorm with a per-feature gain AND a zero-init bias.

    The bias is kept ONLY so the state_dict shape matches ``nn.LayerNorm``.
    The forward never reads it. On reload via ``from_pretrained``,
    HuggingFace re-instantiates the original architecture (which uses
    ``nn.LayerNorm`` for the visual tower) and fills it from this
    state_dict. Without a bias key here the reloaded LayerNorm gets a
    *random* bias -> catastrophic for accuracy (perplexity skyrockets).

    Math: with our recentering, the residual stream entering each norm
    is mean-zero. For mean-zero ``x``:
        LayerNorm(x | weight=1, bias=0) = (x - 0)/std(x) = x/rms(x)
    which equals our RMSNorm output. So on reload the model behaves
    correctly even though HF instantiates LayerNorm rather than RMSNorm.

    ``forward(x) = x * rsqrt(mean(x^2, dim=-1) + eps) * weight``
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))
        # State-dict alignment with nn.LayerNorm -> not used by our forward.
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D401
        # Compute in fp32 for numerical stability, return in input dtype.
        in_dtype = x.dtype
        x32 = x.float()
        rms = x32.pow(2).mean(dim=-1, keepdim=True)
        x_normed = x32 * torch.rsqrt(rms + self.eps)
        return (x_normed * self.weight.float()).to(in_dtype)


# ---------------------------------------------------------------------------
# Linear-level utilities
# ---------------------------------------------------------------------------


@torch.no_grad()
def fuse_affine_into_linear(
    linear: nn.Linear,
    gamma: torch.Tensor,
    beta: torch.Tensor,
) -> None:
    """Fold ``y = gamma * x + beta`` into ``linear`` so ``W' = W diag(gamma)``.

    The bias absorbs ``W @ beta``. Caller passes ``gamma`` / ``beta`` from a
    LayerNorm whose affine has already been read.

    Patch-merger compatibility
    --------------------------
    Some VLM patch mergers (e.g. Qwen3-VL ``visual.merger``) place a
    LayerNorm whose normalised dim ``d`` does not equal the next linear's
    ``in_features``: between norm and linear there is a concatenation of
    ``k`` spatial-neighbour tokens, so ``in_features = k * d``. The math
    still factorises cleanly -> every chunk of ``d`` in the concatenated
    input was produced by the same per-token affine ``(γ, β)`` -> so we tile
    ``γ`` and ``β`` ``k`` times before fusing:

        c_orig[i*d:(i+1)*d] = c[i*d:(i+1)*d] * γ + β        # element-wise
        =>  c_orig = c * tile(γ, k) + tile(β, k)
        =>  W' = W * tile(γ, k)[None, :]
            b' = b + W @ tile(β, k)

    Raises ``ValueError`` if ``in_features`` is not a multiple of ``d`` ->
    the caller is responsible for catching that and deciding whether to
    skip fusion or keep ``γ`` inside the new RMSNorm.
    """
    W = linear.weight.data
    in_features = W.shape[1]
    norm_dim = gamma.shape[-1]

    if in_features != norm_dim:
        if in_features % norm_dim != 0:
            raise ValueError(
                f"Cannot fuse LayerNorm(dim={norm_dim}) into Linear with "
                f"in_features={in_features}: dims are incompatible (not an "
                "integer multiple). This usually means a non-concat reshape "
                "lives between the norm and the linear."
            )
        factor = in_features // norm_dim
        gamma = gamma.repeat(factor)
        beta = beta.repeat(factor)

    bias_exists = linear.bias is not None
    b = (
        linear.bias.data
        if bias_exists
        else torch.zeros(W.size(0), device=W.device, dtype=W.dtype)
    )
    gamma = gamma.to(dtype=W.dtype, device=W.device)
    beta = beta.to(dtype=W.dtype, device=W.device)

    W_new = W * gamma.unsqueeze(0)  # equivalent to W @ diag(gamma) but cheaper
    b_new = b + W @ beta

    linear.weight.copy_(W_new)
    if bias_exists:
        linear.bias.copy_(b_new)
    else:
        linear.bias = nn.Parameter(b_new)


@torch.no_grad()
def recenter_out_proj(linear: nn.Linear) -> None:
    """Apply ``y <- (I - 11^T/d) y`` so the residual update is mean-zero.

    Equivalent to subtracting the per-feature mean of the linear's output.
    """
    W = linear.weight.data
    d_out = W.size(0)
    mean_row = W.mean(dim=0, keepdim=True)
    W_hat = W - mean_row
    linear.weight.copy_(W_hat)
    if linear.bias is not None:
        b = linear.bias.data
        linear.bias.copy_(b - b.mean())


def _mean_subtract_matrix(d: int, device, dtype) -> torch.Tensor:
    return torch.eye(d, device=device, dtype=dtype) - torch.full(
        (d, d), 1.0 / d, device=device, dtype=dtype
    )


def _attach_recenter_after(parent: nn.Module, name: str, dim: int) -> nn.Module:
    """Replace ``parent.name`` with a ``Sequential(original, Linear(I - 11^T/d))``."""
    original = getattr(parent, name)
    device = next(original.parameters()).device
    dtype = next(original.parameters()).dtype

    recenter = nn.Linear(dim, dim, bias=False)
    recenter.weight.data = _mean_subtract_matrix(dim, device=device, dtype=dtype)
    recenter.weight.requires_grad = False

    wrapped = nn.Sequential(original, recenter)
    setattr(parent, name, wrapped)
    return wrapped


# ---------------------------------------------------------------------------
# Submodule lookup helpers (generic but with VLM-friendly fallbacks)
# ---------------------------------------------------------------------------


_DEFAULT_QKV_PATTERNS: tuple[str, ...] = (
    "qkv",
    "q_proj",
    "k_proj",
    "v_proj",
    "query",
    "key",
    "value",
    "to_q",
    "to_k",
    "to_v",
)
_DEFAULT_UP_PROJ_PATTERNS: tuple[str, ...] = (
    "fc1",
    "linear_fc1",
    "dense",
    "up_proj",
    "gate_proj",
    "w1",
    "c_fc",
)
_DEFAULT_DOWN_PROJ_PATTERNS: tuple[str, ...] = (
    "fc2",
    "linear_fc2",
    "down_proj",
    "w2",
    "c_proj",
    "dense2",
)
_DEFAULT_OUT_PROJ_PATTERNS: tuple[str, ...] = (
    "proj",
    "o_proj",
    "out_proj",
    "dense",
    "c_proj",
)
_DEFAULT_INPUT_PROJ_EXCLUSIONS: tuple[str, ...] = (
    "qkv",
    "q_proj",
    "k_proj",
    "v_proj",
    "query",
    "key",
    "value",
    "up_proj",
    "gate_proj",
    "to_q",
    "to_k",
    "to_v",
)


def _find_linears_matching(
    parent: nn.Module, patterns: Sequence[str]
) -> list[tuple[str, nn.Linear]]:
    matches: list[tuple[str, nn.Linear]] = []
    for name, module in parent.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        lname = name.lower()
        if any(p in lname for p in patterns):
            matches.append((name, module))
    return matches


def _find_attention_projections(parent: nn.Module) -> list[tuple[str, nn.Linear]]:
    return _find_linears_matching(parent, _DEFAULT_QKV_PATTERNS)


def _fusion_compatible(linear: nn.Linear, norm_dim: int) -> bool:
    """Return True iff ``fuse_affine_into_linear`` will succeed on this pair.

    The fusion supports either a direct (norm_dim == in_features) match or a
    patch-merger-style concat (in_features is an integer multiple of norm_dim).
    """
    in_features = linear.weight.shape[1]
    return in_features == norm_dim or in_features % norm_dim == 0


def _find_mlp_up_projections(parent: nn.Module) -> list[tuple[str, nn.Linear]]:
    # Restrict the search to a child named like an MLP block where possible.
    for mlp_name in ("mlp", "ffn", "feed_forward", "intermediate"):
        if hasattr(parent, mlp_name):
            mlp = getattr(parent, mlp_name)
            matches = _find_linears_matching(mlp, _DEFAULT_UP_PROJ_PATTERNS)
            if matches:
                return [(f"{mlp_name}.{n}", m) for n, m in matches]
            # Fall back to first Linear inside the mlp.
            for n, m in mlp.named_modules():
                if isinstance(m, nn.Linear):
                    return [(f"{mlp_name}.{n}", m)]
    # No mlp child: search shallow children, exclude attention.
    candidates: list[tuple[str, nn.Linear]] = []
    for n, m in parent.named_children():
        if not isinstance(m, nn.Linear):
            continue
        if any(p in n.lower() for p in _DEFAULT_INPUT_PROJ_EXCLUSIONS):
            continue
        candidates.append((n, m))
    return candidates[:1]


# ---------------------------------------------------------------------------
# Top-level conversion
# ---------------------------------------------------------------------------


@dataclass
class LnToRmsConfig:
    """Knobs for the LayerNorm -> RMSNorm conversion."""

    target_submodule: Optional[str] = None
    """Dot-path of the submodule to convert (e.g. ``"visual"``). ``None`` means
    the entire model. For Qwen3-VL set this to ``"visual"`` so the language
    decoder (which is already RMSNorm) is left alone."""

    eps: float = 1e-6
    recenter_out_proj: bool = True
    recenter_embeddings: bool = True
    target_patterns: Optional[Sequence[str]] = None
    """Optional restriction: only convert LayerNorms whose dotted name contains
    one of these substrings. ``None`` converts every LayerNorm in the target."""

    extra_linears_for_final_norm: tuple[str, ...] = ()
    """For each name listed, the LayerNorm's affine (gamma, beta) is fused into
    that linear when it appears as a "final" norm with no obvious next linear
    detected automatically. Use this for trailing norms like
    ``visual.merger.norm`` whose successor (``linear_fc1``) is found
    deterministically via this list."""

    embedding_attr_candidates: tuple[str, ...] = (
        "patch_embed",            # Conv-based patch embedders (ViT, Qwen-VL)
        "patch_embeddings",
        "embeddings",
        "embedding",
        "token_embedding",
        "embed_tokens",
        "tok_embeddings",
        "pos_embed",
        "position_embeddings",
    )

    skip_final_norm: bool = False
    verbose: bool = True

    recenter_first_block_input: bool = False
    """If True, register a forward_pre_hook on the first transformer block of
    the target subgraph that subtracts the per-token mean of the input.

    Default ``False`` because the same effect is now achieved durably by
    baking recentering into the upstream embedding/patch_embed weights (see
    ``_bake_recenter_into_embedding``). Forward hooks are NOT serialised by
    ``save_pretrained``, so a pipeline that saves and reloads the converted
    model loses the hook silently -> exactly the failure mode that produced
    perplexity 40M after reload.

    Set to ``True`` only when the upstream embedding stack is exotic enough
    that the weight-baking heuristics can't catch it, AND you're keeping
    the converted model in memory (no save/load). The hook will be a no-op
    on a reloaded model."""

    first_block_module_paths: tuple[str, ...] = (
        "blocks.0",
        "layers.0",
        "layer.0",
        "encoder.layer.0",
        "encoder.layers.0",
    )
    """Dotted paths (under the target subgraph) tried in order to locate
    the first transformer block for the forward-pre-hook. The first one that
    resolves is used."""


def _resolve_target(model: nn.Module, dotted: Optional[str]) -> nn.Module:
    """Resolve a dotted submodule path, with HF wrapper-aware fallback.

    Most HF VLMs follow ``XxxForConditionalGeneration -> .model -> .visual``,
    so ``"visual"`` should resolve to ``model.model.visual`` automatically.
    We try the literal path first, then prepend each common wrapper attribute
    (``model``, ``base_model``, ``transformer``) and try again. Raises a
    helpful error listing the top-level children if no match is found.
    """
    if not dotted:
        return model

    def _walk(root: nn.Module, parts: list[str]) -> Optional[nn.Module]:
        obj = root
        for part in parts:
            if not hasattr(obj, part):
                return None
            obj = getattr(obj, part)
        return obj

    parts = dotted.split(".")
    candidates: list[list[str]] = [parts]
    for wrapper in ("model", "base_model", "transformer"):
        if not parts or parts[0] != wrapper:
            candidates.append([wrapper, *parts])

    for cand in candidates:
        resolved = _walk(model, cand)
        if resolved is not None:
            return resolved

    available = list(dict(model.named_children()).keys())
    raise AttributeError(
        f"Could not resolve target submodule '{dotted}' on "
        f"{type(model).__name__}. Top-level children: {available}. "
        f"Tried paths: {[ '.'.join(c) for c in candidates ]}."
    )


def _is_pre_attention(parent: nn.Module) -> bool:
    """Heuristic: is this parent likely an attention block?"""
    for attr in ("attn", "self_attn", "attention", "self_attention"):
        if hasattr(parent, attr):
            return True
    return False


def _resolve_parent(root: nn.Module, dotted_name: str) -> tuple[nn.Module, str]:
    """Return (parent_module, attr_name) for a fully-qualified dotted path."""
    parts = dotted_name.split(".")
    if len(parts) == 1:
        return root, parts[0]
    parent = root
    for part in parts[:-1]:
        if part.isdigit():
            parent = parent[int(part)]
        else:
            parent = getattr(parent, part)
    return parent, parts[-1]


@dataclass
class _NormSite:
    full_name: str
    module: nn.LayerNorm
    parent: nn.Module
    attr_name: str
    block_path: str  # parent dotted-path used for fusion stage tracking


def _collect_layernorms(root: nn.Module, base_path: str, patterns: Optional[Sequence[str]]) -> list[_NormSite]:
    sites: list[_NormSite] = []
    for name, module in root.named_modules():
        if not isinstance(module, nn.LayerNorm):
            continue
        if patterns and not any(p in name for p in patterns):
            continue
        parent, attr = _resolve_parent(root, name)
        full_name = f"{base_path}.{name}" if base_path else name
        block_path = ".".join(name.split(".")[:-1])
        sites.append(_NormSite(full_name, module, parent, attr, block_path))
    return sites


@torch.no_grad()
def convert_layernorm_to_rmsnorm(
    model: nn.Module,
    config: LnToRmsConfig | None = None,
    *,
    log_fn=print,
) -> nn.Module:
    """Convert every LayerNorm under ``config.target_submodule`` to RMSNorm.

    Returns the original ``model`` (modified in place) so the caller can chain
    other conversions.
    """
    cfg = config or LnToRmsConfig()
    target = _resolve_target(model, cfg.target_submodule)
    base = cfg.target_submodule or ""
    if cfg.verbose:
        log_fn(f"ln_to_rms: converting LayerNorms under '{base or '<root>'}'")

    sites = _collect_layernorms(target, base, cfg.target_patterns)
    if cfg.verbose:
        log_fn(f"ln_to_rms: found {len(sites)} LayerNorm modules to process")

    # Track per-block fusion stage so the second norm of a pre-LN block goes to
    # MLP and the first goes to attention.
    block_stage: dict[str, str] = {}
    converted: list[str] = []
    deferred_final: list[_NormSite] = []

    for site in sites:
        block = site.block_path
        if not block:
            # Top-level norm (e.g. visual.norm). Handle in the "final" pass.
            deferred_final.append(site)
            continue

        # Decide whether this is the pre-attention or pre-mlp norm.
        prev_stage = block_stage.get(block)
        if prev_stage is None:
            stage = "attention" if _is_pre_attention(site.parent) else "mlp"
        elif prev_stage == "attention":
            stage = "mlp"
        else:
            stage = "mlp"
        block_stage[block] = stage

        gamma, beta = _read_affine(site.module)
        dim = _norm_dim(site.module)

        # Replace LN with RMS in place. Default to copying γ INTO the
        # RMSNorm weight so γ is never lost. If we successfully fold γ into
        # the next linear(s) below, we reset weight to 1 so γ lives only
        # in the linear (matching the original-script semantics).
        new_norm = RMSNorm(dim, eps=site.module.eps).to(
            device=gamma.device, dtype=gamma.dtype
        )
        new_norm.weight.data.copy_(gamma)
        setattr(site.parent, site.attr_name, new_norm)

        if stage == "attention":
            next_linears = _find_attention_projections(site.parent)
        else:
            next_linears = _find_mlp_up_projections(site.parent)

        if not next_linears:
            if cfg.verbose:
                log_fn(
                    f"ln_to_rms:   {site.full_name} -> RMSNorm (no next linear "
                    f"found; γ preserved in RMSNorm.weight, β dropped)"
                )
        else:
            # Dry-run dim check: only fuse if ALL candidates are compatible,
            # otherwise we'd partially apply γ and break the math.
            all_compatible = all(_fusion_compatible(l, dim) for _, l in next_linears)
            if all_compatible:
                for lname, linear in next_linears:
                    fuse_affine_into_linear(linear, gamma, beta)
                # γ now lives in the linear; reset RMSNorm to identity-affine.
                new_norm.weight.data.fill_(1.0)
                if cfg.verbose:
                    log_fn(
                        f"ln_to_rms:   {site.full_name} -> RMSNorm; gamma/beta "
                        f"fused into {[n for n, _ in next_linears]}"
                    )
            else:
                if cfg.verbose:
                    shapes = [
                        f"{n}(in={l.weight.shape[1]})" for n, l in next_linears
                    ]
                    log_fn(
                        f"ln_to_rms:   {site.full_name} -> RMSNorm; dim "
                        f"mismatch with successors {shapes} vs norm_dim={dim}. "
                        f"γ kept in RMSNorm.weight, β dropped."
                    )
        converted.append(site.full_name)

    # Handle "final" trailing norms (no obvious successor inside the same parent).
    for site in deferred_final:
        if cfg.skip_final_norm:
            continue
        gamma, beta = _read_affine(site.module)
        dim = _norm_dim(site.module)
        new_norm = RMSNorm(dim, eps=site.module.eps).to(
            device=gamma.device, dtype=gamma.dtype
        )
        # γ preserved in RMSNorm.weight as the safe default.
        new_norm.weight.data.copy_(gamma)
        setattr(site.parent, site.attr_name, new_norm)

        # Resolve every explicit successor from config and check dim compatibility.
        candidate_linears: list[tuple[str, nn.Linear]] = []
        for cand in cfg.extra_linears_for_final_norm:
            try:
                parent, attr = _resolve_parent(model, cand)
                linear = getattr(parent, attr)
            except (AttributeError, KeyError, IndexError):
                continue
            if isinstance(linear, nn.Linear):
                candidate_linears.append((cand, linear))

        if candidate_linears and all(
            _fusion_compatible(l, dim) for _, l in candidate_linears
        ):
            for cand, linear in candidate_linears:
                fuse_affine_into_linear(linear, gamma, beta)
            new_norm.weight.data.fill_(1.0)
            if cfg.verbose:
                log_fn(
                    f"ln_to_rms:   final norm {site.full_name} -> RMSNorm; "
                    f"affine fused into {[c for c, _ in candidate_linears]}"
                )
        else:
            if cfg.verbose:
                if not candidate_linears:
                    why = "no successors listed in extra_linears_for_final_norm"
                else:
                    shapes = [
                        f"{c}(in={l.weight.shape[1]})" for c, l in candidate_linears
                    ]
                    why = f"dim mismatch with successors {shapes} vs norm_dim={dim}"
                log_fn(
                    f"ln_to_rms:   final norm {site.full_name} -> RMSNorm; "
                    f"γ kept in RMSNorm.weight, β dropped ({why})"
                )
        converted.append(site.full_name)

    if cfg.recenter_out_proj:
        n_recentered = _recenter_output_projections(target, cfg.verbose, log_fn)
        if cfg.verbose:
            log_fn(f"ln_to_rms: recentered {n_recentered} output projections")

    if cfg.recenter_embeddings:
        n_emb = _attach_recenter_to_embeddings(target, cfg.embedding_attr_candidates, cfg.verbose, log_fn)
        if cfg.verbose:
            log_fn(f"ln_to_rms: attached recenter layer to {n_emb} embedding modules")

    if cfg.recenter_first_block_input:
        ok = _attach_recenter_first_block(
            target, cfg.first_block_module_paths, cfg.verbose, log_fn
        )
        if cfg.verbose and ok:
            log_fn(
                "ln_to_rms: first-block recenter hook in place -> residual "
                "stream is now guaranteed mean-zero entering the block stack"
            )

    if cfg.verbose:
        log_fn(f"ln_to_rms: done. {len(converted)} LayerNorm modules replaced")

    return model


def _read_affine(ln: nn.LayerNorm) -> tuple[torch.Tensor, torch.Tensor]:
    if ln.elementwise_affine and ln.weight is not None:
        gamma = ln.weight.data.detach().clone()
    else:
        # No affine: treat as gamma=1, beta=0.
        dim = _norm_dim(ln)
        gamma = torch.ones(dim, dtype=torch.float32)
    if ln.elementwise_affine and ln.bias is not None:
        beta = ln.bias.data.detach().clone()
    else:
        beta = torch.zeros_like(gamma)
    return gamma, beta


def _norm_dim(ln: nn.LayerNorm) -> int:
    shape = ln.normalized_shape
    return shape[0] if isinstance(shape, tuple) else int(shape)


def _recenter_output_projections(target: nn.Module, verbose: bool, log_fn) -> int:
    n = 0
    for name, module in target.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        lname = name.lower()
        # Match attention out_proj and MLP down_proj.
        is_out_proj = any(p in lname for p in _DEFAULT_OUT_PROJ_PATTERNS) or any(
            p in lname for p in _DEFAULT_DOWN_PROJ_PATTERNS
        )
        in_attn_or_mlp = any(
            scope in lname for scope in ("attn", "attention", "mlp", "ffn", "feed_forward")
        )
        is_input_proj = any(p in lname for p in _DEFAULT_INPUT_PROJ_EXCLUSIONS)
        if is_out_proj and in_attn_or_mlp and not is_input_proj:
            recenter_out_proj(module)
            n += 1
            if verbose:
                log_fn(f"ln_to_rms:   recentered output proj: {name}")
    return n


def _module_contains_conv(module: nn.Module) -> bool:
    """True if ``module`` or any descendant is a Conv1d/Conv2d/Conv3d.

    We skip such "embedding" modules in the wrap-with-Sequential code path
    because their output is not in last-dim-channels layout, so the
    ``(I - 11ᵀ/d)`` linear would silently recenter the wrong axis. Conv-based
    patch embedders (Qwen3-VL, CLIP-ViT, etc.) are handled instead by the
    first-block-input forward-pre-hook (see ``_attach_recenter_first_block``).
    """
    for m in module.modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            return True
    return False


@torch.no_grad()
def _bake_recenter_into_embedding(module: nn.Module) -> bool:
    """Modify ``module``'s weights so its output is mean-zero across features.

    Works for two embedding shapes:

    * ``nn.Embedding(N, d)``: subtract the per-row mean of ``weight``. The
      gathered row is then mean-zero across the feature axis.

    * ``nn.Conv1d / nn.Conv2d / nn.Conv3d``: subtract the cross-output-
      channel mean from the weight and bias. Each spatial output position
      then has zero feature mean. This is the same compensation as
      ``recenter_out_proj``, applied to the conv's output channels.

    Returns True if a recognised type was modified, False otherwise.

    Important: this is a *weight* modification, not a structural change.
    The state_dict shape is unchanged, so save/load via HF auto-classes
    round-trips cleanly.
    """
    if isinstance(module, nn.Embedding):
        w = module.weight.data
        module.weight.data = w - w.mean(dim=-1, keepdim=True)
        return True

    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        w = module.weight.data
        # mean over dim=0 (c_out), keeping shape (1, c_in, *kernel).
        module.weight.data = w - w.mean(dim=0, keepdim=True)
        if module.bias is not None:
            b = module.bias.data
            module.bias.data = b - b.mean()
        return True

    return False


def _attach_recenter_to_embeddings(
    target: nn.Module,
    candidates: Iterable[str],
    verbose: bool,
    log_fn,
) -> int:
    """Bake recentering into every recognised embedding-like module.

    Previously this wrapped each embedding with an ``nn.Sequential(original,
    recenter_linear)``, which changed the module graph and broke save/load
    round-trips (the wrapped state_dict keys were ``embed.0.weight`` instead
    of ``embed.weight``, so HF's ``from_pretrained`` saw them as UNEXPECTED
    and the original key as MISSING -> re-initialising the embedding to
    random values on reload).

    The new implementation modifies weights *in place* so the state_dict
    structure is preserved. Embeddings whose output naturally lives in the
    feature dimension (``nn.Embedding``) get a per-row mean subtraction.
    Conv-based patch embedders get a cross-output-channel mean subtraction
    that makes the conv output mean-zero per spatial position -> replacing
    the old forward-pre-hook on the first transformer block.
    """
    n = 0
    seen: set[int] = set()
    candidates_set = set(candidates)
    for name, module in target.named_modules():
        if id(module) in seen:
            continue
        attr_name = name.rsplit(".", 1)[-1] if name else ""
        if attr_name not in candidates_set:
            continue

        recentered_here: list[str] = []
        baked_ids: set[int] = set()
        for sub_name, sub_module in module.named_modules():
            if id(sub_module) in baked_ids:
                continue
            if _bake_recenter_into_embedding(sub_module):
                baked_ids.add(id(sub_module))
                sub_full = f"{name}.{sub_name}" if sub_name else name
                recentered_here.append(sub_full)

        if recentered_here:
            seen.add(id(module))
            n += 1
            if verbose:
                for sn in recentered_here:
                    log_fn(f"ln_to_rms:   baked recenter into embedding weight: {sn}")
    return n


def _ln_to_rms_first_block_recenter_hook(_mod, args, kwargs):  # noqa: ANN001
    """Forward-pre-hook installed on the first transformer block.

    Subtracts the per-token feature mean from the (first positional) input.
    This guarantees the residual stream is mean-zero entering the block
    stack -> required so that the LN -> RMS substitution stays exact even
    when the upstream embeddings (Conv patch embed + pos_embed, etc.) are
    not individually centred.

    Defined at module level (not as a closure) so the model containing the
    hook remains picklable for pipeline checkpointing.
    """
    if not args:
        return None
    x = args[0]
    if isinstance(x, torch.Tensor) and x.dim() >= 2:
        x = x - x.mean(dim=-1, keepdim=True)
        return ((x, *args[1:]), kwargs)
    return None


def _attach_recenter_first_block(
    target: nn.Module,
    candidate_paths: Iterable[str],
    verbose: bool,
    log_fn,
) -> bool:
    """Register a forward-pre-hook on the first transformer block that
    subtracts the per-token mean of the (first positional) hidden-state input.

    This is the robust way to ensure the residual stream entering the block
    stack is mean-zero, regardless of how the upstream embeddings are
    constructed (Conv patch embed + pos_embed sum, multiple embedding heads
    summed, …). The hook subtracts mean along the last dimension, which is
    the feature dimension for HF transformer blocks.

    Returns True if a block was found and hooked.
    """
    block = None
    matched_path = None
    for path in candidate_paths:
        try:
            obj = target
            for part in path.split("."):
                if part.isdigit():
                    obj = obj[int(part)]
                else:
                    obj = getattr(obj, part)
            block = obj
            matched_path = path
            break
        except (AttributeError, IndexError, KeyError, TypeError):
            continue

    if block is None:
        if verbose:
            log_fn(
                f"ln_to_rms:   first-block recenter hook NOT attached "
                f"(no block found at any of: {list(candidate_paths)})"
            )
        return False

    # Use the module-level (picklable) hook so the model can be checkpointed
    # by the pipeline. A closure here would break pickle.dump.
    block.register_forward_pre_hook(
        _ln_to_rms_first_block_recenter_hook, with_kwargs=True
    )
    if verbose:
        log_fn(
            f"ln_to_rms:   attached first-block recenter hook on '{matched_path}'"
        )
    return True


def _infer_embedding_dim(module: nn.Module) -> Optional[int]:
    if hasattr(module, "embedding_dim"):
        try:
            return int(module.embedding_dim)
        except Exception:  # noqa: BLE001
            pass
    weight = getattr(module, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.ndim >= 1:
        return int(weight.shape[-1])
    return None


__all__ = [
    "RMSNorm",
    "LnToRmsConfig",
    "convert_layernorm_to_rmsnorm",
    "fuse_affine_into_linear",
    "recenter_out_proj",
]
