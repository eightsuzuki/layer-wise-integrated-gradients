"""BERT の ATT IG を複数層まとめて呼んでも、各層がその層の入力 hidden[l] の上で計算されることを固定する。

2026-12-06 に見つかった欠陥（results/nn_z2z_convergence_2026-12/composed/README.md §1.2）:
`compute_attention_ig_global_analysis_multi_layer(_multi_token)` は「最初のレイヤーで埋め込みを
抽出（全レイヤーで同じ入力を使用）」として hidden[layer_indices[0]] を 1 つだけ取り、全層の IG に
渡していた。5532cc45（08-25）で ATT^(l) だけを微分する（input_is_layer_hidden=True）ようにしたとき、
入力を層ごとに取り直す変更が入らなかったため、層 1 以降は「hidden[0] に層 l の attention を当てた値」
になっていた。層 0 だけは正しく、ほかの層ももっともらしい数値を出す。

既知解テスト:
1. 層を束ねた呼び出しの結果が、1 層ずつ（layer_indices=[l]）呼んだ結果と一致する。
2. 束ねた呼び出しの列和が、その層の入力 hidden[l] の上の Δ（= g(1) - g(0)）に一致する（完全性）。
   hidden[0] の上で計算していれば、層 l≥1 で hidden[l] の Δ と一致しない。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytest.importorskip("captum")

SENTENCE = "the quick brown fox jumps over the lazy dog .".split()
LAYERS = [0, 2, 5]
TOKENS = [1, 4]
HEAD = 0


@pytest.fixture(autouse=True)
def _no_compile(monkeypatch):
    # torch.compile はテストでは時間がかかるだけで結果は同じ
    monkeypatch.setenv("PTB_USE_TORCH_COMPILE", "false")


@pytest.fixture(scope="module")
def bert():
    from transformers import BertModel, BertTokenizerFast

    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    model = BertModel.from_pretrained("bert-base-uncased").eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    enc = tok(SENTENCE, is_split_into_words=True, return_tensors="pt").to(device)
    with torch.no_grad():
        hs = model(**enc, output_hidden_states=True).hidden_states
    inputs = {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "token_type_ids": enc.get("token_type_ids"),
    }
    return model, inputs, hs


def _run_multi_layer(model, inputs, hs, layers, token, baseline, steps, cached):
    from utils.calculations.ig.attention.attention_ig import (
        compute_attention_ig_global_analysis_multi_layer as run,
    )

    out = run(
        bert_model=model, inputs=inputs, layer_indices=layers,
        target_token_idx=token, target_head_idx=HEAD, num_steps=steps,
        cached_hidden_states=hs if cached else None,
        baseline_method=baseline, input_type="z", use_direct_computation=False,
    )
    return {l: np.asarray(out[l]["ig_values"], dtype=np.float64) for l in layers}


def _run_multi_token(model, inputs, hs, layers, tokens, baseline, steps, cached):
    from utils.calculations.ig.attention.attention_ig import (
        compute_attention_ig_global_analysis_multi_layer_multi_token as run,
    )

    out = run(
        bert_model=model, inputs=inputs, layer_indices=layers,
        target_token_indices=tokens, target_head_idx=HEAD, num_steps=steps,
        cached_hidden_states=hs if cached else None,
        baseline_method=baseline, input_type="z",
    )
    return {
        (l, t): np.asarray(out[l][t]["ig_values"], dtype=np.float64)
        for l in layers for t in tokens
    }


def _delta(model, hs, layer, token, baseline):
    """本文 Eq.~(ig-att) の g(1) - g(0)。入力はその層の入力 hidden[l]。"""
    nh = model.config.num_attention_heads
    hd = model.config.hidden_size // nh
    z = hs[layer].detach().float()
    attn = model.encoder.layer[layer].attention.self

    def head_out(x):
        c = attn(x)[0]
        return c.view(c.size(0), c.size(1), nh, hd)[:, token, HEAD, :]

    if baseline == "zero":
        base = torch.zeros_like(z)
    else:
        base = z.clone()
        base[:, :] = z[:, token : token + 1, :]
    with torch.no_grad():
        return float(torch.norm(head_out(z) - head_out(base), dim=-1))


def _rel_diff(a, b):
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-8))


@pytest.mark.parametrize("cached", [True, False])
@pytest.mark.parametrize("baseline", ["zero", "self_input_token"])
def test_multi_layer_matches_single_layer_calls(bert, baseline, cached):
    model, inputs, hs = bert
    token, steps = TOKENS[0], 16
    bundled = _run_multi_layer(model, inputs, hs, LAYERS, token, baseline, steps, cached)
    for l in LAYERS:
        single = _run_multi_layer(model, inputs, hs, [l], token, baseline, steps, cached)[l]
        assert _rel_diff(bundled[l], single) < 1e-4, (
            f"層 {l}: 層を束ねた呼び出しが 1 層ずつの呼び出しと一致しない"
            f"（相対差 {_rel_diff(bundled[l], single):.3g}）= 層 {l} の入力 hidden[{l}] を使っていない"
        )


@pytest.mark.parametrize("cached", [True, False])
@pytest.mark.parametrize("baseline", ["zero", "self_input_token"])
def test_multi_layer_multi_token_matches_single_layer_calls(bert, baseline, cached):
    model, inputs, hs = bert
    steps = 16
    bundled = _run_multi_token(model, inputs, hs, LAYERS, TOKENS, baseline, steps, cached)
    for l in LAYERS:
        single = _run_multi_token(model, inputs, hs, [l], TOKENS, baseline, steps, cached)
        for t in TOKENS:
            d = _rel_diff(bundled[(l, t)], single[(l, t)])
            assert d < 1e-4, (
                f"層 {l}・トークン {t}: 層を束ねた呼び出しが 1 層ずつの呼び出しと一致しない（相対差 {d:.3g}）"
            )


@pytest.mark.parametrize("baseline", ["zero", "self_input_token"])
def test_multi_layer_completeness_on_layer_input(bert, baseline):
    """束ねた呼び出しの列和が、その層の入力 hidden[l] 上の Δ に一致する。

    zero ベースラインは収束が遅い（128 steps で層 5・トークン 4 が rel err 0.025）ので steps を上げる。
    """
    model, inputs, hs = bert
    steps = 512 if baseline == "zero" else 128
    bundled = _run_multi_token(model, inputs, hs, LAYERS, TOKENS, baseline, steps, True)
    for l in LAYERS:
        for t in TOKENS:
            delta = _delta(model, hs, l, t, baseline)
            err = abs(bundled[(l, t)].sum() - delta) / max(abs(delta), 1e-8)
            assert err < 0.02, (
                f"層 {l}・トークン {t}: 完全性 rel err {err:.3g}（列和 {bundled[(l, t)].sum():.4g}, "
                f"hidden[{l}] 上の Δ {delta:.4g}）"
            )
