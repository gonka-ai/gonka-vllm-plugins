"""``PoCRunnerBridge`` on vLLM's V2 model runner.

The V2 runner has no ``input_batch`` and no ``cudagraph_dispatcher``. It passes
the batch's request ids in, and carries the ``poc_graphs`` flag itself.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")  # the bridge imports vllm.distributed
import torch  # noqa: E402

from gonka_poc.mixed import bridge as bridge_mod  # noqa: E402
from gonka_poc.mixed.bridge import PoCRunnerBridge  # noqa: E402

SEQ_LEN = 16


def _new(req_id, nonce=None):
    params = None if nonce is None else SimpleNamespace(
        nonce=nonce, max_tokens=8, seq_len=SEQ_LEN, enforced_k_steps=None)
    return SimpleNamespace(req_id=req_id, poc_params=params, num_computed_tokens=0)


def _step(new=(), cached=(), finished=()):
    return SimpleNamespace(
        scheduled_new_reqs=list(new),
        finished_req_ids=set(finished),
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[rid for rid, _ in cached],
            num_computed_tokens=[n for _, n in cached]))


def _loaded_bridge(monkeypatch, enable_prompt_embeds=False, **runner_attrs):
    monkeypatch.setattr(
        "vllm.distributed.get_pp_group", lambda: SimpleNamespace(is_first_rank=True))
    native = SimpleNamespace(
        active=False, fused=False, embed_wrapper=object(),
        set_mask=lambda mask: None, set_embeds=lambda embeds: None)
    monkeypatch.setattr(
        "gonka_poc.mixed.native.attach_native_poc", lambda *a, **k: native)
    monkeypatch.setattr(bridge_mod.fused, "enabled", lambda: False)
    runner = SimpleNamespace(**{
        "model_config": SimpleNamespace(
            get_hidden_size=lambda: 4, is_encoder_decoder=False,
            enable_prompt_embeds=enable_prompt_embeds),
        "max_num_tokens": 32, "device": "cpu", "dtype": torch.float32,
        "supports_mm_inputs": False, **runner_attrs})
    bridge = PoCRunnerBridge(runner)
    bridge.load(SimpleNamespace(model=SimpleNamespace(layers=[])))
    return bridge


def test_poc_row_indices_follow_the_batch_order(monkeypatch):
    monkeypatch.setattr(
        bridge_mod.mixed_decode, "setup_decode_poc", lambda runner, reqs: True)
    bridge = PoCRunnerBridge(SimpleNamespace())
    assert bridge.poc_row_indices(["c", "p"]) == []

    assert bridge.pre_step(_step(new=[_new("p", nonce=3), _new("c"), _new("q", nonce=1)]))
    assert bridge.poc_row_indices(["c", "p", "q"]) == [1, 2]
    assert bridge.poc_row_indices(["q", "c", "p"]) == [0, 2]

    assert bridge.pre_step(_step(cached=[("p", SEQ_LEN)], finished=["q"]))
    assert bridge.poc_row_indices(["p"]) == [0]
    assert not bridge.pre_step(_step(cached=[("c", 5)], finished=["p"]))
    assert bridge.poc_row_indices(["c"]) == []


@pytest.mark.parametrize("poc_graphs", [False, True])
def test_gating_flag_comes_from_the_runner_or_its_dispatcher(monkeypatch, poc_graphs):
    v2 = _loaded_bridge(monkeypatch, poc_graphs=poc_graphs)
    v1 = _loaded_bridge(
        monkeypatch, cudagraph_dispatcher=SimpleNamespace(poc_graphs=poc_graphs))
    for bridge in (v1, v2):
        assert bridge.gated is poc_graphs
        bridge.set_active(True)
        assert bridge.native.active is poc_graphs


def _assert_chat_passes_and_poc_is_refused(monkeypatch, bridge):
    bridge.pre_forward(None, None, 0, batch_view=(1, ["c"]))  # chat step

    bridge._step = {"poc_req_ids": {"p"}}
    monkeypatch.setattr(
        bridge_mod.mixed_decode, "build_unified_mixed_batch_inputs",
        lambda *a, **k: (torch.zeros(1, 4), None, torch.ones(1), None))
    with pytest.raises(RuntimeError, match="VLLM_USE_V2_MODEL_RUNNER=0"):
        bridge.pre_forward(None, None, 1, batch_view=(1, ["p"]))


def test_v2_multimodal_model_loads_and_refuses_poc_rows(monkeypatch):
    bridge = _loaded_bridge(monkeypatch, supports_mm_inputs=True, poc_graphs=True)
    _assert_chat_passes_and_poc_is_refused(monkeypatch, bridge)


def test_v2_prompt_embeds_model_loads_and_refuses_poc_rows(monkeypatch):
    bridge = _loaded_bridge(monkeypatch, enable_prompt_embeds=True, poc_graphs=True)
    _assert_chat_passes_and_poc_is_refused(monkeypatch, bridge)


def test_v2_injects_poc_rows_into_passed_inputs_embeds(monkeypatch):
    bridge = _loaded_bridge(monkeypatch, supports_mm_inputs=True, poc_graphs=True)
    bridge.native.embed_wrapper = SimpleNamespace(inject=lambda buf: buf + 1)
    monkeypatch.setattr(
        bridge_mod.mixed_decode, "setup_decode_poc", lambda runner, reqs: True)
    monkeypatch.setattr(
        bridge_mod.mixed_decode, "build_unified_mixed_batch_inputs",
        lambda *a, **k: (torch.zeros(2, 4), None, torch.ones(2), None))
    assert bridge.pre_step(_step(new=[_new("p", nonce=7)])) is True
    buf = torch.zeros(3, 4)
    bridge.pre_forward(None, None, 2, batch_view=(1, ["p"]), inputs_embeds=buf)
    assert buf[:2].eq(1).all() and buf[2].eq(0).all()
