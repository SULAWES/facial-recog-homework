import pytest
import torch

from scripts.portrait_val.dpp import graph_latency as speed


def test_replay_guard_and_budget():
    with pytest.raises(ValueError, match="frozen"):
        speed.Replay(torch.nn.Linear(1, 1).eval())
    wrap = speed.Replay(torch.nn.Identity().eval())
    with pytest.raises(ValueError, match="CUDA"):
        wrap(torch.ones(1))
    with pytest.raises(ValueError, match="Unsupported call"):
        wrap(torch.ones(1), missing=False)
    expected = dict(adapted=2, attempted=4, expanded=False)
    record = dict(**expected, same_result=True, same_candidates=2, same_slot=True)
    assert speed.same(record, expected)
    for k, v in (("adapted", 4), ("attempted", 8), ("expanded", True),
                 ("same_result", False), ("same_candidates", 1), ("same_slot", False)):
        assert not speed.same(dict(record, **{k: v}), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs require GPU")
@torch.no_grad()
def test_graph_staging_updates_without_mutating_past_result():
    x = torch.arange(120, dtype=torch.float32, device="cuda").reshape(2, 4, 5, 3)
    x = x.permute(0, 3, 1, 2)
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 1), torch.nn.ReLU()).cuda()
    wrap = speed.Replay(model.eval().requires_grad_(False))
    first = wrap(x)
    saved = first.clone()
    wrap.locked = True
    assert torch.equal(wrap(x + 3), model(x + 3))
    assert torch.equal(saved, first) and torch.equal(first, model(x))
    with pytest.raises(ValueError, match="warm-up"):
        wrap(x.contiguous())
    with pytest.raises(ValueError, match="expanded"):
        wrap(x[:1].expand_as(x))
