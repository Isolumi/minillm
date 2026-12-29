import pytest
import torch

from minillm.attention import attend, sdpa
from minillm.kv_cache import ContiguousKVCache


def test_cached_single_query_sees_every_prior_key():
    cache = ContiguousKVCache(3, 1, 8, device=torch.device("cpu"), dtype=torch.float32)
    q = torch.zeros(1, 3, 4, 8)
    k = torch.zeros(1, 3, 1, 8)
    v = torch.arange(3.0).view(1, 3, 1, 1).expand_as(k)
    prompt = attend(q[:, :2], k[:, :2], v[:, :2], cache)
    last = attend(q[:, 2:], k[:, 2:], v[:, 2:], cache)
    torch.testing.assert_close(torch.cat((prompt, last), 1), sdpa(q, k, v, causal=True))
    torch.testing.assert_close(last, torch.ones_like(last))
    with pytest.raises(ValueError):
        cache.append(k[0, :1], v[0, :1])
    assert cache.length == 3
    cache.reset()
    assert cache.read_prefix()[0].shape[1] == 0


def test_reset_disallows_stale_prefix_and_reuses_buffers():
    cache = ContiguousKVCache(4, 1, 8, device=torch.device("cpu"), dtype=torch.float32)
    address = cache.values.data_ptr()
    k = torch.ones(1, 2, 1, 8)
    attend(k, k, k, cache)
    with pytest.raises(ValueError):
        attend(k, k, k, cache)
    assert cache.length == 2
    cache.reset()
    new = torch.zeros(1, 1, 1, 8)
    torch.testing.assert_close(attend(new, new, new, cache), new)
    assert cache.values.data_ptr() == address and cache.length == 1
