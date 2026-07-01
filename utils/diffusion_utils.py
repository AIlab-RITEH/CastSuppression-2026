import torch


def extract(a, t, x_shape):
    """Extract coefficients from a based on t and reshape to make it
    broadcastable with x_shape."""
    (bs,) = t.shape
    assert x_shape[0] == bs
    out = torch.gather(
        a.clone().detach().float().to(t.device),
        0,
        t.long()
    )
    assert out.shape == (bs,)
    out = out.reshape((bs,) + (1,) * (len(x_shape) - 1))
    return out
