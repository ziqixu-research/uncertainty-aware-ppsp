import torch

from ppsp_uq.fusion import alpha_to_opinion, dempster_combine, dempster_combine_pair


def rand_alpha(n=16, k=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, k, generator=g) * 10 + 1


def test_opinion_sums_to_one():
    b, u = alpha_to_opinion(rand_alpha(k=3))
    torch.testing.assert_close(b.sum(-1, keepdim=True) + u, torch.ones_like(u))


def test_vacuous_opinion_is_identity():
    a = rand_alpha()
    vacuous = torch.ones_like(a)  # zero evidence -> b = 0, u = 1
    torch.testing.assert_close(dempster_combine_pair(a, vacuous), a)
    torch.testing.assert_close(dempster_combine_pair(vacuous, a), a)


def test_commutative_and_associative():
    a1, a2, a3 = rand_alpha(seed=1), rand_alpha(seed=2), rand_alpha(seed=3)
    torch.testing.assert_close(dempster_combine_pair(a1, a2), dempster_combine_pair(a2, a1))
    torch.testing.assert_close(dempster_combine([a1, a2, a3]), dempster_combine([a3, a1, a2]),
                               rtol=1e-4, atol=1e-4)


def test_fusion_reduces_uncertainty_and_follows_confident_view():
    confident = torch.tensor([[1.0, 41.0]])   # strong evidence for class 1
    uncertain = torch.tensor([[2.0, 1.0]])    # weak evidence for class 0
    fused = dempster_combine_pair(confident, uncertain)
    _, u_c = alpha_to_opinion(confident)
    _, u_f = alpha_to_opinion(fused)
    assert u_f.item() < u_c.item()
    assert fused.argmax().item() == 1
