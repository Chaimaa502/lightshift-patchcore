import torch

from lightshift.patchcore import greedy_coreset, nn_dist


def test_greedy_coreset_returns_subset():
    torch.manual_seed(0)
    feats = torch.randn(500, 16)
    bank = greedy_coreset(feats, m=20, device="cpu", seed=0)
    assert bank.shape == (20, 16)

    # Chaque ligne de la banque doit etre une ligne EXACTE de feats.
    # Comparaison octet par octet : torch.cdist est approche (astuce mm) et
    # peut renvoyer 2e-3 au lieu de 0 pour deux lignes identiques.
    known = {row.numpy().tobytes() for row in feats}
    for row in bank:
        assert row.numpy().tobytes() in known

    # Aucune ligne selectionnee deux fois.
    assert len({row.numpy().tobytes() for row in bank}) == 20


def test_greedy_coreset_keeps_everything_if_small():
    feats = torch.randn(10, 8)
    assert len(greedy_coreset(feats, m=20)) == 10


def test_nn_dist():
    query = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    bank = torch.tensor([[0.0, 0.0], [2.0, 2.0]])
    distances = nn_dist(query, bank)
    assert distances.shape == (2,)
    assert torch.allclose(distances, torch.tensor([0.0, 2**0.5]), atol=1e-5)
