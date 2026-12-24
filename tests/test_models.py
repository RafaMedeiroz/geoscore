import numpy as np
import pandas as pd
import torch

from geoscore import grid
from geoscore.models import evaluate, gnn


def test_camada_sage_tira_a_media_dos_vizinhos():
    # Grafo em linha 0 - 1 - 2, com arestas nos dois sentidos.
    edges = np.array([[0, 1, 1, 2], [1, 0, 2, 1]])
    adj = gnn.mean_adjacency(edges, 3)
    layer = gnn.SAGELayer(1, 1)
    with torch.no_grad():
        layer.lin_self.weight.fill_(0.0)
        layer.lin_self.bias.fill_(0.0)
        layer.lin_neigh.weight.fill_(1.0)
    x = torch.tensor([[[1.0], [10.0], [100.0]]])            # [T=1, N=3, F=1]
    out = layer(x, adj).squeeze().tolist()
    assert out == [10.0, 50.5, 10.0]


def test_meses_sao_processados_de_forma_independente():
    g = grid.build_grid()
    cells = g["h3"].tolist()[:200]
    adj = gnn.mean_adjacency(grid.edge_index(cells), len(cells))
    net = gnn.HexSAGE(in_dim=5, n_sectors=3).eval()
    x = torch.randn(4, len(cells), 5)
    with torch.no_grad():
        juntos = net(x, adj)
        separado = net(x[2:3], adj)
    assert torch.allclose(juntos[2], separado[0], atol=1e-5)


def test_folds_espaciais_nao_dividem_blocos():
    blocks = pd.Series(np.repeat([f"b{i}" for i in range(23)], 7))
    folds = evaluate.spatial_folds(blocks)
    assert pd.Series(folds).groupby(blocks.to_numpy()).nunique().max() == 1
    assert set(folds) == set(range(evaluate.N_FOLDS))


def test_grafo_e_simetrico():
    cells = grid.build_grid()["h3"].tolist()
    a1 = grid.ring_matrix(cells, 1)
    assert (a1 != a1.T).nnz == 0
    assert a1.diagonal().all()
    assert a1.sum(axis=1).max() == 7        # o hexágono e até 6 vizinhos
    assert grid.edge_index(cells).shape[1] == a1.nnz - len(cells)
