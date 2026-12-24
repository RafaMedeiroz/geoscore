"""Rede neural de grafos em PyTorch: GraphSAGE sobre a grade de hexágonos.

Cada hexágono é um nó e cada par de vizinhos é uma aresta. O modelo recebe apenas
features LOCAIS de cada nó, mês a mês, e aprende sozinho o que importa na vizinhança:
duas camadas enxergam até dois anéis de distância, o mesmo alcance das features de anel
feitas à mão para o modelo tabular.

A saída tem uma cabeça por setor, então uma única passada devolve a probabilidade de
sobrevivência de todos os setores em todos os hexágonos: é exatamente a tabela de scores.

A camada SAGE é implementada com uma matriz de adjacência esparsa, o que mantém o projeto
sem dependências além do PyTorch. Na escala de uma cidade o treino é full-batch; para o
país inteiro a troca natural é amostragem de vizinhos em mini-batch (PyTorch Geometric).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


class SAGELayer(nn.Module):
    """h_i = W_self · x_i + W_viz · média(x_j para j vizinho de i)."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_neigh = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: [T, N, F]. O grafo é o mesmo em todos os meses, então agregamos os T de uma vez.
        t, n, f = x.shape
        flat = x.permute(1, 0, 2).reshape(n, t * f)
        neigh = torch.sparse.mm(adj, flat).reshape(n, t, f).permute(1, 0, 2)
        return self.lin_self(x) + self.lin_neigh(neigh)


class HexSAGE(nn.Module):
    def __init__(self, in_dim: int, n_sectors: int, hidden: int = 64, dropout: float = 0.15):
        super().__init__()
        self.conv1 = SAGELayer(in_dim, hidden)
        self.conv2 = SAGELayer(hidden, hidden)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden + in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_sectors),
        )

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Logits [T, N, setores]."""
        h = self.dropout(torch.relu(self.conv1(x, adj)))
        h = torch.relu(self.conv2(h, adj))
        return self.head(torch.cat([h, x], dim=-1))


def mean_adjacency(edge_index: np.ndarray, n: int) -> torch.Tensor:
    """Adjacência esparsa normalizada por linha: multiplicar por ela tira a média dos vizinhos."""
    src, dst = edge_index
    deg = np.bincount(dst, minlength=n).astype(np.float32)
    values = 1.0 / np.maximum(deg[dst], 1.0)
    idx = torch.tensor(np.vstack([dst, src]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(values), (n, n), check_invariants=True).coalesce()


@dataclass
class GNNModel:
    net: HexSAGE
    mean: np.ndarray
    std: np.ndarray
    t0: int            # primeiro mês coberto pelo tensor de entrada
    history: list

    def scores(self, node_x: np.ndarray, adj: torch.Tensor) -> np.ndarray:
        """Probabilidades [T - t0, N, setores]."""
        x = torch.tensor((node_x[self.t0:] - self.mean) / self.std)
        self.net.eval()
        with torch.no_grad():
            return torch.sigmoid(self.net(x, adj)).numpy()

    def predict(self, node_x: np.ndarray, adj: torch.Tensor, t, h, s) -> np.ndarray:
        return self.scores(node_x, adj)[np.asarray(t) - self.t0, h, s]


def fit(node_x: np.ndarray, adj: torch.Tensor, t, h, s, y, val_mask: np.ndarray,
        epochs: int = 220, lr: float = 5e-3, weight_decay: float = 1e-4, patience: int = 25,
        hidden: int = 64, seed: int = 42, verbose: bool = False) -> GNNModel:
    """Treino full-batch com parada antecipada em blocos espaciais de validação.

    `val_mask` marca as linhas reservadas para escolher a época; elas não entram no gradiente.
    """
    torch.manual_seed(seed)
    t, h, s, y = (np.asarray(a) for a in (t, h, s, y))
    t0 = int(t.min())
    x_np = node_x[t0:]
    mean = x_np.mean(axis=(0, 1), keepdims=True)
    std = x_np.std(axis=(0, 1), keepdims=True) + 1e-6
    x = torch.tensor((x_np - mean) / std)

    tt, hh, ss = (torch.tensor(a, dtype=torch.long) for a in (t - t0, h, s))
    yy = torch.tensor(y, dtype=torch.float32)
    tr = torch.tensor(~val_mask)
    va = torch.tensor(val_mask)

    net = HexSAGE(x.shape[-1], int(s.max()) + 1, hidden=hidden)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    best, bad = float("inf"), 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict] = []

    for epoch in range(epochs):
        net.train()
        opt.zero_grad()
        logits = net(x, adj)[tt, hh, ss]
        loss = loss_fn(logits[tr], yy[tr])
        loss.backward()
        opt.step()

        net.eval()
        with torch.no_grad():
            val = loss_fn(net(x, adj)[tt, hh, ss][va], yy[va]).item()
        history.append({"epoch": epoch, "train_loss": float(loss.item()), "val_loss": val})
        if verbose and epoch % 20 == 0:
            print(f"  época {epoch:3d}  treino {loss.item():.4f}  validação {val:.4f}")
        if val < best - 1e-5:
            best, bad = val, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    assert best_state is not None      # a primeira época sempre melhora sobre o infinito
    net.load_state_dict(best_state)
    return GNNModel(net=net, mean=mean, std=std, t0=t0, history=history)
