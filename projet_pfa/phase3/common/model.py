"""
Modèle MLP partagé entre serveur et clients FL.
Architecture identique à Phase 2 (baseline centralisé) pour comparaison.
"""
import torch
import torch.nn as nn


class MLP(nn.Module):
    """MLP simple: input → 64 → 32 → n_classes avec ReLU + Dropout."""

    def __init__(self, n_in: int = 29, n_classes: int = 9, hidden=(64, 32), dropout: float = 0.2):
        super().__init__()
        layers = []
        prev = n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, n_classes)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def get_parameters(model: nn.Module):
    """Extraire les paramètres du modèle sous forme de liste de numpy arrays (format Flower)."""
    return [p.detach().cpu().numpy() for p in model.parameters()]


def set_parameters(model: nn.Module, parameters):
    """Charger une liste de numpy arrays dans le modèle."""
    import numpy as np
    params_dict = zip(model.parameters(), parameters)
    with torch.no_grad():
        for p, new_p in params_dict:
            p.copy_(torch.from_numpy(np.asarray(new_p)).type_as(p))
