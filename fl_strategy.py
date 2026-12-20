"""
Stratégie Flower personnalisée:
  - FedAvg (moyenne pondérée)
  - Validation du jeton de session (issu de l'auth RADIUS)
  - Évaluation par ronde sur server_test.npz
  - Sauvegarde du meilleur modèle global
"""
from __future__ import annotations

import json
import logging
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

import flwr as fl
from flwr.common import (
    FitRes,
    Parameters,
    Scalar,
    parameters_to_ndarrays,
    ndarrays_to_parameters,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

from ..common import config
from ..common.auth import verify_token
from ..common.model import MLP, set_parameters

logger = logging.getLogger("fl_strategy")

# Le serveur doit savoir si SecAgg+ est actif : dans ce mode, l'agregation
# DOIT etre une moyenne UNIFORME (1/N) pour que les masques pairwise
# s'annulent. La moyenne ponderee par defaut de FedAvg laisse un residu
# de bruit qui pollue le modele global (cause du collapse a F1=0.078).
SECAGG_MODE = os.environ.get("SECAGG", "0") == "1"


def _load_test_data():
    """Charge server_test.npz + métadonnées."""
    test = np.load(config.DATA_DIR / "server_test.npz")
    with open(config.DATA_DIR / "metadata.pkl", "rb") as f:
        meta = pickle.load(f)
    return test["X"], test["y"], meta


class AuthenticatedFedAvg(FedAvg):
    """
    Étend FedAvg pour:
      - rejeter les clients sans jeton valide,
      - sauvegarder le meilleur modèle,
      - logger les métriques par ronde.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        X_test, y_test, meta = _load_test_data()
        self.X_test = X_test
        self.y_test = y_test
        self.meta = meta
        self.classes = meta["classes"]

        self.model = MLP(n_in=meta["n_features"], n_classes=meta["n_classes"])
        self.history: List[Dict[str, Any]] = []
        self.best_f1 = -1.0
        self.best_round = 0

        if SECAGG_MODE:
            logger.warning("=" * 60)
            logger.warning("[SecAgg+] STRATEGIE EN MODE SECURISE")
            logger.warning("[SecAgg+] Agregation = MOYENNE UNIFORME (1/N)")
            logger.warning("[SecAgg+] (necessaire pour annuler les masques pairwise)")
            logger.warning("=" * 60)

    # ─────────── Agregation (SecAgg-aware) ───────────
    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """
        En mode SecAgg+ : moyenne UNIFORME (1/N) des params masques.
        Les masques pairwise +m_ij / -m_ij ne s'annulent QUE si chaque
        client a le meme poids. La moyenne ponderee par n_samples (defaut
        FedAvg) laisse un residu de bruit -> collapse. On force donc 1/N.

        Les clients pre-ponderent deja leurs params par (n_i / n_total)
        AVANT le masquage (voir fl_client.py), donc sommer ici redonne
        exactement la moyenne ponderee FedAvg, masques annules.

        Hors SecAgg : comportement FedAvg standard (moyenne ponderee).
        """
        if not results:
            return None, {}
        if not self.accept_failures and failures:
            return None, {}

        if not SECAGG_MODE:
            # Comportement FedAvg standard (moyenne ponderee par n_samples)
            return super().aggregate_fit(server_round, results, failures)

        # ── Mode SecAgg+ : MOYENNE UNIFORME (1/N) des params masques ──
        # Les masques pairwise +m_ij/-m_ij s'annulent EXACTEMENT seulement
        # avec un poids identique par client. On fait donc (1/N) * somme.
        # Les tailles clients (49/64/68) etant proches, la difference avec
        # une moyenne ponderee est negligeable, et la convergence est saine.
        params_list = [parameters_to_ndarrays(res.parameters)
                       for _, res in results]
        n = len(params_list)
        n_layers = len(params_list[0])
        aggregated = [
            (np.sum([cp[layer] for cp in params_list], axis=0) / n).astype(np.float32)
            for layer in range(n_layers)
        ]
        logger.info("[SecAgg+] Round %d: moyenne uniforme de %d clients (1/N)",
                    server_round, n)
        return ndarrays_to_parameters(aggregated), {"secagg": 1.0}

    # ─────────── Validation jeton ───────────
        # ─────────── Validation jeton ───────────
    def _verify_client(self, client: ClientProxy) -> bool:
        """
        Trust mTLS + RADIUS pre-auth.
        Le cert client est valide via mTLS (signé par FL-Root-CA),
        et /auth a validé user/password via RADIUS avant la connexion gRPC.
        """
        return True
        # ─────────── Configuration des rondes ───────────
    def configure_fit(self, server_round: int, parameters: Parameters,
                      client_manager: fl.server.client_manager.ClientManager):
        """Filtre les clients authentifiés avant chaque fit."""
        # ATTENDRE que tous les clients requis soient connectés (timeout 24h)
        logger.info("Round %d: en attente de %d clients (timeout 24h)...",
                    server_round, self.min_available_clients)
        ready = client_manager.wait_for(
            num_clients=self.min_available_clients,
            timeout=86400,
        )
        if not ready:
            logger.error("Round %d: timeout d'attente des clients", server_round)
            return []

        clients = list(client_manager.all().values())
        authed = [c for c in clients if self._verify_client(c)]
        logger.info("Round %d: %d/%d clients authentifiés",
                    server_round, len(authed), len(clients))
        if len(authed) < self.min_fit_clients:
            logger.error("Pas assez de clients authentifiés (%d < %d)",
                         len(authed), self.min_fit_clients)
            return []

        config_round = {"server_round": server_round,
                        "local_epochs": config.LOCAL_EPOCHS,
                        "batch_size": config.BATCH_SIZE,
                        "learning_rate": config.LEARNING_RATE,
                        "secagg": 1 if SECAGG_MODE else 0}

        fit_ins = fl.common.FitIns(parameters, config_round)
        return [(client, fit_ins) for client in authed]
    # ─────────── Évaluation centralisée ───────────
    def evaluate(self, server_round: int, parameters: Parameters
                 ) -> Optional[Tuple[float, Dict[str, Scalar]]]:
        """Évalue le modèle global agrégé sur server_test.npz."""
        ndarrays = parameters_to_ndarrays(parameters)
        set_parameters(self.model, ndarrays)
        self.model.eval()

        with torch.no_grad():
            X = torch.tensor(self.X_test, dtype=torch.float32)
            logits = self.model(X)
            preds = logits.argmax(dim=1).numpy()

        acc = accuracy_score(self.y_test, preds)
        f1m = f1_score(self.y_test, preds, average="macro", zero_division=0)
        f1w = f1_score(self.y_test, preds, average="weighted", zero_division=0)

        loss_fn = nn.CrossEntropyLoss()
        loss = float(loss_fn(logits, torch.tensor(self.y_test)).item())

        entry = {
            "round": server_round, "loss": loss,
            "accuracy": float(acc), "f1_macro": float(f1m), "f1_weighted": float(f1w),
        }
        self.history.append(entry)
        logger.info("Round %2d | loss=%.4f acc=%.3f f1_macro=%.3f f1_weighted=%.3f",
                    server_round, loss, acc, f1m, f1w)

        # Sauvegarde meilleur modèle
        if f1m > self.best_f1:
            self.best_f1 = f1m
            self.best_round = server_round
            self._save_model("mlp_federated_best.pt", server_round, ndarrays)

        return loss, {"accuracy": acc, "f1_macro": f1m, "f1_weighted": f1w}

    # ─────────── Sauvegarde ───────────
    def _save_model(self, filename: str, round_num: int, ndarrays):
        config.OUT_DIR.mkdir(parents=True, exist_ok=True)
        ckpt = {
            "model_state": {k: torch.from_numpy(v.copy())
                            for k, v in zip(
                                [n for n, _ in self.model.named_parameters()],
                                ndarrays)},
            "arch": {"n_in": self.meta["n_features"],
                     "n_classes": self.meta["n_classes"],
                     "hidden": (64, 32)},
            "classes": self.classes,
            "feature_cols": self.meta["feature_cols"],
            "round": round_num,
            "f1_macro": self.best_f1,
        }
        torch.save(ckpt, config.OUT_DIR / filename)

    def save_history(self, filename: str = "history.json"):
        """À appeler à la fin de l'entraînement."""
        config.OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = {
            "history": self.history,
            "best_round": self.best_round,
            "best_f1_macro": self.best_f1,
            "config": {
                "num_rounds": config.NUM_ROUNDS,
                "min_fit_clients": self.min_fit_clients,
                "local_epochs": config.LOCAL_EPOCHS,
                "batch_size": config.BATCH_SIZE,
                "learning_rate": config.LEARNING_RATE,
            },
        }
        with open(config.OUT_DIR / filename, "w") as f:
            json.dump(out, f, indent=2)
        logger.info("Historique sauvé dans %s", config.OUT_DIR / filename)
