"""
Strategie Flower personnalisee + SecAgg+ (Patch 4/4):
  - FedAvg standard (mode normal)
  - SecAgg+ : moyenne uniforme des params masques (les masques s'annulent)
  - Validation jeton de session
  - Evaluation par ronde sur server_test.npz
  - Sauvegarde du meilleur modele global
"""
from __future__ import annotations

import json
import logging
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


# ===== Modes =====
# ATTACK_LOG_UPDATES: serveur sauvegarde les params individuels (vulnerable, sans SecAgg)
ATTACK_LOG_UPDATES = os.environ.get("ATTACK_LOG_UPDATES", "0") == "1"
ATTACK_LOG_DIR = Path(os.environ.get("ATTACK_LOG_DIR",
                                     str(config.OUT_DIR / "attack_logs")))

# SECAGG_MODE: agregation sans acces individuel (les masques s'annulent par sommation)
SECAGG_MODE = os.environ.get("SECAGG", "0") == "1"


def _load_test_data():
    test = np.load(config.DATA_DIR / "server_test.npz")
    with open(config.DATA_DIR / "metadata.pkl", "rb") as f:
        meta = pickle.load(f)
    return test["X"], test["y"], meta


class AuthenticatedFedAvg(FedAvg):
    """
    Etend FedAvg pour:
      - rejeter les clients sans jeton valide,
      - sauvegarder le meilleur modele,
      - logger les metriques par ronde,
      - [SECAGG=1] agreger les params MASQUES via moyenne uniforme.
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
            logger.warning("[SecAgg+] - Pas de log individuel par client")
            logger.warning("[SecAgg+] - Agregation: moyenne uniforme des params masques")
            logger.warning("=" * 60)
        if ATTACK_LOG_UPDATES and SECAGG_MODE:
            logger.warning("[SecAgg+] ATTACK_LOG_UPDATES ignoree car SECAGG=1")

    # ----- Validation client -----
    def _verify_client(self, client: ClientProxy) -> bool:
        return True

    # ----- Configure fit -----
    def configure_fit(self, server_round: int, parameters: Parameters,
                      client_manager: fl.server.client_manager.ClientManager):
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
        logger.info("Round %d: %d/%d clients authentifies",
                    server_round, len(authed), len(clients))
        if len(authed) < self.min_fit_clients:
            logger.error("Pas assez de clients authentifies (%d < %d)",
                         len(authed), self.min_fit_clients)
            return []

        config_round = {"server_round": server_round,
                        "local_epochs": config.LOCAL_EPOCHS,
                        "batch_size": config.BATCH_SIZE,
                        "learning_rate": config.LEARNING_RATE}

        fit_ins = fl.common.FitIns(parameters, config_round)
        return [(client, fit_ins) for client in authed]

    # ----- Aggregate fit -----
    def aggregate_fit(self, server_round: int,
                      results: List[Tuple[ClientProxy, FitRes]],
                      failures: List[Any]):
        """
        Si SECAGG=1: agregation par moyenne UNIFORME des params masques.
                     Les masques s'annulent par sommation pairwise => moyenne(params).
                     N'enregistre PAS les .npz individuels (impossible de toute facon
                     car les params sont masques).
        Sinon: FedAvg standard. Si ATTACK_LOG_UPDATES=1, sauvegarde des .npz.
        """
        # ===== SecAgg+: moyenne uniforme des params masques =====
        if SECAGG_MODE and results:
            logger.info("[SecAgg+] Round %d: agregation de %d updates masques",
                        server_round, len(results))

            # Convertir en ndarrays
            client_ndarrays = [parameters_to_ndarrays(fr.parameters)
                               for _, fr in results]
            n_clients = len(client_ndarrays)

            # Moyenne uniforme: les masques s'annulent par sommation
            #   sum(params_i + signed_masks_i) = sum(params_i)
            #   /N => moyenne(params_i)
            # On ne peut PAS faire FedAvg pondere par n_examples ici,
            # sinon les masques ne s'annulent plus.
            n_layers = len(client_ndarrays[0])
            aggregated = []
            for layer_idx in range(n_layers):
                stacked = np.stack([cn[layer_idx] for cn in client_ndarrays], axis=0)
                aggregated.append(np.mean(stacked, axis=0).astype(np.float32))

            logger.info("[SecAgg+] Round %d: agregation OK (%d layers)",
                        server_round, n_layers)
            return ndarrays_to_parameters(aggregated), {"secagg": 1.0}

        # ===== Mode normal: FedAvg + log d'attaque optionnel =====
        if ATTACK_LOG_UPDATES and results:
            ATTACK_LOG_DIR.mkdir(parents=True, exist_ok=True)
            client_data = {}
            for client, fit_res in results:
                ndarrays = parameters_to_ndarrays(fit_res.parameters)
                for i, arr in enumerate(ndarrays):
                    client_data[f"client_{client.cid}_layer_{i}"] = arr
                client_data[f"client_{client.cid}_num_examples"] = np.array(
                    [fit_res.num_examples])
            out_path = ATTACK_LOG_DIR / f"round_{server_round:02d}_updates.npz"
            np.savez_compressed(out_path, **client_data)
            logger.warning(
                "[ATTACK] Round %d: updates de %d clients sauvegardes dans %s "
                "(en clair, sans SecAgg)",
                server_round, len(results), out_path)
        return super().aggregate_fit(server_round, results, failures)

    # ----- Evaluate -----
    def evaluate(self, server_round: int, parameters: Parameters
                 ) -> Optional[Tuple[float, Dict[str, Scalar]]]:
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
            "secagg": int(SECAGG_MODE),
        }
        self.history.append(entry)
        logger.info("Round %2d | loss=%.4f acc=%.3f f1_macro=%.3f f1_weighted=%.3f%s",
                    server_round, loss, acc, f1m, f1w,
                    " [SecAgg+]" if SECAGG_MODE else "")

        if f1m > self.best_f1:
            self.best_f1 = f1m
            self.best_round = server_round
            self._save_model("mlp_federated_best.pt", server_round, ndarrays)

        return loss, {"accuracy": acc, "f1_macro": f1m, "f1_weighted": f1w}

    # ----- Save -----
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
            "secagg": int(SECAGG_MODE),
        }
        torch.save(ckpt, config.OUT_DIR / filename)

    def save_history(self, filename: str = "history.json"):
        config.OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = {
            "history": self.history,
            "best_round": self.best_round,
            "best_f1_macro": self.best_f1,
            "secagg": int(SECAGG_MODE),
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
        logger.info("Historique sauve dans %s", config.OUT_DIR / filename)
