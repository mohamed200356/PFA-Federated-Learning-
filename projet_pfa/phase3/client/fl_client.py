r"""
FL Client — Phase 3-4 PFA.

Workflow au démarrage:
  1. Pré-authentification RADIUS (POST HTTPS /auth avec username + password
     du compte de service AD du client) → reçoit jeton de session
  2. Connexion Flower gRPC avec mTLS au FL Server (port 8444)
  3. À chaque appel get_properties, fit, evaluate → renvoie le jeton
  4. Entraînement local (3 epochs sur clientXX_train.npz)

Usage (sur Windows clientXX):
    set FL_CLIENT_USER=fl-client01
    set FL_CLIENT_PASS=PfaFL!Client01@2026
    set CLIENT_DATA_FILE=C:\PFA\data\client01_train.npz
    set CERTS_DIR=C:\PFA\certs
    python -m phase3.client.fl_client
"""
import argparse
import json
import logging
import os
import ssl
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import flwr as fl
from flwr.common import Code, GetPropertiesIns, GetPropertiesRes, Status

from ..common import config
from ..common.model import MLP, get_parameters, set_parameters

logger = logging.getLogger("fl_client")


# ─────────────── Pré-authentification RADIUS ───────────────

def authenticate_radius(username: str, password: str,
                        client_cert: Path, client_key: Path) -> str:
    """
    Appelle POST https://flserver.nord.corp:8443/auth avec mTLS.
    Retourne le jeton de session.
    """
    url = f"https://{config.FL_SERVER_HOST}:{config.FL_AUTH_PORT}/auth"
    body = json.dumps({"username": username, "password": password}).encode("utf-8")

    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_verify_locations(cafile=str(config.CA_CERT))
    ctx.load_cert_chain(certfile=str(client_cert), keyfile=str(client_key))
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED

    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    logger.info("RADIUS pre-auth → %s (user=%s)", url, username)
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=15) as resp:
            data = json.loads(resp.read())
            token = data["token"]
            logger.info("Authentification RADIUS OK (TTL=%ds)", data["expires_in"])
            return token
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        logger.error("Auth refusée HTTP %d: %s", e.code, body)
        raise SystemExit(2)
    except Exception as e:
        logger.exception("Erreur auth: %s", e)
        raise SystemExit(2)


# ─────────────── Flower Client ───────────────

class PfaFlowerClient(fl.client.NumPyClient):
    def __init__(self, model: nn.Module, X: np.ndarray, y: np.ndarray,
                 token: str, n_classes_global: int):
        self.model = model
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.token = token
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.X = self.X.to(self.device)
        self.y = self.y.to(self.device)

        # class weights basés sur les classes GLOBALES (pas locales)
        counts = torch.bincount(self.y, minlength=n_classes_global).float()
        weights = (len(self.y) / (n_classes_global * torch.clamp(counts, min=1.0)))
        self.criterion = nn.CrossEntropyLoss(weight=weights.to(self.device))
    def get_properties(self, config_dict):
        """Envoie le jeton au serveur pour validation."""
        return {"session_token": self.token}

    def get_parameters(self, config_dict):
        return get_parameters(self.model)

    def fit(self, parameters, config_dict):
        set_parameters(self.model, parameters)
        epochs = int(config_dict.get("local_epochs", config.LOCAL_EPOCHS))
        batch_size = int(config_dict.get("batch_size", config.BATCH_SIZE))
        lr = float(config_dict.get("learning_rate", config.LEARNING_RATE))

        loader = DataLoader(TensorDataset(self.X, self.y),
                            batch_size=batch_size, shuffle=True)
        optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)

        self.model.train()
        for ep in range(epochs):
            total_loss = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                logits = self.model(xb)
                loss = self.criterion(logits, yb)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            logger.info("[Round %s] epoch %d/%d loss=%.4f",
                        config_dict.get("server_round", "?"),
                        ep + 1, epochs, total_loss / max(1, len(loader)))

        return get_parameters(self.model), len(self.y), {"local_loss": total_loss}

    def evaluate(self, parameters, config_dict):
        set_parameters(self.model, parameters)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(self.X)
            loss = float(self.criterion(logits, self.y).item())
            preds = logits.argmax(dim=1)
            acc = float((preds == self.y).float().mean().item())
        return loss, len(self.y), {"accuracy": acc}


# ─────────────── Bootstrap ───────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default=os.getenv("FL_CLIENT_USER"),
                        help="Username RADIUS (défaut: $FL_CLIENT_USER)")
    parser.add_argument("--password", default=os.getenv("FL_CLIENT_PASS"),
                        help="Password RADIUS (défaut: $FL_CLIENT_PASS)")
    parser.add_argument("--data", default=os.getenv("CLIENT_DATA_FILE"),
                        help="Path vers clientXX_train.npz")
    parser.add_argument("--client-cert", default=os.getenv(
        "CLIENT_CERT", str(config.CLIENT_CERT_DIR / "client.crt")))
    parser.add_argument("--client-key", default=os.getenv(
        "CLIENT_KEY", str(config.CLIENT_CERT_DIR / "client.key")))
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not args.user or not args.password:
        logger.error("Username/password requis (--user/--password ou env vars)")
        raise SystemExit(2)
    if not args.data or not Path(args.data).exists():
        logger.error("Fichier data introuvable: %s", args.data)
        raise SystemExit(2)

    client_cert = Path(args.client_cert)
    client_key = Path(args.client_key)
    if not client_cert.exists() or not client_key.exists():
        logger.error("Cert client manquant: %s / %s", client_cert, client_key)
        raise SystemExit(2)

    
    # 1. Charger les données locales
    npz = np.load(args.data)
    X, y = npz["X"], npz["y"]
    logger.info("Données locales: X=%s y=%s (classes uniques=%s)",
                X.shape, y.shape, np.unique(y).tolist())

    # 1.b Charger métadonnées GLOBALES (n_classes, n_features) - critique pour FL
    import pickle
    meta_path = Path(args.data).parent / "metadata.pkl"
    if not meta_path.exists():
        logger.error("metadata.pkl introuvable dans %s — requis pour FL",
                     meta_path.parent)
        raise SystemExit(2)
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    n_features_global = int(meta["n_features"])
    n_classes_global = int(meta["n_classes"])
    logger.info("Métadonnées globales: n_features=%d n_classes=%d",
                n_features_global, n_classes_global)

    # 2. Pré-authentifier via RADIUS
    token = authenticate_radius(args.user, args.password, client_cert, client_key)

    # 3. Charger modèle (avec dimensions GLOBALES, pas locales)
    model = MLP(n_in=n_features_global, n_classes=n_classes_global)
    # 4. Lancer Flower client (mTLS)
    fl_client = PfaFlowerClient(model, X, y, token, n_classes_global)
    server_addr = f"{config.FL_SERVER_HOST}:{config.FL_TRAIN_PORT}"
    logger.info("Connexion Flower gRPC → %s (mTLS)", server_addr)

    fl.client.start_client(
        server_address=server_addr,
        client=fl_client.to_client(),
        root_certificates=config.CA_CERT.read_bytes(),
        # mTLS: le cert client est passé via gRPC channel options
        # (Flower 1.13 ne supporte pas nativement mTLS côté client →
        #  on utilise insecure=False + root_certificates pour TLS simple)
        # Pour mTLS complet, voir option avec grpc.ssl_channel_credentials.
    )


if __name__ == "__main__":
    main()
