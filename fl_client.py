r"""
FL Client - Phase 3-4 PFA + SecAgg+ (Patch 3/4).

Workflow au demarrage:
  1. Pre-authentification RADIUS (POST HTTPS /auth) -> recoit jeton de session
  2. [SI SECAGG=1] Generer paire X25519 (sk, pk)
  3. [SI SECAGG=1] POST /pubkey {pk_hex} + token -> serveur enregistre ma pk
  4. [SI SECAGG=1] GET /pubkeys (boucle jusqu'a count >= MIN_CLIENTS)
                   -> recoit toutes les pk des autres
  5. [SI SECAGG=1] Calcul des seeds DH pour chaque peer
  6. Connexion Flower gRPC avec mTLS (port 8444)
  7. Entrainement local (3 epochs)
  8. [SI SECAGG=1] Masquage des params avant envoi au serveur

Usage (Windows clientXX):
    set FL_CLIENT_USER=fl-client01
    set FL_CLIENT_PASS=PfaFL!Client01@2026
    set CLIENT_DATA_FILE=C:\PFA\data\client_train.npz
    set CERTS_DIR=C:\PFA\certs
    set SECAGG=1                       # active SecAgg+
    set SECAGG_SCALE=0.01               # amplitude des masques
    python -m phase3.client.fl_client
"""
import argparse
import json
import logging
import os
import ssl
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import flwr as fl

from ..common import config
from ..common.model import MLP, get_parameters, set_parameters
from ..common.secagg import (
    generate_keypair, derive_pairwise_seed, apply_masks,
)

logger = logging.getLogger("fl_client")


# ===== Mode SecAgg+ =====
SECAGG_MODE = os.environ.get("SECAGG", "0") == "1"
# scale=0.001 (au lieu de 0.01) : les poids du MLP sont deja petits (~+-0.2).
# Un masque a 0.01 ajoute un bruit comparable aux gradients. A 0.001 le
# residu d'arrondi float32 (les masques ne s'annulent pas a la perfection
# en virgule flottante) devient negligeable.
SECAGG_SCALE = float(os.environ.get("SECAGG_SCALE", "0.001"))
SECAGG_POLL_INTERVAL = float(os.environ.get("SECAGG_POLL_INTERVAL", "2.0"))
SECAGG_MAX_WAIT = float(os.environ.get("SECAGG_MAX_WAIT", "300.0"))  # 5 min


# ===== Pre-authentification RADIUS =====

def _make_ssl_context(client_cert: Path, client_key: Path) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_verify_locations(cafile=str(config.CA_CERT))
    ctx.load_cert_chain(certfile=str(client_cert), keyfile=str(client_key))
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


def authenticate_radius(username: str, password: str,
                        client_cert: Path, client_key: Path) -> str:
    url = f"https://{config.FL_SERVER_HOST}:{config.FL_AUTH_PORT}/auth"
    body = json.dumps({"username": username, "password": password}).encode("utf-8")
    ctx = _make_ssl_context(client_cert, client_key)
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    logger.info("RADIUS pre-auth -> %s (user=%s)", url, username)
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=15) as resp:
            data = json.loads(resp.read())
            token = data["token"]
            logger.info("Authentification RADIUS OK (TTL=%ds)", data["expires_in"])
            return token
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        logger.error("Auth refusee HTTP %d: %s", e.code, body)
        raise SystemExit(2)
    except Exception as e:
        logger.exception("Erreur auth: %s", e)
        raise SystemExit(2)


# ===== SecAgg+ : Echange des cles publiques =====

def register_pubkey(token: str, pk_hex: str, client_id: str,
                    client_cert: Path, client_key: Path) -> dict:
    """POST /pubkey avec Bearer token + client_id (pour distinguer 3 clients sous meme user)."""
    url = f"https://{config.FL_SERVER_HOST}:{config.FL_AUTH_PORT}/pubkey"
    body = json.dumps({"pk": pk_hex, "client_id": client_id}).encode("utf-8")
    ctx = _make_ssl_context(client_cert, client_key)
    req = urllib.request.Request(url, data=body, method="POST", headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    })
    with urllib.request.urlopen(req, context=ctx, timeout=15) as resp:
        return json.loads(resp.read())


def fetch_pubkeys(token: str,
                  client_cert: Path, client_key: Path) -> dict:
    """GET /pubkeys avec Bearer token."""
    url = f"https://{config.FL_SERVER_HOST}:{config.FL_AUTH_PORT}/pubkeys"
    ctx = _make_ssl_context(client_cert, client_key)
    req = urllib.request.Request(url, method="GET", headers={
        "Authorization": f"Bearer {token}",
    })
    with urllib.request.urlopen(req, context=ctx, timeout=15) as resp:
        return json.loads(resp.read())


def secagg_setup(token: str, my_sk: bytes, my_pk: bytes, my_client_id: str,
                 client_cert: Path, client_key: Path,
                 min_peers: int = 3) -> Dict[bytes, bytes]:
    """
    1. Enregistre ma pk au serveur (avec mon client_id pour distinction)
    2. Boucle jusqu'a count == min_peers
    3. Pour chaque peer pk : calcule seed_ij = HKDF(X25519(my_sk, peer_pk))
    Returns: dict {peer_pk_bytes -> seed_bytes}  (peers != moi)
    """
    pk_hex = my_pk.hex()
    logger.info("[SecAgg+] register pk (%s...) for client_id=%s",
                pk_hex[:24], my_client_id)
    res = register_pubkey(token, pk_hex, my_client_id, client_cert, client_key)
    logger.info("[SecAgg+] registered: %s", res)

    deadline = time.time() + SECAGG_MAX_WAIT
    while time.time() < deadline:
        data = fetch_pubkeys(token, client_cert, client_key)
        count = data.get("count", 0)
        expected = data.get("expected", min_peers)
        logger.info("[SecAgg+] waiting peers... %d/%d registered", count, expected)
        if count >= expected:
            pubkeys = data.get("pubkeys", {})
            peer_seeds: Dict[bytes, bytes] = {}
            for client_id_other, peer_pk_hex in pubkeys.items():
                if client_id_other == my_client_id:
                    continue
                peer_pk_b = bytes.fromhex(peer_pk_hex)
                seed = derive_pairwise_seed(my_sk, peer_pk_b)
                peer_seeds[peer_pk_b] = seed
                logger.info("[SecAgg+] peer=%s pk=%s... seed_derived",
                            client_id_other, peer_pk_hex[:16])
            return peer_seeds
        time.sleep(SECAGG_POLL_INTERVAL)

    logger.error("[SecAgg+] timeout en attente des peers (%ds)", SECAGG_MAX_WAIT)
    raise SystemExit(3)


# ===== Flower Client =====

class PfaFlowerClient(fl.client.NumPyClient):
    def __init__(self, model: nn.Module, X: np.ndarray, y: np.ndarray,
                 token: str, n_classes_global: int,
                 my_pk: bytes = None, peer_seeds: Dict[bytes, bytes] = None):
        self.model = model
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.token = token
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.X = self.X.to(self.device)
        self.y = self.y.to(self.device)

        # SecAgg+ context
        self.my_pk = my_pk
        self.peer_seeds = peer_seeds or {}

        counts = torch.bincount(self.y, minlength=n_classes_global).float()
        weights = (len(self.y) / (n_classes_global * torch.clamp(counts, min=1.0)))
        self.criterion = nn.CrossEntropyLoss(weight=weights.to(self.device))

    def get_properties(self, config_dict):
        return {"session_token": self.token, "secagg": "1" if SECAGG_MODE else "0"}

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

        # Recupere les params entraines
        params_out = get_parameters(self.model)

        # ===== Masquage SecAgg+ (si actif) =====
        if SECAGG_MODE and self.peer_seeds and self.my_pk:
            params_out = apply_masks(
                params_out,
                my_pk=self.my_pk,
                peer_seeds=self.peer_seeds,
                scale=SECAGG_SCALE,
            )
            logger.info("[SecAgg+] params masques (scale=%.4f, peers=%d)",
                        SECAGG_SCALE, len(self.peer_seeds))
        # ========================================

        return params_out, len(self.y), {"local_loss": total_loss,
                                         "secagg": float(SECAGG_MODE)}

    def evaluate(self, parameters, config_dict):
        set_parameters(self.model, parameters)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(self.X)
            loss = float(self.criterion(logits, self.y).item())
            preds = logits.argmax(dim=1)
            acc = float((preds == self.y).float().mean().item())
        return loss, len(self.y), {"accuracy": acc}


# ===== Bootstrap =====

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default=os.getenv("FL_CLIENT_USER"))
    parser.add_argument("--password", default=os.getenv("FL_CLIENT_PASS"))
    parser.add_argument("--client-id", default=os.getenv("FL_CLIENT_ID"))
    parser.add_argument("--data", default=os.getenv("CLIENT_DATA_FILE"))
    parser.add_argument("--client-cert", default=os.getenv(
        "CLIENT_CERT", str(config.CLIENT_CERT_DIR / "client.crt")))
    parser.add_argument("--client-key", default=os.getenv(
        "CLIENT_KEY", str(config.CLIENT_CERT_DIR / "client.key")))
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if SECAGG_MODE:
        logger.warning("=" * 60)
        logger.warning("[SecAgg+] MODE ACTIF (scale=%.4f)", SECAGG_SCALE)
        logger.warning("=" * 60)

    if not args.user or not args.password:
        logger.error("Username/password requis")
        raise SystemExit(2)

    # client_id est obligatoire en mode SecAgg pour distinguer 3 clients
    # sous le meme username RADIUS
    my_client_id = args.client_id or args.user
    if SECAGG_MODE and not args.client_id:
        logger.warning("[SecAgg+] FL_CLIENT_ID non defini, fallback sur username=%s",
                       args.user)
        logger.warning("[SecAgg+] Si plusieurs clients utilisent le meme RADIUS user,")
        logger.warning("[SecAgg+] DEFINIR FL_CLIENT_ID different par machine!")
    if not args.data or not Path(args.data).exists():
        logger.error("Fichier data introuvable: %s", args.data)
        raise SystemExit(2)

    client_cert = Path(args.client_cert)
    client_key = Path(args.client_key)
    if not client_cert.exists() or not client_key.exists():
        logger.error("Cert client manquant: %s / %s", client_cert, client_key)
        raise SystemExit(2)

    # 1. Charger les donnees locales
    npz = np.load(args.data)
    X, y = npz["X"], npz["y"]
    logger.info("Donnees locales: X=%s y=%s (classes uniques=%s)",
                X.shape, y.shape, np.unique(y).tolist())

    # 1.b Charger metadonnees GLOBALES
    import pickle
    meta_path = Path(args.data).parent / "metadata.pkl"
    if not meta_path.exists():
        logger.error("metadata.pkl introuvable dans %s", meta_path.parent)
        raise SystemExit(2)
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    n_features_global = int(meta["n_features"])
    n_classes_global = int(meta["n_classes"])
    logger.info("Metadonnees globales: n_features=%d n_classes=%d",
                n_features_global, n_classes_global)

    # 2. Pre-auth RADIUS
    token = authenticate_radius(args.user, args.password, client_cert, client_key)

    # 3. SecAgg+ setup (si actif)
    my_sk: bytes = None
    my_pk: bytes = None
    peer_seeds: Dict[bytes, bytes] = {}
    if SECAGG_MODE:
        my_sk, my_pk = generate_keypair()
        logger.info("[SecAgg+] keypair generee (pk=%s...) for client_id=%s",
                    my_pk.hex()[:24], my_client_id)
        peer_seeds = secagg_setup(
            token, my_sk, my_pk, my_client_id,
            client_cert, client_key,
            min_peers=config.MIN_AVAILABLE_CLIENTS,
        )
        logger.info("[SecAgg+] %d peers configures, masquage actif", len(peer_seeds))

    # 4. Charger modele
    model = MLP(n_in=n_features_global, n_classes=n_classes_global)

    # 5. Lancer Flower client
    fl_client = PfaFlowerClient(
        model, X, y, token, n_classes_global,
        my_pk=my_pk, peer_seeds=peer_seeds,
    )
    server_addr = f"{config.FL_SERVER_HOST}:{config.FL_TRAIN_PORT}"
    logger.info("Connexion Flower gRPC -> %s (mTLS)", server_addr)

    fl.client.start_client(
        server_address=server_addr,
        client=fl_client.to_client(),
        root_certificates=config.CA_CERT.read_bytes(),
    )


if __name__ == "__main__":
    main()
