"""
FL Server principal — Phase 3-4 PFA.

Lance:
  1. Le serveur d'authentification HTTPS (RADIUS pre-auth) sur port 8443
  2. Le serveur Flower gRPC avec mTLS sur port 8444
  3. La stratégie FedAvg authentifiée + évaluation centralisée

Usage (sur Ubuntu, FL Server 192.168.0.1):
    cd /opt/pfa
    source venv/bin/activate
    python -m phase3.server.fl_server
"""
import logging
import threading
from pathlib import Path

import flwr as fl

from ..common import config
from ..common.model import MLP, get_parameters
from ..common.auth import _make_dictionary  # noqa: F401  (sanity import)
from .auth_server import run_auth_server
from .fl_strategy import AuthenticatedFedAvg


logger = logging.getLogger("fl_server")


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    config.print_config()

    # 1. Auth server (thread parallèle)
    auth_thread = threading.Thread(target=run_auth_server, daemon=True)
    auth_thread.start()
    logger.info("Auth server thread démarré")

    # 2. Modèle initial
    initial_model = MLP(n_in=29, n_classes=9)
    initial_params = fl.common.ndarrays_to_parameters(get_parameters(initial_model))

    # 3. Stratégie FedAvg authentifiée
    strategy = AuthenticatedFedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,                 # eval centralisée uniquement
        min_fit_clients=config.MIN_FIT_CLIENTS,
        min_available_clients=config.MIN_AVAILABLE_CLIENTS,
        initial_parameters=initial_params,
    )

    # 4. Certificats mTLS
    ca_cert = config.CA_CERT.read_bytes()
    server_cert = config.SERVER_CERT.read_bytes()
    server_key = config.SERVER_KEY.read_bytes()

    # 5. Lancer Flower
    server_addr = f"0.0.0.0:{config.FL_TRAIN_PORT}"
    logger.info("Flower gRPC démarrage sur %s (mTLS)", server_addr)

    history = fl.server.start_server(
        server_address=server_addr,
        config=fl.server.ServerConfig(num_rounds=config.NUM_ROUNDS),
        strategy=strategy,
        certificates=(ca_cert, server_cert, server_key),
    )

    # 6. Sauvegarde finale
    strategy.save_history()

    logger.info("=" * 60)
    logger.info("Entraînement FL terminé")
    logger.info("Meilleur F1 macro: %.4f (ronde %d)",
                strategy.best_f1, strategy.best_round)
    logger.info("Modèle sauvé dans: %s", config.OUT_DIR)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
