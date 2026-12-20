"""
fl_server.py
A executer sur le FL Server Ubuntu (192.168.0.1)

Lancement :
    python3 fl_server.py

Prerequisites :
    pip install flwr scikit-learn numpy pyrad

Architecture :
    - Clients (Client02, Client3) se connectent avec leur certificat machine
    - Le serveur valide chaque client via RADIUS (NPS sur 192.168.0.47)
    - Si validation OK → le client participe au round
    - Apres chaque round → accounting envoye a RADIUS
"""

import flwr as fl
import numpy as np
import logging
import os
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from flwr.common import (
    Parameters, Scalar,
    parameters_to_ndarrays,
    ndarrays_to_parameters,
)
from pyrad.client import Client as RadiusClient
from pyrad.dictionary import Dictionary
import pyrad.packet as packet

# =============================================================
# CONFIG RADIUS
# =============================================================

RADIUS_SERVER       = "192.168.0.47"
RADIUS_SECRET       = os.environ.get("RADIUS_SECRET", "").encode()  # var d'env RADIUS_SECRET
RADIUS_NAS_IP       = "192.168.0.1"            # IP du FL Server
RADIUS_DICT_PATH    = "dictionary"             # fichier dictionary RADIUS
RADIUS_AUTH_PORT    = 1812
RADIUS_ACCT_PORT    = 1813

# =============================================================
# CONFIG FL
# =============================================================

NUM_ROUNDS       = 5
MIN_CLIENTS      = 2
SERVER_ADDRESS   = "0.0.0.0:8080"
TLS_CERT_DIR     = Path("./certs")  # contient ca.crt, server.crt, server.key

# =============================================================
# LOGGING
# =============================================================

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("fl-server")

# =============================================================
# RADIUS HELPERS
# =============================================================

def radius_authenticate(username: str) -> bool:
    """
    Envoie une requete Access-Request a NPS.
    Retourne True si Access-Accept, False sinon.
    """
    try:
        srv = RadiusClient(
            server=RADIUS_SERVER,
            authport=RADIUS_AUTH_PORT,
            secret=RADIUS_SECRET,
            dict=Dictionary(RADIUS_DICT_PATH),
        )
        srv.timeout = 5
        srv.retries = 2

        req = srv.CreateAuthPacket(
            code=packet.AccessRequest,
            User_Name=username,
        )
        req["NAS-IP-Address"] = RADIUS_NAS_IP
        req["NAS-Port"] = 0
        req["Service-Type"] = "Login-User"
        # PAP password vide (validation par groupe AD seulement)
        req["User-Password"] = req.PwCrypt("")

        reply = srv.SendPacket(req)

        if reply.code == packet.AccessAccept:
            log.info(f"RADIUS Access-Accept pour {username}")
            return True
        else:
            log.warning(f"RADIUS Access-Reject pour {username}")
            return False

    except Exception as e:
        log.error(f"RADIUS error pour {username}: {e}")
        return False


def radius_accounting(username: str, session_id: str,
                      session_time: int, status: str = "Stop") -> None:
    """
    Envoie un Accounting-Request a NPS pour audit.
    status = 'Start' au debut du round, 'Stop' a la fin.
    """
    try:
        srv = RadiusClient(
            server=RADIUS_SERVER,
            acctport=RADIUS_ACCT_PORT,
            secret=RADIUS_SECRET,
            dict=Dictionary(RADIUS_DICT_PATH),
        )
        srv.timeout = 5

        req = srv.CreateAcctPacket(User_Name=username)
        req["NAS-IP-Address"] = RADIUS_NAS_IP
        req["Acct-Session-Id"] = session_id
        req["Acct-Session-Time"] = session_time
        req["Acct-Status-Type"] = status

        srv.SendPacket(req)
        log.info(f"RADIUS Accounting [{status}] envoye pour {username}")

    except Exception as e:
        log.warning(f"RADIUS accounting error: {e}")


# =============================================================
# STRATEGIE FL CUSTOM
# =============================================================

class IsolationForestStrategy(fl.server.strategy.FedAvg):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.session_ids = {}   # client_cid → session_id
        self.start_times = {}

    def aggregate_fit(self, server_round: int, results, failures):
        if not results:
            log.error(f"Round {server_round} : aucun resultat")
            return None, {}

        log.info(f"\n=== Round {server_round} — Agregation ===")
        log.info(f"Clients participants : {len(results)}")

        # ----- Validation RADIUS pour chaque client -----
        validated_results = []
        for client_proxy, fit_res in results:
            client_username = fit_res.metrics.get("client_id", "unknown")

            if radius_authenticate(client_username):
                validated_results.append((client_proxy, fit_res))
                # Accounting Start
                session_id = f"FL-R{server_round}-{client_username}"
                self.session_ids[client_proxy.cid] = session_id
                radius_accounting(
                    username=client_username,
                    session_id=session_id,
                    session_time=0,
                    status="Start",
                )
            else:
                log.warning(f"Client {client_username} REJETE par RADIUS")

        if not validated_results:
            log.error("Aucun client valide par RADIUS")
            return None, {}

        # ----- Agregation des parametres -----
        client_params = []
        for client_proxy, fit_res in validated_results:
            params = parameters_to_ndarrays(fit_res.parameters)
            client_params.append(params)
            log.info(f"  {fit_res.metrics.get('client_id'):15s} : "
                     f"offset={params[0][0]:+.4f}, "
                     f"events={fit_res.num_examples}")

        offsets = np.array([p[0][0] for p in client_params])
        contaminations = np.array([p[1][0] for p in client_params])

        offset_global = float(np.mean(offsets))
        contamination_global = float(np.mean(contaminations))

        log.info(f"  → Offset global       : {offset_global:+.4f}")
        log.info(f"  → Contamination glob. : {contamination_global:.4f}")

        aggregated = ndarrays_to_parameters([
            np.array([offset_global]),
            np.array([contamination_global]),
        ])

        return aggregated, {
            "offset_global": offset_global,
            "contamination_global": contamination_global,
            "num_clients": len(validated_results),
        }

    def aggregate_evaluate(self, server_round: int, results, failures):
        if not results:
            return None, {}

        log.info(f"\n=== Round {server_round} — Evaluation ===")

        anomaly_rates_weighted = []
        total_samples = 0

        for client_proxy, eval_res in results:
            client_id = eval_res.metrics.get("client_id", "?")
            rate = eval_res.metrics.get("anomaly_rate", 0.0)
            n = eval_res.num_examples

            anomaly_rates_weighted.append(rate * n)
            total_samples += n

            log.info(f"  {client_id:15s} : "
                     f"{rate*100:5.2f}% anomalies "
                     f"sur {n} events")

            # Accounting Stop
            if client_proxy.cid in self.session_ids:
                radius_accounting(
                    username=client_id,
                    session_id=self.session_ids[client_proxy.cid],
                    session_time=300,  # 5 min approx
                    status="Stop",
                )

        avg_rate = sum(anomaly_rates_weighted) / max(total_samples, 1)
        log.info(f"  → Taux d'anomalies global : {avg_rate*100:.2f}%")

        return float(avg_rate), {"avg_anomaly_rate": float(avg_rate)}


# =============================================================
# MAIN
# =============================================================

def main():
    log.info("=" * 55)
    log.info("FL Server — Anomaly Detection")
    log.info("=" * 55)
    log.info(f"FL Address     : {SERVER_ADDRESS}")
    log.info(f"RADIUS Server  : {RADIUS_SERVER}")
    log.info(f"NAS-IP         : {RADIUS_NAS_IP}")
    log.info(f"Rounds         : {NUM_ROUNDS}")
    log.info(f"Clients min    : {MIN_CLIENTS}")
    log.info("En attente des clients...\n")

    strategy = IsolationForestStrategy(
        min_fit_clients=MIN_CLIENTS,
        min_evaluate_clients=MIN_CLIENTS,
        min_available_clients=MIN_CLIENTS,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
    )

    # TLS si certificats disponibles
    certs = None
    if (TLS_CERT_DIR / "ca.crt").exists():
        log.info("TLS active (certificats trouves)")
        certs = (
            (TLS_CERT_DIR / "ca.crt").read_bytes(),
            (TLS_CERT_DIR / "server.crt").read_bytes(),
            (TLS_CERT_DIR / "server.key").read_bytes(),
        )
    else:
        log.warning("TLS desactive — pas de certificats dans ./certs/")

    fl.server.start_server(
        server_address=SERVER_ADDRESS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
        certificates=certs,
    )

    log.info("\n" + "=" * 55)
    log.info("FL training termine !")
    log.info("=" * 55)


if __name__ == "__main__":
    main()
