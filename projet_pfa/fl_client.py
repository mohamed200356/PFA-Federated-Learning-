"""
fl_client.py
A executer sur chaque client Windows (Client02 et Client3)

Lancement Client02 :
    python fl_client.py --client_id Client02

Lancement Client3 :
    python fl_client.py --client_id Client3

Prerequisites :
    pip install flwr scikit-learn numpy joblib
    Fichiers presents : X_train.npy, X_test.npy

Architecture :
    - Le client utilise son nom AD (Client02 ou Client3) pour s'identifier
    - Le FL Server le valide via RADIUS contre le groupe FL-Participants
    - Si OK → entraine IsolationForest local + envoie offset au serveur
    - Si KO → connexion refusee
"""

import argparse
import flwr as fl
import numpy as np
import joblib
import logging
import socket
from pathlib import Path
from sklearn.ensemble import IsolationForest

# =============================================================
# CONFIG
# =============================================================

DEFAULT_FL_SERVER = "192.168.0.1:8080"
TLS_CA_FILE       = "ca.crt"   # certificat racine AD CS

# =============================================================
# LOGGING
# =============================================================

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("fl-client")

# =============================================================
# ARGS
# =============================================================

parser = argparse.ArgumentParser()
parser.add_argument("--server", type=str, default=DEFAULT_FL_SERVER,
                    help="Adresse du FL server (ex: 192.168.0.1:8080)")
parser.add_argument("--client_id", type=str,
                    default=socket.gethostname(),
                    help="Nom AD du client (ex: Client02)")
args = parser.parse_args()

# =============================================================
# CHARGEMENT DES DONNEES LOCALES
# =============================================================

log.info("=" * 55)
log.info(f"FL Client : {args.client_id}")
log.info(f"FL Server : {args.server}")
log.info("=" * 55)

if not Path("X_train.npy").exists():
    log.error("X_train.npy introuvable dans le dossier courant")
    log.error("Copier X_train.npy et X_test.npy avant de lancer ce script")
    exit(1)

X_train = np.load("X_train.npy")
X_test  = np.load("X_test.npy")

log.info(f"X_train : {X_train.shape}")
log.info(f"X_test  : {X_test.shape}")

# =============================================================
# CLIENT FLOWER
# =============================================================

class AnomalyClient(fl.client.NumPyClient):
    """
    Client FL pour detection d'anomalies dans logs Windows.

    Workflow par round :
      1. fit()      : entraine IsolationForest local sur X_train
                      retourne offset_ + contamination au serveur
      2. evaluate() : applique l'offset global agrege
                      retourne le taux d'anomalies sur X_test
    """

    def __init__(self):
        self.model = IsolationForest(
            n_estimators=100,
            contamination=0.02,
            random_state=42,
            n_jobs=-1,
        )
        self.contamination = 0.02
        self.round = 0

    def get_parameters(self, config):
        offset = getattr(self.model, "offset_", -0.5)
        return [
            np.array([float(offset)]),
            np.array([float(self.contamination)]),
        ]

    def fit(self, parameters, config):
        self.round += 1
        log.info(f"\n--- Round {self.round} : Fit ---")

        # Si le serveur a envoye une contamination globale, on l'applique
        if len(parameters) >= 2:
            global_contamination = float(parameters[1][0])
            if 0 < global_contamination < 0.5:
                self.contamination = global_contamination
                self.model.set_params(contamination=global_contamination)
                log.info(f"Contamination globale appliquee : "
                         f"{global_contamination:.4f}")

        log.info(f"Entrainement local sur {len(X_train)} events...")
        self.model.fit(X_train)
        log.info(f"Offset local : {self.model.offset_:+.4f}")

        joblib.dump(self.model, f"iforest_{args.client_id}.pkl")

        return self.get_parameters(config), len(X_train), {
            "client_id": args.client_id,
            "offset": float(self.model.offset_),
        }

    def evaluate(self, parameters, config):
        log.info(f"\n--- Round {self.round} : Evaluate ---")

        # Appliquer l'offset global du serveur
        if len(parameters) >= 1:
            global_offset = float(parameters[0][0])
            self.model.offset_ = global_offset
            log.info(f"Offset global applique : {global_offset:+.4f}")

        preds  = self.model.predict(X_test)
        scores = self.model.score_samples(X_test)

        n_anomalies = int((preds == -1).sum())
        anomaly_rate = n_anomalies / len(X_test)

        log.info(f"Anomalies : {n_anomalies} / {len(X_test)} "
                 f"({anomaly_rate*100:.2f}%)")

        np.save(f"anomalies_{args.client_id}.npy", preds)
        np.save(f"scores_{args.client_id}.npy",   scores)

        loss = float(-scores.mean())
        return loss, len(X_test), {
            "client_id": args.client_id,
            "anomaly_rate": float(anomaly_rate),
            "n_anomalies": n_anomalies,
        }


# =============================================================
# MAIN
# =============================================================

def main():
    client = AnomalyClient()

    # TLS si certificat CA disponible
    root_certs = None
    if Path(TLS_CA_FILE).exists():
        log.info("TLS active (ca.crt trouve)")
        root_certs = Path(TLS_CA_FILE).read_bytes()
    else:
        log.warning(f"TLS desactive — {TLS_CA_FILE} introuvable")

    fl.client.start_numpy_client(
        server_address=args.server,
        client=client,
        root_certificates=root_certs,
    )

    log.info("\n" + "=" * 55)
    log.info(f"Client {args.client_id} : training termine !")
    log.info(f"  Modele      : iforest_{args.client_id}.pkl")
    log.info(f"  Anomalies   : anomalies_{args.client_id}.npy")
    log.info(f"  Scores      : scores_{args.client_id}.npy")
    log.info("=" * 55)


if __name__ == "__main__":
    main()
