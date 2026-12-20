"""
split_data.py
A executer sur le FL Server (Ubuntu) UNE SEULE FOIS

Divise les donnees en 2 dossiers : client1/ et client2/
Ces dossiers seront copies sur les clients Windows correspondants

Mapping :
  Client02 (Windows AD) ← client1/ (donnees LAPTOP-1MKMTVPM)
  Client3  (Windows AD) ← client2/ (donnees TMP249-G3-M)
"""

import pandas as pd
import numpy as np
import os

print("=== Split des donnees pour FL ===")

X_train  = np.load("X_train.npy")
X_test   = np.load("X_test.npy")
df_train = pd.read_csv("df_train.csv")
df_test  = pd.read_csv("df_test.csv")

CLIENTS = {
    "client1": "LAPTOP-1MKMTVPM",  # → sera copie sur Client02
    "client2": "TMP249-G3-M",      # → sera copie sur Client3
}

for client_id, machine_name in CLIENTS.items():
    os.makedirs(client_id, exist_ok=True)

    mask_train = (df_train["MachineName"] == machine_name).values
    mask_test  = (df_test["MachineName"]  == machine_name).values

    np.save(f"{client_id}/X_train.npy", X_train[mask_train])
    np.save(f"{client_id}/X_test.npy",  X_test[mask_test])

    df_train[mask_train].reset_index(drop=True).to_csv(
        f"{client_id}/df_train.csv", index=False)
    df_test[mask_test].reset_index(drop=True).to_csv(
        f"{client_id}/df_test.csv",  index=False)

    print(f"\n{client_id} ({machine_name}):")
    print(f"  X_train : {X_train[mask_train].shape}")
    print(f"  X_test  : {X_test[mask_test].shape}")

print("""
=== Etapes suivantes ===
1. Copier le dossier client1/ → Client02 Windows (C:\\FL\\)
2. Copier le dossier client2/ → Client3  Windows (C:\\FL\\)
3. Copier fl_client.py sur les 2 clients Windows
4. Lancer fl_server.py sur Ubuntu
5. Lancer fl_client.py sur chaque Windows
""")
