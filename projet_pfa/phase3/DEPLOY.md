# Phase 3-4 — Guide de déploiement PFA

Federated Learning avec Flower + RADIUS (NPS) + mTLS (AD CS) + SecAgg+

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│ DC01.nord.corp (192.168.0.47)                                   │
│  ├─ AD DS — domaine nord.corp + groupe FL-Participants          │
│  ├─ AD CS — CA "FL-Root-CA" (auto-enrollment GPO)               │
│  └─ NPS RADIUS (ports 1812/1813 UDP, FL-Policy)                 │
└──────────────┬──────────────────────────────────────────────────┘
               │ RADIUS Access-Request (PAP)
               │
┌──────────────▼──────────────────────────────────────────────────┐
│ FL Server Ubuntu (192.168.0.1, flserver.nord.corp)              │
│  ├─ Auth Server HTTPS (port 8443, mTLS)                         │
│  └─ Flower gRPC (port 8444, mTLS, FedAvg + SecAgg+)             │
└──────────────▲──────────────────────────────────────────────────┘
               │ gRPC + token HMAC
   ┌───────────┼─────────────┬─────────────┐
   │           │             │             │
┌──┴──────┐ ┌──┴──────┐ ┌────┴────┐ ┌────┴────┐
│CLIENT01 │ │CLIENT02 │ │ CLIENT3 │ │  ...    │
│fl-cli01 │ │fl-cli02 │ │fl-cli03 │ │         │
│data:64  │ │data:68  │ │data:49  │ │         │
└─────────┘ └─────────┘ └─────────┘ └─────────┘
```

---

## Partie 1 — Setup FL Server (Ubuntu 192.168.0.1)

### 1.1 Préparer les répertoires

```bash
sudo mkdir -p /opt/pfa/{data,output_phase3} /etc/flower/certs
sudo chown -R $USER:$USER /opt/pfa /etc/flower
```

### 1.2 Copier les données Phase 1

Depuis ton poste:
```bash
scp phase1_output.zip ubuntu@192.168.0.1:/tmp/
ssh ubuntu@192.168.0.1
unzip /tmp/phase1_output.zip -d /opt/pfa/data/
ls /opt/pfa/data/
# Doit contenir: server_test.npz, centralized_train.npz,
#                client01_train.npz, client02_train.npz, client03_train.npz,
#                metadata.pkl
```

### 1.3 Copier les certificats

```bash
# /etc/flower/certs/ doit contenir:
#   FL-Root-CA.pem   (cert public de la CA)
#   server.crt       (cert serveur signé par la CA — voir Partie 4)
#   server.key       (clé privée serveur)
ls -la /etc/flower/certs/
chmod 600 /etc/flower/certs/server.key
chmod 644 /etc/flower/certs/{server.crt,FL-Root-CA.pem}
```

### 1.4 Installer les dépendances Python

```bash
sudo apt install -y python3.10-venv python3-pip
cd /opt/pfa
python3.10 -m venv venv
source venv/bin/activate
git clone <ton-repo>/phase3 /opt/pfa/phase3
# OU copie le dossier phase3/ depuis le zip livré
cd /opt/pfa
pip install -r phase3/requirements.txt
```

### 1.5 Tester RADIUS depuis Ubuntu (avant de lancer le FL)

```bash
cd /opt/pfa
source venv/bin/activate
export RADIUS_SECRET='<votre-secret-radius>'
python -m phase3.test_radius fl-client01 'PfaFL!Client01@2026'
```

**Résultat attendu:** `✓ Access-Accept`

Si **Access-Reject:** vérifier que `fl-client01` est dans `FL-Participants` et que la NPS Policy `FL-Policy` autorise PAP.

### 1.6 Lancer le FL Server

```bash
cd /opt/pfa
source venv/bin/activate
export RADIUS_SECRET='<votre-secret-radius>'
export DATA_DIR=/opt/pfa/data
export OUT_DIR=/opt/pfa/output_phase3
python -m phase3.server.fl_server
```

**Le serveur attend les 3 clients sur les ports 8443 (auth) + 8444 (Flower).**

---

## Partie 2 — Setup chaque Client Windows (CLIENT01/02/03)

### 2.1 Préparer les répertoires

```powershell
New-Item -Path C:\PFA\data -ItemType Directory -Force
New-Item -Path C:\PFA\certs -ItemType Directory -Force
New-Item -Path C:\PFA\code -ItemType Directory -Force
```

### 2.2 Copier les fichiers

| Source | Destination | Contenu |
|---|---|---|
| `clientXX_train.npz` (Phase 1) | `C:\PFA\data\client_train.npz` | données locales (XX = 01/02/03) |
| `metadata.pkl` (Phase 1) | `C:\PFA\data\metadata.pkl` | encoder + scaler |
| `FL-Root-CA.pem` (DC) | `C:\PFA\certs\FL-Root-CA.pem` | cert racine |
| Cert machine (auto-enrolled) | `C:\PFA\certs\client.crt` + `client.key` | voir 2.3 |
| Code phase3/ | `C:\PFA\code\phase3\` | code Python |

### 2.3 Exporter le cert machine en .crt + .key

PowerShell admin sur le client:
```powershell
# Trouver le cert machine émis par FL-Root-CA
$cert = Get-ChildItem Cert:\LocalMachine\My | `
  Where-Object { $_.Issuer -like "*FL-Root-CA*" } | `
  Select-Object -First 1
Write-Host "Subject: $($cert.Subject)"
Write-Host "Thumbprint: $($cert.Thumbprint)"

# Exporter en PFX (cert + clé privée)
$pwd = ConvertTo-SecureString -String "TempExport2026!" -Force -AsPlainText
Export-PfxCertificate -Cert $cert -FilePath C:\PFA\certs\client.pfx -Password $pwd

# Convertir PFX → PEM (cert) + KEY (clé privée) avec OpenSSL
# (installer OpenSSL: choco install openssl OU télécharger https://slproweb.com/products/Win32OpenSSL.html)
& 'C:\Program Files\OpenSSL-Win64\bin\openssl.exe' pkcs12 `
  -in C:\PFA\certs\client.pfx -out C:\PFA\certs\client.crt -nokeys `
  -password pass:TempExport2026!
& 'C:\Program Files\OpenSSL-Win64\bin\openssl.exe' pkcs12 `
  -in C:\PFA\certs\client.pfx -out C:\PFA\certs\client.key -nocerts -nodes `
  -password pass:TempExport2026!

# Sécuriser
Remove-Item C:\PFA\certs\client.pfx
icacls C:\PFA\certs\client.key /inheritance:r /grant:r SYSTEM:F /grant:r Administrators:F
```

### 2.4 Installer Python 3.10 + dépendances

```powershell
# Python 3.10 doit déjà être installé (vérifier)
python --version  # Python 3.10.x

# Créer venv
cd C:\PFA
python -m venv venv
.\venv\Scripts\Activate.ps1

# Installer dépendances
pip install -r C:\PFA\code\phase3\requirements.txt
```

### 2.5 Tester la résolution DNS et la connexion

```powershell
Test-NetConnection -ComputerName flserver.nord.corp -Port 8443
Test-NetConnection -ComputerName flserver.nord.corp -Port 8444
# Les deux doivent montrer TcpTestSucceeded : True
```

Si DNS ne résout pas `flserver.nord.corp`, ajouter dans `C:\Windows\System32\drivers\etc\hosts`:
```
192.168.0.1   flserver.nord.corp flserver
```

### 2.6 Lancer le client (CLIENT01)

```powershell
cd C:\PFA
.\venv\Scripts\Activate.ps1

# Variables d'env (à adapter par client: 01/02/03)
$env:FL_CLIENT_USER = "fl-client01"
$env:FL_CLIENT_PASS = "PfaFL!Client01@2026"
$env:CLIENT_DATA_FILE = "C:\PFA\data\client_train.npz"
$env:CLIENT_CERT = "C:\PFA\certs\client.crt"
$env:CLIENT_KEY = "C:\PFA\certs\client.key"
$env:CERTS_DIR = "C:\PFA\certs"

# Pour que la lib trouve FL-Root-CA.pem
$env:CA_CERT = "C:\PFA\certs\FL-Root-CA.pem"

cd C:\PFA\code
python -m phase3.client.fl_client
```

**Le client va:**
1. Se connecter au port 8443 (auth) → soumettre `fl-client01` + password à RADIUS
2. Recevoir un jeton de session
3. Se connecter au port 8444 (Flower) avec le jeton
4. Participer aux 30 rondes d'entraînement

---

## Partie 3 — Lancer l'entraînement complet

### Ordre de démarrage strict

1. **DC01:** vérifier que NPS tourne (`Get-Service IAS`)
2. **FL Server:** lancer `python -m phase3.server.fl_server`
3. **CLIENT01:** lancer `python -m phase3.client.fl_client`
4. **CLIENT02:** lancer `python -m phase3.client.fl_client`
5. **CLIENT3:** lancer `python -m phase3.client.fl_client`

### Logs attendus (FL Server)

```
2026-04-30 14:23:01 [INFO] auth_server: Auth server listening on https://0.0.0.0:8443 (mTLS, RADIUS→192.168.0.47:1812)
2026-04-30 14:23:01 [INFO] fl_server: Flower gRPC démarrage sur 0.0.0.0:8444 (mTLS)
2026-04-30 14:23:42 [INFO] auth: Access-Request → 192.168.0.47:1812 for user=fl-client01
2026-04-30 14:23:42 [INFO] auth: Access-Accept for user=fl-client01
2026-04-30 14:23:42 [INFO] auth_server: auth attempt: user=fl-client01 peer_cn=CLIENT01.nord.corp peer=192.168.0.40
...
2026-04-30 14:24:15 [INFO] fl_strategy: Round  1 | loss=2.1245 acc=0.130 f1_macro=0.108 f1_weighted=0.115
2026-04-30 14:24:48 [INFO] fl_strategy: Round  2 | loss=1.9134 acc=0.196 f1_macro=0.187 f1_weighted=0.193
...
2026-04-30 14:32:11 [INFO] fl_strategy: Round 30 | loss=1.1872 acc=0.500 f1_macro=0.553 f1_weighted=0.534
2026-04-30 14:32:11 [INFO] fl_server: Meilleur F1 macro: 0.5614 (ronde 27)
```

### Sortie

`/opt/pfa/output_phase3/`:
- `mlp_federated_best.pt` — meilleur modèle global (à comparer avec `mlp_centralized.pt` Phase 2)
- `history.json` — métriques par ronde

---

## Partie 4 — Signature du certificat serveur (à faire UNE FOIS)

Si `/etc/flower/certs/server.crt` n'existe pas encore, signer le CSR:

### 4.1 Sur DC01 (PowerShell admin)

```powershell
# Le server.csr doit être copié de Ubuntu vers C:\certs\
# Via SCP, partage SMB, ou clé USB

cd C:\certs
certreq -submit -attrib "CertificateTemplate:WebServer" `
  -config "DC01.nord.corp\FL-Root-CA" `
  server.csr server.crt
```

### 4.2 Vérifier sur Ubuntu

```bash
# Copier server.crt de DC01 vers /etc/flower/certs/server.crt
openssl x509 -in /etc/flower/certs/server.crt -noout -subject -issuer -dates
```

Attendu:
```
subject = CN = flserver.nord.corp
issuer  = DC = corp, DC = nord, CN = FL-Root-CA
notBefore=Apr 28 ...
notAfter=Apr 28 ...  (1-2 ans plus tard)
```

---

## Partie 5 — Dépannage

| Symptôme | Cause probable | Solution |
|---|---|---|
| `RADIUS timeout` | Port 1812 UDP bloqué | `sudo ufw allow from 192.168.0.1 to 192.168.0.47 port 1812 proto udp` côté DC |
| `Access-Reject` | User pas dans FL-Participants OU password incorrect | `Get-ADGroupMember FL-Participants` + reset password |
| `Access-Reject` mais user OK | NPS Policy n'autorise pas PAP | Onglet Constraints → Authentication Methods → cocher PAP |
| TLS handshake fail | Cert serveur pas signé par FL-Root-CA | Refaire `certreq -submit` |
| `subject_alt_name` mismatch | Cert serveur a CN ≠ flserver.nord.corp | Régénérer le CSR avec le bon SAN |
| Client ne se connecte pas au 8444 | Firewall Ubuntu bloque | `sudo ufw allow 8443,8444/tcp` |
| `Pas assez de clients authentifiés` | Moins de 3 clients connectés | Lancer les 3 clients avant timeout serveur |

### Logs détaillés

```bash
# Côté serveur Ubuntu
DEBUG=1 python -m phase3.server.fl_server 2>&1 | tee /var/log/fl_server.log

# Côté client Windows
python -m phase3.client.fl_client 2>&1 | Tee-Object C:\PFA\fl_client.log
```

---

## Partie 6 — Validation finale Phase 3

Critères de succès:

- [ ] Les 3 clients passent l'auth RADIUS (logs `Access-Accept`)
- [ ] mTLS handshake OK pour chaque client (pas d'erreur `bad certificate`)
- [ ] 30 rondes Flower complétées sans perte de client
- [ ] `mlp_federated_best.pt` généré
- [ ] F1 macro final ≥ 0.50 (≥ 80% du baseline Phase 2 = 0.607)

Si les 5 critères passent: **Phase 3-4 réussie**, on peut passer à Phase 5 (détection temps réel).

---

## Annexe — Variables d'environnement

| Variable | Défaut | Description |
|---|---|---|
| `FL_SERVER_HOST` | `flserver.nord.corp` | FQDN serveur |
| `FL_SERVER_IP` | `192.168.0.1` | IP serveur |
| `FL_AUTH_PORT` | `8443` | Port HTTPS auth |
| `FL_TRAIN_PORT` | `8444` | Port Flower gRPC |
| `RADIUS_HOST` | `192.168.0.47` | DC01 |
| `RADIUS_PORT` | `1812` | UDP |
| `RADIUS_SECRET` | (vide) | **OBLIGATOIRE** |
| `AD_DOMAIN` | `nord.corp` | |
| `AD_GROUP` | `FL-Participants` | |
| `NUM_ROUNDS` | `30` | rondes FL |
| `LOCAL_EPOCHS` | `3` | epochs/ronde/client |
| `BATCH_SIZE` | `32` | |
| `LEARNING_RATE` | `0.001` | |
| `DATA_DIR` | `/opt/pfa/data` | |
| `OUT_DIR` | `/opt/pfa/output_phase3` | |
