"""KAN-29 : mesure les temps de reponse de l'API en marche, une requete a la fois.

Usage : python mlops/api/mesurer_latence.py [--url http://127.0.0.1:8000] [--requetes 200]
"""
import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

a = argparse.ArgumentParser(description="Latence de l'API (KAN-29)")
# 127.0.0.1 et non localhost : Windows essaie d'abord IPv6, ce qui fausserait la mesure
a.add_argument("--url", default="http://127.0.0.1:8000")
a.add_argument("--requetes", type=int, default=200)
args = a.parse_args()

corps = (Path(__file__).parent / "exemples" / "requete.json").read_bytes()
requete = urllib.request.Request(f"{args.url}/predict/pm25", data=corps, headers={"Content-Type": "application/json"})
total, inference = [], []
try:
    for i in range(args.requetes + 10):
        debut = time.perf_counter()
        with urllib.request.urlopen(requete, timeout=30) as reponse:
            resultat = json.load(reponse)
        if i >= 10:  # les 10 premieres servent de mise en route
            total.append((time.perf_counter() - debut) * 1000)
            inference.append(resultat["temps_inference_ms"])
except urllib.error.HTTPError as erreur:
    raise SystemExit(f"Arret : l'API a repondu {erreur.code} : {erreur.read().decode()}")
except urllib.error.URLError as erreur:
    raise SystemExit(f"Arret : API injoignable sur {args.url} ({erreur.reason})")

print(f"{resultat['model_name']} version {resultat['model_version']}, {args.requetes} requetes")
for nom, durees in (("reponse complete", total), ("modele seul", inference)):
    print(f"  {nom:16} : mediane {np.median(durees):.1f} ms, p95 {np.percentile(durees, 95):.1f} ms, "
          f"maximum {max(durees):.1f} ms")
