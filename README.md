# OC Project 8 — Segmentation sémantique d’images routières

Le projet compare des modèles de segmentation sur Cityscapes et expose le modèle choisi via une API et une application de démonstration.

Le périmètre, le benchmark et les livrables sont décrits dans le [document de cadrage](CADRAGE_PROJET.md).

| Dossier | Contenu |
| --- | --- |
| `notebooks/` | Exploration des données et expériences à exécuter sur Kaggle. |
| `src/` | Code Python réutilisable pour les données, les modèles et les métriques. |
| `configs/` | Paramètres des expériences. |
| `data/` | Données et annotations utilisées localement. |
| `docs/` | Documentation technique. |
| `api/` | API de segmentation. |
| `frontend/` | Interface de démonstration. |
| `tests/` | Vérifications du code et du pipeline. |
| `scripts/` | Commandes de préparation et de transfert des notebooks. |
| `artifacts/` | Modèles, figures et résultats exportés localement. |

Les expériences seront exécutées sur Kaggle et suivies avec MLflow sur Databricks. Le fichier `.env.example` liste les paramètres de configuration attendus. Utiliser un fichier `.env` local ou les secrets Kaggle pour les identifiants réels.

Le [guide Kaggle](docs/TRANSFERT_KAGGLE.md) décrit les dépendances, la préparation d’un notebook depuis un commit Git et son envoi sans exécution.
