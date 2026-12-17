# Exécuter les notebooks sur Kaggle

Les notebooks sont écrits localement et versionnés sur GitHub. Kaggle exécute les entraînements, puis MLflow sur Databricks reçoit les paramètres, métriques et artefacts. Le transfert prépare une version privée du notebook que l’on peut lancer manuellement dans Kaggle.

## Environnement relevé sur Kaggle

| Composant | Version observée le 17 décembre 2026 | Usage |
| --- | --- | --- |
| Python | `3.13.16` | Exécution des notebooks. |
| TensorFlow | `2.21.0` | Backend des modèles U-Net. |
| Keras | `3.13.2` | Entraînement et export des U-Net. |
| PyTorch | `2.11.0+cu130` | Extraction de caractéristiques avec DINOv2. |
| CUDA de PyTorch | `13.0` | Calcul GPU de la distribution PyTorch. |
| Accélérateur | Deux Tesla T4 | GPU détectés par TensorFlow et PyTorch. |

| Fichier | Rôle |
| --- | --- |
| `requirements.txt` | Bibliothèques communes de manipulation des images, de métriques et de visualisation. |
| `requirements-kaggle.txt` | Bibliothèques communes et client MLflow pour Databricks. Installer dans Kaggle uniquement si nécessaire. |
| `constraints-kaggle.txt` | Versions observées des frameworks préinstallés. Appliquées par pip si une dépendance les requiert. |
| `requirements-dev.txt` | CLI Kaggle pour l’envoi depuis un poste local ou un futur workflow GitHub Actions. |

On utilise les frameworks préinstallés par Kaggle. Le script de transfert repose sur la bibliothèque standard de Python et sur Git pour préparer les fichiers. La CLI Kaggle, version `2.2.5` ou compatible avec `--no-run`, est requise au moment de l’envoi.

## Préparer puis transférer un notebook

1. Enregistrer le notebook sous `notebooks/`. Commiter le notebook et les fichiers d’expérience associés, puis pousser le commit vers GitHub. Le script lit la révision `HEAD` par défaut. `--revision <SHA>` permet de cibler un commit précis.
2. Préparer la copie destinée à Kaggle depuis la racine du projet. Remplacer le chemin par le nom du notebook commité et garder le même `--id` pour ses mises à jour.

   ```powershell
   python scripts/push_kaggle.py notebooks/01_baseline.ipynb --id mouhamadoudiagne/oc-p8-baseline --title "OC P8 Baseline"
   ```

   Le dossier affiché sous `.kaggle-staging/` contient le notebook et son `kernel-metadata.json`. Les sorties de cellules sont effacées de la copie. Une première cellule déballe, dans `/kaggle/working`, une archive de `src/`, `configs/` et des fichiers de dépendances Kaggle présents dans le même commit. Ce mécanisme permet de retrouver le code associé au notebook, même si le dépôt GitHub est privé. Les données Cityscapes sont fournies séparément comme entrée Kaggle.
3. Pour effectuer l’envoi lorsque la CLI est disponible, établir la connexion avec `kaggle auth login`, puis relancer la commande avec `--push`. Ajouter `--dataset proprietaire/jeu-cityscapes` lorsque la source Cityscapes est disponible sur Kaggle. L’option `--dataset` peut être répétée pour plusieurs entrées.

   ```powershell
   python scripts/push_kaggle.py notebooks/01_baseline.ipynb --id mouhamadoudiagne/oc-p8-baseline --title "OC P8 Baseline" --push
   ```

   Le script appelle `kaggle kernels push -p <dossier> --no-run`. Cette commande enregistre une version sur Kaggle sans démarrer l’exécution. Le premier envoi sert à créer le notebook distant et les suivants réutilisent le même identifiant. Le profil demandé est **privé**, avec **GPU T4 x2** et accès Internet pour Databricks et les poids préentraînés.
4. Ouvrir le notebook dans Kaggle, vérifier les entrées et lancer les cellules depuis l’éditeur. Pour conserver un résultat d’exécution complet, utiliser **Save Version → Save & Run All**.

La cellule d’initialisation expose `OC_P8_PROJECT_ROOT` pour retrouver les fichiers du projet dans Kaggle et `OC_P8_GIT_COMMIT` pour associer le run MLflow au commit. Les identifiants Databricks sont configurés dans les secrets Kaggle. Pendant le premier essai, vérifier l’accès aux données, la remontée d’une métrique et la récupération d’un artefact dans Databricks.

## Références

- [CLI Kaggle, envoi d’un notebook et option `--no-run`](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)
- [CLI Kaggle, format du fichier `kernel-metadata.json`](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md)
- [MLflow, connexion à un espace Databricks](https://mlflow.org/docs/latest/ml/getting-started/running-notebooks/)
