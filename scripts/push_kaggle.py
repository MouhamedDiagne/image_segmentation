"""Prepare a notebook from a Git commit and optionally send it to Kaggle."""

import argparse
import base64
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATHS = (
    "src", "configs", "requirements.txt", "requirements-kaggle.txt",
    "constraints-kaggle.txt",
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def prepare(notebook_path, kernel_id, title, revision, datasets):
    commit = git("rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}").decode().strip()
    notebook = json.loads(git("show", f"{commit}:{notebook_path}"))
    if notebook.get("nbformat") != 4 or not isinstance(notebook.get("cells"), list):
        raise ValueError("Le fichier doit etre un notebook Jupyter au format 4.")

    tracked_paths = set(git("ls-tree", "--name-only", commit).decode().splitlines())
    bundle_paths = [path for path in BUNDLE_PATHS if path in tracked_paths]
    if not bundle_paths:
        raise ValueError("Aucun fichier de code ou de configuration a joindre au notebook.")
    archive = git("archive", "--format=zip", commit, "--", *bundle_paths)
    encoded = base64.b64encode(archive).decode("ascii")
    bootstrap = {
        "cell_type": "code",
        "metadata": {"tags": ["oc-p8-bootstrap"]},
        "execution_count": None,
        "outputs": [],
        "source": [
            "from base64 import b64decode\n",
            "from io import BytesIO\n",
            "import os\n",
            "from pathlib import Path\n",
            "import sys\n",
            "from zipfile import ZipFile\n",
            "\n",
            f"project_root = Path('/kaggle/working/oc-project-8/{commit}')\n",
            "project_root.mkdir(parents=True, exist_ok=True)\n",
            f"with ZipFile(BytesIO(b64decode({encoded!r}))) as bundle:\n",
            "    bundle.extractall(project_root)\n",
            "sys.path[:0] = [str(project_root / 'src'), str(project_root)]\n",
            "os.environ['OC_P8_PROJECT_ROOT'] = str(project_root)\n",
            f"os.environ['OC_P8_GIT_COMMIT'] = {commit!r}\n",
            f"print('OC Project 8 - Git {commit}')\n",
        ],
    }
    if notebook.get("nbformat_minor", 0) >= 5:
        bootstrap["id"] = f"oc-p8-{commit[:12]}"
    for cell in notebook["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    notebook.get("metadata", {}).pop("widgets", None)
    notebook["cells"].insert(0, bootstrap)

    slug = kernel_id.split("/", 1)[1]
    staging_root = ROOT / ".kaggle-staging"
    staging_root.mkdir(exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=f"{slug}-", dir=staging_root))
    code_file = notebook_path.name
    metadata = {
        "id": kernel_id,
        "title": title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "true",
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": datasets,
        "competition_sources": [],
        "kernel_sources": [],
    }
    for filename, content in ((code_file, notebook), ("kernel-metadata.json", metadata)):
        (staging_dir / filename).write_text(
            json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return staging_dir, commit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", help="Chemin versionne, par exemple notebooks/01_baseline.ipynb")
    parser.add_argument("--id", required=True, help="Identifiant Kaggle owner/slug")
    parser.add_argument("--title", required=True, help="Titre du notebook sur Kaggle")
    parser.add_argument("--revision", default="HEAD", help="Commit Git a publier")
    parser.add_argument("--dataset", action="append", default=[], help="Dataset Kaggle owner/slug, repetable")
    parser.add_argument("--push", action="store_true", help="Envoie la version sur Kaggle sans execution")
    args = parser.parse_args()

    path = PurePosixPath(args.notebook.replace("\\", "/"))
    if path.parts[:1] != ("notebooks",) or ".." in path.parts or path.suffix != ".ipynb":
        parser.error("Le notebook doit etre un fichier .ipynb sous notebooks/.")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*/[a-z0-9][a-z0-9-]*", args.id):
        parser.error("--id doit respecter le format owner/slug.")

    try:
        staging_dir, commit = prepare(path, args.id, args.title, args.revision, args.dataset)
        print(f"Commit : {commit}\nDossier prepare : {staging_dir}", flush=True)
        if args.push:
            kaggle = shutil.which("kaggle")
            if not kaggle:
                parser.exit(1, "La CLI Kaggle n'est pas disponible sur le PATH.\n")
            subprocess.run([kaggle, "kernels", "push", "-p", str(staging_dir), "--no-run"], check=True)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Echec de la preparation ou du transfert : {error}\n")


if __name__ == "__main__":
    main()
