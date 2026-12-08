"""Generate the two lightweight visual288 Colab notebooks."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_REPO = "https://github.com/sgimayank/06Dec.git"

COMMON = {
    "amb": {
        "title": "AMB-DSGDN + visual288 replacement",
        "upstream": "https://github.com/wys-ljq/AMB-DSGDN.git",
        "repo_dir": "AMB-DSGDN",
        "runner": "run_amb.py",
        "epochs": "2",
        "full_epochs": "20",
        "extra": "--batch-size 64 --windows 6 --lr 0.00005 --l2 0.000075 --dropout 0.11 --hidden-dim 512 --n-head 8 --q-base 0.2 --lam 0.9 --p-exe 0.2",
        "data_note": "AMB-DSGDN hard-codes data/meld_multimodal_features.pkl internally, so the notebook copies the swapped pickle there.",
    },
    "digemo": {
        "title": "DiGemo + visual288 replacement",
        "upstream": "https://github.com/xchilryhkang/DiGemo.git",
        "repo_dir": "DiGemo",
        "runner": "run_digemo.py",
        "epochs": "2",
        "full_epochs": "50",
        "extra": "--batch-size 16 --lr 5e-6 --l2 1e-5 --hidden-dim 512 --win 4 4 --heter-n-layers 2 2 2 --dropout-1 0.2 --dropout-2 0.3 --gammas 1.0 0.2 1.0 --num-heads 32 --temp 10.0 --seeds 260",
        "data_note": "DiGemo accepts the replacement pickle path directly.",
    },
}


def md(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True)}


def overview(spec):
    return md(f"""# {spec['title']}

This notebook tests an exact-342 hybrid visual channel: the corrected, utterance-pooled **visual288** representation plus a compressed version of the original DenseNet visual features:

- 260 dimensions: mean/std/max blendshape, mean-abs/std velocity
- 24 dimensions: mean/std/max HSEmotion probabilities
- 4 dimensions: duration, valid fraction, interpolated fraction, has-visual flag
- in default **hybrid** mode, dimensions 288:342 contain a train-only 54-component PCA compression of the original DenseNet visual channel
- set `V288_FEATURE_MODE=replacement` to use zeros in dimensions 288:342 instead

## Before running

Add R2 credentials in Colab **Secrets** as `R2_AK` and `R2_SK`, or set them as environment variables before launching. Values are never printed.

## Runtime

Default is a short **{spec['epochs']}-epoch smoke test** to validate plumbing. After it completes successfully, change `EPOCHS` to **{spec['full_epochs']}** for the fuller recipe. GPU runtime is recommended.

{spec['data_note']}

The notebook pulls this pipeline from GitHub, clones the upstream model repository, builds/downloads the replacement pickle, trains, and uploads artifacts back to R2 under a timestamped prefix.
""")


def config(model, spec):
    return code(f'''#@title 1. Configuration
import os, pathlib, subprocess, sys, time, shutil

PROJECT_REPO = os.environ.get("PROJECT_REPO", "{PROJECT_REPO}")
PROJECT_BRANCH = os.environ.get("PROJECT_BRANCH", "main")
PROJECT_DIR = pathlib.Path("/content/publication_reverse_engineering")
PIPELINE = PROJECT_DIR / "08_Dec_Continue" / "visual288_pipeline"
MODEL = "{model}"
EPOCHS = int(os.environ.get("V288_EPOCHS", "{spec['epochs']}"))
FEATURE_MODE = os.environ.get("V288_FEATURE_MODE", "hybrid")
RUN_TAG = os.environ.get("V288_RUN_TAG") or f"v288_{model}_" + FEATURE_MODE + "_" + time.strftime("%Y%m%d_%H%M%S", time.gmtime())
OUTROOT = pathlib.Path("/content/v288_out") / RUN_TAG
OUTROOT.mkdir(parents=True, exist_ok=True)
print("run tag:", RUN_TAG)
print("epochs :", EPOCHS)
print("feature mode:", FEATURE_MODE)
print("outdir :", OUTROOT)
''')


def clone_project():
    return code('''#@title 2. Pull the visual288 pipeline from GitHub
if not (PROJECT_DIR / ".git").exists():
    subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", "--branch", PROJECT_BRANCH, PROJECT_REPO, str(PROJECT_DIR)], check=True)
    subprocess.run(["git", "sparse-checkout", "set", "08_Dec_Continue/visual288_pipeline"], cwd=PROJECT_DIR, check=True)
else:
    subprocess.run(["git", "fetch", "origin", PROJECT_BRANCH], cwd=PROJECT_DIR, check=True)
    subprocess.run(["git", "checkout", PROJECT_BRANCH], cwd=PROJECT_DIR, check=True)
    subprocess.run(["git", "pull", "--ff-only", "origin", PROJECT_BRANCH], cwd=PROJECT_DIR, check=True)
sys.path.insert(0, str(PIPELINE))
print("pipeline:", PIPELINE)
print("files:", sorted(p.name for p in PIPELINE.glob("*.py")))
''')


def venv():
    return code('''#@title 3. Create the training environment
VENV = pathlib.Path("/content/venv-v288")
PY = str(VENV / "bin" / "python")
if not pathlib.Path(PY).exists():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    UV = shutil.which("uv") or os.path.expanduser("~/.local/bin/uv")
    subprocess.run([UV, "venv", "--python", "3.10", str(VENV)], check=True)
    subprocess.run([UV, "pip", "install", "--python", PY, "--index-url", "https://download.pytorch.org/whl/cu118", "torch==2.0.0"], check=True)
    subprocess.run([UV, "pip", "install", "--python", PY,
        "numpy==1.26.4", "pandas==2.2.2", "scikit-learn==1.4.2", "scipy==1.11.4",
        "boto3", "thop", "tensorboardX", "matplotlib", "seaborn"], check=True)
print(subprocess.check_output([PY, "-c", "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"], text=True))
''')


def clone_upstream(spec):
    return code(f'''#@title 4. Clone upstream model repository
UPSTREAM_URL = "{spec['upstream']}"
REPO = pathlib.Path("/content/{spec['repo_dir']}")
if not (REPO / ".git").exists():
    subprocess.run(["git", "clone", "--depth", "1", UPSTREAM_URL, str(REPO)], check=True)
print("upstream HEAD:", subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip())
''')


def prepare(model, spec):
    copy_block = ""
    if model == "amb":
        copy_block = '''
# AMB's train.py hard-codes this relative pickle path.
amb_data = REPO / "data" / "meld_multimodal_features.pkl"
amb_data.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(PREPARED, amb_data)
DATA_ARG = str(amb_data)
print("copied replacement pickle to AMB hard-coded path:", DATA_ARG)
'''
    else:
        copy_block = '''
DATA_ARG = str(PREPARED)
print("using replacement pickle directly:", DATA_ARG)
'''
    return code(f'''#@title 5. Build/download the visual288 replacement pickle
cmd = [PY, str(PIPELINE / "prepare_visual288_data.py"), "--model", MODEL, "--workdir", "/content/visual288_work", "--feature-mode", FEATURE_MODE]
print("$", " ".join(cmd), flush=True)

# The venv subprocess cannot read Colab Secrets by itself, so fetch them in
# the notebook kernel and pass them through the environment without printing them.
run_env = dict(os.environ)
secret_aliases = {{"R2_AK": ("R2_AK", "r2_AK"), "R2_SK": ("R2_SK", "r2_SK")}}
try:
    from google.colab import userdata
except Exception:
    userdata = None
for key, aliases in secret_aliases.items():
    for alias in aliases:
        value = run_env.get(alias) or (userdata.get(alias) if userdata is not None else None)
        if value:
            run_env[key] = value
            os.environ[key] = value
            break
missing = [key for key in ("R2_AK", "R2_SK") if not run_env.get(key)]
if missing:
    raise RuntimeError(
        "Missing " + ", ".join(missing) + ". Open Colab Secrets, add R2_AK/r2_AK and R2_SK/r2_SK, "
        "enable notebook access to both secrets, then rerun this cell. Values should never be pasted into cells."
    )
print("R2 credentials detected; values are hidden")
prep = subprocess.run(cmd, env=run_env, text=True, capture_output=True)
if prep.stdout:
    print(prep.stdout)
if prep.stderr:
    print(prep.stderr, file=sys.stderr)
if prep.returncode != 0:
    raise RuntimeError(f"prepare_visual288_data.py failed with exit code {{prep.returncode}}; see output above")
suffix = "visual288" if FEATURE_MODE == "replacement" else "visual342hybrid"
PREPARED = pathlib.Path("/content/visual288_work") / (f"{model}_meld_" + suffix + ".pkl")
if not PREPARED.exists():
    raise FileNotFoundError(PREPARED)
print("prepared:", PREPARED, PREPARED.stat().st_size, "bytes")
audit = PREPARED.with_suffix(".audit.json")
if audit.exists():
    print(audit.read_text()[:4000])
{copy_block}
''')


def execute(model, spec):
    return code(f'''#@title 6. Train smoke test
runner = PIPELINE / "{spec['runner']}"
cmd = [PY, str(runner), "--repo", str(REPO), "--data", DATA_ARG, "--outdir", str(OUTROOT), "--epochs", str(EPOCHS)] + "{spec['extra']}".split()
print("$", " ".join(cmd), flush=True)
env = dict(os.environ)
env["PYTHONPATH"] = str(PIPELINE) + os.pathsep + str(REPO)
t0 = time.time()
proc = subprocess.Popen(cmd, cwd=REPO, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
lines = []
for line in proc.stdout:
    lines.append(line.rstrip("\\n"))
    print(line, end="", flush=True)
rc = proc.wait()
wall = time.time() - t0
pathlib.Path(OUTROOT, "stdout.log").write_text("\\n".join(lines) + "\\n", encoding="utf-8")
print(f"exit={{rc}} wall={{wall:.1f}}s")
if rc != 0:
    raise SystemExit(f"runner failed with {{rc}}; see stdout.log")
''')


def upload(model, spec):
    return code(f'''#@title 7. Upload artifacts to R2 and print summary
import exp2_lib as L
client = L.r2_client()
prefix = f"results/visual288/{{MODEL}}/{{RUN_TAG}}"
keys = L.r2_put_tree(client, str(OUTROOT), prefix)
print(f"uploaded {{len(keys)}} files to {{prefix}}")
summary = OUTROOT / "summary.md"
if not summary.exists():
    nested = sorted(OUTROOT.glob("seed_*/summary.md"))
    if nested:
        summary = nested[0]
if summary.exists():
    print("\\n" + "=" * 78)
    print(summary.read_text(encoding="utf-8"))
else:
    print("summary.md not found; inspect", OUTROOT)
''')


def notes(spec):
    return md(f"""## Interpretation checklist

1. The run completing without shape/key errors validates the replacement plumbing.
2. Compare against the EXP-002 baselines on the same 2,610-row test set:
   - AMB-DSGDN original visual: accuracy 67.55, weighted-F1 66.00
   - DiGemo original visual: accuracy 67.47, weighted-F1 66.11
3. Inspect the captured visual unimodal head. The original visual head was near neutral base rate; movement above that is evidence the corrected visual channel is being used.
4. Two epochs are only a smoke test. For a substantive comparison rerun with `V288_EPOCHS={spec['full_epochs']}` or edit `EPOCHS` in the configuration cell.
5. The feature-level probe before model training gave full-test neutral/non-neutral ROC-AUC approximately:
   - original DenseNet visual: 0.577
   - visual288 blendshape-only: 0.588
   - visual288 combined: 0.599
   These are feature probes, not end-to-end model results.
""")


def notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def main():
    for model, spec in COMMON.items():
        cells = [overview(spec), config(model, spec), clone_project(), venv(), clone_upstream(spec), prepare(model, spec), execute(model, spec), upload(model, spec), notes(spec)]
        path = HERE / f"{model}_visual288_colab.ipynb"
        path.write_text(json.dumps(notebook(cells), indent=1), encoding="utf-8")
        code_text = "\n\n".join("".join(c["source"]).rstrip("\n") for c in cells if c["cell_type"] == "code")
        py_path = HERE / f"{model}_visual288_colab.py"
        py_path.write_text("# Generated script twin of the notebook; regenerate with build_colab_notebooks.py.\n\n" + code_text + "\n", encoding="utf-8")
        print(path.name, path.stat().st_size, "|", py_path.name, py_path.stat().st_size)


if __name__ == "__main__":
    main()
