# Generated script twin of the notebook; regenerate with build_colab_notebooks.py.

#@title 1. Configuration
import os, pathlib, subprocess, sys, time, shutil

PROJECT_REPO = os.environ.get("PROJECT_REPO", "https://github.com/sgimayank/06Dec.git")
PROJECT_BRANCH = os.environ.get("PROJECT_BRANCH", "main")
PROJECT_DIR = pathlib.Path("/content/publication_reverse_engineering")
PIPELINE = PROJECT_DIR / "08_Dec_Continue" / "visual288_pipeline"
MODEL = "amb"
EPOCHS = int(os.environ.get("V288_EPOCHS", "2"))
FEATURE_MODE = os.environ.get("V288_FEATURE_MODE", "hybrid")
RUN_TAG = os.environ.get("V288_RUN_TAG") or f"v288_amb_" + FEATURE_MODE + "_" + time.strftime("%Y%m%d_%H%M%S", time.gmtime())
OUTROOT = pathlib.Path("/content/v288_out") / RUN_TAG
OUTROOT.mkdir(parents=True, exist_ok=True)
print("run tag:", RUN_TAG)
print("epochs :", EPOCHS)
print("feature mode:", FEATURE_MODE)
print("outdir :", OUTROOT)

#@title 2. Pull the visual288 pipeline from GitHub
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

#@title 3. Create the training environment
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

#@title 4. Clone upstream model repository
UPSTREAM_URL = "https://github.com/wys-ljq/AMB-DSGDN.git"
REPO = pathlib.Path("/content/AMB-DSGDN")
if not (REPO / ".git").exists():
    subprocess.run(["git", "clone", "--depth", "1", UPSTREAM_URL, str(REPO)], check=True)
print("upstream HEAD:", subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip())

#@title 5. Build/download the visual288 replacement pickle
cmd = [PY, str(PIPELINE / "prepare_visual288_data.py"), "--model", MODEL, "--workdir", "/content/visual288_work", "--feature-mode", FEATURE_MODE]
print("$", " ".join(cmd), flush=True)

# The venv subprocess cannot read Colab Secrets by itself, so fetch them in
# the notebook kernel and pass them through the environment without printing them.
run_env = dict(os.environ)
secret_aliases = {"R2_AK": ("R2_AK", "r2_AK"), "R2_SK": ("R2_SK", "r2_SK")}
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
    raise RuntimeError(f"prepare_visual288_data.py failed with exit code {prep.returncode}; see output above")
suffix = "visual288" if FEATURE_MODE == "replacement" else "visual342hybrid"
PREPARED = pathlib.Path("/content/visual288_work") / (f"amb_meld_" + suffix + ".pkl")
if not PREPARED.exists():
    raise FileNotFoundError(PREPARED)
print("prepared:", PREPARED, PREPARED.stat().st_size, "bytes")
audit = PREPARED.with_suffix(".audit.json")
if audit.exists():
    print(audit.read_text()[:4000])

# AMB's train.py hard-codes this relative pickle path.
amb_data = REPO / "data" / "meld_multimodal_features.pkl"
amb_data.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(PREPARED, amb_data)
DATA_ARG = str(amb_data)
print("copied replacement pickle to AMB hard-coded path:", DATA_ARG)

#@title 6. Train smoke test
runner = PIPELINE / "run_amb.py"
cmd = [PY, str(runner), "--repo", str(REPO), "--data", DATA_ARG, "--outdir", str(OUTROOT), "--epochs", str(EPOCHS)] + "--batch-size 64 --windows 6 --lr 0.00005 --l2 0.000075 --dropout 0.11 --hidden-dim 512 --n-head 8 --q-base 0.2 --lam 0.9 --p-exe 0.2".split()
print("$", " ".join(cmd), flush=True)
env = dict(os.environ)
env["PYTHONPATH"] = str(PIPELINE) + os.pathsep + str(REPO)
t0 = time.time()
proc = subprocess.Popen(cmd, cwd=REPO, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
lines = []
for line in proc.stdout:
    lines.append(line.rstrip("\n"))
    print(line, end="", flush=True)
rc = proc.wait()
wall = time.time() - t0
pathlib.Path(OUTROOT, "stdout.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"exit={rc} wall={wall:.1f}s")
if rc != 0:
    raise SystemExit(f"runner failed with {rc}; see stdout.log")

#@title 7. Upload artifacts to R2 and print summary
import exp2_lib as L
client = L.r2_client()
prefix = f"results/visual288/{MODEL}/{RUN_TAG}"
keys = L.r2_put_tree(client, str(OUTROOT), prefix)
print(f"uploaded {len(keys)} files to {prefix}")
summary = OUTROOT / "summary.md"
if not summary.exists():
    nested = sorted(OUTROOT.glob("seed_*/summary.md"))
    if nested:
        summary = nested[0]
if summary.exists():
    print("\n" + "=" * 78)
    print(summary.read_text(encoding="utf-8"))
else:
    print("summary.md not found; inspect", OUTROOT)
