"""Folder locations for every script. Edit config.json (copy config.example.json) rather than the scripts."""
import json, os

ROOT = os.path.dirname(os.path.abspath(__file__))
_cfg_file = os.path.join(ROOT, "config.json")
if not os.path.exists(_cfg_file):
    _cfg_file = os.path.join(ROOT, "config.example.json")
CFG = json.load(open(_cfg_file))

def _abs(p): return p if os.path.isabs(p) else os.path.join(ROOT, p)

DATA_ROOT = _abs(CFG["data_root"])
DATA = {k: os.path.join(DATA_ROOT, v) for k, v in CFG["datasets"].items()}
WEIGHTS = _abs(CFG["weights"])
WORK = _abs(CFG["work_dir"])            # intermediate files (scores, metadata); not committed
RESULTS = os.path.join(ROOT, "results")  # tables, figures and analysis records; committed
PRIVATE = _abs(CFG["private_dir"])      # files that must not be made public; not committed
for d in (WORK, PRIVATE, os.path.join(RESULTS, "records"), os.path.join(RESULTS, "tables")):
    os.makedirs(d, exist_ok=True)

def work(name): return os.path.join(WORK, name)
