"""Build the 112 x 112, 25-frame ED->ES window caches in data/cache/ from the raw datasets (run once after downloading the data; existing files are kept).
EchoNet-Dynamic and the EchoNet-Pediatric training / validation caches are also built on first use by scripts.train_baseline.load; they are listed here so that one command prepares everything.
Usage: TPN_ALLOW_TEST=1 PYTHONPATH=. .venv/bin/python -m scripts.build_caches [camus] [acdc] [ped] [echonet]   (default: all)"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import acdc, camus  # noqa: E402
from src.datasets.echonet_cache import build_cache as echonet_cache  # noqa: E402
from src.datasets.ped_cache import build_cache as ped_cache  # noqa: E402

C = Path("data/cache"); C.mkdir(parents=True, exist_ok=True); todo = sys.argv[1:] or ["camus", "acdc", "ped", "echonet"]
test = os.environ.get("TPN_ALLOW_TEST") == "1"
if "camus" in todo:  # CAMUS A4C half sequences, official split (TRAIN 400 / VAL 50 / TEST 50)
    for s in ("TRAIN", "VAL") + (("TEST",) if test else ()):
        print(camus.build_cache("data/camus/CAMUS_public", s, C / f"camus_{s.lower()}_4ch.npz"), flush=True)
if "acdc" in todo:  # ACDC mid-ventricular short-axis slices (TRAIN 100 patients, TEST 50)
    for s, nm in (("TRAIN", "acdc_train_sax.npz"),) + ((("TEST", "acdc_test_sax.npz"),) if test else ()):
        print(acdc.build_cache("data/acdc/ACDC/database", s, C / nm), flush=True)
if "ped" in todo:  # EchoNet-Pediatric: training caches as used by scripts.matrix_ours.get, all test videos
    for v in ("A4C", "PSAX"):
        print(ped_cache(v, "TRAIN", 3100, 0, str(C / f"ped_{v.lower()}_TRAIN_3100_s0.npz")), flush=True)
    if test:
        print(ped_cache("A4C", "TEST", 100000, 0, str(C / "ped_a4c_test_all.npz")), flush=True)
        print(ped_cache("PSAX", "TEST", 1000, 0, str(C / "ped_psax_TEST_1000_s0.npz")), flush=True)
if "echonet" in todo:  # EchoNet-Dynamic: 2,500 training and 1,300 test windows (seed 0)
    root = "data/EchoNet/raw/EchoNet-Dynamic"
    print(echonet_cache(root, "TRAIN", 2500, 0, str(C / "echonet_TRAIN_2500_s0.npz")), flush=True)
    if test:
        print(echonet_cache(root, "TEST", 1300, 0, str(C / "echonet_TEST_1300_s0.npz")), flush=True)
