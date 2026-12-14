import cv2
import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from src.datasets import acdc, echonet
from src.datasets.common import MissingDataError, resample_time


def _fake_acdc(root, n=2):
    rng = np.random.default_rng(0)
    for i in range(1, n + 1):
        d = root / "training" / f"patient{i:03d}"; d.mkdir(parents=True)
        (d / "Info.cfg").write_text("ED: 1\nES: 5\nGroup: NOR\nHeight: 170\nNbFrame: 10\nWeight: 70\n")
        vol = rng.normal(size=(100, 100, 5, 10)).astype(np.float32)
        aff = np.diag([1.5, 1.5, 8, 1])
        nib.save(nib.Nifti1Image(vol, aff), d / f"{d.name}_4d.nii.gz")
        seg = np.zeros((100, 100, 5), np.int16)
        yy, xx = np.mgrid[:100, :100]; r = np.hypot(yy - 50, xx - 50)
        seg[(r < 20) & (r >= 10)] = 2; seg[r < 10] = 3
        seg = np.repeat(seg[:, :, None], 5, 2) if seg.ndim == 2 else seg
        for z in range(5):
            seg[:, :, z] = np.where(r < 10, 3, np.where(r < 20, 2, 0))
        for f in (1, 5):
            nib.save(nib.Nifti1Image(seg, aff), d / f"{d.name}_frame{f:02d}_gt.nii.gz")


def test_acdc_loader(tmp_path):
    _fake_acdc(tmp_path)
    ps = acdc.patients(tmp_path, "TRAIN")
    d = acdc.load_patient(tmp_path, "TRAIN", ps[0])
    sl = d["slices"][0]
    assert sl["cycle"].shape == (25, 112, 112) and sl["ed"].shape == (112, 112)
    assert abs(sl["cycle"].mean()) < 1e-3
    assert sl["ed"].sum() > 0 and d["group"] == "NOR"


def test_missing_data_raises(tmp_path):
    with pytest.raises(MissingDataError):
        acdc.patients(tmp_path, "TRAIN")
    with pytest.raises(MissingDataError):
        echonet.load_index(tmp_path)


def test_echonet_loader(tmp_path):
    (tmp_path / "Videos").mkdir()
    w = cv2.VideoWriter(str(tmp_path / "Videos" / "a.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30, (112, 112), False)
    for i in range(40):
        w.write(np.full((112, 112), i * 5, np.uint8))
    w.release()
    pd.DataFrame({"FileName": ["a"], "EF": [55.0], "Split": ["TRAIN"]}).to_csv(tmp_path / "FileList.csv", index=False)
    rows = []
    for fr, r in ((5, 30), (25, 20)):  # ED large, ES small
        for k in range(21):
            y = 30 + 2 * k
            rows.append(["a.avi", 56 - r, y, 56 + r, y, fr])
    pd.DataFrame(rows, columns=["FileName", "X1", "Y1", "X2", "Y2", "Frame"]).to_csv(tmp_path / "VolumeTracings.csv", index=False)
    fl, tr = echonet.load_index(tmp_path)
    d = echonet.load_video(tmp_path, "a", tr)
    assert d["cycle"].shape == (25, 112, 112) and d["first_is_ed"] and d["mask_first"].sum() > d["mask_last"].sum()


def test_resample_time_endpoints():
    v = np.arange(10, dtype=float)[:, None, None] * np.ones((10, 2, 2))
    r = resample_time(v, 5)
    assert r[0, 0, 0] == 0 and r[-1, 0, 0] == 9


def test_tracing_mask_skips_long_axis_row():
    rows = [[50, 10, 56, 70]]  # long axis, would cut a sliver through the mask if used
    for k in range(20):
        y = 12 + 3 * k
        rows.append([40, y, 70, y])
    df = pd.DataFrame(rows, columns=["X1", "Y1", "X2", "Y2"])
    m = echonet.tracing_mask(df)
    assert m[40, 55] and m[50, 55]  # solid between the walls, no hole along the axis
    assert m.sum() > 0.9 * 30 * 57 * 0.95


def test_pediatric_loader_filters_and_splits(tmp_path):
    from src.datasets import echonet_pediatric as ped
    v = tmp_path / "A4C"; (v / "Videos").mkdir(parents=True)
    names = ["P1-S1-000001.avi", "P2-S2-000002.avi", "P3-S3-000003.avi"]
    for nm in names[:2]:
        w = cv2.VideoWriter(str(v / "Videos" / nm), cv2.VideoWriter_fourcc(*"MJPG"), 30, (112, 112), False)
        for i in range(40):
            w.write(np.full((112, 112), i * 5, np.uint8))
        w.release()
    pd.DataFrame({"FileName": names, "EF": [55., 30., 60.], "Split": [0, 8, 1]}).to_csv(v / "FileList.csv", index=False)
    rows = []
    for nm, big in zip(names, (30, 30, 30)):
        for fr, r in ((5, big), (25, big - 10)):
            for a in np.linspace(0, 2 * np.pi, 30, endpoint=False):
                rows.append([nm, 56 + r * np.cos(a), 56 + r * np.sin(a), str(fr)])
    rows.append(["P3-S3-000003.avi", np.nan, np.nan, "No Systolic"])  # P3 is flagged missing -> dropped
    pd.DataFrame(rows, columns=["FileName", "X", "Y", "Frame"]).to_csv(v / "VolumeTracings.csv", index=False)
    fl, tr = ped.load_index(tmp_path, "A4C")
    assert list(fl.FileName) == names[:2] and list(ped.split_files(fl, "TRAIN").FileName) == [names[0]] and list(ped.split_files(fl, "TEST").FileName) == [names[1]]
    d = ped.load_video(tmp_path, "A4C", names[0], tr)
    assert d["cycle"].shape == (25, 112, 112) and d["first_is_ed"] and d["mask_first"].sum() > d["mask_last"].sum()
