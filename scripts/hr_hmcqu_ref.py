"""HMC-QU A4C marked cycles: ITEMS = [(name, video path, reference frame, end-of-cycle frame)]."""
import glob, os, re, zipfile

R = "data/hmcqu_raw/extracted/HMC-QU Dataset-Kaggle v1.0"
z = zipfile.ZipFile(f"{R}/A4C.xlsx"); ss = [re.sub("<.*?>", "", s) for s in re.findall(r"<si>(.*?)</si>", z.read("xl/sharedStrings.xml").decode(), re.S)]
files = {os.path.basename(p).replace(" ", "")[:-4]: p for p in glob.glob(f"{R}/HMC-QU/A4C/*.avi")}
ITEMS = []
for r in re.findall(r"<row .*?</row>", z.read("xl/worksheets/sheet1.xml").decode(), re.S)[2:]:
    d = {}
    for m in re.finditer(r'<c r="([A-Z]+)\d+"([^>]*?)(?:/>|>(.*?)</c>)', r, re.S):
        v = re.search(r"<v>(.*?)</v>", m.group(3) or "")
        if v: d[m.group(1)] = ss[int(v.group(1))] if 't="s"' in m.group(2) else v.group(1)
    if "A" in d and "H" in d and "I" in d:
        n = d["A"].replace(" ", ""); a, b = float(d["H"]), float(d["I"])
        if n in files and b > a: ITEMS.append((n, files[n], a, b))
