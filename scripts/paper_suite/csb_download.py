"""Phase 4: download CSB dataset_20221008 (github.com/TheMakiran/BenchmarkELimages) into $CSB_ROOT/ (never
Dataset/). File lists come from the GitHub trees API; files from raw.githubusercontent.com. Re-running skips files
that already have the expected size.

  python scripts/paper_suite/csb_download.py
"""
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CSB_ROOT = os.environ.get("CSB_ROOT", os.path.join(ROOT, "data", "CSB"))  # CSB data folder
REPO, BRANCH, SUB = "TheMakiran/BenchmarkELimages", "main", "dataset_20221008"
OUT = os.path.join(CSB_ROOT, SUB)


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "paper-suite"})) as r:
        return json.load(r)


def fetch(item):
    rel, size = item
    dst = os.path.join(OUT, *rel.split("/"))
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    url = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/{SUB}/{rel}"
    with urllib.request.urlopen(url) as r, open(dst + ".part", "wb") as f:
        f.write(r.read())
    os.replace(dst + ".part", dst)
    assert os.path.getsize(dst) == size, rel
    return 1


def main():
    items = []
    for e in get_json(f"https://api.github.com/repos/{REPO}/contents/{SUB}?ref={BRANCH}"):
        if e["type"] == "file":
            items.append((e["name"], e["size"]))
        else:
            tree = get_json(f"https://api.github.com/repos/{REPO}/git/trees/{e['sha']}")
            assert not tree["truncated"]
            items += [(f"{e['name']}/{t['path']}", t["size"]) for t in tree["tree"] if t["type"] == "blob"]
    with ThreadPoolExecutor(16) as ex:
        n = sum(ex.map(fetch, items))
    with open(os.path.join(OUT, "download_manifest.json"), "w") as f:
        json.dump({"repo": REPO, "branch": BRANCH, "folder": SUB, "files": len(items), "sizes": dict(items)}, f)
    print(f"{len(items)} files listed, {n} downloaded -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
