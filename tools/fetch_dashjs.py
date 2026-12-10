"""Fetch the pinned dash.js player locally; not required for timeline tests."""
from pathlib import Path
from urllib.request import urlretrieve

URL = "https://cdn.jsdelivr.net/npm/dashjs@4.7.4/dist/dash.all.min.js"
if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "static" / "dash.all.min.js"
    if target.exists():
        print(f"Already exists: {target}")
    else:
        temp = target.with_suffix(".js.tmp")
        urlretrieve(URL, temp)
        temp.replace(target)
        print(f"Downloaded: {target}")
