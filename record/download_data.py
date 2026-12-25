# Downloads raw prose (FineWeb-Edu sample-10BT) and code (codeparrot-clean, Python) shards.
import os, time
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import hf_hub_download
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
OUT = "/dev/shm/raw"
jobs = [
    ("HuggingFaceFW/fineweb-edu", "sample/10BT/000_00000.parquet"),
    ("HuggingFaceFW/fineweb-edu", "sample/10BT/001_00000.parquet"),
    ("HuggingFaceFW/fineweb-edu", "sample/10BT/013_00000.parquet"),   # holdout prose source
    ("codeparrot/codeparrot-clean", "file-000000000001.json.gz"),
    ("codeparrot/codeparrot-clean", "file-000000000002.json.gz"),
    ("codeparrot/codeparrot-clean", "file-000000000003.json.gz"),
    ("codeparrot/codeparrot-clean", "file-000000000054.json.gz"),     # holdout code source
]
def dl(j):
    t = time.time()
    p = hf_hub_download(repo_id=j[0], filename=j[1], repo_type="dataset", local_dir=OUT)
    print(f"done {j[1]} {os.path.getsize(p)/1e6:.0f}MB in {time.time()-t:.0f}s", flush=True)
    return p
with ThreadPoolExecutor(7) as ex:
    list(ex.map(dl, jobs))
print("ALL DONE", flush=True)
