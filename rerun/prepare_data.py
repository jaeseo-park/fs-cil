# Data preparation: tokenizes prose (FineWeb-Edu) and code (codeparrot-clean Python) with the GPT-NeoX BPE,
# builds (1) a document-shuffled 70/30 prose/code training stream and (2) three disjoint held-out eval sets:
#   prose_eval  [N,1025], code_eval [N,1025], cross_eval [N,1025] (prose -> code -> prose segments).
# Held-out documents come from shards that are never used for training (fineweb 013 / codeparrot 054).
import gzip, json, os, time
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)
if os.path.exists(os.path.join(OUT, "train.bin")):
    raise FileExistsError("Use a fresh data directory to avoid overwriting train.bin")
EOS = 0
T1 = 1025  # 1024 inputs + 1 target
tok = Tokenizer.from_file(f"{OUT}/tokenizer/tokenizer.json")
if hasattr(tok, "compile"):
    tok = tok.compile() or tok
t0 = time.time()

def enc(texts):
    return [np.asarray(e.ids, dtype=np.uint16) for e in tok.encode_batch(texts)]

def prose_docs(path, max_docs=None):
    pf = pq.ParquetFile(path)
    docs = []
    for rg in range(pf.metadata.num_row_groups):
        texts = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
        docs += enc(texts)
        if max_docs and len(docs) >= max_docs:
            return docs[:max_docs]
    return docs

def code_docs(path, max_docs=None):
    docs, buf = [], []
    with gzip.open(path, "rt") as f:
        for line in f:
            buf.append(json.loads(line)["content"])
            if len(buf) == 20000:
                docs += enc(buf); buf = []
                if max_docs and len(docs) >= max_docs:
                    return docs[:max_docs]
    if buf:
        docs += enc(buf)
    return docs[:max_docs] if max_docs else docs

# ---------------- training docs ----------------
P = prose_docs(f"{RAW}/sample/10BT/000_00000.parquet") + prose_docs(f"{RAW}/sample/10BT/001_00000.parquet")
print(f"prose train docs {len(P)} tokens {sum(map(len,P))/1e9:.3f}B  t={time.time()-t0:.0f}s", flush=True)
C = []
for i in (1, 2, 3):
    C += code_docs(f"{RAW}/file-00000000000{i}.json.gz")
print(f"code train docs {len(C)} tokens {sum(map(len,C))/1e9:.3f}B  t={time.time()-t0:.0f}s", flush=True)

# document-level shuffled mixture, target 30% code tokens
rng = np.random.default_rng(1234)
p_tok = sum(map(len, P)); c_tok = sum(map(len, C))
target_c = int(p_tok * 0.30 / 0.70)
c_order = rng.permutation(len(C))
c_sel, acc = [], 0
for j in c_order:
    if acc >= target_c:
        break
    c_sel.append(j); acc += len(C[j])
items = [(0, i) for i in range(len(P))] + [(1, j) for j in c_sel]
perm = rng.permutation(len(items))
lens = np.array([len(P[items[k][1]]) if items[k][0] == 0 else len(C[items[k][1]]) for k in perm], dtype=np.int64) + 1
total = int(lens.sum())
arr = np.memmap(f"{OUT}/train.bin", dtype=np.uint16, mode="w+", shape=(total,))
doc_start = np.zeros(len(perm), dtype=np.int64); doc_dom = np.zeros(len(perm), dtype=np.uint8)
pos = 0
for n, k in enumerate(perm):
    d, i = items[k]
    x = P[i] if d == 0 else C[i]
    doc_start[n] = pos; doc_dom[n] = d
    arr[pos:pos + len(x)] = x; arr[pos + len(x)] = EOS
    pos += len(x) + 1
arr.flush()
np.save(f"{OUT}/train_doc_start.npy", doc_start); np.save(f"{OUT}/train_doc_dom.npy", doc_dom)
print(f"train stream tokens {total/1e9:.3f}B (code frac {acc/(acc+p_tok):.3f})  t={time.time()-t0:.0f}s", flush=True)
del P, C

# ---------------- held-out eval sets ----------------
HP = prose_docs(f"{RAW}/sample/10BT/013_00000.parquet", max_docs=40000)
HC = code_docs(f"{RAW}/file-000000000054.json.gz", max_docs=40000)
rng = np.random.default_rng(777)
HP = [HP[i] for i in rng.permutation(len(HP))]
HC = [HC[i] for i in rng.permutation(len(HC))]

def stream(docs):
    out = []
    for d in docs:
        out.append(d); out.append(np.array([EOS], dtype=np.uint16))
    return np.concatenate(out)

# split held-out docs: first half -> per-domain eval, second half -> cross-domain eval (disjoint)
sp, sc = stream(HP[:20000]), stream(HC[:20000])
xp, xc = stream(HP[20000:]), stream(HC[20000:])
NP = NC = 2048; NX = 1024
prose_eval = sp[: NP * T1].reshape(NP, T1)
code_eval = sc[: NC * T1].reshape(NC, T1)
assert prose_eval.shape == (NP, T1) and code_eval.shape == (NC, T1)
# cross-domain: [prose 341][EOS][code 341][EOS][prose 341]  -> 1025 tokens; domain labels per position
seg = 341
cross, cross_dom = [], []
ip = ic = 0
for n in range(NX):
    a = xp[ip:ip + seg]; ip += seg
    b = xc[ic:ic + seg]; ic += seg
    c = xp[ip:ip + seg]; ip += seg
    s = np.concatenate([a, [EOS], b, [EOS], c]).astype(np.uint16)
    dm = np.concatenate([np.zeros(seg + 1), np.ones(seg + 1), np.zeros(seg)]).astype(np.uint8)
    assert len(s) == T1
    cross.append(s); cross_dom.append(dm)
cross = np.stack(cross); cross_dom = np.stack(cross_dom)
np.save(f"{OUT}/prose_eval.npy", prose_eval.astype(np.int32))
np.save(f"{OUT}/code_eval.npy", code_eval.astype(np.int32))
np.save(f"{OUT}/cross_eval.npy", cross.astype(np.int32))
np.save(f"{OUT}/cross_eval_dom.npy", cross_dom)
print("eval shapes", prose_eval.shape, code_eval.shape, cross.shape, f"t={time.time()-t0:.0f}s", flush=True)
from pathlib import Path
from run_support import sha256
hashes = {p.name: sha256(p) for p in Path(OUT).glob("*_eval*.npy")}
hashes["train.bin"] = sha256(Path(OUT) / "train.bin")
hashes["tokenizer.json"] = sha256(Path(OUT) / "tokenizer" / "tokenizer.json")
Path(OUT, "sha256.json").write_text(json.dumps(hashes, indent=2))
print("DONE", flush=True)
