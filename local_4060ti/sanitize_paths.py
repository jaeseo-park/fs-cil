#!/usr/bin/env python
"""Before publishing: replace absolute local paths (which contain the local user name) in local_4060ti/results/ by
repo-relative paths.  JSON files are rewritten value by value (numbers untouched); text logs by plain substitution.
Usage: python local_4060ti/sanitize_paths.py [--dry]"""
import json, os, re, sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
HOME = os.path.expanduser("~")
VENV = os.path.dirname(os.path.dirname(sys.executable))       # .../.venv


def variants(p):
    p = os.path.normpath(p)
    return {p + os.sep, p.replace("\\", "/") + "/", p.replace("\\", "\\\\") + "\\\\", p, p.replace("\\", "/")}


RULES = [(v, "") for v in sorted(variants(ROOT), key=len, reverse=True) if v.endswith(("/", "\\"))]
RULES += [(v, "<venv>") for v in sorted(variants(VENV), key=len, reverse=True) if not v.endswith(("/", "\\"))]
RULES += [(v, "<home>") for v in sorted(variants(HOME), key=len, reverse=True) if not v.endswith(("/", "\\"))]
RULES += [(os.path.normpath(ROOT), "."), (os.path.normpath(ROOT).replace("\\", "/"), ".")]


def clean(s):
    for a, b in RULES:
        s = s.replace(a, b)
    return s


def walk(o):
    if isinstance(o, str):
        return clean(o)
    if isinstance(o, list):
        return [walk(x) for x in o]
    if isinstance(o, dict):
        return {clean(k): walk(v) for k, v in o.items()}
    return o


def main():
    dry = "--dry" in sys.argv
    changed = []
    for dp, _, fs in os.walk(os.path.join(HERE, "results")):
        for f in fs:
            p = os.path.join(dp, f)
            raw = open(p, encoding="utf-8", errors="surrogateescape").read()
            if f.endswith(".json"):
                obj = json.loads(raw)
                new_obj = walk(obj)
                if new_obj != obj:
                    changed.append(p)
                    if not dry:
                        json.dump(new_obj, open(p, "w", encoding="utf-8"), indent=1)
            elif f.endswith(".jsonl"):
                lines = [json.dumps(walk(json.loads(l))) for l in raw.splitlines() if l.strip()]
                new = "\n".join(lines) + "\n"
                if new != raw:
                    changed.append(p)
                    if not dry:
                        open(p, "w", encoding="utf-8").write(new)
            else:
                new = clean(raw)
                if new != raw:
                    changed.append(p)
                    if not dry:
                        open(p, "w", encoding="utf-8", errors="surrogateescape").write(new)
    left = []
    user = os.path.basename(HOME)
    for dp, _, fs in os.walk(os.path.join(HERE, "results")):
        for f in fs:
            t = open(os.path.join(dp, f), encoding="utf-8", errors="replace").read()
            if dry:
                t = clean(t)
            if re.search(re.escape(user), t, re.I):
                left.append(os.path.join(dp, f))
    print(("would change" if dry else "changed"), len(changed), "files;", "files still containing the user name:", left)


if __name__ == "__main__":
    main()
