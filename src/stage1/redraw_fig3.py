"""只重跑单图部分（秒级）并重画图 3；把新的 invariants 合并回 summary.json。"""
import json, os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp.py"), encoding="utf-8").read()
head = src.split("# ---------------------------------------------------------------- 实验 2")[0]
ns = {"__file__": os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp.py")}
exec(compile(head, "exp_part1", "exec"), ns)
S_path = os.path.join(ns["OUT"], "summary.json")
S = json.load(open(S_path, encoding="utf-8"))
S["invariants"] = ns["summary"]["invariants"]
S["invariant_fields"] = ns["summary"]["invariant_fields"]
json.dump(S, open(S_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("invariants:", {k: v[:2] for k, v in S["invariants"].items()})
