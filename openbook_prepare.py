"""Rebuild the OpenBookQA extension. Each stage runs in a separate process."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import zipfile

import numpy as np

from refit_archive import ENCODER, check, make_encoder, norm, sha, verify
from refit_stability import fit
from retrievers import SYSTEMS, fusion, query_expression

ZIP = "OpenBookQA-V1-Sep2018.zip"
SOURCE = {ZIP: "82368cf05df2e3b309c17d162e10b888b4d768fad6e171e0a041954c8553be46"}
FLAN = {
    "model.safetensors": "1dfb70afdcedceb9f9fae2f9b68e004ad934361fb35b9b2bd50b45ea90790fc8",
    "config.json": "7c1853dbfa0e4aac093eb109a358b6ab25fe86b7c15185a91322f0ed26f0f940",
    "tokenizer.json": "fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a",
    "tokenizer_config.json": "4c55124402e4ce48c7125d04b9af152a125eda9e7c80829f8f99f2ec69f3f68d",
    "special_tokens_map.json": "5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f",
    "spiece.model": "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86",
    "generation_config.json": "f5a1c7e2be8092018d8835128987edf0111637dd98e90599cc80310fef75d95a",
}
RANK_SHA = "8243760ea3ae5175331f618768967ac52b9a2c5c2f49b6731537bdc9463d274c"
# Superseded run with a tied LM head. Its ranks were otherwise valid.
INVALID_PRED = "d44524bba693ac9ccdecd6cd74cccf2ffbe45ab4697f04cd09ba007b755d6289"
LETTERS = "ABCD"
N, DEV, TEST = 5957, 4957, 5457
PREFIX = "OpenBookQA-V1-Sep2018/Data/"
ARMS = ("direct", "random", *SYSTEMS)


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_ranks(folder):
    check(digest(folder / "ranks.json") == RANK_SHA, "rank mismatch")


def read(folder, stage):
    """Expose option keys only for fit rows or only at final evaluation."""
    verify(folder / "inputs", SOURCE)
    rows, keys, groups = [], [], []
    with zipfile.ZipFile(folder / "inputs" / ZIP) as z:
        facts = [f.strip().strip('"') for f in z.read(PREFIX + "Main/openbook.txt")
                 .decode("utf8").splitlines() if f.strip()]
        check(len(set(facts)) == len(facts) == 1326, "fact inventory")
        fact_index = {s: i for i, s in enumerate(facts)}
        for split, stop in zip(("train", "dev", "test"), (DEV, TEST, N)):
            for line in z.read(PREFIX + "Main/" + split + ".jsonl").splitlines():
                r = json.loads(line)
                q = r["question"]
                check("".join(c["label"] for c in q["choices"]) == LETTERS, "choice order")
                rows.append((r["id"], q["stem"], [c["text"] for c in q["choices"]]))
                if (stage == "fit" and split != "test") or (stage == "score" and split == "test"):
                    keys.append(LETTERS.index(r["answerKey"]))
            check(len(rows) == stop, "split size")
            if stage in ("fit", "score"):
                for line in z.read(PREFIX + "Additional/" + split + "_complete.jsonl").splitlines():
                    a = json.loads(line)
                    check(a["id"] == rows[len(groups)][0], "fact alignment")
                    groups.append(fact_index[a["fact1"]])
                check(len(groups) == stop, "fact rows")
    check(len(set(row[0] for row in rows)) == N, "IDs")
    return facts, rows, np.array(keys), np.array(groups)


def rank(folder, encoder, facts, rows):
    verify(encoder, ENCODER)
    stems = [q for _, q, _ in rows]
    encode = make_encoder(encoder)
    docs, queries = encode(facts), encode(stems)
    nearest = np.argsort(-(queries @ docs.T), kind="stable")[:, :50]
    db = sqlite3.connect(":memory:")
    db.execute("CREATE VIRTUAL TABLE facts USING fts5(text)")
    db.executemany("INSERT INTO facts VALUES (?)", [(f,) for f in facts])
    sql = "SELECT rowid-1 FROM facts WHERE facts MATCH ? ORDER BY bm25(facts),rowid LIMIT 50"
    ranked = {arm: [] for arm in ARMS if arm != "direct"}
    for i, (uid, q, _) in enumerate(rows):
        expr = query_expression(q)
        sparse = [r[0] for r in db.execute(sql, (expr,))] if expr else []
        dense = nearest[i].tolist()
        ranked["bm25"].append(sparse[:5])
        ranked["dense"].append(dense[:5])
        ranked["hybrid"].append(fusion(sparse, dense))
        if i >= TEST:
            ranked["random"].append(sorted(range(len(facts)),
                                           key=lambda j: sha(f"random|{uid}|{j}"))[:5])
    db.close()
    target = folder / "ranks.json"
    target.write_text(json.dumps(ranked, separators=(",", ":")), encoding="utf8")
    print("ranks", digest(target))


def prompt(row, facts):
    _, stem, choices = row
    prefix = "Facts:\n" + "\n".join(facts) + "\n\n" if facts else ""
    options = "\n".join(f"{k}. {v}" for k, v in zip(LETTERS, choices))
    return f"{prefix}Question: {stem}\n{options}\nAnswer with one letter:"


def load_flan(model_dir, device):
    """Stream only the hash-verified float32 checkpoint, one tensor at a time."""
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForSeq2SeqLM

    verify(model_dir, FLAN)
    cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    with init_empty_weights(include_buffers=False):
        net = AutoModelForSeq2SeqLM.from_config(
            cfg, dtype=torch.bfloat16, attn_implementation="eager")
    state = {}
    # Map the converted tensors on disk to limit private virtual memory.
    backing = model_dir.parent / "flan-bf16.bin"
    mapped = np.memmap(backing, mode="w+", dtype=np.uint16, shape=(990311424 // 4,))
    with (model_dir / "model.safetensors").open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
        header.pop("__metadata__", None)
        for key, spec in sorted(header.items(), key=lambda x: x[1]["data_offsets"][0]):
            start, end = spec["data_offsets"]
            check(spec["dtype"] == "F32" and f.tell() == 8 + size + start, "layout")
            buf = bytearray(end - start)
            check(f.readinto(buf) == len(buf), "tensor read")
            val = torch.frombuffer(buf, dtype=torch.float32).reshape(spec["shape"])
            dest = torch.from_numpy(mapped[start // 4:end // 4]).view(torch.bfloat16)
            dest = dest.reshape(spec["shape"])
            source = val.bfloat16()
            dest.copy_(source)
            check(torch.equal(dest, source), "checkpoint conversion")
            state[key] = dest.to(device)
            del source, val, buf
        check(not f.read(1), "trailing data")
    check("lm_head.weight" in state and "shared.weight" in state, "missing table")
    for stack in ("encoder", "decoder"):
        state[stack + ".embed_tokens.weight"] = state["shared.weight"]
    net.load_state_dict(state, assign=True, strict=True)
    # T5 uses a shared input table but this checkpoint has a distinct LM head.
    # Unconditional tie_weights() after loading overwrites that trained head.
    check(net.config.scale_decoder_outputs is False, "unexpected T5 scaling")
    for name, tensor in net.state_dict().items():
        check(tensor.data_ptr() == state[name].data_ptr(), f"weight changed: {name}")
    check(net.lm_head.weight.data_ptr() != net.shared.weight.data_ptr(), "tied output")
    check(all(p.dtype == torch.bfloat16 for p in net.parameters()), "weights")
    return net.eval().requires_grad_(False)


def generate(folder, model_dir, facts, rows, device, batch_size):
    import torch
    from transformers import AutoTokenizer, __version__ as transformers_version

    check_ranks(folder)
    torch.manual_seed(20261216)
    torch.set_num_threads(12)
    torch.set_num_interop_threads(1)
    net = load_flan(model_dir, device)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    ids = [tok.encode(s, add_special_tokens=False) for s in LETTERS]
    check(ids == [[71], [272], [205], [309]], "letter tokens")
    check(net.config.decoder_start_token_id == tok.pad_token_id == 0, "start")
    ranked = json.loads((folder / "ranks.json").read_text(encoding="utf8"))
    cache_key = sha(digest(folder / "ranks.json") + digest(Path(__file__))
                    + str(torch.__version__) + transformers_version + device + str(batch_size))
    letters = torch.tensor([x[0] for x in ids], device=device)
    x = np.zeros((N, 768), dtype=np.float32)
    outputs = {}
    with torch.inference_mode():
        for arm in ARMS:
            start = TEST if arm == "random" else 0
            pred = np.full(N - start, -1, dtype=np.int8)
            unc = np.zeros(N - start, dtype=np.float32)
            texts = [prompt(row, [] if arm == "direct" else [facts[k] for k in ranked[arm][i]])
                     for i, row in enumerate(rows[start:])]
            lengths = [len(tok.encode(t, truncation=False)) for t in texts]
            longest = max(lengths)
            check(longest <= 512, "context limit")
            order = np.argsort(lengths, kind="stable")
            cache = folder / f"{arm}-{cache_key}.npz"
            done = 0
            if cache.exists():
                with np.load(cache, allow_pickle=False) as part:
                    done = int(part["done"])
                    pred, unc = part["pred"], part["unc"]
                    if arm == "direct":
                        x = part["x"]
                check(0 <= done <= len(order) and (done == len(order) or done % batch_size == 0)
                      and pred.shape == unc.shape == order.shape
                      and np.isin(pred[order[:done]], range(4)).all()
                      and (pred[order[done:]] == -1).all(), "checkpoint mismatch")
            for j in range(done, len(pred), batch_size):
                block = order[j:j + batch_size]
                batch = tok([texts[i] for i in block], padding=True, truncation=False,
                            return_tensors="pt")
                out = net(**batch.to(device), decoder_input_ids=torch.zeros(
                    (len(block), 1), dtype=torch.long, device=device),
                    use_cache=False, output_hidden_states=arm == "direct")
                z = out.logits[:, 0, :].index_select(1, letters).float()
                check(torch.isfinite(z).all().item(), "nonfinite logits")
                pred[block] = z.argmax(1).cpu().numpy()
                unc[block] = (1 - z.softmax(1).amax(1)).cpu().numpy()
                if arm == "direct":
                    x[block] = out.decoder_hidden_states[-1][:, 0, :].float().cpu().numpy()
                del out
                done = j + len(block)
                if done % (batch_size * 64) == 0 or done == len(pred):
                    tmp = cache.with_suffix(".tmp.npz")
                    np.savez(tmp, done=done, pred=pred, unc=unc,
                             x=x if arm == "direct" else np.empty(0))
                    tmp.replace(cache)
                    print(arm, done, flush=True)
            check(np.isin(pred, range(4)).all(), "incomplete arm")
            if arm == "bm25":
                empty = np.array([not r for r in ranked[arm]])
                print("empty BM25", empty.sum(), "padding changes",
                      (outputs["direct"][empty] != pred[empty]).sum())
                pred[empty] = outputs["direct"][empty]
            outputs[arm] = pred
            if arm == "direct":
                outputs["uncertainty"] = unc[TEST:]
            print(arm, len(pred), "longest", longest, flush=True)
    check(np.isfinite(x).all(), "states")
    np.save(folder / "direct.npy", x, allow_pickle=False)
    np.savez(folder / "pred.npz", **outputs)
    print("states", digest(folder / "direct.npy"), "pred", digest(folder / "pred.npz"))


def splits(rows, groups):
    stems = np.array([norm(q) for _, q, _ in rows])
    train = np.flatnonzero(~np.isin(stems[:DEV], stems[DEV:]))
    cal = DEV + np.flatnonzero(~np.isin(stems[DEV:TEST], stems[TEST:]))
    yield "stem", train, cal
    keep = ~np.isin(groups, groups[TEST:])
    yield "disjoint", train[keep[train]], cal[keep[cal]]


def write_csv(path, columns):
    with path.open("w", newline="", encoding="utf8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(columns.keys())
        writer.writerows(zip(*columns.values(), strict=True))


def check_inputs(folder):
    check_ranks(folder)
    check(digest(folder / "pred.npz") != INVALID_PRED, "invalid first-run projection")


def fit_all(folder, rows, keys, groups):
    check_inputs(folder)
    check(len(keys) == TEST, "training labels")
    x = np.load(folder / "direct.npy", allow_pickle=False).astype(np.float64)
    check(x.shape == (N, 768) and np.isfinite(x).all(), "states")
    scores = dict(tie=[sha("tie|" + uid) for uid, _, _ in rows[TEST:]],
                  group=[sha("group|" + str(g)) for g in groups[TEST:]])
    log = {f: digest(folder / f) for f in ("ranks.json", "pred.npz", "direct.npy")}
    with np.load(folder / "pred.npz", allow_pickle=False) as pred:
        scores["uncertainty"] = pred["uncertainty"].astype(np.float64)
        for rule, tr, ca in splits(rows, groups):
            log[rule] = dict(train=len(tr), dev=len(ca))
            for arm in SYSTEMS:
                y = np.stack([pred[m][:TEST] == keys for m in ("direct", arm)], axis=1)
                out, temps = fit(x, y.astype(np.int64), tr, ca)
                log[rule][arm] = temps
                for h, score in zip((4, 3), out):
                    check(np.isfinite(score).all(), "scores")
                    scores[f"{rule}_{arm}_{h}"] = score
    target = folder / "scores.csv"
    write_csv(target, scores)
    log["scores.csv"] = digest(target)
    record = json.dumps(log, indent=2, allow_nan=False)
    (folder / "freeze.json").write_text(record + "\n", encoding="utf8", newline="\n")
    print(record)


def verify_lock(folder, freeze):
    check_inputs(folder)
    log = json.loads(freeze.read_text(encoding="utf8"))
    for f in ("scores.csv", "ranks.json", "direct.npy", "pred.npz"):
        check(log[f] == digest(folder / f), f"changed {f}")


def evaluate(folder, rows, keys, groups):
    from openbook import COLUMNS, read_scores

    check(len(keys) == N - TEST, "test labels")
    with (folder / "scores.csv").open(encoding="utf8", newline="") as src:
        scores = list(csv.DictReader(src))
    check([s["tie"] for s in scores] == [sha("tie|" + r[0]) for r in rows[TEST:]], "order")
    check([s["group"] for s in scores] == [sha("group|" + str(g)) for g in groups[TEST:]],
          "groups")
    columns = {k: [s[k] for s in scores] for k in scores[0]}
    with np.load(folder / "pred.npz", allow_pickle=False) as pred:
        for m in ARMS:
            p = pred[m]
            check(p.shape == ((N - TEST,) if m == "random" else (N,))
                  and np.isin(p, range(4)).all(), "prediction shape or label")
            columns[m] = (p[-len(keys):] == keys).astype(int)
    target = folder / "openbook.csv"
    write_csv(target, {k: columns[k] for k in COLUMNS})
    with target.open(encoding="utf8", newline="") as f:
        read_scores(f)
    print(target.name, digest(target))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("rank", "generate", "fit", "score"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    stage, folder = args.stage, args.folder
    if stage == "score":
        if args.freeze is None:
            parser.error("specify the lock created by fit with --freeze")
        verify_lock(folder, args.freeze)
    facts, rows, keys, groups = read(folder, stage)
    if stage == "rank":
        if args.encoder is None:
            parser.error("rank requires --encoder")
        rank(folder, args.encoder, facts, rows)
    elif stage == "generate":
        generate(folder, folder / "flan", facts, rows, "cpu", 8)
    elif stage == "fit":
        fit_all(folder, rows, keys, groups)
    else:
        evaluate(folder, rows, keys, groups)


if __name__ == "__main__":
    main()
