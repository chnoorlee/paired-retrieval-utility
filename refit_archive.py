"""Reconstruct the archive study from local upstream files. See REFIT.md."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import string
import tarfile
import unicodedata
import warnings

TASKS = ("nq", "squad", "trivia", "2wikimultihopqa", "hotpotqa", "musique")
MODELS = ("flan_t5_xl", "flan_t5_xxl", "gpt")
DEV, HELD = "dev_500", "test"
ARCHIVES = {
    "processed_data.tar.gz": "6482d1c567f7a9f169e96f01c1c5c85328026c8c8c88f2116f48482c2a1c7db9",
    "predictions.tar.gz": "56f49ead6689ae85020662592bb1ee24aaf73573fa4cb51a8fec56d2b1d987f8",
}
ENCODER = {
    "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
    "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "tokenizer_config.json": "acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}
DELETE = str.maketrans("", "", string.punctuation)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(directory, files):
    for filename, expected in files.items():
        with (directory / filename).open("rb") as stream:
            check(hashlib.file_digest(stream, "sha256").hexdigest() == expected,
                  f"Checksum mismatch for {filename}")


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def norm(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[\W_]+", " ", text).strip()


def exact(prediction, references):
    def clean(answer):
        lower = answer.lower().translate(DELETE)
        return " ".join(re.sub(r"\b(a|an|the)\b", " ", lower).split())

    value = clean(prediction)
    return int(bool(value) and any(value == clean(ref) for ref in references))


def token(prediction, references):
    padded = " " + norm(prediction) + " "
    return int(any(ref and " " + ref + " " in padded for ref in map(norm, references)))


def read_members(path, wanted):
    seen = set()
    with tarfile.open(path, "r|gz") as archive:
        for entry in archive:
            if entry.name in wanted:
                check(entry.isfile() and entry.name not in seen, "Invalid archive member")
                seen.add(entry.name)
                with archive.extractfile(entry) as stream:
                    yield wanted[entry.name], stream
    check(seen == wanted.keys(), "Incomplete archive")


def split_questions(source):
    names = {
        f"./processed_data/{ds}/{part}_subsampled.jsonl": (part, ds)
        for part in (DEV, HELD) for ds in TASKS
    }
    questions = {}
    cells = {}
    for key, stream in read_members(source / "processed_data.tar.gz", names):
        part, ds = key
        ids = cells[key] = []
        for line in stream:
            record = json.loads(line)
            uid = ds + "|" + record["question_id"]
            check(uid not in questions and norm(record["question_text"]), "Question mismatch")
            questions[uid] = record["question_text"]
            ids.append(uid)
        check(len(ids) == 500, "Question count")
    held = [uid for ds in TASKS for uid in cells[HELD, ds]]
    distinct = {norm(questions[uid]) for uid in held}
    counts = Counter(norm(questions[uid]) for ds in TASKS for uid in cells[DEV, ds])
    check(len(distinct) == 3000 and len(counts) == 2999 and distinct.isdisjoint(counts),
          "Unexpected duplicate or split overlap")
    train, cal = [], []
    for ds in TASKS:
        ids = [uid for uid in cells[DEV, ds] if counts[norm(questions[uid])] == 1]
        ids.sort(key=lambda uid: sha("cal|" + uid))
        cal.extend(ids[:100])
        train.extend(ids[100:])
    check((len(train), len(cal)) == (2398, 600), "Incorrect fitting splits")
    return questions, cells, train, cal, held


def read_predictions(source, cells, *, evaluation):
    """Read evaluation labels and retrieval responses only on the second pass."""
    paths = {}
    for (part, ds), ids in cells.items():
        for model in MODELS:
            k = 6 if model == "gpt" else 15
            for branch in ("nor", "oner"):
                prefix = f"predictions/{part}/{branch}_qa_{model}_{ds}____prompt_set_1"
                if branch == "oner":
                    prefix += f"___bm25_retrieval_count__{k}___distractor_count__1"
                for field in ("prediction", "ground_truth"):
                    if evaluation and part != HELD:
                        continue
                    if not evaluation and part == HELD and (branch, field) != ("nor", "prediction"):
                        continue
                    name = f"{prefix}/{field}__{ds}_to_{ds}__{part}_subsampled.json"
                    paths[name] = ds, model, branch, field, ids

    answers = {(m, b): {} for m in MODELS for b in ("nor", "oner")}
    refs = {}
    for key, stream in read_members(source / "predictions.tar.gz", paths):
        ds, model, branch, field, ids = key
        pairs = json.load(stream, object_pairs_hook=list)
        check(len(pairs) == len(ids) and {ds + "|" + i for i, _ in pairs} == set(ids),
              "Answer ID mismatch")
        for question_id, value in pairs:
            uid = ds + "|" + question_id
            if field == "prediction":
                check(isinstance(value, str), "Expected a prediction string")
                answers[model, branch][uid] = value
            else:
                check(isinstance(value, list) and value and all(isinstance(v, str) for v in value),
                      "Expected a reference list")
                check(refs.setdefault(uid, set(value)) == set(value), "Inconsistent references")
    return answers, refs


def make_encoder(snapshot):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261213)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    model, info = AutoModel.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.float32, output_loading_info=True,
    )
    check(not info["missing_keys"] and not info.get("mismatched_keys"), "Incomplete encoder")
    model.eval().cpu()

    @torch.inference_mode()
    def encode(texts):
        vectors = []
        for start in range(0, len(texts), 32):
            batch = tokenizer(texts[start:start + 32], padding=True, truncation=True,
                              max_length=256, return_tensors="pt")
            mask = batch["attention_mask"].unsqueeze(-1)
            mean = (model(**batch).last_hidden_state * mask).sum(1) / mask.sum(1)
            vectors.append(torch.nn.functional.normalize(mean, dim=1))
        return torch.cat(vectors).numpy()

    return encode


def fit_scores(question, direct, lengths, base, rag, n_train):
    """Train, calibrate and score using only the development outcome vectors."""
    import numpy as np
    from scipy.optimize import minimize_scalar
    from scipy.special import logsumexp, softmax
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    features = np.column_stack((question, direct)).astype(np.float64)
    check(features.shape == (5998, 768) and len(base) == len(rag) == 2998 and n_train == 2398,
          "Feature or target alignment")
    x = StandardScaler().fit(features[:n_train]).transform(features)
    train, cal, held = slice(n_train), slice(n_train, len(base)), slice(len(base), None)
    utility = rag - base
    targets = dict(four=2 * base + rag, three=1 + utility, base=base, rag=rag,
                   question_only=1 + utility)
    raw, p, temperatures = {}, {}, {}
    warnings.simplefilter("error", ConvergenceWarning)
    for name, labels in targets.items():
        design = x[:, :384] if name == "question_only" else x
        estimator = LogisticRegression(C=.001, solver="lbfgs", tol=1e-8, max_iter=1000,
                                       random_state=0).fit(design[train], labels[train])
        n_classes = 4 if name == "four" else 2 if name in ("base", "rag") else 3
        check(np.array_equal(estimator.classes_, np.arange(n_classes))
              and np.array_equal(np.unique(labels[cal]), estimator.classes_)
              and max(estimator.n_iter_) < 1000, "Classifier fit")

        def logits(rows):
            z = design[rows] @ estimator.coef_.T + estimator.intercept_
            return z if z.shape[1] > 1 else np.column_stack((np.zeros(len(z)), z[:, 0]))

        validation = logits(cal)

        def loss(log_t):
            z = validation / np.exp(log_t)
            return np.mean(logsumexp(z, axis=1) - z[np.arange(len(z)), labels[cal]])

        fit = minimize_scalar(loss, method="bounded", bounds=(np.log(.05), np.log(20.)),
                              options={"maxiter": 1000, "xatol": 1e-12})
        check(fit.success and fit.fun <= min(loss(v) for v in np.log([.05, 1, 20])) + 1e-7,
              "Temperature optimization")
        temperature = temperatures[name] = float(np.exp(fit.x))
        z = logits(held)
        raw[name], p[name] = softmax(z, axis=1), softmax(z / temperature, axis=1)
        if name == "four":
            origin = estimator.intercept_[[0, 3]] / temperature
            neutral = z[:, [0, 3]] / temperature
            tangent = logsumexp(origin) + (neutral - origin) @ softmax(origin)
            control = softmax(np.column_stack((z[:, 1:3] / temperature, tangent)), axis=1)
            p["tangent"] = control
    ridge = Ridge(alpha=1000., solver="cholesky").fit(x[train], utility[train])
    print("Temperatures", {k: round(t, 6) for k, t in temperatures.items()}, flush=True)
    return dict(
        four=p["four"][:, 1] - p["four"][:, 2],
        three=p["three"][:, 2] - p["three"][:, 0],
        uncalibrated_four=raw["four"][:, 1] - raw["four"][:, 2],
        uncalibrated_three=raw["three"][:, 2] - raw["three"][:, 0],
        question_only=p["question_only"][:, 2] - p["question_only"][:, 0],
        marginals=p["rag"][:, 1] - p["base"][:, 1],
        error=1 - p["base"][:, 1],
        benefit=p["four"][:, 1],
        avoid_harm=-p["four"][:, 2],
        length=np.asarray(lengths),
        ridge=ridge.predict(x[held]),
        tangent=p["tangent"][:, 0] - p["tangent"][:, 1],
    )


def reconstruct(source, snapshot):
    import numpy as np

    questions, cells, train, cal, held = split_questions(source)
    answers, refs = read_predictions(source, cells, evaluation=False)
    dev, ids = train + cal, train + cal + held
    check(set(refs).isdisjoint(held), "Unexpected evaluation targets")
    encode = make_encoder(snapshot)
    print("Encoding questions", flush=True)
    question = encode([questions[uid] for uid in ids])
    scores = {}
    for model in MODELS:
        print("Encoding and fitting", model, flush=True)
        direct = answers[model, "nor"]
        b, r = [np.array([exact(answers[model, k][uid], refs[uid]) for uid in dev])
                for k in ("nor", "oner")]
        scores[model] = fit_scores(question, encode([direct[uid] for uid in ids]),
                                   [len(direct[uid].split()) for uid in held], b, r, len(train))
    return cells, held, scores


def compare(source, published, cells, held, scores):
    import numpy as np

    answers, refs = read_predictions(source, cells, evaluation=True)
    check(set(refs) == set(held), "Evaluation reference IDs")
    columns = {"dataset", "model", "id", "tie", "base_em", "base_token", "rag_em", "rag_token"}
    columns.update("score_" + name for name in scores[MODELS[0]])
    errors = {}
    ranks, changes = 0, 0
    with published.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        check(set(reader.fieldnames or ()) == columns and len(reader.fieldnames) == len(columns),
              "CSV fields")
        for j, ds in enumerate(TASKS):
            subset = slice(500 * j, 500 * (j + 1))
            for model in MODELS:
                rows = [next(reader) for _ in range(500)]
                ids = held[subset]
                for row, uid in zip(rows, ids, strict=True):
                    check(None not in row and None not in row.values()
                          and row["dataset"] == ds and row["model"] == model
                          and row["id"] == sha(uid) and row["tie"] == sha("tie|" + uid),
                          "CSV alignment")
                    for branch, prefix in (("nor", "base"), ("oner", "rag")):
                        answer = answers[model, branch][uid]
                        check(row[prefix + "_em"] == str(exact(answer, refs[uid]))
                              and row[prefix + "_token"] == str(token(answer, refs[uid])),
                              "Outcome mismatch")
                ties = [row["tie"] for row in rows]
                for name, predicted in scores[model].items():
                    expected = np.array([float(row["score_" + name]) for row in rows])
                    actual = predicted[subset]
                    error = float(np.max(np.abs(expected - actual)))
                    check(np.isfinite(error), "Nonfinite score")
                    errors[name] = max(errors.get(name, 0.), error)
                    old, new = [np.lexsort((ties, -s)) for s in (expected, actual)]
                    ranks += int(np.count_nonzero(old != new))
                    changes += sum(len(set(old[:k]) ^ set(new[:k])) for k in (125, 250, 375))
        check(next(reader, None) is None, "Extra CSV rows")
    print("Maximum absolute errors", errors)
    print("Differing rank positions", ranks, "changed selections across quotas", changes)
    check(max(errors.values()) <= 1e-5 and changes == 0, "Refit differs from released scores")
    print("Verified 9,000 pairs, 36,000 binary outcomes, 108,000 scores and 648 quota sets.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Folder with both tar.gz files")
    parser.add_argument("--snapshot", type=Path, required=True, help="Local MiniLM directory")
    parser.add_argument("--published", type=Path,
                        default=Path(__file__).resolve().parent / "data" / "adaptive.csv")
    args = parser.parse_args()
    verify(args.source, ARCHIVES)
    verify(args.snapshot, ENCODER)
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      HF_HUB_DISABLE_PROGRESS_BARS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1")
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1), warnings.catch_warnings():
        result = reconstruct(args.source, args.snapshot)
        compare(args.source, args.published, *result)


if __name__ == "__main__":
    main()
