import argparse
import re
import zipfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pandas as pd
import Stemmer
import torch
from catboost import CatBoostRanker, Pool
from sklearn.model_selection import GroupShuffleSplit
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification

COMP = "search-project-vk-ir-hse-fall-2026"
MODEL = "BAAI/bge-reranker-v2-m3"
SEED = 42
stemmer = Stemmer.Stemmer("russian")
stemmer.maxCacheSize = 200000


@lru_cache(maxsize=20000)
def query_tokens(text):
    return tokenize(text)


def tokenize(text):
    return stemmer.stemWords(
        re.findall(r"[a-zа-я0-9]+", text.lower().replace("ё", "е"))
    )


def load_pairs(z):
    def queries(split):
        return pd.read_csv(
            z.open(f"vkmarco-doc{split}-queries.tsv"),
            sep="\t",
            header=None,
            names=["QueryId", "Query"],
        )

    train = pd.read_csv(
        z.open("vkmarco-doctrain-qrels.tsv"),
        sep=r"\s+",
        header=None,
        names=["QueryId", "unused", "DocumentId", "Relevance"],
    ).drop(columns="unused")
    train = train.merge(queries("train"), on="QueryId", validate="many_to_one")
    test = pd.read_csv(z.open("objects.csv")).merge(
        queries("eval"), on="QueryId", validate="many_to_one"
    )
    pairs = pd.concat(
        [train.assign(test=False), test.assign(test=True)], ignore_index=True
    )
    assert pairs.Query.notna().all()
    return pairs, pd.read_csv(z.open("sample_submission.csv"))


def extract(z, pairs, work):
    # One streaming pass: lexical statistics and compact neural inputs.
    index = defaultdict(list)
    for i, doc in enumerate(pairs.DocumentId):
        index[doc].append(i)
    vocab = set(t for q in pairs.Query.unique() for t in query_tokens(q))
    df, lengths, found = Counter(), np.zeros(3), set()
    rows, records, texts = {}, {}, {}
    with z.open("vkmarco-docs.tsv") as stream, tqdm(
        total=z.getinfo("vkmarco-docs.tsv").file_size, unit="B", unit_scale=True
    ) as bar:
        for raw in stream:
            bar.update(len(raw))
            doc = raw.split(b"\t", 1)[0].decode(errors="replace")
            if doc not in index or doc in found:
                continue
            parts = raw.rstrip(b"\r\n").split(b"\t", 3)
            if len(parts) != 4:
                continue
            url, title = [p.decode(errors="replace") for p in parts[1:3]]
            body = parts[3][:32000].decode(errors="replace")[:8000]
            fields = [tokenize(title), tokenize(body), tokenize(unquote(url))]
            counts = [Counter(f) for f in fields]
            lens = np.array([len(f) for f in fields])
            lengths += lens
            df.update(set().union(*counts) & vocab)
            for i in index[doc]:
                q = pairs.Query.iat[i]
                qt = query_tokens(q)
                terms = set(qt)
                bigrams = set(zip(qt, qt[1:]))
                values = [len(qt), *lens, len(url), url.count("/")]
                for field, count, text in zip(fields, counts, [title, body, url]):
                    overlap = len(terms & count.keys())
                    values.extend(
                        [
                            overlap,
                            overlap / max(len(terms), 1),
                            sum(count[t] for t in terms),
                            overlap / max(len(terms | count.keys()), 1),
                            int(q.lower() in text.lower()),
                            len(bigrams & set(zip(field, field[1:])))
                            / max(len(bigrams), 1),
                        ]
                    )
                rows[i] = values
                records[i] = [
                    (t, [c[t] for c in counts])
                    for t in terms
                    if any(c[t] for c in counts)
                ]
            texts[doc] = title + "\n" + body[:4000]
            found.add(doc)
            if len(found) == len(index):
                break
    assert len(found) == len(index), f"Missing documents: {len(index)-len(found)}"
    x = np.asarray([rows[i] for i in range(len(pairs))], dtype=np.float32)
    avg = np.maximum(lengths / len(found), 1)
    weights = np.array([[2, 1, 0.5], [4, 1, 0.5], [1, 3, 0.5], [1, 1, 3]])
    bm = np.zeros((len(pairs), 4), dtype=np.float32)
    for i, terms in tqdm(records.items(), desc="BM25F"):
        for t, tf in terms:
            v = weights @ (np.array(tf) / (0.25 + 0.75 * x[i, 1:4] / avg))
            bm[i] += (
                np.log1p((len(found) - df[t] + 0.5) / (df[t] + 0.5))
                * 2.2
                * v
                / (1.2 + v)
            )
    names = ["qlen", "tlen", "blen", "ulen", "urlchars", "depth"] + [
        f"{f}_{m}"
        for f in ["title", "body", "url"]
        for m in ["overlap", "coverage", "tf", "jaccard", "exact", "bigram"]
    ]
    features = pd.DataFrame(
        np.column_stack([x, bm]),
        columns=names + ["bm25f", "bm_title", "bm_body", "bm_url"],
    )
    features.to_parquet(work / "lexical.parquet", index=False)
    pd.DataFrame({"DocumentId": list(texts), "Text": list(texts.values())}).to_parquet(
        work / "texts.parquet", index=False
    )
    return features


def neural_scores(pairs, work, batch_size):
    texts = pd.read_parquet(work / "texts.parquet").set_index("DocumentId").Text
    path = work / "scores.npy"
    scores = np.load(path) if path.exists() else np.full(len(pairs), np.nan, np.float32)
    assert len(scores) == len(pairs)
    pending = np.flatnonzero(~np.isfinite(scores))
    if not len(pending):
        return scores
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            MODEL, torch_dtype=torch.float16
        )
        .cuda()
        .eval()
    )
    offset, step = 0, 0
    with tqdm(total=len(pending), desc="Cross-Encoder") as bar:
        while offset < len(pending):
            idx = pending[offset : offset + batch_size]
            batch = pairs.iloc[idx]
            try:
                inputs = tokenizer(
                    batch.Query.tolist(),
                    texts.loc[batch.DocumentId].tolist(),
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                ).to("cuda")
                with torch.inference_mode():
                    scores[idx] = model(**inputs).logits.flatten().float().cpu().numpy()
            except torch.cuda.OutOfMemoryError:
                if batch_size == 1:
                    raise
                batch_size //= 2
                torch.cuda.empty_cache()
                continue
            offset += len(idx)
            step += 1
            bar.update(len(idx))
            if step % 100 == 0:
                np.save(work / "scores_tmp.npy", scores)
                (work / "scores_tmp.npy").replace(path)
    np.save(path, scores)
    assert np.isfinite(scores).all()
    return scores


def relative(x, pairs):
    groups = x.groupby([pairs.test, pairs.QueryId])
    extra = {}
    for c in x.columns:
        g = groups[c]
        lo, hi = g.transform("min"), g.transform("max")
        extra[c + "_rank"] = g.rank(pct=True)
        extra[c + "_norm"] = (x[c] - lo) / (hi - lo + 1e-6)
        extra[c + "_z"] = (x[c] - g.transform("mean")) / (
            g.transform("std").fillna(0) + 1e-6
        )
    return pd.concat([x, pd.DataFrame(extra)], axis=1).fillna(0).astype("float32")


def ndcg(pairs, scores):
    values = []
    for _, g in pairs.assign(score=scores).groupby("QueryId"):
        gain = 2.0 ** g.Relevance.to_numpy() - 1
        discount = np.log2(np.arange(2, min(len(g), 10) + 2))
        ideal = (np.sort(gain)[::-1][:10] / discount).sum()
        values.append(
            (gain[np.argsort(-g.score.to_numpy(), kind="stable")[:10]] / discount).sum()
            / ideal
            if ideal
            else 0
        )
    return np.mean(values)


def normalize(pairs, scores):
    g = pd.Series(scores, index=pairs.index).groupby(pairs.QueryId)
    lo, hi = g.transform("min"), g.transform("max")
    return (scores - lo.to_numpy()) / (hi - lo + 1e-8).to_numpy()


def run(root, batch_size=32):
    assert torch.cuda.is_available(), "Select a CUDA GPU runtime"
    work = root / "results_v2"
    work.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(root / "data" / f"{COMP}.zip") as z:
        pairs, sample = load_pairs(z)
        x = (
            pd.read_parquet(work / "lexical.parquet")
            if all((work / f).exists() for f in ["lexical.parquet", "texts.parquet"])
            else extract(z, pairs, work)
        )
    x["neural"] = neural_scores(pairs, work, batch_size)
    x = relative(x, pairs)
    train, test = pairs[~pairs.test], pairs[pairs.test]
    a, b = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(
            train, groups=train.QueryId
        )
    )
    tr, va = [train.iloc[i].sort_values("QueryId") for i in (a, b)]

    def pool(p):
        return Pool(x.loc[p.index], label=p.Relevance, group_id=p.QueryId)

    model = CatBoostRanker(
        iterations=1000,
        depth=7,
        learning_rate=0.05,
        loss_function="YetiRank",
        eval_metric="NDCG:top=10;type=Exp",
        task_type="GPU",
        random_seed=SEED,
        verbose=100,
        early_stopping_rounds=80,
    )
    model.fit(pool(tr), eval_set=pool(va), use_best_model=True)
    model.save_model(str(work / "ranker.cbm"))

    def predictions(p, alpha):
        cat = normalize(p, model.predict(x.loc[p.index]))
        neural = normalize(p, x.loc[p.index, "neural"].to_numpy())
        return (1 - alpha) * cat + alpha * neural

    metrics = pd.DataFrame(
        [(a, ndcg(va, predictions(va, a))) for a in np.linspace(0, 1, 11)],
        columns=["alpha", "ndcg10"],
    )
    metrics.to_csv(work / "metrics.csv", index=False)
    print(metrics)
    alpha = float(metrics.loc[metrics.ndcg10.idxmax(), "alpha"])
    submission = sample[["ObjectId"]].merge(
        pd.DataFrame(
            {"ObjectId": test.ObjectId.astype(int), "Score": predictions(test, alpha)}
        ),
        on="ObjectId",
        validate="one_to_one",
        how="left",
    )
    assert submission.Score.notna().all() and np.isfinite(submission.Score).all()
    submission.to_csv(work / "submission.csv", index=False)
    print("Saved:", work / "submission.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    run(args.root, args.batch_size)
