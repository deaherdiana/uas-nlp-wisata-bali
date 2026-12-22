"""Tahap offline: python train.py --data data/reviews.csv --version v1 (lalu v2)."""
import argparse, json, os, platform, random
import joblib, numpy as np, pandas as pd, sklearn, gensim
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel
from sklearn.decomposition import LatentDirichletAllocation as LDA, NMF
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import GroupShuffleSplit
from preprocess import preprocess, mask

SEEDS = [42, 7, 123]

def build(name, k, seed):
    if name == "lda":
        return LDA(n_components=k, random_state=seed, max_iter=100)
    return NMF(n_components=k, random_state=seed, solver="mu", init="nndsvda",
               beta_loss="kullback-leibler", max_iter=500)

def top_words(model, vocab, n=10):
    return [[str(vocab[i]) for i in row.argsort()[::-1][:n]] for row in model.components_]

def coherence(topics, texts, dictionary, metric):
    return float(CoherenceModel(topics=topics, texts=texts, dictionary=dictionary,
                                coherence=metric, processes=1).get_coherence())

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--version", choices=["v1", "v2"], default="v2")
    p.add_argument("--split", help="split_assignment.csv UTS (kolom id, split)")
    a = p.parse_args()
    random.seed(42); np.random.seed(42)

    df = pd.read_csv(a.data)
    raw = len(df)
    df = df.dropna(subset=["review_text"]).drop_duplicates("review_text")
    df["clean"] = [preprocess(t, a.version) for t in df.review_text]
    df = df[df.clean.str.split().str.len() >= 3].reset_index(drop=True)

    if a.split:
        old = pd.read_csv(a.split)[["id", "split"]]
        df = df.merge(old, on="id", how="inner")
    else:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        _, hold = next(splitter.split(df, groups=df.destination))
        df["split"] = "dev"
        df.loc[hold, "split"] = "holdout"
    dev, hold = df[df.split == "dev"], df[df.split == "holdout"]
    assert not set(dev.destination) & set(hold.destination), "destinasi bocor"

    vec = CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                          ngram_range=(1, 2), min_df=3, max_df=0.8)
    X_dev = vec.fit_transform(dev.clean)
    X_hold = vec.transform(hold.clean)
    vocab = vec.get_feature_names_out()
    analyze = vec.build_analyzer()
    dev_tok = [analyze(t) for t in dev.clean]
    hold_tok = [analyze(t) for t in hold.clean]
    d_dev, d_hold = Dictionary(dev_tok), Dictionary(hold_tok)

    rows = []
    for name in ["lda", "nmf"]:
        for k in range(3, 11):
            runs = [top_words(build(name, k, s).fit(X_dev), vocab) for s in SEEDS]
            # stabilitas: Jaccard kata teratas antar-seed, topik paling mirip
            stab = np.mean([max(len(set(t) & set(u)) / len(set(t) | set(u)) for u in other)
                            for other in runs[1:] for t in runs[0]])
            rows.append(dict(
                model=name, k=k,
                npmi=np.mean([coherence(t, dev_tok, d_dev, "c_npmi") for t in runs]),
                c_v=np.mean([coherence(t, dev_tok, d_dev, "c_v") for t in runs]),
                diversity=len({w for t in runs[0] for w in t}) / sum(map(len, runs[0])),
                stability=stab))
    res = pd.DataFrame(rows)
    out = f"models/{a.version}"
    os.makedirs(out, exist_ok=True); os.makedirs("reports", exist_ok=True)
    res.to_csv(f"reports/tuning_{a.version}.csv", index=False)

    summary, models = [], {}
    for name in ["lda", "nmf"]:
        best = res[res.model == name].sort_values("npmi", ascending=False).iloc[0]
        m = build(name, int(best.k), 42).fit(X_dev)
        models[name] = m
        topics = top_words(m, vocab)
        summary.append(dict(
            model=name, k=int(best.k), npmi_dev=best.npmi,
            npmi_holdout=coherence(topics, hold_tok, d_hold, "c_npmi"),
            cv_holdout=coherence(topics, hold_tok, d_hold, "c_v"),
            perplexity_holdout=m.perplexity(X_hold) if name == "lda" else None))
    summ = pd.DataFrame(summary)
    summ.to_csv(f"reports/hasil_evaluasi_{a.version}.csv", index=False)
    # dipilih dari dev saja; holdout hanya untuk laporan
    chosen = summ.sort_values("npmi_dev", ascending=False).iloc[0].model
    model = models[chosen]
    topics = top_words(model, vocab)

    W = model.transform(X_dev)
    examples = {str(i): [mask(t)[:200] for t in dev.review_text.iloc[W[:, i].argsort()[::-1][:3]]]
                for i in range(len(topics))}
    for part, X, frame in [("dev", X_dev, dev), ("holdout", X_hold, hold)]:
        dist = model.transform(X)
        dist = dist / np.clip(dist.sum(1, keepdims=True), 1e-12, None)
        frame[["id", "destination", "category", "clean"]].assign(
            topic=dist.argmax(1), score=dist.max(1), n_features=np.asarray(X.sum(1)).ravel()
        ).to_csv(f"reports/dokumen_{part}_{a.version}.csv", index=False)

    joblib.dump(model, f"{out}/model.joblib")
    joblib.dump(vec, f"{out}/bow_vectorizer.joblib")
    names = {str(i): ", ".join(t[:3]) for i, t in enumerate(topics)}
    for fname, obj in [
        ("label_map", names),
        ("topics", {"keywords": topics, "examples": examples}),
        ("config", dict(version=a.version, model=chosen, k=len(topics), seed=42,
                        rows_raw=raw, dev=len(dev), holdout=len(hold), vocab=len(vocab),
                        python=platform.python_version(), sklearn=sklearn.__version__,
                        gensim=gensim.__version__))]:
        with open(f"{out}/{fname}.json", "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
    print(summ.to_string(index=False), "\nTerpilih:", chosen, names)

if __name__ == "__main__":
    main()
