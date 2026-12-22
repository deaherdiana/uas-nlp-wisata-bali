"""Tahap online: streamlit run app.py"""
import csv, json, os, time
from datetime import datetime
import joblib, pandas as pd, streamlit as st
from preprocess import preprocess, mask

st.set_page_config(page_title="Topik Ulasan Wisata Bali")

@st.cache_resource
def load(v):
    folder = f"models/{v}"
    read = lambda n: json.load(open(f"{folder}/{n}.json", encoding="utf-8"))
    return (joblib.load(f"{folder}/model.joblib"), joblib.load(f"{folder}/bow_vectorizer.joblib"),
            read("label_map"), read("topics"))

def log(name, row):
    os.makedirs("logs", exist_ok=True)
    path = f"logs/{name}.csv"
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=row.keys())
        if new:
            w.writeheader()
        w.writerow(row)

st.title("Topik ulasan wisata Bali")
versions = sorted((v for v in ["v1", "v2"] if os.path.exists(f"models/{v}/model.joblib")), reverse=True)
if not versions:
    st.error("Model belum ada. Jalankan train.py terlebih dahulu.")
    st.stop()
version = st.sidebar.selectbox("Versi model", versions)
model, vec, names, topics = load(version)
text = st.text_area("Tulis ulasan", max_chars=2000)

if st.button("Cari topik"):
    start = time.perf_counter()
    st.session_state.pop("result", None)
    if len(text.split()) < 3:
        st.warning("Tulis minimal 3 kata.")
    else:
        clean = preprocess(text, version)
        X = vec.transform([clean])
        if X.sum() == 0:
            st.warning("Tidak ada kata yang dikenali model. Coba ulasan tentang wisata.")
            status, dist = "tidak_dikenal", None
        else:
            dist = model.transform(X)[0]
            dist = dist / dist.sum()
            status = "ok"
        ms = round((time.perf_counter() - start) * 1000, 1)
        row = dict(time=datetime.now().isoformat(timespec="seconds"), version=version,
                   text=mask(text), status=status,
                   topic="" if dist is None else int(dist.argmax()), ms=ms)
        log("log_demo", row)
        st.session_state.result = (row, None if dist is None else dist.tolist(), int(X.sum()))

if "result" in st.session_state:
    row, dist, n = st.session_state.result
    st.caption(f"Waktu respons {row['ms']} ms, {n} fitur dikenali")
    if dist:
        best, v = row["topic"], row["version"]
        st.subheader(f"Topik {best}: {names[str(best)]}")
        st.write("Kata kunci: " + ", ".join(topics["keywords"][best]))
        if n < 3 or max(dist) < 0.5:
            st.info("Keyakinan rendah: ulasan pendek atau memuat beberapa topik.")
        st.bar_chart(pd.DataFrame({"proporsi": dist}, index=[f"{i}: {names[str(i)]}" for i in range(len(dist))]))
        with st.expander("Contoh ulasan terkait"):
            for t in topics["examples"][str(best)]:
                st.write("- " + t)
    fb = st.radio("Apakah hasilnya sesuai?", ["Sesuai", "Tidak sesuai"], index=None)
    note = st.text_input("Koreksi atau masukan (tanpa data pribadi)")
    if st.button("Kirim umpan balik") and fb:
        log("feedback", {**row, "feedback": fb, "note": mask(note)})
        st.success("Umpan balik tersimpan.")
