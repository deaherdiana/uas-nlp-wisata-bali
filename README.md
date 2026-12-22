# Topic modeling ulasan wisata Bali (UAS NLP)

## Menjalankan
    pip install -r requirements.txt
    python train.py --data ../data/raw/reviews_bali_700.csv --split ../data/split/split_assignment.csv --version v1
    python train.py --data ../data/raw/reviews_bali_700.csv --split ../data/split/split_assignment.csv --version v2
    streamlit run app.py

Aplikasi memuat model dari `models/` tanpa melatih ulang.

## Berkas
- `preprocess.py`: preprocessing bersama (v1 aturan UTS, v2 perbaikan)
- `train.py`: split, BoW, LDA vs NMF, pemilihan K di dev, evaluasi, simpan model
- `app.py`: validasi, inferensi, log, umpan balik
- `models/<versi>/`: model, vectorizer, label_map, topics, config
- `reports/`: skor tuning, hasil evaluasi, topik per dokumen
- `logs/`: log anonim dan umpan balik

## Contoh
Input: "Parkirnya sempit dan harga tiket masuk mahal". Output: topik dominan, kata kunci, proporsi.

## Data dan lisensi
Ulasan publik Google Maps untuk keperluan akademik. Data mentah tidak diunggah ke repositori publik.
`topics.json` memuat cuplikan ulasan yang sudah di-masking; periksa izinnya sebelum dipublikasikan.
