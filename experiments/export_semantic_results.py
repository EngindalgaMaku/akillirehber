"""semantic_similarity_results tablosunu CSV'ye aktarir (Tablo 6 istatistik analizi icin).

Kullanim (Windows PowerShell):
    pip install psycopg2-binary
    $env:DATABASE_URL = "postgres://KULLANICI:SIFRE@HOST:PORT/postgres"
    python experiments/export_semantic_results.py

Not: Tablolar 'postgres' veritabaninda degilse betik diger veritabanlarini da dener.
"""
import csv
import os
import sys
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import psycopg2

URL = os.environ.get("DATABASE_URL")
if not URL:
    sys.exit("DATABASE_URL ortam degiskeni tanimli degil.")

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(exist_ok=True)

COLS = ("id, group_name, batch_session_id, course_id, question, bloom_level, "
        "rouge1, rouge2, rougel, bertscore_f1, original_bertscore_f1, latency_ms, "
        "embedding_model_used, llm_model_used, search_alpha, search_top_k, "
        "reranker_used, reranker_provider, reranker_model, created_at")

SUMMARY = """
SELECT group_name, embedding_model_used, reranker_used, reranker_model,
       llm_model_used, search_alpha, search_top_k, COUNT(*) AS n,
       ROUND(AVG(rouge1)::numeric, 4) AS rouge1,
       ROUND(AVG(bertscore_f1)::numeric, 4) AS bert_f1,
       MIN(created_at)::date AS tarih
FROM semantic_similarity_results
GROUP BY 1,2,3,4,5,6,7 ORDER BY tarih, group_name;
"""


def with_db(url, db):
    p = urlparse(url)
    return urlunparse(p._replace(path="/" + db))


def has_table(conn):
    with conn.cursor() as c:
        c.execute("SELECT to_regclass('public.semantic_similarity_results')")
        return c.fetchone()[0] is not None


conn = psycopg2.connect(URL)
if not has_table(conn):
    with conn.cursor() as c:
        c.execute("SELECT datname FROM pg_database WHERE NOT datistemplate")
        dbs = [r[0] for r in c.fetchall()]
    conn.close()
    conn = None
    for db in dbs:
        try:
            cand = psycopg2.connect(with_db(URL, db))
        except Exception:
            continue
        if has_table(cand):
            conn = cand
            print(f"Tablo '{db}' veritabaninda bulundu.")
            break
        cand.close()
    if conn is None:
        sys.exit(f"semantic_similarity_results bulunamadi. Veritabanlari: {dbs}")

with conn.cursor() as c:
    c.execute(f"SELECT {COLS} FROM semantic_similarity_results ORDER BY id")
    rows = c.fetchall()
    header = [d[0] for d in c.description]
with open(OUT_DIR / "semantic_similarity_results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(header)
    w.writerows(rows)

with conn.cursor() as c:
    c.execute(SUMMARY)
    srows = c.fetchall()
    sheader = [d[0] for d in c.description]
with open(OUT_DIR / "semantic_similarity_summary.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(sheader)
    w.writerows(srows)

conn.close()
print(f"{len(rows)} satir -> {OUT_DIR / 'semantic_similarity_results.csv'}")
print(f"{len(srows)} grup  -> {OUT_DIR / 'semantic_similarity_summary.csv'}")
