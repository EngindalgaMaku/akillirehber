"""RAGAS sonuclarini (evaluation_results + quick_test_results) CSV'ye aktarir.

Kullanim (PowerShell):
    $env:DATABASE_URL = "postgres://KULLANICI:SIFRE@HOST:PORT/postgres"
    python experiments/export_ragas_results.py
"""
import csv, os, sys
from pathlib import Path
from urllib.parse import urlparse, urlunparse
import psycopg2

URL = os.environ.get("DATABASE_URL") or sys.exit("DATABASE_URL tanimli degil.")
OUT = Path(__file__).resolve().parent / "results"; OUT.mkdir(exist_ok=True)

QUERIES = {
    "ragas_evaluation_results.csv": """
        SELECT r.id, r.run_id, er.name AS run_name, er.config::text AS run_config, er.created_at AS run_created,
               r.question_text, r.faithfulness, r.answer_relevancy, r.context_precision,
               r.context_recall, r.answer_correctness, r.latency_ms, r.llm_model,
               r.embedding_model, r.evaluation_model, r.search_alpha
        FROM evaluation_results r JOIN evaluation_runs er ON er.id = r.run_id ORDER BY r.id""",
    "ragas_quick_test_results.csv": """
        SELECT id, group_name, question, llm_model, evaluation_model, embedding_model,
               search_top_k, search_alpha, reranker_used, faithfulness, answer_relevancy,
               context_precision, context_recall, answer_correctness, latency_ms, created_at
        FROM quick_test_results ORDER BY id""",
}

def find_conn():
    conn = psycopg2.connect(URL)
    with conn.cursor() as c:
        c.execute("SELECT to_regclass('public.evaluation_results')")
        if c.fetchone()[0]: return conn
        c.execute("SELECT datname FROM pg_database WHERE NOT datistemplate")
        dbs = [r[0] for r in c.fetchall()]
    conn.close()
    for db in dbs:
        try:
            cand = psycopg2.connect(urlunparse(urlparse(URL)._replace(path="/" + db)))
        except Exception:
            continue
        with cand.cursor() as c:
            c.execute("SELECT to_regclass('public.evaluation_results')")
            if c.fetchone()[0]: return cand
        cand.close()
    sys.exit("evaluation_results tablosu bulunamadi.")

conn = find_conn()
for name, q in QUERIES.items():
    with conn.cursor() as c:
        try:
            c.execute(q)
        except Exception as e:
            print(f"{name}: atlandi ({e})"); conn.rollback(); continue
        rows = c.fetchall(); hdr = [d[0] for d in c.description]
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
    print(f"{len(rows)} satir -> {OUT / name}")
conn.close()
