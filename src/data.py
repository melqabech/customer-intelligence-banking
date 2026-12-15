"""Phase 1 — chargement des 8 tables PKDD'99 dans DuckDB, audit de qualité et faisabilité.

Usage : python -m src.data
"""
import json
import duckdb
import pandas as pd
from .config import RAW, DB_PATH, SQL_DIR, TAB

COLS = {
    "district": ["district_id", "district_name", "region", "num_inhabitants", "n_munic_lt500",
                 "n_munic_500_1999", "n_munic_2000_9999", "n_munic_ge10000", "num_cities",
                 "ratio_urban", "average_salary", "unemployment_95", "unemployment_96",
                 "entrep_per1000", "crimes_95", "crimes_96"],
    "account": ["account_id", "district_id", "create_date", "frequency"],
    "client": ["client_id", "birth_date", "gender", "district_id"],
    "disp": ["disp_id", "client_id", "account_id", "disp_type"],
    "card": ["card_id", "disp_id", "card_type", "issued_date"],
    "loan": ["loan_id", "account_id", "granted_date", "amount", "duration", "payments", "status"],
    "orders": ["order_id", "account_id", "bank_to", "account_to", "amount", "category"],
    "trans": ["trans_id", "account_id", "trans_date", "amount", "balance", "trans_type",
              "operation", "category", "other_bank_id", "other_account_id"],
}
FILES = {"district": "fin_district", "account": "fin_account", "client": "fin_client",
         "disp": "fin_disp", "card": "fin_card", "loan": "fin_loan",
         "orders": "fin_order", "trans": "fin_trans"}


def read_raw(table: str) -> pd.DataFrame:
    df = pd.read_csv(RAW / f"{FILES[table]}.tsv", sep="\t", header=None, names=COLS[table],
                     dtype=str, keep_default_na=False)
    for c in df.columns:
        if c.endswith("_date"):
            df[c] = pd.to_datetime(df[c])
        elif c in ("operation", "category", "other_bank_id", "bank_to", "district_name", "region",
                   "frequency", "gender", "disp_type", "card_type", "status", "trans_type"):
            df[c] = df[c].str.strip()
        else:
            df[c] = pd.to_numeric(df[c].replace("", None).str.strip(), errors="coerce")
    return df


def build_database() -> duckdb.DuckDBPyConnection:
    if DB_PATH.exists():
        DB_PATH.unlink()
    con = duckdb.connect(str(DB_PATH))
    con.execute((SQL_DIR / "01_schema.sql").read_text())
    for t in ["district", "account", "client", "disp", "card", "loan", "orders", "trans"]:
        df = read_raw(t)
        con.register("tmp", df)
        con.execute(f"INSERT INTO {t} SELECT * FROM tmp")
        con.unregister("tmp")
    con.execute((SQL_DIR / "02_customer_dim.sql").read_text())
    con.execute((SQL_DIR / "03_account_month.sql").read_text())
    return con


def connect(read_only=True):
    return duckdb.connect(str(DB_PATH), read_only=read_only)


def audit(con) -> dict:
    q = lambda s: con.execute(s).fetchdf()
    rows = {t: int(con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in FILES}
    # Intégrité référentielle
    integrity = {
        "trans_sans_compte": q("SELECT COUNT(*) n FROM trans t LEFT JOIN account a USING(account_id) WHERE a.account_id IS NULL").n[0],
        "carte_sans_disp": q("SELECT COUNT(*) n FROM card c LEFT JOIN disp d USING(disp_id) WHERE d.disp_id IS NULL").n[0],
        "comptes_sans_titulaire": q("SELECT COUNT(*) n FROM account a WHERE NOT EXISTS (SELECT 1 FROM disp d WHERE d.account_id=a.account_id AND d.disp_type='O')").n[0],
        "comptes_plusieurs_titulaires": q("SELECT COUNT(*) n FROM (SELECT account_id FROM disp WHERE disp_type='O' GROUP BY 1 HAVING COUNT(*)>1)").n[0],
        "clients_plusieurs_comptes": q("SELECT COUNT(*) n FROM (SELECT client_id FROM disp GROUP BY 1 HAVING COUNT(*)>1)").n[0],
        "cartes_sur_mandataire": q("SELECT COUNT(*) n FROM card c JOIN disp d USING(disp_id) WHERE d.disp_type='D'").n[0],
        "comptes_plusieurs_prets": q("SELECT COUNT(*) n FROM (SELECT account_id FROM loan GROUP BY 1 HAVING COUNT(*)>1)").n[0],
        "trans_avant_ouverture": q("SELECT COUNT(*) n FROM trans t JOIN account a USING(account_id) WHERE t.trans_date < a.create_date").n[0],
        "cartes_avant_ouverture": q("SELECT COUNT(*) n FROM card c JOIN disp d USING(disp_id) JOIN account a ON a.account_id=d.account_id WHERE c.issued_date < a.create_date").n[0],
        "trans_doublons_id": q("SELECT COUNT(*) - COUNT(DISTINCT trans_id) n FROM trans").n[0],
        "trans_category_nulle": q("SELECT COUNT(*) n FROM trans WHERE category IS NULL").n[0],
        "trans_montant_nul": q("SELECT COUNT(*) n FROM trans WHERE amount = 0").n[0],
        "district_valeurs_manquantes": q("SELECT COUNT(*) n FROM district WHERE unemployment_95 IS NULL OR crimes_95 IS NULL").n[0],
    }
    integrity = {k: int(v) for k, v in integrity.items()}
    period = q("SELECT MIN(trans_date) dmin, MAX(trans_date) dmax FROM trans").astype(str).iloc[0].to_dict()

    # Faisabilité des cibles
    events_year = q("""
        SELECT y, SUM(cards) cartes, SUM(loans) prets, SUM(accounts) comptes_ouverts FROM (
          SELECT YEAR(issued_date) y, 1 cards, 0 loans, 0 accounts FROM card
          UNION ALL SELECT YEAR(granted_date), 0, 1, 0 FROM loan
          UNION ALL SELECT YEAR(create_date), 0, 0, 1 FROM account) GROUP BY y ORDER BY y""")
    events_year.to_csv(TAB / "audit_events_by_year.csv", index=False)
    gaps = q("""
        WITH r AS (SELECT account_id, trans_date FROM trans WHERE COALESCE(category,'') NOT IN ('IC','ST','IO')),
        g AS (SELECT account_id, trans_date - LAG(trans_date) OVER (PARTITION BY account_id ORDER BY trans_date) gap FROM r)
        SELECT COUNT(*) FILTER (WHERE gap > 90) gaps_90, COUNT(DISTINCT account_id) FILTER (WHERE gap > 90) accounts_90,
               COUNT(*) FILTER (WHERE gap > 180) gaps_180, COUNT(DISTINCT account_id) FILTER (WHERE gap > 180) accounts_180,
               QUANTILE_CONT(gap, 0.5) gap_median, QUANTILE_CONT(gap, 0.99) gap_p99 FROM g""").iloc[0].to_dict()
    last_tx = q("""SELECT STRFTIME(m, '%Y-%m') mois, COUNT(*) comptes FROM (
        SELECT account_id, DATE_TRUNC('month', MAX(trans_date)) m FROM trans
        WHERE COALESCE(category,'') NOT IN ('IC','ST','IO') GROUP BY 1) GROUP BY 1 ORDER BY 1""")
    last_tx.to_csv(TAB / "audit_last_relevant_tx_month.csv", index=False)
    op_mix = q("""SELECT trans_type, COALESCE(operation,'') operation, COALESCE(category,'') category,
                  COUNT(*) n, ROUND(SUM(amount)) montant FROM trans GROUP BY ALL ORDER BY n DESC""")
    op_mix.to_csv(TAB / "audit_operation_mix.csv", index=False)
    res = {"rows": rows, "integrity": integrity, "period": period,
           "inactivity_gaps": {k: float(v) for k, v in gaps.items()},
           "accounts_last_relevant_tx_before_2018_10": int(last_tx[last_tx.mois < "2018-10"].comptes.sum()),
           "cards_by_type": q("SELECT card_type, COUNT(*) n FROM card GROUP BY 1").set_index("card_type").n.to_dict(),
           "loans_by_status": q("SELECT status, COUNT(*) n FROM loan GROUP BY 1").set_index("status").n.to_dict()}
    res["cards_by_type"] = {k: int(v) for k, v in res["cards_by_type"].items()}
    res["loans_by_status"] = {k: int(v) for k, v in res["loans_by_status"].items()}
    pd.DataFrame([{"controle": k, "valeur": v} for k, v in integrity.items()]).to_csv(TAB / "audit_integrity.csv", index=False)
    (TAB / "audit_summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    return res


if __name__ == "__main__":
    con = build_database()
    print(json.dumps(audit(con), indent=2, ensure_ascii=False))
    con.close()
