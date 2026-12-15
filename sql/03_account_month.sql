-- Agrégats mensuels par compte. Les débits sont stockés en négatif : volumes en valeur absolue. « Pertinent » = transaction initiée par le client
-- (hors intérêts crédités IC, frais de relevé ST et intérêts débiteurs IO).
CREATE OR REPLACE TABLE account_month AS
WITH t AS (
    SELECT account_id, trans_date, amount, balance, trans_type,
           COALESCE(TRIM(operation), '') AS op, COALESCE(TRIM(category), '') AS cat,
           DATE_TRUNC('month', trans_date) AS month,
           COALESCE(TRIM(category), '') NOT IN ('IC', 'ST', 'IO') AS relevant
    FROM trans)
SELECT account_id, month,
    COUNT(*) FILTER (WHERE relevant)                                   AS n_tx,
    COUNT(*)                                                           AS n_tx_all,
    COUNT(DISTINCT trans_date) FILTER (WHERE relevant)                 AS active_days,
    COALESCE(SUM(ABS(amount)) FILTER (WHERE relevant), 0)              AS amount_tx,
    COALESCE(SUM(amount) FILTER (WHERE relevant AND trans_type = 'C'), 0)          AS amount_credit,
    COALESCE(SUM(ABS(amount)) FILTER (WHERE relevant AND trans_type IN ('D', 'P')), 0)  AS amount_debit,
    COUNT(*) FILTER (WHERE relevant AND trans_type = 'C')              AS n_credit,
    COUNT(*) FILTER (WHERE relevant AND trans_type IN ('D', 'P'))      AS n_debit,
    COUNT(*) FILTER (WHERE op = 'CCW')                                 AS n_card_withdrawal,
    COUNT(*) FILTER (WHERE op = 'WIC')                                 AS n_cash_withdrawal,
    COUNT(*) FILTER (WHERE op = 'CIC')                                 AS n_cash_credit,
    COUNT(*) FILTER (WHERE op = 'ROB')                                 AS n_remittance,
    COUNT(*) FILTER (WHERE op = 'COB')                                 AS n_collection,
    COUNT(*) FILTER (WHERE cat = 'HH')                                 AS n_household,
    COUNT(*) FILTER (WHERE cat = 'PE')                                 AS n_pension,
    COUNT(*) FILTER (WHERE cat = 'IN')                                 AS n_insurance,
    COUNT(*) FILTER (WHERE cat = 'LO')                                 AS n_loan_payment,
    COUNT(*) FILTER (WHERE cat = 'IO')                                 AS n_overdraft_interest,
    COUNT(DISTINCT op || '|' || cat || '|' || trans_type) FILTER (WHERE relevant) AS n_op_types,
    AVG(balance)                                                       AS balance_mean,
    MIN(balance)                                                       AS balance_min,
    MAX(balance)                                                       AS balance_max,
    ARG_MAX(balance, trans_date)                                       AS balance_end,
    MAX(trans_date) FILTER (WHERE relevant)                            AS last_tx_date
FROM t
GROUP BY account_id, month;
