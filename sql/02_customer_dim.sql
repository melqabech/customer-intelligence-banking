-- Unité d'analyse : le compte, rattaché à son titulaire (disp_type = 'O').
-- Chaque compte a exactement un titulaire et chaque client une seule disposition :
-- « client » = titulaire du compte. Les mandataires sont comptés comme attribut.
CREATE OR REPLACE TABLE customer AS
SELECT a.account_id,
       o.client_id                                   AS owner_client_id,
       a.create_date, a.frequency                    AS statement_freq,
       a.district_id                                 AS account_district_id,
       c.gender, c.birth_date,
       d.region, d.ratio_urban, d.average_salary, d.unemployment_96,
       d.entrep_per1000, d.num_inhabitants,
       (SELECT COUNT(*) FROM disp x WHERE x.account_id = a.account_id AND x.disp_type = 'D') AS n_disponents,
       (SELECT MIN(cd.issued_date) FROM card cd JOIN disp y ON cd.disp_id = y.disp_id
         WHERE y.account_id = a.account_id)          AS first_card_date,
       (SELECT MIN(cd.card_type) FROM card cd JOIN disp y ON cd.disp_id = y.disp_id
         WHERE y.account_id = a.account_id)          AS card_type,
       l.granted_date                                AS loan_date,
       l.amount AS loan_amount, l.duration AS loan_duration,
       l.payments AS loan_payment, l.status AS loan_status,
       (SELECT COUNT(*) FROM orders r WHERE r.account_id = a.account_id) AS n_permanent_orders,
       (SELECT COALESCE(SUM(r.amount), 0) FROM orders r WHERE r.account_id = a.account_id) AS permanent_orders_amount
FROM account a
JOIN disp o   ON o.account_id = a.account_id AND o.disp_type = 'O'
JOIN client c ON c.client_id = o.client_id
LEFT JOIN district d ON d.district_id = c.district_id
LEFT JOIN loan l     ON l.account_id = a.account_id;
