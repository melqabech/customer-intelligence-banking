-- Schéma relationnel PKDD'99 (version Teradata : dates +20 ans, montants / 10).
-- Syntaxe standard compatible PostgreSQL et DuckDB.
CREATE TABLE district (
    district_id INTEGER PRIMARY KEY, district_name VARCHAR, region VARCHAR,
    num_inhabitants INTEGER, n_munic_lt500 INTEGER, n_munic_500_1999 INTEGER,
    n_munic_2000_9999 INTEGER, n_munic_ge10000 INTEGER, num_cities INTEGER,
    ratio_urban DOUBLE, average_salary DOUBLE, unemployment_95 DOUBLE,
    unemployment_96 DOUBLE, entrep_per1000 INTEGER, crimes_95 INTEGER, crimes_96 INTEGER);
CREATE TABLE account (
    account_id INTEGER PRIMARY KEY, district_id INTEGER REFERENCES district,
    create_date DATE NOT NULL, frequency CHAR(1));          -- M / W / T : fréquence des relevés
CREATE TABLE client (
    client_id INTEGER PRIMARY KEY, birth_date DATE, gender CHAR(1),
    district_id INTEGER REFERENCES district);
CREATE TABLE disp (                                         -- relation client <-> compte
    disp_id INTEGER PRIMARY KEY, client_id INTEGER REFERENCES client,
    account_id INTEGER REFERENCES account, disp_type CHAR(1));  -- O = titulaire, D = mandataire
CREATE TABLE card (
    card_id INTEGER PRIMARY KEY, disp_id INTEGER REFERENCES disp,
    card_type CHAR(1), issued_date DATE);                   -- J junior, C classic, G gold
CREATE TABLE loan (
    loan_id INTEGER PRIMARY KEY, account_id INTEGER REFERENCES account,
    granted_date DATE, amount DOUBLE, duration INTEGER, payments DOUBLE, status CHAR(1));
CREATE TABLE orders (                                       -- ordres permanents (pas de date)
    order_id INTEGER PRIMARY KEY, account_id INTEGER REFERENCES account,
    bank_to VARCHAR, account_to BIGINT, amount DOUBLE, category VARCHAR);
CREATE TABLE trans (
    trans_id INTEGER PRIMARY KEY, account_id INTEGER REFERENCES account,
    trans_date DATE NOT NULL, amount DOUBLE, balance DOUBLE,
    trans_type CHAR(1),          -- C crédit, D débit, P retrait espèces
    operation VARCHAR,           -- CCW, CIC, COB, WIC, ROB ou vide
    category VARCHAR,            -- IC, IO, PE, LO, HH, ST, IN ou vide
    other_bank_id VARCHAR, other_account_id BIGINT);
