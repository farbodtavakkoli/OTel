-- =============================================================================
-- SnowTelco world model, part 2: people, organizations, names, IDs, contacts,
-- addresses. One row per party; customers point to them.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- Account holders (individuals) for every non-organization customer, plus the
-- main contact person of each organization customer.
CREATE OR REPLACE TABLE W_PERSON AS
WITH c AS (
  SELECT CUST_N, CUST_TYPE, IS_ORGANIZATION, DICOFRE, GENDER, BIRTH_DATE, ACQ_DATE, BRAND
  FROM W_CUSTOMER
), people AS (
  SELECT CUST_N AS PERSON_N, CUST_N, FALSE AS IS_CONTACT_PERSON, GENDER, BIRTH_DATE, DICOFRE
  FROM c WHERE NOT IS_ORGANIZATION
  UNION ALL
  SELECT 5000000 + CUST_N, CUST_N, TRUE,
         IFF(SYN_U(CUST_N, 'cpg') < 0.47, 'F', 'M'),
         DATEADD(day, -ROUND((32 + 11 * ABS(SYN_N(CUST_N, 'cpage'))) * 365.25), ACQ_DATE),
         DICOFRE
  FROM c WHERE IS_ORGANIZATION
)
SELECT pe.*,
       FLOOR(YEAR(pe.BIRTH_DATE) / 10) * 10 AS BIRTH_DECADE,
       -- ~14% foreign nationals (INE population estimates 2025: 14.0% of residents); the
       -- split by nationality is an estimate (Brazilians the largest group).
       CASE WHEN SYN_U(pe.PERSON_N, 'nat') < 0.86 THEN 'Portuguesa'
            WHEN SYN_U(pe.PERSON_N, 'nat2') < 0.40 THEN 'Brasileira'
            WHEN SYN_U(pe.PERSON_N, 'nat2') < 0.50 THEN 'Britânica'
            WHEN SYN_U(pe.PERSON_N, 'nat2') < 0.60 THEN 'Cabo-verdiana'
            WHEN SYN_U(pe.PERSON_N, 'nat2') < 0.70 THEN 'Ucraniana'
            WHEN SYN_U(pe.PERSON_N, 'nat2') < 0.78 THEN 'Indiana'
            WHEN SYN_U(pe.PERSON_N, 'nat2') < 0.86 THEN 'Francesa'
            WHEN SYN_U(pe.PERSON_N, 'nat2') < 0.93 THEN 'Romena'
            ELSE 'Italiana' END AS NATIONALITY,
       SYN_U(pe.PERSON_N, 'n2') < 0.62 AS HAS_SECOND_GIVEN_NAME,
       SYN_U(pe.PERSON_N, 's2') < 0.88 AS HAS_TWO_FAMILY_NAMES
FROM people pe;

-- Pick names from the frequency lists (birth decade clamped to the lists' range).
CREATE OR REPLACE TABLE W_PERSON_NAME AS
WITH d AS (SELECT MIN(BIRTH_DECADE) AS LO, MAX(BIRTH_DECADE) AS HI FROM REF_FIRST_NAME),
p AS (
  SELECT w.*, LEAST(d.HI, GREATEST(d.LO, w.BIRTH_DECADE)) AS DEC_KEY FROM W_PERSON w, d
)
SELECT p.PERSON_N,
       g1.ITEM AS GIVEN1,
       IFF(p.HAS_SECOND_GIVEN_NAME AND g2.ITEM <> g1.ITEM, g2.ITEM, NULL) AS GIVEN2,
       IFF(p.HAS_TWO_FAMILY_NAMES AND s1.ITEM <> s2.ITEM, s1.ITEM, NULL) AS FAMILY_MOTHER,
       s2.ITEM AS FAMILY_FATHER
FROM p
JOIN W_PICK g1 ON g1.LIST = 'FN_' || p.GENDER || '_' || p.DEC_KEY AND g1.B = SYN_B(p.PERSON_N, 'given1')
JOIN W_PICK g2 ON g2.LIST = 'FN_' || p.GENDER || '_' || p.DEC_KEY AND g2.B = SYN_B(p.PERSON_N, 'given2')
JOIN W_PICK s1 ON s1.LIST = 'SURNAME' AND s1.B = SYN_B(p.PERSON_N, 'mother')
JOIN W_PICK s2 ON s2.LIST = 'SURNAME' AND s2.B = SYN_B(p.PERSON_N, 'father');

-- Foreign nationals (other than Brazilian and Cape Verdean, who use Portuguese
-- naming) get names typical of their country: one given name and one family name.
UPDATE W_PERSON_NAME n
SET GIVEN1 = f.GIVEN[MOD(ABS(HASH(n.PERSON_N, 'fg')), ARRAY_SIZE(f.GIVEN))]::VARCHAR,
    GIVEN2 = NULL, FAMILY_MOTHER = NULL,
    FAMILY_FATHER = f.FAMILY[MOD(ABS(HASH(n.PERSON_N, 'ff')), ARRAY_SIZE(f.FAMILY))]::VARCHAR
FROM W_PERSON p, (
  SELECT 'Britânica' AS NAT, 'F' AS G, ARRAY_CONSTRUCT('Emma', 'Olivia', 'Sophie', 'Charlotte', 'Lucy', 'Hannah', 'Sarah', 'Emily') AS GIVEN,
         ARRAY_CONSTRUCT('Smith', 'Jones', 'Taylor', 'Brown', 'Williams', 'Wilson', 'Johnson', 'Davies', 'Evans', 'Thomas') AS FAMILY
  UNION ALL SELECT 'Britânica', 'M', ARRAY_CONSTRUCT('James', 'Oliver', 'Thomas', 'William', 'Daniel', 'Matthew', 'David', 'Richard'),
         ARRAY_CONSTRUCT('Smith', 'Jones', 'Taylor', 'Brown', 'Williams', 'Wilson', 'Johnson', 'Davies', 'Evans', 'Thomas')
  UNION ALL SELECT 'Ucraniana', 'F', ARRAY_CONSTRUCT('Olena', 'Iryna', 'Oksana', 'Natalia', 'Tetiana', 'Yulia', 'Svitlana', 'Anastasiia'),
         ARRAY_CONSTRUCT('Kovalenko', 'Shevchenko', 'Bondarenko', 'Tkachenko', 'Kravchenko', 'Melnyk', 'Boyko', 'Oliinyk')
  UNION ALL SELECT 'Ucraniana', 'M', ARRAY_CONSTRUCT('Oleksandr', 'Andrii', 'Serhii', 'Dmytro', 'Volodymyr', 'Yurii', 'Mykola', 'Taras'),
         ARRAY_CONSTRUCT('Kovalenko', 'Shevchenko', 'Bondarenko', 'Tkachenko', 'Kravchenko', 'Melnyk', 'Boyko', 'Oliinyk')
  UNION ALL SELECT 'Indiana', 'F', ARRAY_CONSTRUCT('Priya', 'Anjali', 'Pooja', 'Neha', 'Kavita', 'Sunita', 'Deepa', 'Harpreet'),
         ARRAY_CONSTRUCT('Sharma', 'Singh', 'Kumar', 'Patel', 'Gupta', 'Kaur', 'Shah', 'Mehta', 'Reddy')
  UNION ALL SELECT 'Indiana', 'M', ARRAY_CONSTRUCT('Rahul', 'Amit', 'Rajesh', 'Sandeep', 'Vikram', 'Arjun', 'Gurpreet', 'Manoj'),
         ARRAY_CONSTRUCT('Sharma', 'Singh', 'Kumar', 'Patel', 'Gupta', 'Shah', 'Mehta', 'Reddy', 'Yadav')
  UNION ALL SELECT 'Francesa', 'F', ARRAY_CONSTRUCT('Camille', 'Julie', 'Marie', 'Léa', 'Chloé', 'Manon', 'Sophie', 'Claire'),
         ARRAY_CONSTRUCT('Martin', 'Bernard', 'Dubois', 'Thomas', 'Robert', 'Richard', 'Petit', 'Durand', 'Leroy')
  UNION ALL SELECT 'Francesa', 'M', ARRAY_CONSTRUCT('Nicolas', 'Julien', 'Pierre', 'Thomas', 'Antoine', 'Philippe', 'Laurent', 'Mathieu'),
         ARRAY_CONSTRUCT('Martin', 'Bernard', 'Dubois', 'Thomas', 'Robert', 'Richard', 'Petit', 'Durand', 'Leroy')
  UNION ALL SELECT 'Romena', 'F', ARRAY_CONSTRUCT('Elena', 'Ioana', 'Andreea', 'Maria', 'Mihaela', 'Alexandra', 'Gabriela', 'Cristina'),
         ARRAY_CONSTRUCT('Popescu', 'Ionescu', 'Popa', 'Dumitru', 'Stan', 'Stoica', 'Gheorghe', 'Munteanu', 'Constantin')
  UNION ALL SELECT 'Romena', 'M', ARRAY_CONSTRUCT('Andrei', 'Ionuț', 'Mihai', 'Alexandru', 'Florin', 'Gabriel', 'Cristian', 'Adrian'),
         ARRAY_CONSTRUCT('Popescu', 'Ionescu', 'Popa', 'Dumitru', 'Stan', 'Stoica', 'Gheorghe', 'Munteanu', 'Constantin')
  UNION ALL SELECT 'Italiana', 'F', ARRAY_CONSTRUCT('Giulia', 'Francesca', 'Chiara', 'Sara', 'Valentina', 'Federica', 'Elena', 'Martina'),
         ARRAY_CONSTRUCT('Rossi', 'Russo', 'Ferrari', 'Esposito', 'Bianchi', 'Romano', 'Colombo', 'Ricci', 'Marino')
  UNION ALL SELECT 'Italiana', 'M', ARRAY_CONSTRUCT('Marco', 'Luca', 'Alessandro', 'Andrea', 'Matteo', 'Giuseppe', 'Francesco', 'Davide'),
         ARRAY_CONSTRUCT('Rossi', 'Russo', 'Ferrari', 'Esposito', 'Bianchi', 'Romano', 'Colombo', 'Ricci', 'Marino')
) f
WHERE p.PERSON_N = n.PERSON_N AND f.NAT = p.NATIONALITY AND f.G = p.GENDER;

-- Where the addresses are. A postal area (CP4) is placed around the municipal seat, a street
-- around its area and a door along its street (about 6 m per door number, on the street's
-- bearing, est.), so neighbours stay together and 02_world_52 hangs them from the same boxes and
-- cabinets. An area or street keeps its first draw when that falls on its municipality's land
-- (W_MUNI_AREA: the outline less its water); otherwise it is redrawn around the municipality's anchor (an area) or its area
-- (a street), each redraw closer in (spread x 0.8^k, up to 15 redraws), and failing that placed on
-- the anchor or the area. A door that would fall off the land goes on the other side of the street, or
-- on the street point itself. Redraws take MIN_BY over a unique draw number, so they repeat.
CREATE OR REPLACE TABLE W_AREA_POINT AS
WITH a AS (
  SELECT DISTINCT DICOFRE, CP4, HASH(DICOFRE, CP4) AS AREA_H FROM W_STREET
), c AS (
  SELECT a.DICOFRE, a.CP4, k.INDEX AS DRAW, g.ANCHOR_LATITUDE, g.ANCHOR_LONGITUDE,
         IFF(k.INDEX = 0, m.LATITUDE + 0.03 * SYN_N(a.AREA_H, 'alat'),
             g.ANCHOR_LATITUDE + 0.03 * POWER(0.8, k.INDEX) * SYN_N2(a.AREA_H, k.INDEX, 'alat')) AS C_LAT,
         IFF(k.INDEX = 0, m.LONGITUDE + 0.03 * SYN_N(a.AREA_H, 'alon'),
             g.ANCHOR_LONGITUDE + 0.03 * POWER(0.8, k.INDEX) * SYN_N2(a.AREA_H, k.INDEX, 'alon')) AS C_LON,
         ST_CONTAINS(g.AREA, ST_MAKEGEOMPOINT(C_LON, C_LAT)) AS INSIDE
  FROM a
  JOIN W_MUNI m ON m.DICOFRE = a.DICOFRE
  JOIN W_MUNI_AREA g ON g.DICOFRE = a.DICOFRE,
  TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, 16))) k
)
SELECT DICOFRE, CP4, MIN(IFF(INSIDE, DRAW, NULL)) AS DRAW,
       COALESCE(MIN_BY(C_LAT, IFF(INSIDE, DRAW, NULL)), ANY_VALUE(ANCHOR_LATITUDE)) AS LATITUDE,
       COALESCE(MIN_BY(C_LON, IFF(INSIDE, DRAW, NULL)), ANY_VALUE(ANCHOR_LONGITUDE)) AS LONGITUDE
FROM c GROUP BY 1, 2;

CREATE OR REPLACE TABLE W_STREET_POINT AS
WITH s AS (
  SELECT DISTINCT DICOFRE, CP4, STREET_FULL, HASH(DICOFRE, CP4, STREET_FULL) AS STREET_H FROM W_STREET
), c AS (
  SELECT s.DICOFRE, s.CP4, s.STREET_FULL, s.STREET_H, k.INDEX AS DRAW, ap.LATITUDE AS A_LAT, ap.LONGITUDE AS A_LON,
         ap.LATITUDE + (0.002 + 0.006 * (1 - m.URBANITY))
           * IFF(k.INDEX = 0, SYN_N(s.STREET_H, 'slat'), POWER(0.8, k.INDEX) * SYN_N2(s.STREET_H, k.INDEX, 'slat')) AS C_LAT,
         ap.LONGITUDE + (0.002 + 0.006 * (1 - m.URBANITY))
           * IFF(k.INDEX = 0, SYN_N(s.STREET_H, 'slon'), POWER(0.8, k.INDEX) * SYN_N2(s.STREET_H, k.INDEX, 'slon')) AS C_LON,
         ST_CONTAINS(g.AREA, ST_MAKEGEOMPOINT(C_LON, C_LAT)) AS INSIDE
  FROM s
  JOIN W_AREA_POINT ap ON ap.DICOFRE = s.DICOFRE AND ap.CP4 = s.CP4
  JOIN W_MUNI m ON m.DICOFRE = s.DICOFRE
  JOIN W_MUNI_AREA g ON g.DICOFRE = s.DICOFRE,
  TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, 16))) k
)
SELECT DICOFRE, CP4, STREET_FULL, STREET_H, MIN(IFF(INSIDE, DRAW, NULL)) AS DRAW,
       COALESCE(MIN_BY(C_LAT, IFF(INSIDE, DRAW, NULL)), ANY_VALUE(A_LAT)) AS LATITUDE,
       COALESCE(MIN_BY(C_LON, IFF(INSIDE, DRAW, NULL)), ANY_VALUE(A_LON)) AS LONGITUDE
FROM c GROUP BY 1, 2, 3, 4;

-- Home address on a real street (CTT), with door number and, in towns, a floor, and its point.
-- DOOR_SIDE is 1 when the door is on its own side of the street, -1 on the other, 0 on the street point.
CREATE OR REPLACE TABLE W_ADDRESS AS
WITH a AS (
  SELECT p.PERSON_N,
         p.DICOFRE,
         s.CP4, s.CP3, s.POSTAL_DESIGNATION, s.LOCALITY, s.STREET_TYPE, s.STREET_NAME, s.STREET_FULL,
         1 + FLOOR(EXP(2.6 + 1.0 * SYN_N(p.PERSON_N, 'door'))) AS DOOR_NUMBER,
         IFF(SYN_U(p.PERSON_N, 'apt') < 0.25 + 0.55 * m.URBANITY,
             CASE WHEN SYN_U(p.PERSON_N, 'floor') < 0.12 THEN 'R/C' ELSE (1 + FLOOR(SYN_U(p.PERSON_N, 'floorn') * 8))::VARCHAR || '.º' END
               || ' ' || CASE FLOOR(SYN_U(p.PERSON_N, 'side') * 4) WHEN 0 THEN 'Esq.' WHEN 1 THEN 'Dto.' WHEN 2 THEN 'Frente' ELSE 'A' END,
             NULL) AS FLOOR_SIDE,
         m.REGION_TYPE, m.FIXED_AREA_CODE
  FROM W_PERSON p
  JOIN W_MUNI m ON m.DICOFRE = p.DICOFRE
  JOIN W_STREET s ON s.DICOFRE = p.DICOFRE AND s.IDX = 1 + FLOOR(SYN_U(p.PERSON_N, 'street') * m.N_STREETS)
), d AS (
  SELECT a.*, sp.LATITUDE AS S_LAT, sp.LONGITUDE AS S_LON,
         0.000054 * a.DOOR_NUMBER::NUMBER * COS(2 * PI() * SYN_U(sp.STREET_H, 'sbear')) AS D_LAT,
         0.00007 * a.DOOR_NUMBER::NUMBER * SIN(2 * PI() * SYN_U(sp.STREET_H, 'sbear')) AS D_LON,
         CASE WHEN ST_CONTAINS(g.AREA, ST_MAKEGEOMPOINT(S_LON + D_LON, S_LAT + D_LAT)) THEN 1
              WHEN ST_CONTAINS(g.AREA, ST_MAKEGEOMPOINT(S_LON - D_LON, S_LAT - D_LAT)) THEN -1 ELSE 0 END AS DOOR_SIDE
  FROM a
  JOIN W_STREET_POINT sp ON sp.DICOFRE = a.DICOFRE AND sp.CP4 = a.CP4 AND sp.STREET_FULL = a.STREET_FULL
  JOIN W_MUNI_AREA g ON g.DICOFRE = a.DICOFRE
)
SELECT PERSON_N, DICOFRE, CP4, CP3, POSTAL_DESIGNATION, LOCALITY, STREET_TYPE, STREET_NAME, STREET_FULL, DOOR_NUMBER, FLOOR_SIDE,
       REGION_TYPE, FIXED_AREA_CODE, DOOR_SIDE,
       CASE DOOR_SIDE WHEN 1 THEN S_LAT + D_LAT WHEN -1 THEN S_LAT - D_LAT ELSE S_LAT END AS LATITUDE,
       CASE DOOR_SIDE WHEN 1 THEN S_LON + D_LON WHEN -1 THEN S_LON - D_LON ELSE S_LON END AS LONGITUDE
FROM d;

-- Identity: NIF (individuals start with 1 or 2; one per person, never shared),
-- citizen card or passport, contacts.
CREATE OR REPLACE TABLE W_PERSON_ID AS
SELECT p.PERSON_N,
       SYN_NIF(IFF(SYN_U(p.PERSON_N, 'nifp') < 0.7, '2', '1')
               || LPAD(SYN_SLOT(ROW_NUMBER() OVER (PARTITION BY SYN_U(p.PERSON_N, 'nifp') < 0.7 ORDER BY HASH(p.PERSON_N, 'nif')) - 1,
                                10000000)::VARCHAR, 7, '0')) AS NIF,
       IFF(p.NATIONALITY = 'Portuguesa',
           -- The 8-digit civil identification number is unique per person.
           LPAD(SYN_SLOT(ROW_NUMBER() OVER (PARTITION BY p.NATIONALITY = 'Portuguesa' ORDER BY HASH(p.PERSON_N, 'cc')) - 1, 100000000)::VARCHAR, 8, '0')
             || ' ' || MOD(ABS(HASH(p.PERSON_N, 'ccd')), 10)
             || ' ' || CHR(65 + MOD(ABS(HASH(p.PERSON_N, 'cc1')), 26)) || CHR(65 + MOD(ABS(HASH(p.PERSON_N, 'cc2')), 26))
             || MOD(ABS(HASH(p.PERSON_N, 'cc3')), 10),
           NULL) AS CITIZEN_CARD_NR,
       IFF(p.NATIONALITY <> 'Portuguesa',
           CHR(65 + MOD(ABS(HASH(p.PERSON_N, 'pp1')), 26)) || CHR(65 + MOD(ABS(HASH(p.PERSON_N, 'pp2')), 26))
             || LPAD(MOD(ABS(HASH(p.PERSON_N, 'pp')), 10000000)::VARCHAR, 7, '0'),
           NULL) AS PASSPORT_NR,
       DATEADD(day, -FLOOR(SYN_U(p.PERSON_N, 'idissue') * 3600), '<% end_date %>'::DATE) AS ID_ISSUE_DATE,
       -- Contact mobile on another operator's range (91 Vodafone, 93 NOS, 96 MEO). Each
       -- person gets an odd slot of the range; numbers ported in to SnowTelco take the even
       -- slots (part 4), so the two never collide. Part 4 replaces it with the person's own
       -- SnowTelco number when they have one.
       p.MOB_PREFIX
         || LPAD(SYN_SLOT(2 * (ROW_NUMBER() OVER (PARTITION BY p.MOB_PREFIX ORDER BY HASH(p.PERSON_N, 'mob')) - 1) + 1, 10000000)::VARCHAR, 7, '0') AS CONTACT_MOBILE,
       -- E-mail: name-based, common Portuguese providers (est. shares).
       SYN_U(p.PERSON_N, 'hasmail') < IFF(YEAR(p.BIRTH_DATE) < 1950, 0.45, 0.93) AS HAS_EMAIL,
       CASE WHEN SYN_U(p.PERSON_N, 'mdom') < 0.52 THEN 'gmail.com' WHEN SYN_U(p.PERSON_N, 'mdom') < 0.70 THEN 'hotmail.com'
            WHEN SYN_U(p.PERSON_N, 'mdom') < 0.82 THEN 'sapo.pt' WHEN SYN_U(p.PERSON_N, 'mdom') < 0.90 THEN 'outlook.pt'
            WHEN SYN_U(p.PERSON_N, 'mdom') < 0.95 THEN 'outlook.com' ELSE 'live.com.pt' END AS EMAIL_DOMAIN
FROM (SELECT w.*, CASE FLOOR(SYN_U(w.PERSON_N, 'mobp') * 10) WHEN 0 THEN '91' WHEN 1 THEN '91' WHEN 2 THEN '91'
                       WHEN 3 THEN '93' WHEN 4 THEN '93' WHEN 5 THEN '93' ELSE '96' END AS MOB_PREFIX
      FROM W_PERSON w) p;

-- Organizations: SME / corporate / public customers, plus departments and cost
-- centres for the large accounts (COMPOSITE_ORGANIZATION hierarchy).
-- Company names are unique, as the RNPC requires: each company draws a different name
-- (weighted sample without replacement) from ~500k candidates built from surname pairs,
-- initials, place words and sectors; frequent surnames are weighted up. The ranked pool
-- is kept: customers take the first ranks, prospect companies (part 9b) the next ones.
CREATE OR REPLACE TABLE W_ORG_NAME_POOL AS
WITH sn AS (SELECT SURNAME AS S, WEIGHT / (SUM((WEIGHT)::NUMBER(38,12)) OVER ())::FLOAT AS W FROM REF_SURNAME WHERE WEIGHT > 0),
ini AS (
  SELECT I, SUM((WEIGHT)::NUMBER(38,12))::FLOAT / (SUM((SUM((WEIGHT)::NUMBER(38,12))::FLOAT)::NUMBER(38,12)) OVER ())::FLOAT AS W
  FROM (SELECT UPPER(LEFT(SYN_ASCII(NAME), 1)) AS I, WEIGHT FROM REF_FIRST_NAME WHERE WEIGHT > 0) GROUP BY I
),
sec AS (
  SELECT VALUE::VARCHAR AS S FROM TABLE(FLATTEN(ARRAY_CONSTRUCT(
    'Construções', 'Transportes', 'Distribuição', 'Consultoria', 'Engenharia', 'Restauração', 'Imobiliária',
    'Contabilidade', 'Logística', 'Comércio', 'Serviços', 'Indústrias', 'Têxteis', 'Metalomecânica',
    'Clínica', 'Farmácia', 'Hotelaria', 'Informática', 'Agrícola', 'Seguros', 'Energia', 'Cerâmica')))
),
wrd AS (
  SELECT VALUE::VARCHAR AS W FROM TABLE(FLATTEN(ARRAY_CONSTRUCT(
    'Atlântico', 'Lusitânia', 'Douro', 'Tejo', 'Minho', 'Mondego', 'Sado', 'Serra da Estrela', 'Algarve',
    'Ribatejo', 'Alentejo', 'Beira', 'Ibérica', 'Oceano', 'Estrela', 'Horizonte', 'Ponte', 'Vale Verde',
    'Nova Era', 'Global', 'Central', 'Norte', 'Sul', 'Prime', 'Luz', 'Farol', 'Castelo', 'Ribeira')))
),
cand AS (
  -- "Silva & Santos", "Silva, Santos & Filhos", "Transportes J. Silva", "Douro Engenharia", "JMS - Informática".
  SELECT a.S || ' & ' || b.S AS STEM, 'PAR' AS KIND, 0.28 * a.W * b.W AS W FROM sn a JOIN sn b ON b.S <> a.S
  UNION ALL SELECT a.S || ', ' || b.S || ' & Filhos', 'FILHOS', 0.12 * a.W * b.W FROM sn a JOIN sn b ON b.S <> a.S
  UNION ALL SELECT s.S || ' ' || i.I || '. ' || n.S, 'SETOR', 0.25 * i.W * n.W / 22 FROM sec s, ini i, sn n
  UNION ALL SELECT w.W || ' ' || s.S, 'MARCA', 0.15 / 616 FROM wrd w, sec s
  UNION ALL SELECT i1.I || i2.I || i3.I || ' - ' || s.S, 'SIGLA', 0.20 * i1.W * i2.W * i3.W / 22 FROM ini i1, ini i2, ini i3, sec s
)
SELECT STEM, KIND, ROW_NUMBER() OVER (ORDER BY -LN(SYN_U(HASH(STEM), 'stem')) / W, STEM) AS RK FROM cand;

-- Public bodies: the municipality first, then its school groups and municipal services,
-- with the article the official name uses ("Câmara Municipal do Porto", "da Maia").
CREATE OR REPLACE TABLE W_MUNI_NAME AS
WITH art AS (
  SELECT column1 AS MUNICIPALITY, column2 AS ART FROM VALUES
    ('Alandroal', 'do'), ('Barreiro', 'do'), ('Bombarral', 'do'), ('Cadaval', 'do'), ('Cartaxo', 'do'), ('Corvo', 'do'),
    ('Crato', 'do'), ('Entroncamento', 'do'), ('Funchal', 'do'), ('Fundão', 'do'), ('Gavião', 'do'), ('Marco de Canaveses', 'do'),
    ('Montijo', 'do'), ('Nordeste', 'do'), ('Peso da Régua', 'do'), ('Porto', 'do'), ('Porto Moniz', 'do'), ('Porto Santo', 'do'),
    ('Redondo', 'do'), ('Sabugal', 'do'), ('Sardoal', 'do'), ('Seixal', 'do'),
    ('Amadora', 'da'), ('Azambuja', 'da'), ('Batalha', 'da'), ('Calheta', 'da'), ('Chamusca', 'da'), ('Covilhã', 'da'),
    ('Figueira da Foz', 'da'), ('Figueira de Castelo Rodrigo', 'da'), ('Golegã', 'da'), ('Guarda', 'da'), ('Horta', 'da'),
    ('Lourinhã', 'da'), ('Lousã', 'da'), ('Madalena', 'da'), ('Maia', 'da'), ('Marinha Grande', 'da'), ('Mealhada', 'da'),
    ('Moita', 'da'), ('Murtosa', 'da'), ('Nazaré', 'da'), ('Pampilhosa da Serra', 'da'), ('Ponta do Sol', 'da'),
    ('Povoação', 'da'), ('Praia da Vitória', 'da'), ('Póvoa de Lanhoso', 'da'), ('Póvoa de Varzim', 'da'), ('Ribeira Brava', 'da'),
    ('Ribeira Grande', 'da'), ('Sertã', 'da'), ('Trofa', 'da'), ('Vidigueira', 'da'),
    ('Caldas da Rainha', 'das'), ('Lajes das Flores', 'das'), ('Lajes do Pico', 'das'), ('Velas', 'das')
)
SELECT m.DICOFRE, m.MUNICIPALITY,
       CASE WHEN m.MUNICIPALITY = 'Lagoa' AND m.REGION_TYPE = 'azores' THEN 'da' ELSE COALESCE(a.ART, 'de') END AS ART,
       -- Two Lagoas and two Calhetas: the island ones carry the region.
       IFF(COUNT(*) OVER (PARTITION BY m.MUNICIPALITY) > 1 AND m.REGION_TYPE <> 'mainland',
           IFF(m.REGION_TYPE = 'azores', 'Açores', 'Madeira'), NULL) AS REGION_TAG,
       LOWER(REGEXP_REPLACE(SYN_ASCII(m.MUNICIPALITY), '[^a-z0-9]', ''))
         || IFF(COUNT(*) OVER (PARTITION BY m.MUNICIPALITY) > 1 AND m.REGION_TYPE <> 'mainland', '-' || m.REGION_TYPE, '') AS SLUG
FROM W_MUNI m LEFT JOIN art a ON a.MUNICIPALITY = m.MUNICIPALITY;

CREATE OR REPLACE TABLE W_ORG AS
WITH pick AS (SELECT STEM, KIND, RK FROM W_ORG_NAME_POOL),
co AS (
  SELECT c.CUST_N, c.CUST_TYPE, ROW_NUMBER() OVER (ORDER BY HASH(c.CUST_N, 'orgname')) AS RK
  FROM W_CUSTOMER c WHERE c.IS_ORGANIZATION AND c.CUST_TYPE <> 'PUB'
),
mu AS (SELECT * FROM W_MUNI_NAME),
pub AS (
  SELECT c.CUST_N, mu.*, ROW_NUMBER() OVER (PARTITION BY c.DICOFRE ORDER BY c.CUST_N) AS K
  FROM W_CUSTOMER c JOIN mu ON mu.DICOFRE = c.DICOFRE
  WHERE c.CUST_TYPE = 'PUB'
),
nm AS (
  SELECT co.CUST_N,
         IFF(co.CUST_TYPE = 'CORP' AND SYN_U(co.CUST_N, 'grupo') < 0.30, 'Grupo ' || p.STEM, p.STEM)
           || CASE WHEN co.CUST_TYPE = 'CORP' THEN ', S.A.'
                   WHEN p.KIND <> 'FILHOS' AND SYN_U(co.CUST_N, 'unip') < 0.35 THEN ', Unipessoal Lda.' ELSE ', Lda.' END AS LEGAL_NAME,
         LOWER(REGEXP_REPLACE(SYN_ASCII(REPLACE(IFF(co.CUST_TYPE = 'CORP' AND SYN_U(co.CUST_N, 'grupo') < 0.30, 'Grupo ' || p.STEM, p.STEM),
                                                '&', 'e')), '[^a-z0-9]', '')) || '.pt' AS EMAIL_DOMAIN
  FROM co JOIN pick p ON p.RK = co.RK
  UNION ALL
  SELECT CUST_N,
         CASE WHEN K = 1 THEN 'Câmara Municipal ' WHEN K = 2 THEN 'Agrupamento de Escolas '
              WHEN K = 3 THEN 'Serviços Municipalizados ' ELSE 'Agrupamento de Escolas n.º ' || (K - 2) || ' ' END
           || ART || ' ' || MUNICIPALITY || COALESCE(' (' || REGION_TAG || ')', ''),
         CASE WHEN K = 1 THEN 'cm-' || SLUG WHEN K = 2 THEN 'ae' || SLUG WHEN K = 3 THEN 'smas-' || SLUG
              ELSE 'ae' || (K - 2) || SLUG END || '.pt'
  FROM pub
)
SELECT c.CUST_N AS ORG_N, c.CUST_N, NULL::NUMBER AS PARENT_ORG_N, c.CUST_TYPE, c.DICOFRE, nm.LEGAL_NAME,
       -- NIPC: unique; even slots of the 5xxxxxxx (companies) and 6xxxxxxx (public bodies)
       -- ranges. Dealers take the odd slots (part 8).
       SYN_NIF(IFF(c.CUST_TYPE = 'PUB', '6', '5')
               || LPAD(SYN_SLOT(2 * (ROW_NUMBER() OVER (PARTITION BY c.CUST_TYPE = 'PUB' ORDER BY HASH(c.CUST_N, 'nipc')) - 1),
                                10000000)::VARCHAR, 7, '0')) AS NIPC,
       'HEAD'::VARCHAR AS ORG_UNIT_TYPE,
       nm.EMAIL_DOMAIN
FROM W_CUSTOMER c
JOIN nm ON nm.CUST_N = c.CUST_N
WHERE c.IS_ORGANIZATION;

-- Departments (3-8) and cost centres (2-4 per department) for corporate and public accounts.
INSERT INTO W_ORG
WITH d AS (
  SELECT o.ORG_N AS PARENT, o.CUST_N, o.CUST_TYPE, o.DICOFRE, o.LEGAL_NAME, o.NIPC, o.EMAIL_DOMAIN, k.INDEX AS K
  FROM W_ORG o, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, 3 + MOD(ABS(HASH(o.ORG_N, 'ndept')), 6)))) k
  WHERE o.CUST_TYPE IN ('CORP', 'PUB')
)
SELECT 9000000 + d.PARENT * 10 + d.K, d.CUST_N, d.PARENT, d.CUST_TYPE, d.DICOFRE,
       d.LEGAL_NAME || ' - ' || ARRAY_CONSTRUCT('Direção Comercial', 'Direção Financeira', 'Recursos Humanos', 'Operações',
                                                  'Sistemas de Informação', 'Logística', 'Direção Técnica', 'Serviços Partilhados')[d.K]::VARCHAR,
       d.NIPC, 'DEPARTMENT', d.EMAIL_DOMAIN
FROM d;

INSERT INTO W_ORG
WITH cc AS (
  SELECT o.ORG_N AS PARENT, o.CUST_N, o.CUST_TYPE, o.DICOFRE, o.LEGAL_NAME, o.NIPC, o.EMAIL_DOMAIN, k.INDEX AS K
  FROM W_ORG o, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, 2 + MOD(ABS(HASH(o.ORG_N, 'ncc')), 3)))) k
  WHERE o.ORG_UNIT_TYPE = 'DEPARTMENT'
)
-- Cost centre numbers are consecutive within a department (100-999).
SELECT cc.PARENT * 10 + cc.K, cc.CUST_N, cc.PARENT, cc.CUST_TYPE, cc.DICOFRE,
       cc.LEGAL_NAME || ' / Centro de Custo ' || LPAD((100 + MOD(ABS(HASH(cc.PARENT, 'ccn')), 896) + cc.K)::VARCHAR, 3, '0'),
       cc.NIPC, 'COST_CENTRE', cc.EMAIL_DOMAIN
FROM cc;

-- E-mail addresses: one mailbox per person, unique within its domain. People pick
-- common patterns (est. shares); a second "maria.silva" at the same provider gets a
-- numbered variant. Contact persons use their company's domain.
CREATE OR REPLACE TABLE W_PERSON_EMAIL AS
WITH b AS (
  SELECT p.PERSON_N, p.IS_CONTACT_PERSON, YEAR(p.BIRTH_DATE) AS BIRTH_YEAR, SYN_U(p.PERSON_N, 'mailpat') AS U,
         REGEXP_REPLACE(SYN_ASCII(n.GIVEN1), '[^a-z]', '') AS G, REGEXP_REPLACE(SYN_ASCII(n.FAMILY_FATHER), '[^a-z]', '') AS F,
         IFF(p.IS_CONTACT_PERSON, o.EMAIL_DOMAIN, i.EMAIL_DOMAIN) AS DOMAIN
  FROM W_PERSON p
  JOIN W_PERSON_NAME n ON n.PERSON_N = p.PERSON_N
  JOIN W_PERSON_ID i ON i.PERSON_N = p.PERSON_N
  LEFT JOIN W_ORG o ON o.ORG_N = p.CUST_N AND p.IS_CONTACT_PERSON
  WHERE i.HAS_EMAIL
), l AS (
  SELECT b.*,
         CASE WHEN b.IS_CONTACT_PERSON OR b.U < 0.35 THEN b.G || '.' || b.F
              WHEN b.U < 0.60 THEN b.G || '.' || b.F || RIGHT(b.BIRTH_YEAR::VARCHAR, 2)
              WHEN b.U < 0.75 THEN b.G || b.F || LPAD(MOD(ABS(HASH(b.PERSON_N, 'mailnn')), 100)::VARCHAR, 2, '0')
              WHEN b.U < 0.90 THEN LEFT(b.G, 1) || '.' || b.F
              ELSE b.G || '_' || b.F || b.BIRTH_YEAR END AS LOCAL_PART
  FROM b
)
-- No pattern ends in "." + digits, so the numbered variants cannot clash with another address.
SELECT PERSON_N, LOCAL_PART || IFF(RN > 1, '.' || (RN - 1), '') || '@' || DOMAIN AS EMAIL_ADDRESS
FROM (SELECT l.*, ROW_NUMBER() OVER (PARTITION BY l.DOMAIN, l.LOCAL_PART ORDER BY l.PERSON_N) AS RN FROM l);

SELECT CASE WHEN COUNT(*) = 0 THEN 'CHECK FAILED (people): none'
            WHEN (SELECT COUNT(*) - COUNT(DISTINCT NIF) FROM W_PERSON_ID) > 0 THEN 'CHECK FAILED (people): duplicate NIFs'
            WHEN (SELECT COUNT(*) - COUNT(DISTINCT LEFT(CITIZEN_CARD_NR, 8)) FROM W_PERSON_ID WHERE CITIZEN_CARD_NR IS NOT NULL) > 0
              THEN 'CHECK FAILED (people): duplicate civil ID numbers'
            WHEN (SELECT COUNT(*) - COUNT(DISTINCT CONTACT_MOBILE) FROM W_PERSON_ID) > 0 THEN 'CHECK FAILED (people): duplicate contact mobiles'
            WHEN (SELECT COUNT(*) - COUNT(DISTINCT NIPC) FROM W_ORG WHERE ORG_UNIT_TYPE = 'HEAD') > 0 THEN 'CHECK FAILED (people): duplicate NIPCs'
            WHEN (SELECT COUNT(*) - COUNT(DISTINCT LEGAL_NAME) FROM W_ORG) > 0 THEN 'CHECK FAILED (people): duplicate organization names'
            WHEN (SELECT COUNT(*) - COUNT(DISTINCT EMAIL_DOMAIN) FROM W_ORG WHERE ORG_UNIT_TYPE = 'HEAD') > 0 THEN 'CHECK FAILED (people): shared company domains'
            WHEN (SELECT COUNT(*) - COUNT(DISTINCT EMAIL_ADDRESS) FROM W_PERSON_EMAIL) > 0 THEN 'CHECK FAILED (people): duplicate e-mail addresses'
            ELSE 'people OK: ' || COUNT(*) || ' persons, ' || (SELECT COUNT(*) FROM W_ORG) || ' organization units, '
                 || (SELECT COUNT(*) FROM W_PERSON_EMAIL) || ' e-mail addresses (all identifiers unique)' END
FROM W_PERSON;
