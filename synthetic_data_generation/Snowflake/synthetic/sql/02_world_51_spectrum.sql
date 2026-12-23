-- =============================================================================
-- SnowTelco world model, part 5a: spectrum. SnowTelco's rights of use (one unified
-- ANACOM licence), the yearly spectrum fees, and the radio carrier each band uses.
--
-- The portfolio is fictional and mid-size, like NOS's or Vodafone's
-- (reference/spectrum_portfolio.csv): it mirrors Vodafone's blocks, which in reality would
-- overlap. 800, 1800 and 2600 MHz come from the 2011 multiband auction, 900 and 1800 MHz
-- partly from the GSM licence, 2100 MHz from the 2000 UMTS tender, 700 MHz and 3.6 GHz from
-- the 2021 5G auction. The 2011-2012 rights expire on 09.03.2027 and the older ones in 2033:
-- SnowTelco asked for their renewal, and ANACOM's draft decision of 29.06.2026 (not final at
-- the end of the window) would extend them (REF_NETWORK_RULE RENEWAL_DRAFT_*).
-- 900 MHz is held but not deployed (no B8 cells).
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- Rights of use, with the renewal the 2026 draft decision proposes and the yearly fee:
-- EUR 90,800 per MHz assigned (counted over both directions of a paired block, est.: the
-- fee texts leave it open), 80% off the 2021-auction 700 MHz and 3.6 GHz rights in their
-- first term; pro rata by days (Portaria 1473-B/2008 as amended, REF_NETWORK_RULE).
CREATE OR REPLACE TABLE W_SPECTRUM_RIGHT AS
WITH r AS (
  SELECT RULE_CODE, VALUE, TRY_TO_DATE(VALUE::INT::VARCHAR, 'YYYYMMDD') AS D FROM REF_NETWORK_RULE
)
SELECT ROW_NUMBER() OVER (ORDER BY p.GRANTED_ON, p.BLOCK_CODE) AS RIGHT_N, p.BLOCK_CODE, p.BAND, p.BAND_CODE,
       SPLIT_PART(p.TECHNOLOGY, ' ', 1)::VARCHAR AS TECHNOLOGY, p.DUPLEX, p.MHZ_TOTAL, p.UPLINK_MHZ, p.DOWNLINK_MHZ, p.ORIGIN,
       p.GRANTED_ON, p.VALID_TO, p.PRICE_EUR, p.OBLIGATIONS,
       CASE WHEN p.BAND IN ('800 MHz', '1800 MHz', '2100 MHz') THEN r1.D WHEN p.BAND = '2600 MHz' THEN r2.D WHEN p.BAND = '900 MHz' THEN r3.D END AS RENEWAL_DRAFT_TO,
       p.BAND <> '900 MHz' AS DEPLOYED,
       p.ORIGIN LIKE 'Leilão 5G%' AS FROM_2021_AUCTION,
       ROUND(p.MHZ_TOTAL * fee.VALUE * IFF(p.ORIGIN LIKE 'Leilão 5G%', 1 - red.VALUE / 100, 1)) AS ANNUAL_FEE_EUR
FROM REF_SPECTRUM_PORTFOLIO p
JOIN r fee ON fee.RULE_CODE = 'SPECTRUM_FEE_EUR_PER_MHZ_YEAR'
JOIN r red ON red.RULE_CODE = 'SPECTRUM_FEE_REDUCTION_700_3600_2021_PCT'
JOIN r r1 ON r1.RULE_CODE = 'RENEWAL_DRAFT_800_1800_2100_TO'
JOIN r r2 ON r2.RULE_CODE = 'RENEWAL_DRAFT_2600_TO'
JOIN r r3 ON r3.RULE_CODE = 'RENEWAL_DRAFT_900_TO';

-- Fee per right and calendar year, for the days the right was held.
CREATE OR REPLACE TABLE W_SPECTRUM_FEE AS
SELECT s.RIGHT_N, y.YR AS FEE_YEAR,
       DATEDIFF(day, GREATEST(s.GRANTED_ON, DATE_FROM_PARTS(y.YR, 1, 1)), LEAST(s.VALID_TO, DATE_FROM_PARTS(y.YR + 1, 1, 1))) AS DAYS_HELD,
       ROUND(s.ANNUAL_FEE_EUR * DAYS_HELD / DATEDIFF(day, DATE_FROM_PARTS(y.YR, 1, 1), DATE_FROM_PARTS(y.YR + 1, 1, 1)), 2) AS FEE_EUR,
       -- ANACOM bills the year's fee in the first quarter of the next year (est.).
       DATE_FROM_PARTS(y.YR + 1, 3, 15) AS BILLED_ON
FROM W_SPECTRUM_RIGHT s
CROSS JOIN (SELECT 2022 + column1 AS YR FROM VALUES (0), (1), (2), (3), (4)) y
WHERE s.GRANTED_ON < DATE_FROM_PARTS(y.YR + 1, 1, 1);

-- Radio carriers per band: channel inside SnowTelco's block, the 3GPP channel number
-- (E-UTRA EARFCN, TS 36.101 5.7.3; NR-ARFCN, TS 38.104 5.4.2), antennas and effective
-- busy-hour sector capacity (est.). The LTE base cell of each sector (B3 or B20, W_CELL layer
-- 0) stands for the sector's 800 and 1800 MHz carriers: 40-60 Mbps by urbanity, as before.
-- 2100 and 2600 MHz carriers are added where cells congest (02_world_66); 2100 MHz runs a
-- 15 MHz LTE carrier in the 2x19.8 MHz block.
CREATE OR REPLACE TABLE W_CARRIER AS
SELECT column1::VARCHAR AS BAND, column2::VARCHAR AS TECHNOLOGY, column3::VARCHAR AS BLOCK_CODE, column4::NUMBER(5,1) AS CHANNEL_MHZ,
       column5::NUMBER(8,2) AS DL_CENTRE_MHZ, column6::NUMBER(7,0) AS ARFCN, column7::VARCHAR AS ANTENNAS,
       column8::NUMBER(5,0) AS BH_CAPACITY_MBPS, column9::NUMBER(2,0) AS LAYER, column10::VARCHAR AS ROLE
FROM VALUES
  ('B20', '4G', 'SPEC-800', 10, 806.0, 6300, '2T2R', NULL, 0, 'Cobertura (célula base do setor)'),
  ('B3', '4G', 'SPEC-1800', 20, 1815.0, 1300, '4T4R', NULL, 0, 'Capacidade (célula base do setor)'),
  ('n78', '5G', 'SPEC-3600', 90, 3564.99, 637666, '32T32R (MIMO massivo)', 400, 1, 'Capacidade 5G'),
  ('n28', '5G', 'SPEC-700', 10, 773.0, 154600, '2T2R', 30, 2, 'Cobertura 5G'),
  ('B1', '4G', 'SPEC-2100', 15, 2118.0, 80, '4T4R', 25, 3, 'Capacidade adicional'),
  ('B7', '4G', 'SPEC-2600', 20, 2640.0, 2950, '4T4R', 35, 4, 'Capacidade adicional');

SELECT CASE
         WHEN (SELECT COUNT(*) FROM W_SPECTRUM_RIGHT) <> 7 OR (SELECT COUNT(*) FROM W_SPECTRUM_RIGHT WHERE ANNUAL_FEE_EUR IS NULL OR ANNUAL_FEE_EUR <= 0) > 0
              OR (SELECT COUNT(*) FROM W_SPECTRUM_RIGHT WHERE NOT FROM_2021_AUCTION AND RENEWAL_DRAFT_TO IS NULL) > 0
           THEN 'CHECK FAILED (spectrum): rights, fees or renewal dates missing'
         -- Every deployed band has a carrier inside an owned block, and every cell's band is one.
         WHEN (SELECT COUNT(*) FROM W_CARRIER c LEFT JOIN W_SPECTRUM_RIGHT s ON s.BLOCK_CODE = c.BLOCK_CODE AND s.DEPLOYED WHERE s.BLOCK_CODE IS NULL) > 0
              OR (SELECT COUNT(*) FROM W_CELL ce LEFT JOIN W_CARRIER c ON c.BAND = ce.BAND WHERE c.BAND IS NULL) > 0
              OR (SELECT COUNT(*) FROM W_CARRIER c JOIN W_SPECTRUM_RIGHT s ON s.BLOCK_CODE = c.BLOCK_CODE
                  WHERE c.CHANNEL_MHZ > IFF(s.DUPLEX = 'TDD', s.MHZ_TOTAL, s.MHZ_TOTAL / 2)) > 0
           THEN 'CHECK FAILED (spectrum): a carrier outside the portfolio, wider than its block, or a cell on an unknown band'
         -- 3.6 GHz rollout obligation: 917 own base stations for the first 50 MHz plus 183 per
         -- further 10 MHz within 3 years of the right (Regulamento 987-A/2020 art. 44.º).
         WHEN (SELECT COUNT(DISTINCT c.SITE_N) FROM W_CELL c CROSS JOIN W_SPECTRUM_RIGHT s
               WHERE c.BAND = 'n78' AND s.BAND_CODE = 'n78'
                 AND c.START_DATE <= DATEADD(year, (SELECT VALUE FROM REF_NETWORK_RULE WHERE RULE_CODE = 'OBL_3600_YEARS'), s.GRANTED_ON))
              < (SELECT a.VALUE + b.VALUE * ((SELECT MHZ_TOTAL FROM W_SPECTRUM_RIGHT WHERE BAND_CODE = 'n78') - 50) / 10
                 FROM REF_NETWORK_RULE a, REF_NETWORK_RULE b WHERE a.RULE_CODE = 'OBL_3600_SITES_FIRST_50MHZ' AND b.RULE_CODE = 'OBL_3600_SITES_PER_EXTRA_10MHZ')
           THEN 'CHECK FAILED (spectrum): the 3.6 GHz rollout obligation is not met'
         -- 700 MHz coverage obligation: 95% of the population by the end of 2025, with any
         -- band; a municipality counts as covered in proportion to its sites with 5G then.
         WHEN (SELECT SUM(m.POPULATION_2021 * x.COVERED) / SUM(m.POPULATION_2021) * 100
               FROM W_MUNI m JOIN (SELECT s.DICOFRE, AVG(IFF(c5.SITE_N IS NOT NULL, 1, 0)) AS COVERED
                                   FROM W_SITE s LEFT JOIN (SELECT DISTINCT SITE_N FROM W_CELL WHERE TECHNOLOGY = '5G' AND START_DATE <= '2025-12-31') c5
                                     ON c5.SITE_N = s.SITE_N GROUP BY 1) x ON x.DICOFRE = m.DICOFRE)
              < (SELECT VALUE FROM REF_NETWORK_RULE WHERE RULE_CODE = 'OBL_700_POP_COVERAGE_PCT')
           THEN 'CHECK FAILED (spectrum): 5G covers less than the 700 MHz obligation by the end of 2025'
         ELSE 'spectrum OK: ' || (SELECT SUM(MHZ_TOTAL) FROM W_SPECTRUM_RIGHT) || ' MHz in 7 rights, fees '
              || (SELECT ROUND(SUM(FEE_EUR) / 1e6, 2) FROM W_SPECTRUM_FEE WHERE FEE_YEAR = 2025) || ' M EUR in 2025; '
              || (SELECT COUNT(DISTINCT SITE_N) FROM W_CELL WHERE BAND = 'n78' AND START_DATE <= '2024-11-29') || ' sites on 3.6 GHz by 29.11.2024; 5G covers '
              || (SELECT ROUND(SUM(m.POPULATION_2021 * x.COVERED) / SUM(m.POPULATION_2021) * 100, 1)
                  FROM W_MUNI m JOIN (SELECT s.DICOFRE, AVG(IFF(c5.SITE_N IS NOT NULL, 1, 0)) AS COVERED
                                      FROM W_SITE s LEFT JOIN (SELECT DISTINCT SITE_N FROM W_CELL WHERE TECHNOLOGY = '5G' AND START_DATE <= '2025-12-31') c5
                                        ON c5.SITE_N = s.SITE_N GROUP BY 1) x ON x.DICOFRE = m.DICOFRE)
              || '% of the population at the end of 2025'
       END;
