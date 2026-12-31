-- ============================================================================================
-- 02_world_99c_security_detail.sql (data release V5): the security detail behind the incidents of
-- 02_world_99_security.sql. What a security operations centre and CSIRT keep beside each incident:
--   1. vulnerabilities: the weakness each incident recorded, and the findings of vulnerability
--      management on SnowTelco's network and IT (CVEs with their CVSS score, the assets exposed and
--      the fix that closed them);
--   2. the threat actors the CSIRT attributed, and the tools they used (booter service, botnets,
--      phishing kits);
--   3. indicators of compromise: look-alike domains taken down, lure links, sender addresses and SMS
--      sender IDs, the top source addresses of each flood and credential-stuffing attack;
--   4. the endpoints of the DDoS flows and the signature detections (IDS, mail gateway).
-- Draws use labels starting 99c_. Every fact stays inside its incident's life (STARTED_TS to
-- CLOSED_TS) or, for findings, inside the data window (2024-10-01 to 2026-11-23).
-- Sources: NVD (nvd.nist.gov, consulted 2026-12-28) for each CVE identifier, description, CVSS base
-- score and vector, publication date and CPE; MITRE CWE (cwe.mitre.org). Attackers' addresses come
-- from the RFC 5737 documentation ranges (192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24), so no
-- real host is named; the world's own public addresses already use the RFC 2544 range 198.18.0.0/15.
-- ============================================================================================

-- --- 1. Vulnerabilities ------------------------------------------------------------------------
-- SOURCE: 'NVD' a real CVE that concerns the product named (checked on NVD), 'ILUSTRATIVO' a vendor
-- advisory finding made up for the world (no CVE identifier is claimed), 'INCIDENTE' the weakness an
-- incident's assessment records (W_SEC_INCIDENT.WEAKNESS). ASSET says which assets are exposed.
-- FIX_K numbers the fix action that resolved it, PATCH the release applied (SPEC_N: W1's software
-- release specification ATOMIC_SOFTWARE_SPECIFICATION 22/SPEC_N, when there is one).
CREATE OR REPLACE TABLE W_SEC_VULN AS
WITH f (VULN_K, SOURCE, CVE, ASSET, VENDOR, PRODUCT, TITLE, CWE, CVSS, CVSS_VECTOR, PUBLISHED_D, DISCOVERED_D,
        FIX_K, FIX_KIND, FIX_TEXT, FIX_FROM, FIX_TO, PATCH, SPEC_N, CPE) AS (SELECT * FROM VALUES
  -- Nokia SR OS on the 10 Nokia 7750 SR-7s BNGs (W_BNG). Found by the first quarterly scan of the
  -- period (2024-10-14, est.); the BGP one closed by configuration as Nokia advises, the two
  -- published 2024-10-17 by configuration and then the SR OS 23.10 upgrade (release est.).
  (1, 'NVD', 'CVE-2023-41376', 'BNG_NOKIA', 'Nokia', 'SR OS 22.10',
   'Sessões BGP reiniciadas por atualizações malformadas quando error-handling update-fault-tolerance não está ativo',
   NULL, '7.5', 'CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:N/I:N/A:H', '2023-08-29', '2024-10-14',
   1, 'Alteração de configuração', 'Ativação de error-handling update-fault-tolerance (RFC 7606) em todas as sessões BGP dos BNG Nokia',
   '2024-10-22', '2024-10-31', NULL, NULL, 'cpe:2.3:o:nokia:sr_os:22.10:*:*:*:*:*:*:*'),
  (2, 'NVD', 'CVE-2023-6729', 'BNG_NOKIA', 'Nokia', 'SR OS 22.10',
   'Acesso de leitura e escrita a todo o sistema de ficheiros por SFTP/SCP para utilizadores com access console',
   NULL, '7.3', 'CVSS:3.1/AV:L/AC:L/PR:L/UI:R/S:U/C:H/I:H/A:H', '2024-10-17', '2024-10-18',
   2, 'Alteração de configuração', 'Retirada do perfil access console aos utilizadores de SFTP/SCP e revisão dos perfis de gestão',
   '2024-10-28', '2024-11-08', NULL, NULL, 'cpe:2.3:o:nokia:sr_os:22.10:*:*:*:*:*:*:*'),
  (3, 'NVD', 'CVE-2023-6728', 'BNG_NOKIA', 'Nokia', 'SR OS 22.10',
   'Cifra do ficheiro bof.cfg vulnerável a ataque de força bruta',
   NULL, '3.3', 'CVSS:3.1/AV:L/AC:L/PR:L/UI:N/S:U/C:L/I:N/A:N', '2024-10-17', '2024-10-18',
   3, 'Atualização de software', 'Atualização do SR OS dos BNG Nokia para 23.10, em janela de manutenção, um BNG por noite',
   '2025-01-13', '2025-02-07', 'Nokia SR OS 23.10', NULL, 'cpe:2.3:o:nokia:sr_os:22.10:*:*:*:*:*:*:*'),
  -- ZTE ZXHN H298A DSL routers (W_DEVICE). NVD lists no CPE for it yet: the name is est. The fixed
  -- firmware is pushed by the auto-configuration server (TR-069) in waves (window est.).
  (4, 'NVD', 'CVE-2026-34474', 'CPE_H298A', 'ZTE', 'ZXHN H298A 1.1',
   'Divulgação das credenciais de administração e de Wi-Fi por pedido forjado à interface web do router',
   'CWE-200', '7.5', 'CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N', '2026-05-06', '2026-05-07',
   4, 'Atualização de firmware', 'Firmware corrigido da ZTE distribuído aos routers ZXHN H298A pelo servidor de autoconfiguração (TR-069), em vagas',
   '2026-05-25', '2026-07-10', 'Firmware ZTE ZXHN H298A com correção de segurança', NULL, 'cpe:2.3:h:zte:zxhn_h298a:1.1:*:*:*:*:*:*:*'),
  -- Ericsson Network Manager, the OSS of the Ericsson RAN (version 24.x at the time, est.): no
  -- resource of the world stands for it, so no asset is exposed in W_SEC_VULN_ASSET.
  (5, 'NVD', 'CVE-2025-27258', 'OSS_ENM', 'Ericsson', 'Ericsson Network Manager 24.4',
   'Escalada de privilégios no Ericsson Network Manager anterior a 25.1 GA',
   'CWE-284', '9.8', 'CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H', '2025-10-13', '2025-10-14',
   5, 'Atualização de software', 'Atualização do Ericsson Network Manager para 25.2 GA (corrige CVE-2025-27258 e CVE-2025-27259)',
   '2025-11-17', '2025-11-17', 'Ericsson Network Manager 25.2 GA', NULL, 'cpe:2.3:a:ericsson:network_manager:24.4:*:*:*:*:*:*:*'),
  (6, 'NVD', 'CVE-2025-27259', 'OSS_ENM', 'Ericsson', 'Ericsson Network Manager 24.4',
   'Exfiltração limitada de dados ou redirecionamento de utilizadores no Ericsson Network Manager anterior a 25.2 GA',
   NULL, '5.4', 'CVSS:3.1/AV:N/AC:L/PR:L/UI:R/S:C/C:L/I:L/A:N', '2025-10-13', '2025-10-14',
   5, NULL, NULL, NULL, NULL, NULL, NULL, 'cpe:2.3:a:ericsson:network_manager:24.4:*:*:*:*:*:*:*'),
  -- Third parties' servers the amplification floods reflect off: not SnowTelco's, never fixed by it.
  (7, 'NVD', 'CVE-2013-5211', 'REFLETOR_NTP', 'NTP Project', 'ntpd anterior a 4.2.7p26',
   'Amplificação de tráfego pelo comando monlist do ntpd (refletores NTP de terceiros)',
   'CWE-406', '5.0', 'AV:N/AC:L/Au:N/C:N/I:N/A:P', '2014-01-02', NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
   'cpe:2.3:a:ntp:ntp:4.2.7:p25:*:*:*:*:*:*'),
  (8, 'NVD', 'CVE-2018-1000115', 'REFLETOR_MEMCACHED', 'memcached', 'memcached 1.5.5',
   'Amplificação de tráfego pelo suporte UDP do memcached (refletores memcached de terceiros)',
   'CWE-406', '7.5', 'CVSS:3.0/AV:N/AC:L/PR:N/UI:N/S:U/C:N/I:N/A:H', '2018-03-05', NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
   'cpe:2.3:a:memcached:memcached:1.5.5:*:*:*:*:*:*:*'),
  (9, 'NVD', 'CVE-2006-0987', 'REFLETOR_DNS', 'ISC', 'BIND anterior a 9.4.1-P1',
   'Amplificação de tráfego por servidores DNS recursivos abertos (refletores DNS de terceiros)',
   NULL, '5.0', 'AV:N/AC:L/Au:N/C:N/I:N/A:P', '2006-03-03', NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
   'cpe:2.3:a:isc:bind:9.3.2:*:*:*:*:*:*:*'),
  -- Illustrative vendor advisories on the OLTs (no CVE claimed; scores and the prior releases in the
  -- CPE names est.), closed by the firmware campaigns the world already holds (W_PLANT_WORK KIND
  -- FIRMWARE_OLT, 2025).
  (11, 'ILUSTRATIVO', NULL, 'OLT_HUAWEI', 'Huawei', 'SmartAX MA5800 firmware anterior a V100R025C10',
   'Negação de serviço no plano de controlo do OLT por pacotes malformados (aviso do fabricante; constatação ilustrativa)',
   'CWE-20', '6.5', 'CVSS:3.1/AV:A/AC:L/PR:N/UI:N/S:U/C:N/I:N/A:H', '2025-01-15', '2025-01-20',
   11, 'Atualização de firmware', 'Campanha de atualização dos OLT Huawei MA5800-X17 para V100R025C10',
   '2025-03-03', '2025-05-22', 'Huawei V100R025C10', 7111, 'cpe:2.3:o:huawei:smartax_ma5800_firmware:v100r024c10:*:*:*:*:*:*:*'),
  (12, 'ILUSTRATIVO', NULL, 'OLT_NOKIA', 'Nokia', 'ISAM FX-16 anterior a R25.06',
   'Escalada de privilégios na interface de gestão do OLT (aviso do fabricante; constatação ilustrativa)',
   'CWE-269', '7.2', 'CVSS:3.1/AV:N/AC:L/PR:H/UI:N/S:U/C:H/I:H/A:H', '2025-02-12', '2025-02-17',
   12, 'Atualização de firmware', 'Campanha de atualização dos OLT Nokia ISAM FX-16 para R25.06',
   '2025-05-05', '2025-07-24', 'Nokia R25.06', 7113, 'cpe:2.3:o:nokia:isam_fx-16_firmware:r24.12:*:*:*:*:*:*:*')
),
w AS (SELECT WEAKNESS, MIN(DETECTED_TS)::DATE AS FIRST_D, COUNT(*) AS N FROM W_SEC_INCIDENT WHERE WEAKNESS IS NOT NULL GROUP BY 1)
SELECT VULN_K::NUMBER(6, 0) AS VULN_K, SOURCE::VARCHAR AS SOURCE, CVE::VARCHAR AS CVE, ASSET::VARCHAR AS ASSET,
       VENDOR::VARCHAR AS VENDOR, PRODUCT::VARCHAR AS PRODUCT, TITLE::VARCHAR AS TITLE, CWE::VARCHAR AS CWE,
       CVSS::VARCHAR AS CVSS, CVSS_VECTOR::VARCHAR AS CVSS_VECTOR, PUBLISHED_D::DATE AS PUBLISHED_D,
       DISCOVERED_D::DATE AS DISCOVERED_D, FIX_K::NUMBER(6, 0) AS FIX_K, FIX_KIND::VARCHAR AS FIX_KIND,
       FIX_TEXT::VARCHAR AS FIX_TEXT, FIX_FROM::DATE AS FIX_FROM, FIX_TO::DATE AS FIX_TO, PATCH::VARCHAR AS PATCH,
       SPEC_N::NUMBER(6, 0) AS SPEC_N, CPE::VARCHAR AS CPE, NULL::VARCHAR AS WEAKNESS, NULL::NUMBER(6, 0) AS INCIDENTS
FROM f
UNION ALL
-- The incidents' weaknesses, numbered 101+ by their text. CWE where one applies (MITRE CWE: 308
-- single-factor authentication, 269 improper privilege management, 311 missing encryption).
SELECT 100 + DENSE_RANK() OVER (ORDER BY w.WEAKNESS), 'INCIDENTE', NULL, 'INCIDENTE', NULL, NULL, w.WEAKNESS,
       CASE WHEN w.WEAKNESS ILIKE '%dois passos%' OR w.WEAKNESS ILIKE '%multifator%' THEN 'CWE-308'
            WHEN w.WEAKNESS ILIKE '%perfis de acesso%' THEN 'CWE-269'
            WHEN w.WEAKNESS ILIKE '%sem cifra%' THEN 'CWE-311' END,
       NULL, NULL, NULL, w.FIRST_D, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, w.WEAKNESS, w.N
FROM w;

-- Assets exposed to each finding, as the scan found them on its discovery date, and the day each was
-- fixed: the BNG's change night (draw inside the fix window), the OLT's own firmware work
-- (W_PLANT_WORK), the router's TR-069 push. Routers removed before their push, and 3% (est.) never
-- online during the waves, stay unfixed (FIXED_D NULL).
CREATE OR REPLACE TABLE W_SEC_VULN_ASSET AS
WITH v AS (SELECT * FROM W_SEC_VULN WHERE ASSET IN ('BNG_NOKIA', 'CPE_H298A', 'OLT_HUAWEI', 'OLT_NOKIA')),
a AS (
  SELECT v.VULN_K, 'BNG' AS ASSET_KIND, b.BNG_N AS ASSET_N, NULL::NUMBER(38, 0) AS LINE_N, b.BNG_CODE AS ASSET_NAME,
         DATEADD(day, FLOOR(SYN_U2(b.BNG_N, v.VULN_K, '99c_bngfix') * (DATEDIFF(day, v.FIX_FROM, v.FIX_TO) + 1)), v.FIX_FROM) AS FIXED_D
  FROM v JOIN W_BNG b ON b.MODEL ILIKE 'Nokia%' AND b.IN_SERVICE_DATE <= v.DISCOVERED_D
  WHERE v.ASSET = 'BNG_NOKIA'
  UNION ALL
  SELECT v.VULN_K, 'OLT', o.OLT_N, NULL, o.OLT_CODE, pw.WORK_DATE
  FROM v JOIN W_OLT_CHASSIS o ON o.MODEL ILIKE SPLIT_PART(v.ASSET, '_', 2) || '%' AND o.INSTALL_DATE <= v.DISCOVERED_D
  LEFT JOIN W_PLANT_WORK pw ON pw.OLT_N = o.OLT_N AND pw.KIND = 'FIRMWARE_OLT' AND pw.DESCRIPTION LIKE '%(' || v.PATCH || ')%'
  WHERE v.ASSET LIKE 'OLT_%'
  UNION ALL
  SELECT v.VULN_K, 'ROUTER', d.DEVICE_N, d.LINE_N, d.SERIAL,
         IFF(SYN_U(d.DEVICE_N, '99c_offline') < 0.03, NULL,  -- (est.) never online during the waves
             NULLIF(LEAST(DATEADD(day, FLOOR(SYN_U(d.DEVICE_N, '99c_tr069') * (DATEDIFF(day, v.FIX_FROM, v.FIX_TO) + 1)), v.FIX_FROM),
                          COALESCE(d.REMOVED_DATE, '9999-12-31'::DATE)), d.REMOVED_DATE))
  FROM v JOIN W_DEVICE d ON d.MODEL = 'ZXHN H298A' AND d.INSTALL_DATE <= v.DISCOVERED_D
   AND COALESCE(d.REMOVED_DATE, '9999-12-31'::DATE) > v.DISCOVERED_D
  WHERE v.ASSET = 'CPE_H298A')
SELECT a.VULN_K::NUMBER(6, 0) AS VULN_K, a.ASSET_KIND::VARCHAR AS ASSET_KIND, a.ASSET_N::NUMBER(38, 0) AS ASSET_N,
       a.LINE_N::NUMBER(38, 0) AS LINE_N, a.ASSET_NAME::VARCHAR AS ASSET_NAME, v.DISCOVERED_D AS EXPOSED_D, a.FIXED_D::DATE AS FIXED_D
FROM a JOIN W_SEC_VULN v ON v.VULN_K = a.VULN_K;

-- --- 2. Threat actors, their attribution and their tools ------------------------------------------
-- Actors as SnowTelco's CSIRT attributes them (est., illustrative: the world names no group). Floods
-- by amplification are bought from booter services (Europol, operation PowerOFF:
-- https://www.europol.europa.eu/operations-services-and-innovation/operations/operation-poweroff);
-- SYN floods and carpet bombing come from IoT botnets of the Mirai family; the phishing and smishing
-- campaigns, credential stuffing and the staff mailbox take-overs each from their own group. The MEO
-- outage's attacker and the human errors have no actor. CRM misuse is one actor per employee and
-- the subcontractor's breaches one per subcontractor (W_SEC_INSIDER below, and ORG_N).
CREATE OR REPLACE TABLE W_SEC_ACTOR AS
SELECT ACTOR_K::NUMBER(6, 0) AS ACTOR_K, NAME::VARCHAR AS NAME, MOTIVE::VARCHAR AS MOTIVE, REFERENCE::VARCHAR AS REFERENCE
FROM VALUES
  (1, 'Clientes de serviços booter (DDoS por encomenda)', 'Vingança ou extorsão contra clientes: jogadores online e pequenas empresas',
   'CSIRT SnowTelco: ataques por amplificação com refletores típicos de serviços booter; Europol, operação PowerOFF'),
  (2, 'Operadores de botnet IoT da família Mirai', 'Financeiro: aluguer da botnet para ataques de negação de serviço',
   'CSIRT SnowTelco: inundações SYN e carpet bombing a partir de câmaras e routers comprometidos'),
  (3, 'Grupo de phishing de falsos reembolsos SnowTelco', 'Financeiro: recolha de dados de cartões de pagamento',
   'CSIRT SnowTelco: o mesmo kit e o mesmo padrão de domínios em todas as campanhas por e-mail'),
  (4, 'Grupo de smishing com plataforma de phishing como serviço', 'Financeiro: falsos pagamentos de faturas e de pontos',
   'CSIRT SnowTelco: páginas falsas servidas pela mesma plataforma; denúncias à PJ (UNC3T)'),
  (5, 'Atacantes de credential stuffing contra a área de cliente', 'Financeiro: revenda de contas e encomendas fraudulentas de equipamentos',
   'CSIRT SnowTelco: listas de credenciais divulgadas noutros serviços, testadas a partir de proxies residenciais'),
  (6, 'Atacantes de phishing de credenciais de correio empresarial', 'Financeiro: acesso a caixas de correio para fraude por e-mail',
   'CSIRT SnowTelco: página falsa de autenticação do correio da empresa')
  AS t(ACTOR_K, NAME, MOTIVE, REFERENCE);

-- The CRM misuse cases: the employee is a SnowTelco care agent (W_CARE_AGENT, role AGENTE, employer
-- SNOWTELCO) in post on the day the misuse began, drawn by the incident.
CREATE OR REPLACE TABLE W_SEC_INSIDER AS
SELECT i.SEC_N, a.AGENT_N
FROM W_SEC_INCIDENT i
JOIN W_CARE_AGENT a ON a.ROLE = 'AGENTE' AND a.EMPLOYER = 'SNOWTELCO' AND a.HIRE_DATE <= i.STARTED_TS::DATE
 AND COALESCE(a.LEAVE_DATE, '9999-12-31'::DATE) > i.STARTED_TS::DATE
WHERE i.ATTACK_VECTOR = 'Consultas ao CRM sem motivo de serviço'
QUALIFY ROW_NUMBER() OVER (PARTITION BY i.SEC_N ORDER BY SYN_U2(i.SEC_N, a.AGENT_N, '99c_insider'), a.AGENT_N) = 1;

-- Each malicious incident's actor: ACTOR_K for a group, AGENT_N for an insider, ORG_N for a subcontractor.
CREATE OR REPLACE TABLE W_SEC_ATTRIB AS
SELECT i.SEC_N,
       CASE WHEN i.ATTACK_VECTOR LIKE 'Inundação UDP por amplificação%' THEN 1
            WHEN i.ATTACK_VECTOR IN ('Inundação TCP SYN', 'Carpet bombing UDP (todo o prefixo do cliente)') THEN 2
            WHEN i.ATTACK_VECTOR = 'E-mail com ligação para sítio falso' THEN 3
            WHEN i.ATTACK_VECTOR = 'SMS com ligação para sítio falso' THEN 4
            WHEN i.CATEGORY = 'ACESSO_INDEVIDO' THEN 5
            WHEN i.ATTACK_VECTOR = 'E-mail de phishing com falsa página de autenticação' THEN 6 END::NUMBER(6, 0) AS ACTOR_K,
       s.AGENT_N, IFF(i.CAUSE = 'Erro humano no subcontratante', i.ORG_N, NULL)::NUMBER(38, 0) AS ORG_N
FROM W_SEC_INCIDENT i LEFT JOIN W_SEC_INSIDER s ON s.SEC_N = i.SEC_N
WHERE ACTOR_K IS NOT NULL OR s.AGENT_N IS NOT NULL OR i.CAUSE = 'Erro humano no subcontratante';

-- The actors' tools (est., illustrative), with what the attributed incidents say each obtained.
CREATE OR REPLACE TABLE W_SEC_TOOL AS
WITH t (TOOL_K, ACTOR_K, BOTNET_K, NAME) AS (SELECT * FROM VALUES
  (1, 1, NULL, 'Serviço booter com refletores NTP, SSDP, DNS, memcached e CLDAP'),
  (2, 2, 1, 'Botnet IoT da família Mirai (câmaras e routers comprometidos)'),
  (3, 3, NULL, 'Kit de phishing com falsa página de reembolso SnowTelco'),
  (4, 4, NULL, 'Plataforma de smishing com falsas páginas de pagamento SnowTelco'),
  (5, 5, 2, 'Botnet de proxies residenciais'),
  (6, 5, NULL, 'Ferramenta de credential stuffing com configuração para a área de cliente'),
  (7, 6, NULL, 'Kit de phishing com falsa página de autenticação do correio (adversary-in-the-middle)')),
r AS (SELECT a.ACTOR_K, COUNT(*) AS N, MAX(i.ATTACK_GBPS) AS GBPS, SUM(i.ACCOUNTS_ACCESSED) AS ACCOUNTS,
             SUM(i.DOMAINS_REMOVED) AS DOMAINS, SUM(i.REPORTS_RECEIVED) AS REPORTS, MAX(i.SUBJECTS_AFFECTED) AS SUBJECTS
      FROM W_SEC_ATTRIB a JOIN W_SEC_INCIDENT i ON i.SEC_N = a.SEC_N WHERE a.ACTOR_K IS NOT NULL GROUP BY 1)
SELECT t.TOOL_K::NUMBER(6, 0) AS TOOL_K, t.ACTOR_K::NUMBER(6, 0) AS ACTOR_K, t.BOTNET_K::NUMBER(6, 0) AS BOTNET_K, t.NAME::VARCHAR AS NAME,
       (CASE WHEN t.ACTOR_K IN (1, 2) THEN r.N || ' ataques; pico de ' || REPLACE(TO_VARCHAR(r.GBPS, 'FM9990.0'), '.', ',') || ' Gbit/s'
             WHEN t.ACTOR_K = 5 THEN r.N || ' ataques; ' || r.ACCOUNTS || ' contas de clientes acedidas'
             WHEN t.ACTOR_K = 6 THEN r.N || ' caixas de correio comprometidas; até ' || r.SUBJECTS || ' titulares afetados num caso'
             ELSE r.N || ' campanhas; ' || r.DOMAINS || ' domínios removidos; ' || r.REPORTS || ' denúncias de clientes' END)::VARCHAR AS RESULTS
FROM t JOIN r ON r.ACTOR_K = t.ACTOR_K;

-- --- 3. Indicators of compromise ----------------------------------------------------------------
-- One look-alike domain per domain the incident took down (DOMAINS_REMOVED; one for each staff
-- mailbox take-over's fake login page): brand variant, lure word, two digits and a cheap TLD, the
-- pattern of takedown reports (est.); the first one's lure link and, for e-mail, its sender
-- address; the SMS sender ID the smishing spoofed; the five sources sending most traffic in each
-- DDoS flood and credential-stuffing attack (documentation ranges: reflectors 203.0.113.0/24, IoT
-- bots 192.0.2.0/24, residential proxies 198.51.100.0/24), with the service port they send from.
-- First and last seen inside the incident: first reports within 2 h of its start (est.), last
-- sighting before containment. IND_J: domains 1..n, link 100, sender 101, SMS sender 102, sources 201-205.
CREATE OR REPLACE TABLE W_SEC_INDICATOR AS
WITH g AS (SELECT ROW_NUMBER() OVER (ORDER BY SEQ4()) AS J FROM TABLE(GENERATOR(ROWCOUNT => 60))),
i AS (SELECT SEC_N, CATEGORY, ATTACK_VECTOR, DOMAINS_REMOVED, STARTED_TS,
             GREATEST(STARTED_TS, COALESCE(CONTAINED_TS, ENDED_TS, CLOSED_TS)) AS END_TS,
             CASE WHEN SUBTYPE ILIKE '%reembolso%' THEN 'R' WHEN SUBTYPE ILIKE '%fatura%' THEN 'F'
                  WHEN SUBTYPE ILIKE '%pontos%' THEN 'P' WHEN SUBTYPE LIKE 'Phishing: caixa%' THEN 'S' END AS LURE,
             CASE WHEN ATTACK_VECTOR LIKE '%NTP' THEN 123 WHEN ATTACK_VECTOR LIKE '%SSDP' THEN 1900 WHEN ATTACK_VECTOR LIKE '%DNS' THEN 53
                  WHEN ATTACK_VECTOR LIKE '%memcached' THEN 11211 WHEN ATTACK_VECTOR LIKE '%CLDAP' THEN 389 END AS SRC_PORT,
             CASE WHEN ATTACK_VECTOR LIKE 'Inundação UDP por amplificação%' THEN '203.0.113.'
                  WHEN CATEGORY = 'DDOS' AND EVENT_KEY IS NULL THEN '192.0.2.' WHEN CATEGORY = 'ACESSO_INDEVIDO' THEN '198.51.100.' END AS NET
      FROM W_SEC_INCIDENT WHERE ATTACK_VECTOR IS NOT NULL),
dom AS (
  SELECT i.*, g.J,
         GET(ARRAY_CONSTRUCT('snowtelco', 'snow-telco', 'snowtelcopt', 'snovvtelco', 'snowtelc0', 'mysnowtelco', 'snowtelco-cliente'),
             FLOOR(SYN_U2(i.SEC_N, g.J, '99c_brand') * 7)::INT)::VARCHAR || '-'
         || GET(CASE i.LURE WHEN 'R' THEN ARRAY_CONSTRUCT('reembolso', 'devolucao', 'pagamento-duplicado', 'apoio', 'reembolsos')
                            WHEN 'F' THEN ARRAY_CONSTRUCT('fatura', 'faturas', 'pagamento', 'regularizar', 'divida')
                            WHEN 'P' THEN ARRAY_CONSTRUCT('pontos', 'premios', 'recompensas', 'loja', 'resgate')
                            ELSE ARRAY_CONSTRUCT('login', 'webmail', 'conta', 'sso', 'portal') END,
                FLOOR(SYN_U2(i.SEC_N, g.J, '99c_word') * 5)::INT)::VARCHAR
         || LPAD(FLOOR(SYN_U2(i.SEC_N, g.J, '99c_num') * 100)::VARCHAR, 2, '0') || '.'
         || GET(ARRAY_CONSTRUCT('com', 'net', 'info', 'online', 'top', 'shop', 'site', 'xyz', 'live', 'click'),
                FLOOR(SYN_U2(i.SEC_N, g.J, '99c_tld') * 10)::INT)::VARCHAR AS DOMAIN
  FROM i JOIN g ON g.J <= IFF(i.LURE = 'S', 1, i.DOMAINS_REMOVED)
  WHERE i.LURE IS NOT NULL),
x AS (
  SELECT SEC_N, J AS IND_J, 'DOMINIO' AS KIND, DOMAIN AS VALUE, NULL::NUMBER(6, 0) AS PORT, STARTED_TS, END_TS FROM dom
  UNION ALL
  SELECT SEC_N, 100, 'URL', 'https://' || DOMAIN || '/' || CASE LURE WHEN 'R' THEN 'reembolso/confirmar' WHEN 'F' THEN 'fatura/pagar'
                                                              WHEN 'P' THEN 'pontos/resgatar' ELSE 'auth/login' END, NULL, STARTED_TS, END_TS
  FROM dom WHERE J = 1
  UNION ALL
  SELECT SEC_N, 101, 'EMAIL', IFF(LURE = 'S', 'suporte-ti@', 'reembolsos@') || DOMAIN, NULL, STARTED_TS, END_TS
  FROM dom WHERE J = 1 AND LURE IN ('R', 'S')
  UNION ALL
  SELECT SEC_N, 102, 'SMS_REMETENTE',
         GET(ARRAY_CONSTRUCT('SnowTelco', 'SNOWTELCO', 'Snow-Info', IFF(LURE = 'P', 'SnowPontos', 'SnowFatura'), 'SNOW PT'),
             FLOOR(SYN_U(SEC_N, '99c_sender') * 5)::INT)::VARCHAR, NULL, STARTED_TS, END_TS
  FROM i WHERE ATTACK_VECTOR = 'SMS com ligação para sítio falso'
  UNION ALL
  -- distinct hosts per incident: a drawn start plus 37 steps (37 and 254 are coprime)
  SELECT i.SEC_N, 200 + g.J, 'IPV4', i.NET || (1 + MOD(FLOOR(SYN_U(i.SEC_N, '99c_host') * 254) + g.J * 37, 254))::VARCHAR,
         COALESCE(i.SRC_PORT, 1024 + FLOOR(SYN_U2(i.SEC_N, g.J, '99c_sport') * 64511)), i.STARTED_TS, i.END_TS
  FROM i JOIN g ON g.J <= 5 WHERE i.NET IS NOT NULL)
SELECT x.SEC_N::NUMBER(6, 0) AS SEC_N, x.IND_J::NUMBER(6, 0) AS IND_J, x.KIND::VARCHAR AS KIND, x.VALUE::VARCHAR AS VALUE,
       x.PORT::NUMBER(6, 0) AS PORT,
       LEAST(x.END_TS, DATEADD(minute, FLOOR(SYN_U2(x.SEC_N, x.IND_J, '99c_first') * 120), x.STARTED_TS)) AS FIRST_SEEN_TS,
       GREATEST(LEAST(x.END_TS, DATEADD(minute, FLOOR(SYN_U2(x.SEC_N, x.IND_J, '99c_first') * 120), x.STARTED_TS)),
                DATEADD(minute, -FLOOR(SYN_U2(x.SEC_N, x.IND_J, '99c_last') * 90), x.END_TS)) AS LAST_SEEN_TS
FROM x;

-- --- 4. Endpoints of the DDoS flows, signature detections, phishing e-mails ----------------------
-- Each NetFlow event (a flood with no other operator's event) has its destination (EP_J 0) and its
-- five top sources (EP_J 1-5, the indicators 201-205). A customer target is the IPv4 address its
-- access had when the attack began (IP_N; behind CGNAT the shared public address takes the flood);
-- the infrastructure targets are SnowTelco's anycast DNS resolvers and the customer portal, given
-- addresses here (198.19.250.53/.54 and .10, outside every address pool; checked below).
-- Destination port: the victim's random port for reflected floods and carpet bombing (est.), 443 or
-- 53 for the services, 443 for SYN floods on customers.
CREATE OR REPLACE TABLE W_SEC_ENDPOINT AS
WITH e AS (SELECT * FROM W_SEC_INCIDENT WHERE CATEGORY = 'DDOS' AND EVENT_KEY IS NULL),
t AS (SELECT e.SEC_N, ip.IP_N, ip.KIND AS IP_KIND, COALESCE(ip.NAT_ADDRESS, ip.ADDRESS) AS ADDRESS
      FROM e JOIN W_LINE_IP ip ON ip.CUST_N = e.TARGET_CUST_N AND ip.FAMILY = 'IPv4'
       AND ip.VALID_FROM <= e.STARTED_TS::DATE AND COALESCE(ip.VALID_TO, '9999-12-31'::DATE) > e.STARTED_TS::DATE
      QUALIFY ROW_NUMBER() OVER (PARTITION BY e.SEC_N ORDER BY ip.IP_N) = 1)
SELECT e.SEC_N::NUMBER(6, 0) AS SEC_N, 0::NUMBER(6, 0) AS EP_J, 'Destino'::VARCHAR AS ROLE,
       COALESCE(t.ADDRESS, IFF(e.TARGET ILIKE '%DNS%', IFF(SYN_U(e.SEC_N, '99c_dns') < 0.5, '198.19.250.53', '198.19.250.54'), '198.19.250.10'))::VARCHAR AS ADDRESS,
       t.IP_N::NUMBER(38, 0) AS IP_N, t.IP_KIND::VARCHAR AS IP_KIND,
       (CASE WHEN e.TARGET ILIKE '%DNS%' THEN 53 WHEN e.TARGET ILIKE '%Portal%' THEN 443 WHEN e.PROTOCOL = 6 THEN 443
             ELSE 1024 + FLOOR(SYN_U(e.SEC_N, '99c_dport') * 64511) END)::NUMBER(6, 0) AS PORT
FROM e LEFT JOIN t ON t.SEC_N = e.SEC_N
UNION ALL
SELECT d.SEC_N, d.IND_J - 200, IFF(e.ATTACK_VECTOR LIKE '%amplificação%', 'Origem (refletor)', 'Origem (bot)'),
       d.VALUE, NULL, NULL, d.PORT
FROM W_SEC_INDICATOR d JOIN e ON e.SEC_N = d.SEC_N WHERE d.KIND = 'IPV4';

-- Detections by signature: the edge IDS flags each reflected flood by the reflector's service port
-- and response size (rules est.; sampled 1:1000, est.), shortly before the incident's detection; the
-- mail gateway's retroactive URL check flags the phishing e-mail behind each staff mailbox
-- take-over (message size 40-120 KB, est.).
CREATE OR REPLACE TABLE W_SEC_SIGNATURE AS
SELECT SIG_K::NUMBER(6, 0) AS SIG_K, SENSOR::VARCHAR AS SENSOR, NAME::VARCHAR AS NAME, PORT::NUMBER(6, 0) AS PORT FROM VALUES
  (1, 'IDS de fronteira', 'Respostas NTP monlist de grande dimensão (UDP 123) para um só destino', 123),
  (2, 'IDS de fronteira', 'Respostas SSDP de grande dimensão (UDP 1900) para um só destino', 1900),
  (3, 'IDS de fronteira', 'Respostas DNS ANY de grande dimensão (UDP 53) para um só destino', 53),
  (4, 'IDS de fronteira', 'Respostas memcached (UDP 11211) para um só destino', 11211),
  (5, 'IDS de fronteira', 'Respostas CLDAP de grande dimensão (UDP 389) para um só destino', 389),
  (6, 'Gateway de correio', 'Ligação para página de autenticação falsa (reputação de URL, verificação retroativa)', NULL)
  AS t(SIG_K, SENSOR, NAME, PORT);

CREATE OR REPLACE TABLE W_SEC_SIGNATURE_EVENT AS
SELECT i.SEC_N::NUMBER(6, 0) AS SEC_N, s.SIG_K, 'Entrada'::VARCHAR AS DIRECTION,
       (CASE WHEN s.SIG_K = 6 THEN 40000 + FLOOR(SYN_U(i.SEC_N, '99c_mailsize') * 80000) ELSE ROUND(i.ATTACK_BYTES / 1000) END)::NUMBER(38, 0) AS BYTES,
       (CASE WHEN s.SIG_K = 6 THEN NULL ELSE ROUND(i.ATTACK_PACKETS / 1000) END)::NUMBER(38, 0) AS PACKETS,
       GREATEST(i.STARTED_TS, DATEADD(second, -FLOOR(SYN_U(i.SEC_N, '99c_sigts') * 180), i.DETECTED_TS)) AS TS
FROM W_SEC_INCIDENT i
JOIN W_SEC_SIGNATURE s ON (s.PORT IS NOT NULL AND i.ATTACK_VECTOR LIKE 'Inundação UDP por amplificação%' AND i.EVENT_KEY IS NULL
                           AND s.PORT = (SELECT MIN(d.PORT) FROM W_SEC_INDICATOR d WHERE d.SEC_N = i.SEC_N AND d.KIND = 'IPV4'))
                       OR (s.SIG_K = 6 AND i.ATTACK_VECTOR = 'E-mail de phishing com falsa página de autenticação');

-- The phishing e-mails: one per e-mail campaign and staff mailbox take-over, with its subject (drawn
-- from the lures customers reported, est.), sender, link, sightings and the reports received.
CREATE OR REPLACE TABLE W_SEC_PHISH_EMAIL AS
SELECT i.SEC_N::NUMBER(6, 0) AS SEC_N,
       (CASE WHEN i.CATEGORY = 'PHISHING' THEN
          GET(ARRAY_CONSTRUCT('Reembolso de pagamento em duplicado', 'Tem um reembolso pendente', 'Confirme os seus dados para receber o reembolso',
                              'SnowTelco: devolução do valor cobrado em excesso'), FLOOR(SYN_U(i.SEC_N, '99c_subject') * 4)::INT)::VARCHAR
          || ' de ' || REPLACE(TO_VARCHAR((800 + FLOOR(SYN_U(i.SEC_N, '99c_amount') * 5200)) / 100, 'FM990.00'), '.', ',') || ' €'
        ELSE GET(ARRAY_CONSTRUCT('A sua palavra-passe do correio expira hoje', 'Caixa de correio cheia: valide a sua conta',
                                 'Documento partilhado consigo: Avaliação de desempenho'), FLOOR(SYN_U(i.SEC_N, '99c_subject') * 3)::INT)::VARCHAR END)::VARCHAR AS SUBJECT,
       se.VALUE AS SENDER, u.VALUE AS LINK, u.FIRST_SEEN_TS, u.LAST_SEEN_TS, i.REPORTS_RECEIVED::NUMBER(9, 0) AS REPORTS
FROM W_SEC_INCIDENT i
JOIN W_SEC_INDICATOR u ON u.SEC_N = i.SEC_N AND u.IND_J = 100
JOIN W_SEC_INDICATOR se ON se.SEC_N = i.SEC_N AND se.IND_J = 101
WHERE i.ATTACK_VECTOR IN ('E-mail com ligação para sítio falso', 'E-mail de phishing com falsa página de autenticação');

-- --- Check (fails closed) ---------------------------------------------------------------------
SELECT CASE WHEN bad > 0 THEN 'CHECK FAILED (99c_security_detail): ' || bad_what
            ELSE '99c_security_detail OK: ' || vulns || ' vulnerabilities, ' || assets || ' exposed assets (' || unfixed || ' unfixed), '
                 || attributed || ' incidents attributed, ' || indicators || ' indicators, ' || endpoints || ' flow endpoints, '
                 || sig_events || ' signature events, ' || emails || ' phishing e-mails' END
FROM (SELECT
  (SELECT COUNT(*) FROM W_SEC_VULN) AS vulns,
  (SELECT COUNT(*) FROM W_SEC_VULN_ASSET) AS assets,
  (SELECT COUNT_IF(FIXED_D IS NULL) FROM W_SEC_VULN_ASSET) AS unfixed,
  (SELECT COUNT(*) FROM W_SEC_ATTRIB) AS attributed,
  (SELECT COUNT(*) FROM W_SEC_INDICATOR) AS indicators,
  (SELECT COUNT(*) FROM W_SEC_ENDPOINT) AS endpoints,
  (SELECT COUNT(*) FROM W_SEC_SIGNATURE_EVENT) AS sig_events,
  (SELECT COUNT(*) FROM W_SEC_PHISH_EMAIL) AS emails,
  ARRAY_TO_STRING(ARRAY_CONSTRUCT_COMPACT(
    IFF((SELECT COUNT_IF(ASSET_KIND <> 'ROUTER' AND FIXED_D IS NULL) + COUNT_IF(FIXED_D < EXPOSED_D) FROM W_SEC_VULN_ASSET) > 0, 'BNG/OLT unfixed or fixed before found', NULL),
    IFF((SELECT COUNT(*) FROM W_SEC_INCIDENT i LEFT JOIN W_SEC_ATTRIB a ON a.SEC_N = i.SEC_N
         WHERE a.SEC_N IS NULL AND (i.CATEGORY IN ('PHISHING', 'ACESSO_INDEVIDO') OR (i.CATEGORY = 'DDOS' AND i.EVENT_KEY IS NULL)
               OR i.ATTACK_VECTOR = 'Consultas ao CRM sem motivo de serviço')) > 0, 'malicious incident without actor', NULL),
    IFF((SELECT COUNT(*) FROM W_SEC_INDICATOR d JOIN W_SEC_INCIDENT i ON i.SEC_N = d.SEC_N
         WHERE d.FIRST_SEEN_TS > d.LAST_SEEN_TS OR d.FIRST_SEEN_TS < i.STARTED_TS OR d.LAST_SEEN_TS > COALESCE(i.CLOSED_TS, d.LAST_SEEN_TS)) > 0, 'indicator seen outside its incident', NULL),
    IFF((SELECT COUNT(*) FROM W_SEC_INDICATOR WHERE KIND = 'DOMINIO') <> (SELECT SUM(DOMAINS_REMOVED) + COUNT_IF(SUBTYPE LIKE 'Phishing: caixa%') FROM W_SEC_INCIDENT), 'domains <> domains removed', NULL),
    IFF((SELECT COUNT(*) FROM W_SEC_ENDPOINT WHERE EP_J = 0) <> (SELECT COUNT(*) FROM W_SEC_INCIDENT WHERE CATEGORY = 'DDOS' AND EVENT_KEY IS NULL)
        OR (SELECT COUNT(*) FROM (SELECT SEC_N, EP_J FROM W_SEC_ENDPOINT GROUP BY 1, 2 HAVING COUNT(*) > 1)) > 0, 'flow endpoints missing or doubled', NULL),
    IFF((SELECT COUNT(*) FROM W_LINE_IP WHERE ADDRESS LIKE '198.19.250.%' OR NAT_ADDRESS LIKE '198.19.250.%') > 0, 'service addresses inside a pool', NULL),
    IFF((SELECT COUNT(*) FROM W_SEC_INDICATOR WHERE VALUE IS NULL) + (SELECT COUNT(*) FROM W_SEC_PHISH_EMAIL WHERE SUBJECT IS NULL OR SENDER IS NULL)
        + (SELECT COUNT(*) FROM W_SEC_TOOL WHERE RESULTS IS NULL) > 0, 'empty indicator, e-mail or tool result', NULL),
    IFF((SELECT COUNT(*) FROM W_SEC_INSIDER) <> (SELECT COUNT(*) FROM W_SEC_INCIDENT WHERE ATTACK_VECTOR = 'Consultas ao CRM sem motivo de serviço'), 'insider not found', NULL)
  ), '; ') AS bad_what,
  LENGTH(bad_what) AS bad);
