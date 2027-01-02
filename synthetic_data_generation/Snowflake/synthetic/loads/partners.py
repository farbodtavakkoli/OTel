"""Partners and settlement: external organisations (ANACOM, national operators,
suppliers and manufacturers, the courier, field-service contractors, roaming
partners, dealers) with their party roles, dealers' sales agents, business
partner accounts and agreements; monthly roaming, interconnect and commission
settlements with their rated lines, regulated rates and payments; sales
commissions per order with clawbacks."""
from __future__ import annotations

from sidload import Entity, Link

from .catalog import pm_spec_k, vals
from .ids import W, register, sid

register("partners", {
    "PARTNER_ROLE_SPEC": 435, "PARTNER_AGR_ROLE": 436, "PARTNER_AGR_SPEC": 437, "PARTNER_AGR_TERM": 438,
    "PARTNER_RATE_SPEC": 439, "SETTLEMENT_ROLE": 440, "SETTLEMENT_CHAR_SPEC": 441, "SETTLEMENT_CHAR_USE": 442,
    "SETTLEMENT_CHAR": 443, "PARTNER_PM": 444, "COMMISSION_RULE": 445, "COMMISSION_SPEC_TYPE": 446,
})

ROLE_SPECS = [  # n, code (W_EXT_ORG.ORG_KIND or own), name, description
    (1, "REGULADOR", "Regulador setorial", "Entidade que regula e supervisiona o setor das comunicações eletrónicas"),
    (2, "OPERADOR_NACIONAL", "Operador nacional interligado", "Operador de comunicações eletrónicas com contrato de interligação"),
    (3, "OPERADOR_ROAMING", "Parceiro de roaming internacional", "Operador móvel estrangeiro com acordo de roaming"),
    (4, "AGENTE_AUTORIZADO", "Agente autorizado", "Loja independente que vende ofertas SnowTelco por conta da SnowTelco"),
    (5, "VENDA_DIRETA", "Empresa de venda porta a porta", "Venda direta ao domicílio por conta da SnowTelco"),
    (6, "FORNECEDOR_REDE", "Fornecedor de equipamento de rede", "Rede de acesso rádio e fibra"),
    (7, "FORNECEDOR_EQUIPAMENTO", "Fornecedor de equipamento de cliente", "Routers, boxes de TV e cartões SIM"),
    (8, "FABRICANTE_TERMINAIS", "Fabricante de terminais", "Telemóveis vendidos pela SnowTelco"),
    (9, "LOGISTICA", "Prestador de serviços logísticos", "Entrega ao domicílio de equipamentos e cartões SIM"),
    (10, "INSTALADOR", "Prestador de serviços técnicos", "Instalação e reparação no terreno"),
    (11, "VENDEDOR", "Vendedor", "Agente comercial de um agente autorizado ou de uma empresa de venda porta a porta"),
    (12, "FABRICANTE", "Fabricante", "Fabricante de equipamentos ou terminais instalados ou vendidos pela SnowTelco"),
    (13, "CONTACT_CENTER", "Prestador de serviços de contact center", "Atendimento a clientes por conta da SnowTelco"),
    (14, "AUTORIDADE_CONTROLO", "Autoridade de controlo de proteção de dados",
     "Autoridade nacional de controlo para efeitos do RGPD (Lei 58/2019, art. 3.º), notificada das violações de dados pessoais"),
]

COUNTRIES = [  # ISO 3166-1 alpha-2, European Portuguese name
    ("AO", "Angola"), ("AT", "Áustria"), ("AU", "Austrália"), ("BE", "Bélgica"), ("BR", "Brasil"), ("CA", "Canadá"),
    ("CH", "Suíça"), ("CN", "China"), ("CV", "Cabo Verde"), ("CZ", "Chéquia"), ("DE", "Alemanha"), ("DK", "Dinamarca"),
    ("ES", "Espanha"), ("FI", "Finlândia"), ("FR", "França"), ("GB", "Reino Unido"), ("GR", "Grécia"), ("HR", "Croácia"),
    ("HU", "Hungria"), ("IE", "Irlanda"), ("IS", "Islândia"), ("IT", "Itália"), ("JP", "Japão"), ("KR", "Coreia do Sul"),
    ("LU", "Luxemburgo"), ("MA", "Marrocos"), ("MT", "Malta"), ("MZ", "Moçambique"), ("NL", "Países Baixos"),
    ("NO", "Noruega"), ("PL", "Polónia"), ("PT", "Portugal"), ("RO", "Roménia"), ("SE", "Suécia"), ("TR", "Turquia"),
    ("UA", "Ucrânia"), ("US", "Estados Unidos"), ("ZA", "África do Sul"),
]

PRELUDE = f"""
-- Load-time keys and labels for the external organisations.
CREATE OR REPLACE TABLE {W}.L_PARTNERS_ROLE_SPEC AS
SELECT * FROM {vals(["SPEC_N", "CODE", "NAME", "DESCRIPTION"], ROLE_SPECS)};
CREATE OR REPLACE TABLE {W}.L_PARTNERS_ORG AS
SELECT e.*, rs.SPEC_N AS ROLE_SPEC_N, c.COUNTRY_PT, p.IS_EU, p.DATA_CAP_FACTOR, p.VOICE_SMS_CAP_FACTOR,
       p.NON_EU_DATA_EUR_GB, p.NON_EU_VOICE_EUR_MIN, p.NON_EU_SMS_EUR, d.DEALER_N, d.KIND AS DEALER_KIND,
       CASE e.ORG_KIND WHEN 'REGULADOR' THEN 'REG' WHEN 'OPERADOR_NACIONAL' THEN 'OPN' WHEN 'OPERADOR_ROAMING' THEN 'ROA'
            WHEN 'AGENTE_AUTORIZADO' THEN 'AGE' WHEN 'VENDA_DIRETA' THEN 'VDI' WHEN 'FABRICANTE_TERMINAIS' THEN 'FAB'
            WHEN 'LOGISTICA' THEN 'LOG' WHEN 'INSTALADOR' THEN 'INS' WHEN 'CONTACT_CENTER' THEN 'CCT' WHEN 'AUTORIDADE_CONTROLO' THEN 'AUT' ELSE 'FOR' END
          || '-' || LPAD(e.ORG_N::VARCHAR, 4, '0') AS ROLE_CODE,
       CASE WHEN e.ORG_KIND = 'OPERADOR_ROAMING' THEN 'Roaming internacional - ' || c.COUNTRY_PT || IFF(p.IS_EU, ' (UE/EEE)', ' (fora da UE/EEE)')
            WHEN e.ORG_KIND = 'AGENTE_AUTORIZADO' THEN 'Agente autorizado - loja em ' || d.MUNICIPALITY || ' (' || d.DISTRICT || ')'
            WHEN e.ORG_KIND = 'VENDA_DIRETA' THEN 'Venda porta a porta - ' || d.REGION || ' (sede em ' || d.MUNICIPALITY || ')'
            ELSE e.SUPPLIES || COALESCE(' - ' || NULLIF(c.COUNTRY_PT, 'Portugal'), '') END AS SCOPE,
       CASE WHEN e.ORG_KIND IN ('REGULADOR', 'AUTORIDADE_CONTROLO') THEN 'Entidade administrativa independente'
            WHEN e.LEGAL_NAME LIKE '%S.A.' THEN 'Sociedade anónima'
            WHEN e.LEGAL_NAME LIKE '%Unipessoal Lda.' THEN 'Sociedade unipessoal por quotas'
            WHEN e.LEGAL_NAME LIKE '%Lda.' THEN 'Sociedade por quotas' ELSE 'Entidade estrangeira' END AS ORG_TYPE,
       e.ORG_KIND IN ('FORNECEDOR_REDE', 'FORNECEDOR_EQUIPAMENTO', 'FABRICANTE_TERMINAIS') AS IS_VENDOR,
       e.ORG_KIND IN ('OPERADOR_ROAMING', 'OPERADOR_NACIONAL', 'AGENTE_AUTORIZADO', 'VENDA_DIRETA') AS IS_PARTNER
FROM {W}.W_EXT_ORG e
JOIN {W}.L_PARTNERS_ROLE_SPEC rs ON rs.CODE = e.ORG_KIND
LEFT JOIN (SELECT * FROM {vals(["ISO2", "COUNTRY_PT"], COUNTRIES)}) c ON c.ISO2 = e.COUNTRY_ISO2
LEFT JOIN {W}.W_ROAM_PARTNER p ON p.ORG_N = e.ORG_N
LEFT JOIN {W}.W_DEALER d ON d.ORG_N = e.ORG_N;
"""

ORGS = f"{W}.L_PARTNERS_ORG o"

# What each manufacturer supplies, from the scope of its supply agreement (catalog resource specs).
PROVIDES = [("%SIM%", 1), ("%telemóve%", 2), ("%routers de fibra%", 3), ("%ADSL%", 4), ("%boxes de TV%", 5),
            ("%rádio 4G%", 6), ("%rádio 4G/5G%", 7), ("%OLT%", 8)]
# Supplier and resource specification pairs (also the items of the supply frameworks, parties_links.py).
SUPPLIED = f"""(SELECT o.ORG_N, k.SPEC_N FROM {ORGS}
       JOIN (SELECT * FROM {vals(["PATTERN", "SPEC_N"], PROVIDES)}) k ON o.SUPPLIES ILIKE k.PATTERN WHERE o.IS_VENDOR
 UNION SELECT o.ORG_N, sp.SPEC_N FROM {ORGS} JOIN {W}.L_TOPOLOGY_SPEC sp ON sp.VENDOR = o.NAME WHERE o.IS_VENDOR) x"""

AGR_SPECS = [  # n, W_EXT_ORG.AGREEMENT_TYPE, specification, agreement type, partner's role, document prefix, description
    (1, "ROAMING", "Acordo de roaming internacional (GSMA AA.12)", "Acordo de roaming internacional", "Parceiro de roaming", "AR",
     "Acesso recíproco às redes móveis para clientes em roaming, com tarifas interoperadores (IOT) e liquidação mensal"),
    (2, "INTERLIGACAO", "Contrato de interligação", "Contrato de interligação", "Operador interligado", "CI",
     "Interligação de redes e terminação recíproca de chamadas às tarifas reguladas, com liquidação mensal"),
    (3, "AGENCIA", "Contrato de agência", "Contrato de agência", "Agente", "AG",
     "Promoção e venda de ofertas SnowTelco por conta da SnowTelco, remunerada por comissão por venda"),
    (4, "FORNECIMENTO", "Acordo-quadro de fornecimento", "Acordo-quadro de fornecimento", "Fornecedor", "AQ",
     "Condições gerais de fornecimento de equipamentos de rede, de cliente e de terminais"),
    (5, "PRESTACAO_SERVICOS", "Contrato de prestação de serviços", "Contrato de prestação de serviços", "Prestador de serviços", "PS",
     "Prestação continuada de serviços de entrega ao domicílio, de instalação e reparação ou de atendimento a clientes"),
]
AGR_COLS = ["SPEC_N", "CODE", "NAME", "TYPE_NAME", "ROLE_NAME", "PREFIX", "DESCRIPTION"]
# Agreements with their type: one per external organisation except the regulator.
AGREEMENTS = f"{ORGS} JOIN (SELECT * FROM {vals(AGR_COLS, AGR_SPECS)}) g ON g.CODE = o.AGREEMENT_TYPE"

# Commercial terms of each agreement, from the world model (IOT as a share of the EU caps, or negotiated).
INTENT = """CASE o.AGREEMENT_TYPE
  WHEN 'ROAMING' THEN 'Acesso recíproco às redes móveis para clientes em roaming. ' || IFF(o.IS_EU,
       'IOT de dados a ' || (o.DATA_CAP_FACTOR * 100)::NUMBER(5, 1) || '% e de voz e SMS a ' || (o.VOICE_SMS_CAP_FACTOR * 100)::NUMBER(5, 1)
         || '% dos limites grossistas do Regulamento (UE) 2022/612',
       'IOT negociado: ' || TO_VARCHAR(o.NON_EU_DATA_EUR_GB, 'FM990.00') || ' EUR/GB, ' || TO_VARCHAR(o.NON_EU_VOICE_EUR_MIN, 'FM990.00')
         || ' EUR/min, ' || TO_VARCHAR(o.NON_EU_SMS_EUR, 'FM990.00') || ' EUR/SMS')
  WHEN 'INTERLIGACAO' THEN o.SUPPLIES || ': terminação recíproca de chamadas às Eurotarifas do Regulamento Delegado (UE) 2021/654'
  WHEN 'AGENCIA' THEN g.DESCRIPTION || IFF(o.ORG_KIND = 'VENDA_DIRETA', ' (venda porta a porta, comissão +10%)', ' (loja de agente autorizado)')
       || '; estorno se o cliente sair nos primeiros 180 dias'
  ELSE o.SUPPLIES END"""
TERMS = """CASE g.SPEC_N
  WHEN 1 THEN 'Faturação recíproca 25 dias após o fim de cada mês; liquidação do saldo líquido a 30 dias da fatura'
  WHEN 2 THEN 'Faturação recíproca 15 dias após o fim de cada mês; liquidação do saldo líquido a 30 dias da fatura'
  ELSE 'Extrato mensal de comissões no dia 10 do mês seguinte, acrescido de IVA e pago a 30 dias; estorno de 100% da comissão '
       || 'se o cliente sair até 90 dias após a ativação e de 50% entre 91 e 180 dias' END"""


def num(expr: str, dec: int = 5) -> str:
    """A decimal as text without trailing zeros (0.00200 -> 0.002)."""
    return f"REGEXP_REPLACE(TO_VARCHAR(({expr})::NUMBER(38, {dec})), '[.]?0+$', '')"


RATE_NAMES = [  # regulated rate codes of REF_WHOLESALE_RATE: code, service, name, legal basis
    ("EU_ROAM_DATA", "DADOS", "Limite grossista de dados em roaming na UE/EEE", "Regulamento (UE) 2022/612, artigo 11.º, n.º 1"),
    ("EU_ROAM_VOICE", "VOZ", "Limite grossista de chamadas em roaming na UE/EEE", "Regulamento (UE) 2022/612, artigo 9.º, n.º 1"),
    ("EU_ROAM_SMS", "SMS", "Limite grossista de SMS em roaming na UE/EEE", "Regulamento (UE) 2022/612, artigo 10.º, n.º 1"),
    ("EU_MTR", "TERMINACAO_MOVEL", "Eurotarifa de terminação móvel", "Regulamento Delegado (UE) 2021/654 da Comissão, artigo 4.º, n.º 1"),
    ("EU_FTR", "TERMINACAO_FIXA", "Eurotarifa de terminação fixa", "Regulamento Delegado (UE) 2021/654 da Comissão, artigo 5.º, n.º 1"),
]
OTHER_RATES = [  # n, code, service, unit, name, basis: negotiated IOTs (rate per partner) and commission lines
    (101, "IOT_NEGOCIADO", "DADOS", "EUR/GB", "Tarifa interoperadores (IOT) negociada fora da UE/EEE - dados", "Acordo bilateral de roaming; tarifa por parceiro"),
    (102, "IOT_NEGOCIADO", "VOZ", "EUR/min", "Tarifa interoperadores (IOT) negociada fora da UE/EEE - voz", "Acordo bilateral de roaming; tarifa por parceiro"),
    (103, "IOT_NEGOCIADO", "SMS", "EUR/SMS", "Tarifa interoperadores (IOT) negociada fora da UE/EEE - SMS", "Acordo bilateral de roaming; tarifa por parceiro"),
    (201, "COMISSAO", None, None, "Comissões de agência", "Tabela de comissões do contrato de agência"),
    (202, "ESTORNO", None, None, "Estorno de comissões", "Cliente que sai nos primeiros 180 dias após a ativação"),
]
SERVICE_PT = ("CASE l.SERVICE WHEN 'DADOS' THEN 'dados' WHEN 'VOZ' THEN 'voz' WHEN 'SMS' THEN 'SMS' "
              "WHEN 'TERMINACAO_MOVEL' THEN 'terminação móvel' ELSE 'terminação fixa' END")

# Settlements and their lines, in one numbering: roaming and interconnect settlements keep
# SETTLEMENT_N, commission statements are 1000000 + STATEMENT_N. AMOUNT is SnowTelco's view:
# positive when the partner owes SnowTelco, negative when SnowTelco pays; the signed lines add up to it.
PRELUDE_SETTLEMENT = f"""
CREATE OR REPLACE TABLE {W}.L_PARTNERS_RATE AS
SELECT ROW_NUMBER() OVER (ORDER BY r.RATE_CODE, r.VALID_FROM) AS RATE_N, r.RATE_CODE, m.SERVICE, r.VALID_FROM, r.VALID_TO,
       r.RATE_EUR::NUMBER(12, 5) AS RATE_EUR, r.UNIT,
       m.NAME || ': ' || {num("r.RATE_EUR")} || ' ' || r.UNIT || IFF(r.VALID_TO IS NULL, ' desde ' || TO_VARCHAR(r.VALID_FROM, 'YYYY-MM-DD'),
         ' de ' || TO_VARCHAR(r.VALID_FROM, 'YYYY-MM-DD') || ' a ' || TO_VARCHAR(r.VALID_TO, 'YYYY-MM-DD')) AS NAME, m.BASIS
FROM {W}.REF_WHOLESALE_RATE r JOIN (SELECT * FROM {vals(["RATE_CODE", "SERVICE", "NAME", "BASIS"], RATE_NAMES)}) m ON m.RATE_CODE = r.RATE_CODE
UNION ALL
SELECT RATE_N, RATE_CODE, SERVICE, NULL, NULL, NULL, UNIT, NAME, BASIS
FROM {vals(["RATE_N", "RATE_CODE", "SERVICE", "UNIT", "NAME", "BASIS"], OTHER_RATES)};
CREATE OR REPLACE TABLE {W}.L_PARTNERS_STATEMENT AS
SELECT t.*, 1000000 + t.STATEMENT_N AS SK, ROUND(t.VAT_EUR, 2)::NUMBER(18, 2) AS VAT, v.TAX_N
FROM {W}.W_COMMISSION_STATEMENT t
JOIN {W}.W_DEALER d ON d.DEALER_N = t.DEALER_N
JOIN {W}.W_MUNI m ON m.DICOFRE = d.DICOFRE
JOIN {W}.L_VAT v ON v.REGION_TYPE = m.REGION_TYPE AND v.VAT_RATE = t.VAT_RATE;
CREATE OR REPLACE TABLE {W}.L_PARTNERS_SETTLEMENT AS
SELECT s.SETTLEMENT_N AS SK, s.ORG_N, s.KIND, IFF(s.KIND = 'ROAMING', 1, 2) AS SPEC_N, s.MONTH_START, s.NET_EUR::NUMBER(18, 2) AS AMOUNT,
       s.INVOICE_DATE, s.DUE_DATE, s.PAID_DATE,
       CASE s.STATUS WHEN 'LIQUIDADO' THEN 'Liquidado' WHEN 'EM_ATRASO' THEN 'Em atraso' ELSE 'Faturado' END AS STATUS,
       IFF(s.KIND = 'ROAMING', 'LQR-', 'LQI-') || TO_VARCHAR(s.MONTH_START, 'YYYYMM') || '-' || LPAD(s.ORG_N::VARCHAR, 4, '0') AS NUMBER,
       IFF(s.KIND = 'ROAMING', 'liquidação de roaming ', 'liquidação de interligação ') || TO_VARCHAR(s.MONTH_START, 'YYYY-MM') AS LABEL,
       NULL::NUMBER AS N_SALES, NULL::NUMBER AS N_CLAWBACKS
FROM {W}.W_SETTLEMENT s
UNION ALL
SELECT t.SK, t.ORG_N, 'COMISSOES', 3, t.MONTH_START, -(t.NET_EUR + t.VAT), t.STATEMENT_DATE, DATEADD(day, 30, t.STATEMENT_DATE), t.PAID_DATE,
       IFF(t.PAID_DATE IS NULL, 'Faturado', 'Liquidado'), 'EXC-' || TO_VARCHAR(t.MONTH_START, 'YYYYMM') || '-' || LPAD(t.ORG_N::VARCHAR, 4, '0'),
       'extrato de comissões ' || TO_VARCHAR(t.MONTH_START, 'YYYY-MM'), t.N_SALES, t.N_CLAWBACKS
FROM {W}.L_PARTNERS_STATEMENT t;
CREATE OR REPLACE TABLE {W}.L_PARTNERS_LINE AS
SELECT l.LINE_N AS LK, l.SETTLEMENT_N AS SK, IFF(l.DIRECTION = 'A_RECEBER', 'USO', 'CREDITO') AS LINE_CLASS,
       IFF(l.DIRECTION = 'A_RECEBER', 1, -1) * l.AMOUNT_EUR::NUMBER(18, 2) AS QUANTITY, s.INVOICE_DATE, r.RATE_N,
       l.UNIT, l.VOLUME::NUMBER(18, 3) AS VOLUME, l.RATE_EUR::NUMBER(12, 5) AS RATE_EUR, l.CAP_EUR::NUMBER(12, 5) AS CAP_EUR,
       CASE WHEN l.KIND = 'ROAMING' AND l.DIRECTION = 'A_RECEBER' THEN 'Roaming de visitantes - ' || {SERVICE_PT} || ': clientes de ' || e.NAME || ' na rede SnowTelco'
            WHEN l.KIND = 'ROAMING' THEN 'Roaming dos clientes SnowTelco - ' || {SERVICE_PT} || ' na rede ' || e.NAME
            WHEN l.DIRECTION = 'A_RECEBER' THEN 'Interligação - ' || {SERVICE_PT} || ' na rede SnowTelco de chamadas da rede ' || e.NAME
            ELSE 'Interligação - ' || {SERVICE_PT} || ' na rede ' || e.NAME || ' de chamadas da rede SnowTelco' END
         || ' (' || {num("l.VOLUME", 3)} || ' ' || l.UNIT || ' x ' || {num("l.RATE_EUR")} || ' EUR)' AS DESCRIPTION,
       NULL::NUMBER AS TAX_N, NULL::NUMBER AS TAXED_LK
FROM {W}.W_SETTLEMENT_LINE l
JOIN {W}.W_SETTLEMENT s ON s.SETTLEMENT_N = l.SETTLEMENT_N
JOIN {W}.W_EXT_ORG e ON e.ORG_N = l.ORG_N
JOIN {W}.L_PARTNERS_RATE r ON r.RATE_CODE = l.RATE_CODE
 AND IFF(r.RATE_CODE = 'IOT_NEGOCIADO', r.SERVICE = l.SERVICE, l.MONTH_START BETWEEN r.VALID_FROM AND COALESCE(r.VALID_TO, '9999-12-31'))
UNION ALL
-- Commission statements: commissions owed to the dealer, clawbacks it owes back, VAT on the net.
SELECT t.SK * 10 + k.J, t.SK, CASE k.J WHEN 1 THEN 'CREDITO' WHEN 2 THEN 'DEBITO' ELSE 'IVA' END,
       CASE k.J WHEN 1 THEN -t.GROSS_EUR WHEN 2 THEN t.CLAWBACK_EUR ELSE -t.VAT END, t.STATEMENT_DATE,
       CASE k.J WHEN 1 THEN 201 WHEN 2 THEN 202 END, NULL, NULL, NULL, NULL,
       CASE k.J WHEN 1 THEN 'Comissões de ' || t.N_SALES || ' vendas concluídas em ' || TO_VARCHAR(t.MONTH_START, 'YYYY-MM')
                WHEN 2 THEN 'Estorno de ' || t.N_CLAWBACKS || ' comissões de clientes que saíram em ' || TO_VARCHAR(t.MONTH_START, 'YYYY-MM')
                ELSE 'IVA ' || ROUND(t.VAT_RATE * 100) || '% sobre ' || TO_VARCHAR(t.NET_EUR, 'FM9999990.00') || ' EUR' END,
        -- VAT applies to the commission line, or to the clawback line in a month with no new sales.
        IFF(k.J = 3, t.TAX_N, NULL), IFF(k.J = 3, t.SK * 10 + IFF(t.GROSS_EUR <> 0, 1, 2), NULL)
FROM {W}.L_PARTNERS_STATEMENT t
JOIN (SELECT 1 AS J UNION ALL SELECT 2 UNION ALL SELECT 3) k
  ON (k.J = 1 AND t.GROSS_EUR <> 0) OR (k.J = 2 AND t.CLAWBACK_EUR <> 0) OR (k.J = 3 AND t.VAT <> 0);
"""
SETTLEMENTS = f"(SELECT s.*, e.NAME AS PARTNER_NAME FROM {W}.L_PARTNERS_SETTLEMENT s JOIN {W}.W_EXT_ORG e ON e.ORG_N = s.ORG_N) s"
LINES = f"{W}.L_PARTNERS_LINE l"

SETTLEMENT_SPECS = [  # n, agreement type, spec type, name, description
    (1, "ROAMING", "Roaming", "Liquidação mensal de roaming internacional",
     "Faturação recíproca do tráfego de roaming (ficheiros TAP via clearing house) 25 dias após o fim do mês; liquidação do saldo líquido a 30 dias"),
    (2, "INTERLIGACAO", "Interligação", "Liquidação mensal de interligação nacional",
     "Terminação de chamadas na rede de cada operador às Eurotarifas, faturada 15 dias após o fim do mês; liquidação do saldo líquido a 30 dias"),
    (3, "AGENCIA", "Comissões", "Extrato mensal de comissões de agência",
     "Comissões das vendas concluídas no mês menos os estornos de clientes que saíram no mês, com IVA; emitido no dia 10 do mês seguinte e pago a 30 dias"),
]
CHAR_SPECS = [  # n, name, value type, description; 1-5 describe a settlement, 6-9 a rated line
    (1, "Período de referência", "string", "Mês a que respeita a liquidação (AAAA-MM)"),
    (2, "Data de vencimento", "date", "Data limite de pagamento do saldo"),
    (3, "Estado da liquidação", "string", "Faturado, Em atraso ou Liquidado"),
    (4, "Vendas comissionadas (n.º)", "integer", "Vendas concluídas no mês com direito a comissão"),
    (5, "Estornos (n.º)", "integer", "Comissões estornadas no mês por saída do cliente"),
    (6, "Volume", "decimal", "Tráfego faturado na linha"),
    (7, "Unidade", "string", "GB, min ou SMS"),
    (8, "Preço unitário (EUR)", "decimal", "Tarifa aplicada por unidade"),
    (9, "Limite grossista regulado (EUR)", "decimal", "Limite ou Eurotarifa aplicável no mês da linha"),
]
CHAR_COLS = ["K", "NAME", "VALUE_TYPE", "DESCR"]
# Characteristics each settlement specification declares (its ENTITY_SPEC_CHAR_USE rows).
SETTLEMENT_USES = [(n, k) for n in (1, 2, 3) for k in (1, 2, 3, 4, 5) if k <= 3 or n == 3]

PLANS = [  # n, W_COMMISSION.PLAN_CODE (or own), name, multiple of the monthly fee, formula, value (rules of 02_world_89)
    (1, "COM_PRE", "Comissão de ativação pré-pago", None, "5 EUR por cartão pré-pago ativado; +10% em venda porta a porta", "5.00 EUR por ativação"),
    (2, "COM_MOV", "Comissão de angariação móvel pós-pago", "2", "2 x mensalidade sem IVA do tarifário; +10% em venda porta a porta", "200% da mensalidade"),
    (3, "COM_FIBRA", "Comissão de angariação fibra e fibra com móvel (1P/2P)", "2.5", "2.5 x mensalidade sem IVA; +10% em venda porta a porta",
     "250% da mensalidade"),
    (4, "COM_CONV", "Comissão de angariação pacotes com televisão (3P a 5P)", "3", "3 x mensalidade sem IVA; +10% em venda porta a porta",
     "300% da mensalidade"),
    (5, "COM_ADICAO", "Comissão de serviço adicional", "1", "1 x mensalidade sem IVA; +10% em venda porta a porta", "100% da mensalidade"),
    (6, "ESTORNO", "Estorno de comissão", None, "-100% da comissão se o cliente sair até 90 dias após a ativação; -50% entre 91 e 180 dias",
     "-100% / -50% da comissão"),
]
PLAN_COLS = ["SPEC_N", "PLAN_CODE", "NAME", "MULT", "FORMULA", "VALUE"]

# One SALES_COMMISSION per commission, and a negative one per clawback (local 9e12 + COMMISSION_N).
_COMMISSION = f"""FROM {W}.W_COMMISSION c
  JOIN (SELECT * FROM {vals(PLAN_COLS, PLANS)}) p ON p.PLAN_CODE = c.PLAN_CODE
  JOIN {W}.CAT_OFFER f ON f.OFFER_CODE = c.OFFER_CODE"""
COMMISSIONS = f"""(SELECT c.*, p.NAME AS PLAN_NAME, p.MULT, f.NAME AS OFFER_NAME, FALSE AS IS_CLAWBACK, c.COMMISSION_N AS CK,
        c.AMOUNT AS VALUE_EUR, p.SPEC_N
  {_COMMISSION}
  UNION ALL
  SELECT c.*, p.NAME, p.MULT, f.NAME, TRUE, 9000000000000 + c.COMMISSION_N, -c.CLAWBACK_AMOUNT, 6
  {_COMMISSION}
  WHERE c.CLAWBACK_AMOUNT > 0) m"""
COMMISSION_DESCR = """IFF(m.IS_CLAWBACK,
    'Estorno de ' || (m.CLAWBACK_PCT * 100)::INT || '% da comissão COM' || LPAD(m.COMMISSION_N::VARCHAR, 9, '0') || ' (' || m.OFFER_NAME
      || '): cliente saiu ' || DATEDIFF(day, m.EARNED_DATE, m.CLAWBACK_DATE) || ' dias após a ativação, em ' || TO_VARCHAR(m.CLAWBACK_DATE, 'YYYY-MM-DD'),
    m.OFFER_NAME || ' | ativação em ' || TO_VARCHAR(m.EARNED_DATE, 'YYYY-MM-DD') || ' | '
      || IFF(m.MULT IS NULL, '5.00 EUR', m.MULT || ' x ' || TO_VARCHAR(m.MONTHLY_NET_EUR, 'FM9990.00') || ' EUR')
      || IFF(m.SALES_CHANNEL = 6, ' + 10% venda porta a porta', ''))"""


def _role(spec: str, descr: str, rid: str = "o.ROLE_CODE") -> dict:
    """PARTY_ROLE and ROOT_ENTITY values of a role played by an external organisation."""
    return {"PARTY_ID": sid("EXT_ORG", "o.ORG_N"), "ORGANIZATION_ID": sid("EXT_ORG", "o.ORG_N"),
            "PARTY_ROLE_SPECIFICATION_ID": sid("PARTNER_ROLE_SPEC", spec), "ENTITY_SPECIFICATION_ID": sid("PARTNER_ROLE_SPEC", spec),
            "PARTY_ROLE.STATUS": "'Ativo'", "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "o.SINCE_DATE::TIMESTAMP_NTZ",
            "ROOT_ENTITY.ID": rid, "ROOT_ENTITY.NAME": "o.NAME", "ROOT_ENTITY.DESCRIPTION": descr}


def specs() -> list:
    s: list = [PRELUDE]
    # --- external organisations and their names ------------------------------------------
    # Real organisations carry no registration number; fictional dealers and contractors their NIPC.
    s.append(Entity(
        "ATOMIC_ORGANIZATION", ORGS, sid("EXT_ORG", "o.ORG_N"),
        {"PARTY.ID": "o.NIPC", "PARTY.VALID_FOR_START_DATE_TIME": "o.SINCE_DATE::TIMESTAMP_NTZ",
         "IS_LEGAL_ENTITY": "TRUE", "TYPE": "o.ORG_TYPE"},
        label="external organisations (regulator, operators, suppliers, partners, dealers)"))
    name = {"ORGANIZATION_ID": sid("EXT_ORG", "o.ORG_N"), "PARTY_ID": sid("EXT_ORG", "o.ORG_N"),
            "LANGUAGE_ID": f"IFF(o.COUNTRY_ISO2 = 'PT', {sid('LANGUAGE', '1')}, NULL)",
            "VALID_FOR_START_DATE_TIME": "o.SINCE_DATE::TIMESTAMP_NTZ"}
    s.append(Entity(
        "ORGANIZATION_NAME", ORGS, sid("EXT_ORG_NAME", "o.ORG_N"),
        dict(name, TRADING_NAME="o.NAME",
             NAME_TYPE="IFF(o.NAME = o.LEGAL_NAME AND o.NIPC IS NOT NULL, 'Denominação social', 'Nome comercial')"),
        label="trade names"))
    s.append(Entity(
        "ORGANIZATION_NAME", ORGS, sid("EXT_ORG_NAME", "100000 + o.ORG_N"),
        dict(name, TRADING_NAME="o.LEGAL_NAME",
             NAME_TYPE="IFF(o.ORG_KIND IN ('REGULADOR', 'AUTORIDADE_CONTROLO'), 'Designação oficial', 'Denominação social')"),
        where="o.LEGAL_NAME <> o.NAME", label="legal names (where different from the trade name)"))

    # --- party roles ----------------------------------------------------------------------------
    s.append(Entity(
        "PARTY_ROLE_SPECIFICATION", f"{W}.L_PARTNERS_ROLE_SPEC r", sid("PARTNER_ROLE_SPEC", "r.SPEC_N"),
        {"STATUS": "'Ativo'", "ROOT_ENTITY.ID": "'PAP-' || r.CODE", "ROOT_ENTITY.NAME": "r.NAME", "ROOT_ENTITY.DESCRIPTION": "r.DESCRIPTION"},
        label="role specifications for partners, suppliers and sales agents"))
    # ANACOM and CNPD oversee SnowTelco's compliance (they receive its incident notifications): SID's
    # regulatory bodies. Until V5 they were ENTERPRISE.REGULATOR rows.
    s.append(Entity("REGULATORY_BODY", ORGS, sid("REGULATOR_ROLE", "o.ORG_N"), _role("o.ROLE_SPEC_N", "o.SCOPE"),
                    where="o.ORG_KIND IN ('REGULADOR', 'AUTORIDADE_CONTROLO')",
                    label="regulatory bodies: the sector regulator (ANACOM) and the data protection authority (CNPD)"))
    s.append(Entity("PARTNER", ORGS, sid("PARTNER_ROLE", "o.ORG_N"), _role("o.ROLE_SPEC_N", "o.SCOPE"),
                    where="o.ORG_KIND IN ('OPERADOR_ROAMING', 'OPERADOR_NACIONAL')",
                    label="roaming partners and interconnected national operators"))
    # Dealers sell SnowTelco's offers under its brand and hand the customer over once the sale is
    # made: SID's distributors (an agent only helps reach customers). Until V5 they were AGENT rows.
    s.append(Entity("DISTRIBUTOR", ORGS, sid("PARTNER_ROLE", "o.ORG_N"), _role("o.ROLE_SPEC_N", "o.SCOPE"),
                    where="o.ORG_KIND IN ('AGENTE_AUTORIZADO', 'VENDA_DIRETA')",
                    label="dealers: authorised agents and door-to-door firms (distributors)"))
    s.append(Entity("SUPPLIER", ORGS, sid("SUPPLIER_ROLE", "o.ORG_N"), _role("o.ROLE_SPEC_N", "o.SCOPE"),
                    where="o.ORG_KIND IN ('FORNECEDOR_REDE', 'FORNECEDOR_EQUIPAMENTO', 'FABRICANTE_TERMINAIS', 'INSTALADOR', 'CONTACT_CENTER')",
                    label="suppliers: network and customer equipment, handsets, field-service contractors, contact centre"))
    # The courier delivers the equipment and SIM cards sold online or by phone: a supplier in charge of
    # shipping goods (SID's shipping carrier). Until V5 it was a plain SUPPLIER row.
    s.append(Entity("SHIPPING_CARRIER", ORGS, sid("SUPPLIER_ROLE", "o.ORG_N"), _role("o.ROLE_SPEC_N", "o.SCOPE"),
                    where="o.ORG_KIND = 'LOGISTICA'", label="the courier delivering online and phone orders (shipping carrier)"))
    s.append(Entity("VENDOR", ORGS, sid("VENDOR_ROLE", "o.ORG_N"),
                    _role("12", "'Fabricante - ' || o.SCOPE", "'VND-' || LPAD(o.ORG_N::VARCHAR, 4, '0')"),
                    where="o.IS_VENDOR", label="manufacturers whose equipment SnowTelco installs or sells"))
    s.append(Link(
        "SUPPLIER_PROVIDES", SUPPLIED,
        {"SUPPLIER_ID": sid("SUPPLIER_ROLE", "x.ORG_N"), "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "x.SPEC_N")},
        label="supplier -> resource specifications (catalog equipment; OLT chassis and cards of topology.py)"))

    # --- dealers' sales agents --------------------------------------------------------------------
    agents = f"""{W}.W_SALES_AGENT a
JOIN {W}.W_SALES_AGENT_NAME n ON n.AGENT_N = a.AGENT_N
JOIN {W}.W_EXT_ORG d ON d.ORG_N = a.ORG_N"""
    full = "n.GIVEN1 || ' ' || n.FAMILY_MOTHER || ' ' || n.FAMILY_FATHER"
    person = sid("STAFF_PERSON", "100000 + a.AGENT_N")
    s.append(Entity(
        "INDIVIDUAL", agents, person,
        {"PARTY.VALID_FOR_START_DATE_TIME": "a.START_DATE::TIMESTAMP_NTZ",
         "GENDER": "IFF(a.GENDER = 'F', 'Feminino', 'Masculino')",
         "ALIVE_DURING": "TO_VARCHAR(a.BIRTH_DATE, 'YYYY-MM-DD') || '/'"},
        label="sales agents (people)"))
    s.append(Entity(
        "INDIVIDUAL_NAME", agents, sid("STAFF_PERSON_NAME", "100000 + a.AGENT_N"),
        {"INDIVIDUAL_ID": person, "PARTY_ID": person, "LANGUAGE_ID": sid("LANGUAGE", "1"),
         "GIVEN_NAMES": "n.GIVEN1", "FAMILY_NAMES": "n.FAMILY_MOTHER || ' ' || n.FAMILY_FATHER", "PREFERRED_GIVEN_NAME": "n.GIVEN1",
         "FORMATTED_NAME": full, "LEGAL_NAME": full, "FORM_OF_ADDRESS": "IFF(a.GENDER = 'F', 'Sra.', 'Sr.')",
         "PARTY_NAME.VALID_FOR_START_DATE_TIME": "a.START_DATE::TIMESTAMP_NTZ"},
        label="sales agent names"))
    s.append(Entity(
        "SALES_AGENT", agents, sid("SALES_AGENT", "a.AGENT_N"),
        {"PARTY_ID": person, "ORGANIZATION_ID": sid("EXT_ORG", "a.ORG_N"),
         "PARTY_ROLE_SPECIFICATION_ID": sid("PARTNER_ROLE_SPEC", "11"), "ENTITY_SPECIFICATION_ID": sid("PARTNER_ROLE_SPEC", "11"),
         "PARTY_ROLE.STATUS": "IFF(a.END_DATE IS NULL, 'Ativo', 'Cessado')",
         "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "a.START_DATE::TIMESTAMP_NTZ",
         "PARTY_ROLE.VALID_FOR_END_DATE_TIME": "a.END_DATE::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'VEN' || LPAD(a.AGENT_N::VARCHAR, 5, '0')",
         "ROOT_ENTITY.NAME": "IFF(a.GENDER = 'F', 'Vendedora', 'Vendedor') || ' - ' || d.NAME",
         "ROOT_ENTITY.DESCRIPTION": "IFF(a.KIND = 'AGENTE', 'Venda em loja de agente autorizado', 'Venda porta a porta') || ' | ' || d.LEGAL_NAME"},
        label="sales agents (role; ORGANIZATION_ID = the dealer that employs them)"))

    # --- business partner accounts ------------------------------------------------------------------
    s.append(Entity("PAYMENT_METHOD", "(SELECT 1 AS N) x", sid("PARTNER_PM", "1"),
                    {"NAME": "'Transferência bancária'", "ID": "'TRF-PARCEIROS'",
                     "DESCRIPTION": "'Liquidação de saldos com operadores, agentes e outros parceiros por transferência bancária'",
                     "PAYMENT_METHOD_SPECIFICATION_ID": sid("PM_SPEC", pm_spec_k("'TRANSFERENCIA'"))},
                    label="payment method of partner settlements"))
    s.append(Entity(
        "BUSINESS_PARTNER_ACCOUNT", ORGS, sid("BP_ACCOUNT", "o.ORG_N"),
        {"ACCOUNT.ID": "'CP' || LPAD(o.ORG_N::VARCHAR, 8, '0')", "ACCOUNT.NAME": "o.NAME", "ACCOUNT.STATUS": "'Ativa'",
         "ACCOUNT.TYPE": "CASE o.ORG_KIND WHEN 'OPERADOR_ROAMING' THEN 'Conta de parceiro de roaming' "
                         "WHEN 'OPERADOR_NACIONAL' THEN 'Conta de interligação' ELSE 'Conta de comissões de agência' END",
         "PAYMENT_METHOD_ID": sid("PARTNER_PM", "1"), "SERVICE_PROVIDER_ID": sid("SERVICE_PROVIDER", "1")},
        where="o.IS_PARTNER", label="business partner accounts (roaming partners, national operators, dealers)"))
    s.append(Link("PARTY_ROLE_POSSESES_BP_ACCOUNT", ORGS,
                  {"PARTY_ROLE_ID": sid("PARTNER_ROLE", "o.ORG_N"), "PARTY_ACCOUNT_ID": sid("BP_ACCOUNT", "o.ORG_N")},
                  where="o.IS_PARTNER", label="partner role -> business partner account"))

    # --- agreements ------------------------------------------------------------------------------------
    for leaf, kinds in (("LEGALY_BINDING_AGREEMENT_SPECIFICATION", (1, 2, 3)), ("FRAMEWORK_AGREEMENT_SPECIFICATION", (4, 5))):
        s.append(Entity(
            leaf, vals(AGR_COLS, [r for r in AGR_SPECS if r[0] in kinds]), sid("PARTNER_AGR_SPEC", "v.SPEC_N"),
            {"STATUS": "'Ativo'", "ROOT_ENTITY.ID": "'ACP-' || v.CODE", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCRIPTION"},
            label="partner agreement specifications"))
    doc = "g.PREFIX || '-' || YEAR(o.SINCE_DATE) || '/' || LPAD(o.ORG_N::VARCHAR, 4, '0')"
    agreement = {
        "AGREEMENT_SPECIFICATION_ID": sid("PARTNER_AGR_SPEC", "g.SPEC_N"),
        "LEGALY_BINDING_AGREEMENT_SPECIFICATION_ID": sid("PARTNER_AGR_SPEC", "g.SPEC_N"),
        "ENTITY_SPECIFICATION_ID": sid("PARTNER_AGR_SPEC", "g.SPEC_N"),
        "DOCUMENT_NUMBER": doc, "AGREEMENT.STATUS": "'Em vigor'", "AGREEMENT.TYPE": "g.TYPE_NAME", "STATEMENT_OF_INTENT": INTENT,
        "AGREEMENT.VALID_FOR_START_DATE_TIME": "o.SINCE_DATE::TIMESTAMP_NTZ",
        "BUSINESS_INTERACTION.ID": doc, "BUSINESS_INTERACTION.START_DATE": "o.SINCE_DATE::TIMESTAMP_NTZ",
        "BUSINESS_INTERACTION.STATUS": "'Ativo'", "BUSINESS_INTERACTION.DESCRIPTION": "o.AGREEMENT_NAME",
        "ROOT_ENTITY.NAME": "o.AGREEMENT_NAME", "ROOT_ENTITY.DESCRIPTION": "o.SCOPE"}
    s.append(Entity("PARTY_REVENUE_SHARING_AGREEMENT", AGREEMENTS, sid("PARTNER_AGREEMENT", "o.ORG_N"), agreement,
                    where="g.SPEC_N <= 3", label="roaming, interconnect and agency agreements (settled on revenue)"))
    s.append(Entity("FRAMEWORK_AGREEMENT", AGREEMENTS, sid("PARTNER_AGREEMENT", "o.ORG_N"),
                    dict(agreement, FRAMEWORK_AGREEMENT_SPECIFICATION_ID=sid("PARTNER_AGR_SPEC", "g.SPEC_N")),
                    where="g.SPEC_N >= 4", label="supply and service framework agreements"))
    s.append(Entity(
        "PARTY_REV_SHARE_TERM_OR_CONDITION", AGREEMENTS, sid("PARTNER_AGR_TERM", "o.ORG_N"),
        {"AGGREGATE_SHARED_REVENUE": "TRUE", "REVENUE_SHARE_TIME_PERIOD": "'Mensal'",
         "REVENUE_SHARE_PROVIDED_USING": "CASE g.SPEC_N WHEN 1 THEN 'Ficheiros TAP trocados através da clearing house' "
                                         "WHEN 2 THEN 'Registos de tráfego de interligação' ELSE 'Encomendas concluídas e cessações de clientes' END",
         "PARTY_REVENUE_SHARING_AGREEMENT_ID": sid("PARTNER_AGREEMENT", "o.ORG_N"),
         "AGREEMENT_TERM_OR_CONDITION.DESCRIPTION": TERMS, "NUMBER": "'1'",
         "AGREEMENT_TERM_OR_CONDITION.VALID_FOR_START_DATE_TIME": "o.SINCE_DATE::TIMESTAMP_NTZ",
         "AGREEMENT_ID": sid("PARTNER_AGREEMENT", "o.ORG_N"), "LEGALY_BINDING_AGREEMENT_ID": sid("PARTNER_AGREEMENT", "o.ORG_N"),
         "ROOT_ENTITY.NAME": "IFF(g.SPEC_N = 3, 'Condições de comissionamento e liquidação', 'Condições de liquidação')"},
        where="g.SPEC_N <= 3", label="settlement terms of the revenue-sharing agreements"))
    # Parties to each agreement: the partner and SnowTelco, each in an agreement role.
    s.append(Entity(
        "AGREEMENT_ROLE", AGREEMENTS, sid("PARTNER_AGR_ROLE", "o.ORG_N"),
        {"AGREEMENT_ROLE.NAME": "g.ROLE_NAME", "PARTY_ID": sid("EXT_ORG", "o.ORG_N"), "ORGANIZATION_ID": sid("EXT_ORG", "o.ORG_N"),
         "PARTY_ROLE.STATUS": "'Ativo'", "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "o.SINCE_DATE::TIMESTAMP_NTZ",
         "ROOT_ENTITY.NAME": "g.ROLE_NAME || ' - ' || o.NAME"},
        label="partners as contracting parties"))
    s.append(Entity(
        "AGREEMENT_ROLE", f"(SELECT MIN(SINCE_DATE) AS D FROM {W}.W_EXT_ORG WHERE AGREEMENT_TYPE IS NOT NULL) x",
        sid("PARTNER_AGR_ROLE", "0"),
        {"AGREEMENT_ROLE.NAME": "'Operador contratante'", "PARTY_ID": sid("PROVIDER_PARTY", "1"), "ORGANIZATION_ID": sid("PROVIDER_PARTY", "1"),
         "PARTY_ROLE.STATUS": "'Ativo'", "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "x.D::TIMESTAMP_NTZ",
         "ROOT_ENTITY.NAME": "'Operador contratante - SnowTelco'"},
        label="SnowTelco as contracting party of its partner agreements"))
    for role, who in (("o.ORG_N", "partner"), ("0", "SnowTelco")):
        s.append(Link("AGREEMENT_INVOLVES", AGREEMENTS,
                      {"AGREEMENT_ID": sid("PARTNER_AGREEMENT", "o.ORG_N"), "AGREEMENT_ROLE_ID": sid("PARTNER_AGR_ROLE", role)},
                      label=f"partner agreement -> {who}"))

    # --- settlement specifications, characteristics and rates ---------------------------------------
    s.append(PRELUDE_SETTLEMENT)
    s.append(Link(
        "PARTY_SETTLEMENT_SPECIFICATION",
        f"""{vals(["N", "AGR", "SPEC_TYPE", "NAME", "DESCR"], SETTLEMENT_SPECS)}
JOIN (SELECT AGREEMENT_TYPE, MIN(SINCE_DATE) AS D FROM {W}.W_EXT_ORG GROUP BY 1) a ON a.AGREEMENT_TYPE = v.AGR""",
        {"PARTY_SETTLEMENT_SPECIFICATION_ID": sid("SETTLEMENT_SPEC", "v.N"), "NAME": "v.NAME", "DESCRIPTION": "v.DESCR",
         "SPEC_TYPE": "v.SPEC_TYPE", "VALID_FOR_START_DATE_TIME": "a.D::TIMESTAMP_NTZ"},
        label="settlement specifications (roaming, interconnect, commission statements)"))
    s.append(Link(
        "CHARACTERISTIC_SPECIFICATION", vals(CHAR_COLS, CHAR_SPECS),
        {"CHARACTERISTIC_SPECIFICATION_ID": sid("SETTLEMENT_CHAR_SPEC", "v.K"), "NAME": "v.NAME", "VALUE_TYPE": "v.VALUE_TYPE",
         "DESCRIPTION": "v.DESCR", "ID": "'CAR-L' || v.K", "MIN_CARDINALITY": "0", "MAX_CARDINALITY": "1", "EXTENSIBLE": "FALSE"},
        label="settlement and rated-line characteristic specifications"))
    use = {"MIN_CARDINALITY": "1", "MAX_CARDINALITY": "1", "CAN_BE_OVER_RIDDEN": "FALSE", "EXTENSIBLE": "FALSE", "IS_PACKAGE": "FALSE",
           "NAME": "c.NAME", "CHARACTERISTIC_SPECIFICATION2_ID": sid("SETTLEMENT_CHAR_SPEC", "c.K")}
    settlement_uses = f"""{vals(["SPEC_N", "K"], SETTLEMENT_USES)}
JOIN (SELECT * FROM {vals(CHAR_COLS, CHAR_SPECS)}) c ON c.K = v.K"""
    s.append(Link("ENTITY_SPEC_CHAR_USE", settlement_uses,
                  dict(use, ENTITY_SPEC_CHAR_USE_ID=sid("SETTLEMENT_CHAR_USE", "v.SPEC_N * 100 + v.K")),
                  label="characteristics used by the settlement specifications"))
    s.append(Link("PARTY_SETTLEMENT_SPECIFICATION_DECLARES", settlement_uses,
                  {"PARTY_SETTLEMENT_SPECIFICATION_ID": sid("SETTLEMENT_SPEC", "v.SPEC_N"),
                   "ENTITY_SPEC_CHAR_USE_ID": sid("SETTLEMENT_CHAR_USE", "v.SPEC_N * 100 + v.K")},
                  label="settlement specification -> characteristic use"))
    s.append(Entity(
        "APPLIED_PARTY_BILLING_RATE_SPEC", f"{W}.L_PARTNERS_RATE r", sid("PARTNER_RATE_SPEC", "r.RATE_N"),
        {"STATUS": "IFF(r.VALID_TO IS NULL OR r.VALID_TO >= '<% end_date %>', 'Em vigor', 'Expirado')",
         "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "r.VALID_FROM::TIMESTAMP_NTZ",
         "ENTITY_SPECIFICATION.VALID_FOR_END_DATE_TIME": "r.VALID_TO::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "r.RATE_CODE || COALESCE('-' || TO_VARCHAR(r.VALID_FROM, 'YYYYMMDD'), '-' || r.SERVICE, '')",
         "ROOT_ENTITY.NAME": "r.NAME", "ROOT_ENTITY.DESCRIPTION": "r.BASIS"},
        label="rate specifications: EU roaming caps and Eurorates by period, negotiated IOTs, commission tables"))
    # Rated lines describe volume, unit, unit rate and (when regulated) the cap, as uses of their rate spec.
    s.append(Link(
        "ENTITY_SPEC_CHAR_USE",
        f"""{W}.L_PARTNERS_RATE r JOIN (SELECT * FROM {vals(CHAR_COLS, CHAR_SPECS)}) c
  ON c.K BETWEEN 6 AND 9 AND r.RATE_N < 200 AND (c.K < 9 OR r.RATE_CODE <> 'IOT_NEGOCIADO')""",
        dict(use, ENTITY_SPEC_CHAR_USE_ID=sid("SETTLEMENT_CHAR_USE", "10000 + r.RATE_N * 100 + c.K"),
             ENTITY_SPECIFICATION_ID=sid("PARTNER_RATE_SPEC", "r.RATE_N")),
        label="characteristics used by the usage rate specifications"))

    # --- settlements -----------------------------------------------------------------------------------
    s.append(Link(
        "PARTY_SETTLEMENT", SETTLEMENTS,
        {"PARTY_SETTLEMENT_ID": sid("SETTLEMENT", "s.SK"), "AMOUNT": "s.AMOUNT", "AMOUNT_CURRENCY": "'EUR'",
         "SETTLEMENT_DATE": "s.INVOICE_DATE::TIMESTAMP_NTZ", "SETTLEMENT_NUMBER": "s.NUMBER",
         "PARTY_ACCOUNT_ID": sid("BP_ACCOUNT", "s.ORG_N"), "AGREEMENT_ID": sid("PARTNER_AGREEMENT", "s.ORG_N"),
         "PARTY_SETTLEMENT_SPECIFICATION_ID": sid("SETTLEMENT_SPEC", "s.SPEC_N")},
        label="monthly settlements: roaming, interconnect and dealer commission statements (net, SnowTelco's view)"))
    s.append(Link(
        "PARTY_SETTLEMENT_ROLE", f"{SETTLEMENTS} CROSS JOIN (SELECT 1 AS K UNION ALL SELECT 2) k",
        {"PARTY_SETTLEMENT_ROLE_ID": sid("SETTLEMENT_ROLE", "s.SK * 10 + k.K"),
         "PARTY_SETTLEMENT_ROLE_TYPE": "IFF(k.K = 1, 'Responsável pelo pagamento', 'Beneficiário do pagamento')",
         "PARTY_ROLE_ID": f"IFF((k.K = 1) = (s.AMOUNT >= 0), {sid('PARTNER_ROLE', 's.ORG_N')}, {sid('SERVICE_PROVIDER', '1')})",
         "PARTY_SETTLEMENT_ID": sid("SETTLEMENT", "s.SK")},
        label="who pays the net balance and who receives it"))

    # --- settlement lines: what the partner is liable for (charges) and what it is owed (credits) ---
    apbr = {"APPLIED_PARTY_BILLING_RATE.DATE": "l.INVOICE_DATE::TIMESTAMP_NTZ", "APPLIED_PARTY_BILLING_RATE.DESCRIPTION": "l.DESCRIPTION",
            "QUANTITY": "l.QUANTITY", "QUANTITY_CURRENCY": "'EUR'", "PARTY_SETTLEMENT_ID": sid("SETTLEMENT", "l.SK"),
            "APPLIED_PARTY_BILLING_RATE_SPEC_ID": sid("PARTNER_RATE_SPEC", "l.RATE_N")}
    for leaf, cls, label in (
            ("APPLIED_PARTY_BILLING_PRODUCT_USAGE_RATE", "USO", "rated traffic SnowTelco charges the partner (receivable)"),
            ("APPLIED_PARTY_BILLING_CREDIT", "CREDITO", "traffic the partner charges SnowTelco and dealer commissions (payable, negative)"),
            ("APPLIED_PARTY_BILLING_CHARGE", "DEBITO", "commission clawbacks charged back to the dealer")):
        s.append(Entity(leaf, LINES, sid("SETTLEMENT_RATE", "l.LK"), apbr, where=f"l.LINE_CLASS = '{cls}'", label=label))
    tax = {k: v for k, v in apbr.items() if k != "APPLIED_PARTY_BILLING_RATE_SPEC_ID"}
    s.append(Entity(
        "APPLIED_PARTY_BILLING_TAX_RATE", LINES, sid("SETTLEMENT_RATE", "l.LK"),
        dict(tax, TAX_DEFINITION_ID=sid("TAX_DEFINITION", "l.TAX_N"),
             **{"APPLIED_PARTY_BILLING_TAX_RATE.APPLIED_PARTY_BILLING_RATE_ID": sid("SETTLEMENT_RATE", "l.TAXED_LK")}),
        where="l.LINE_CLASS = 'IVA'", label="VAT on the dealers' commission statements"))
    s.append(Link(
        "CHARACTERISTIC_VALUE", f"{W}.L_PARTNERS_SETTLEMENT s JOIN (SELECT column1 AS K FROM VALUES (1), (2), (3), (4), (5)) k ON k.K <= 3 OR s.SPEC_N = 3",
        {"CHARACTERISTIC_VALUE_ID": sid("SETTLEMENT_CHAR", "s.SK * 10 + k.K"),
         "VALUE": "CASE k.K WHEN 1 THEN TO_VARCHAR(s.MONTH_START, 'YYYY-MM') WHEN 2 THEN TO_VARCHAR(s.DUE_DATE, 'YYYY-MM-DD') "
                  "WHEN 3 THEN s.STATUS WHEN 4 THEN s.N_SALES::VARCHAR ELSE s.N_CLAWBACKS::VARCHAR END",
         "VALID_FOR_START_DATE_TIME": "CASE WHEN k.K <> 3 THEN s.INVOICE_DATE WHEN s.PAID_DATE IS NOT NULL THEN s.PAID_DATE "
                                      "WHEN s.STATUS = 'Em atraso' THEN DATEADD(day, 1, s.DUE_DATE) ELSE s.INVOICE_DATE END::TIMESTAMP_NTZ",
         "PARTY_SETTLEMENT_ID": sid("SETTLEMENT", "s.SK"), "CHARACTERISTIC_SPECIFICATION_ID": sid("SETTLEMENT_CHAR_SPEC", "k.K"),
         "ENTITY_SPEC_CHAR_USE_ID": sid("SETTLEMENT_CHAR_USE", "s.SPEC_N * 100 + k.K")},
        label="settlement characteristics: period, due date, status (sales and clawbacks for statements)"))
    s.append(Link(
        "CHARACTERISTIC_VALUE", f"{LINES} JOIN (SELECT column1 AS K FROM VALUES (6), (7), (8), (9)) k "
                                "ON l.VOLUME IS NOT NULL AND (k.K < 9 OR l.CAP_EUR IS NOT NULL)",
        {"CHARACTERISTIC_VALUE_ID": sid("SETTLEMENT_CHAR", "1000000000 + l.LK * 10 + k.K"),
         "VALUE": f"CASE k.K WHEN 6 THEN {num('l.VOLUME', 3)} WHEN 7 THEN l.UNIT WHEN 8 THEN {num('l.RATE_EUR')} ELSE {num('l.CAP_EUR')} END",
         "VALID_FOR_START_DATE_TIME": "l.INVOICE_DATE::TIMESTAMP_NTZ", "APPLIED_PARTY_BILLING_RATE_ID": sid("SETTLEMENT_RATE", "l.LK"),
         "CHARACTERISTIC_SPECIFICATION_ID": sid("SETTLEMENT_CHAR_SPEC", "k.K"),
         "ENTITY_SPEC_CHAR_USE_ID": sid("SETTLEMENT_CHAR_USE", "10000 + l.RATE_N * 100 + k.K")},
        label="rated-line characteristics: volume, unit, unit rate, regulated cap"))

    # --- payments of the net balances -------------------------------------------------------------------
    paid = "s.PAID_DATE IS NOT NULL AND s.AMOUNT <> 0"
    s.append(Entity(
        "BUSINESS_PARTNER_PAYMENT", SETTLEMENTS, sid("PARTNER_PAYMENT", "s.SK"),
        {"BUSINESS_PARTNER_PAYMENT.PAYMENT_METHOD_ID": sid("PARTNER_PM", "1"), "PARTY_PAYMENT.PAYMENT_METHOD_ID": sid("PARTNER_PM", "1"),
         "AMOUNT": "ABS(s.AMOUNT)", "AMOUNT_CURRENCY": "'EUR'", "REMAINING_AMOUNT": "0", "REMAINING_AMOUNT_CURRENCY": "'EUR'",
         "PARTY_PAYMENT.DATE": "s.PAID_DATE::TIMESTAMP_NTZ",
         "PARTY_PAYMENT.DESCRIPTION": "IFF(s.AMOUNT > 0, 'Recebimento de ', 'Pagamento a ') || s.PARTNER_NAME || ' - ' || s.LABEL || ' (' || s.NUMBER || ')'",
         "DIRECTION": "IFF(s.AMOUNT > 0, 'Recebimento', 'Pagamento')",
         "PARTY_PAYMENT.ID": "'TRF-' || TO_VARCHAR(s.PAID_DATE, 'YYYYMMDD') || '-' || LPAD(s.SK::VARCHAR, 7, '0')",
         "PARTY_PAYMENT.STATUS": "'Confirmado'",
         "PARTY_ROLE_ID": sid("PARTNER_ROLE", "s.ORG_N"), "PARTY_ROLE_ID_2": sid("SERVICE_PROVIDER", "1")},
        where=paid, label="settlement payments by bank transfer (received or paid)"))
    s.append(Link("PARTY_SETTLEMENT_PAYMENT", SETTLEMENTS,
                  {"PARTY_SETTLEMENT_PAYMENT_ID": sid("PARTNER_PAYMENT", "s.SK"), "PARTY_SETTLEMENT_ID": sid("SETTLEMENT", "s.SK")},
                  where=paid, label="payment applied to its settlement (same ID as the payment)"))
    for table, sign, label in (("BP_PAYMENT_RECEIVED_FROM_BP_ACC", ">", "payments received from partner accounts"),
                               ("BP_PAYMENT_MADE_TO_BP_ACC", "<", "payments made to partner accounts")):
        s.append(Link(table, SETTLEMENTS,
                      {"PARTY_PAYMENT_ID": sid("PARTNER_PAYMENT", "s.SK"), "PARTY_ACCOUNT_ID": sid("BP_ACCOUNT", "s.ORG_N")},
                      where=f"{paid} AND s.AMOUNT {sign} 0", label=label))

    # --- sales commissions ---------------------------------------------------------------------------------
    s.append(Entity(
        "SALES_COMMISSION_RULE", "(SELECT 1 AS N) x", sid("COMMISSION_RULE", "1"),
        {"HAS_SUB_RULES": "FALSE", "IS_MANDATORY_EVALUATION": "TRUE", "USAGE": "'Comissionamento de agentes e de venda porta a porta'",
         "KEY_WORDS": "'estorno; comissão; cessação antecipada'", "ROOT_ENTITY.ID": "'REGRA-ESTORNO'",
         "ROOT_ENTITY.NAME": "'Estorno de comissão por cessação nos primeiros 180 dias'",
         "ROOT_ENTITY.DESCRIPTION": "'Evento: cessação do contrato pelo cliente. Condição: até 180 dias após a ativação. "
                                    "Ação: estornar 100% da comissão até 90 dias e 50% entre 91 e 180 dias.'"},
        label="clawback rule (policy rule of every commission specification)"))
    types = vals(["N", "NAME", "DESCR"], [(1, "Comissão de angariação", "Comissões por venda concluída"),
                                          (2, "Estorno", "Devolução de comissões por cessação antecipada do cliente")])
    s.append(Entity("SALES_COMMISSION_SPECIFICATION_TYPE", types, sid("COMMISSION_SPEC_TYPE", "v.N"),
                    {"NAME": "v.NAME", "DESCRIPTION": "v.DESCR"}, label="commission specification types"))
    plans = vals(PLAN_COLS, PLANS)
    s.append(Entity(
        "SALES_COMMISSION_SPECIFICATION", plans, sid("COMMISSION_SPEC", "v.SPEC_N"),
        {"FORMULA": "v.FORMULA", "SALES_COMMISSION_SPECIFICATION.VALUE": "v.VALUE",
         "SALES_COMMISSION_POLICY_RULE_ID": sid("COMMISSION_RULE", "1"), "STATUS": "'Ativo'",
         "ROOT_ENTITY.ID": "v.PLAN_CODE", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.FORMULA"},
        label="commission plans and the clawback"))
    s.append(Link("SALES_COM_SPEC_TYPE_CATEGORIZES", plans,
                  {"SALES_COMMISSION_SPECIFICATION_ID": sid("COMMISSION_SPEC", "v.SPEC_N"),
                   "SALES_COMMISSION_SPECIFICATION_TYPE_ID": sid("COMMISSION_SPEC_TYPE", "IFF(v.SPEC_N = 6, 2, 1)")},
                  label="commission specification -> type"))
    s.append(Link("SALES_COM_SPEC_APPLICABLE_FOR", f"{plans} CROSS JOIN (SELECT column1 AS R FROM VALUES (4), (5), (11)) r",
                  {"PARTY_ROLE_SPECIFICATION_ID": sid("PARTNER_ROLE_SPEC", "r.R"), "SALES_COMMISSION_SPECIFICATION_ID": sid("COMMISSION_SPEC", "v.SPEC_N")},
                  label="commission plans apply to authorised agents, door-to-door firms and their sales agents"))
    s.append(Entity(
        "SALES_COMMISSION", COMMISSIONS, sid("COMMISSION", "m.CK"),
        {"SALES_COMMISSION.VALUE": "TO_VARCHAR(m.VALUE_EUR, 'FM999990.00') || ' EUR'",
         "SALES_COMMISSION_SPECIFICATION_ID": sid("COMMISSION_SPEC", "m.SPEC_N"), "ENTITY_SPECIFICATION_ID": sid("COMMISSION_SPEC", "m.SPEC_N"),
         "ROOT_ENTITY.ID": "IFF(m.IS_CLAWBACK, 'EST', 'COM') || LPAD(m.COMMISSION_N::VARCHAR, 9, '0')",
         "ROOT_ENTITY.NAME": "IFF(m.IS_CLAWBACK, 'Estorno de comissão', m.PLAN_NAME)", "ROOT_ENTITY.DESCRIPTION": COMMISSION_DESCR},
        label="commissions per completed dealer order, and clawbacks (negative) when the customer leaves within 180 days"))
    for role, who in ((sid("SALES_AGENT", "m.AGENT_N"), "sales agent who sold"), (sid("PARTNER_ROLE", "m.ORG_N"), "dealer that is paid")):
        s.append(Link("SALES_COMMISSION_APPLIED_TO", COMMISSIONS, {"PARTY_ROLE_ID": role, "SALES_COMMISSION_ID": sid("COMMISSION", "m.CK")},
                      label=f"commission -> {who}"))
    s.append(Link("SALES_COM_APPLIED_ACCORDING_TO_CPO", COMMISSIONS,
                  {"CUSTOMER_PRODUCT_ORDER_ID": sid("ORDER", "m.ORDER_N"), "SALES_COMMISSION_ID": sid("COMMISSION", "m.CK")},
                  label="commission -> customer order (orders.py)"))
    # The sales agent who took each dealer order (orders.py links the customer to the same orders).
    s.append(Link("PARTY_ROLE_INVOLVED_IN_CUSTOMER_PRODUCT_ORDER", f"{W}.W_ORDER_SALE o",
                  {"CUSTOMER_PRODUCT_ORDER_ID": sid("ORDER", "o.ORDER_N"), "PARTY_ROLE2_ID": sid("SALES_AGENT", "o.AGENT_N")},
                  label="dealer order -> sales agent"))
    s += contractor_invoices()
    return s


# --- field contractors' monthly invoices (02_world_86 W_CONTRACTOR_INVOICE) -------------------------------
# One invoice per contractor and month, issued on the fifth working day of the next month (est., as the
# contact-centre outsourcer's), with VAT at 23% (a service to SnowTelco, established in Lisbon) and paid by
# transfer at 30 days; its lines are the installs and repairs completed and the visits that failed for a
# reason not the contractor's own, at the contract prices. Settlements 3000000 + contractor * 1000 + month,
# lines 32000000 + line, VAT 34000000 + settlement, rates 400 + contractor * 10 + kind of visit.
CONTRACTOR_ORG = "200 + b.CONTRACTOR_N"   # W_EXT_ORG.ORG_N of a contractor (02_world_89)
CONTRACTOR_SERVICES = [(1, "INSTALACAO", "Instalação concluída", "INSTALL_EUR"), (2, "REPARACAO", "Reparação concluída", "REPAIR_EUR"),
                       (3, "DESLOCACAO", "Deslocação sem sucesso (motivo alheio ao prestador)", "CALLOUT_EUR")]
PRELUDE_CONTRACTOR = f"""
CREATE OR REPLACE TABLE {W}.L_PARTNERS_CONTRACTOR_BILL AS
WITH m AS (
  SELECT CONTRACTOR_N, MONTH_START, SUM(AMOUNT_NET) AS NET, SUM(VISITS) AS VISITS FROM {W}.W_CONTRACTOR_INVOICE GROUP BY 1, 2
), d AS (
  SELECT x.MONTH_START, c.D FROM {W}.W_CAL c JOIN (SELECT DISTINCT DATEADD(month, 1, MONTH_START) AS MONTH_START FROM m) x
    ON DATE_TRUNC(month, c.D) = x.MONTH_START AND c.IS_OFFICE_DAY
  QUALIFY ROW_NUMBER() OVER (PARTITION BY x.MONTH_START ORDER BY c.D) = 5
)
SELECT 3000000 + m.CONTRACTOR_N * 1000 + DATEDIFF(month, '2024-01-01', m.MONTH_START) AS SK, m.CONTRACTOR_N, m.MONTH_START,
       m.NET::NUMBER(18, 2) AS NET, ROUND(m.NET * 0.23, 2)::NUMBER(18, 2) AS VAT, m.VISITS, d.D AS INVOICE_DATE,
       DATEADD(day, 30, d.D) AS DUE_DATE, IFF(DATEADD(day, 30, d.D) <= '<% end_date %>'::DATE, DATEADD(day, 30, d.D), NULL) AS PAID_DATE,
       'FT PST' || LPAD(m.CONTRACTOR_N::VARCHAR, 2, '0') || ' ' || YEAR(d.D) || '/' || LPAD(MONTH(m.MONTH_START)::VARCHAR, 3, '0') AS NUMBER
FROM m JOIN d ON d.MONTH_START = DATEADD(month, 1, m.MONTH_START)
-- from the first month of the data, as the other partners' settlements (the visits of late September
-- 2024 are the work in flight when the data begins; their invoice falls before it)
WHERE d.D <= '<% end_date %>'::DATE AND m.MONTH_START >= '<% start_date %>'::DATE;
CREATE OR REPLACE TABLE {W}.L_PARTNERS_CONTRACTOR_RATE AS
SELECT 400 + c.CONTRACTOR_N * 10 + v.K AS RATE_N, c.CONTRACTOR_N, c.NAME AS CONTRACTOR_NAME, v.K, v.SERVICE, v.NAME,
       CASE v.K WHEN 1 THEN c.INSTALL_EUR WHEN 2 THEN c.REPAIR_EUR ELSE c.CALLOUT_EUR END AS EUR_VISIT
FROM {W}.W_CONTRACTOR c CROSS JOIN (SELECT * FROM {vals(["K", "SERVICE", "NAME", "COL"], CONTRACTOR_SERVICES)}) v;
"""


def contractor_invoices() -> list:
    s: list = [PRELUDE_CONTRACTOR]
    s.append(Link("PARTY_SETTLEMENT_SPECIFICATION", f"(SELECT MIN(SINCE_DATE) AS SINCE_DATE FROM {W}.W_EXT_ORG WHERE ORG_KIND = 'INSTALADOR') o",
                  {"PARTY_SETTLEMENT_SPECIFICATION_ID": sid("SETTLEMENT_SPEC", "5"),
                   "NAME": "'Fatura mensal de serviços técnicos de instalação e reparação'",
                   "DESCRIPTION": "'Instalações e reparações concluídas e deslocações sem sucesso por motivo alheio ao prestador, ao preço do contrato, "
                                  "acrescidas de IVA e pagas a 30 dias; visitas falhadas por falta de material não são faturadas'",
                   "SPEC_TYPE": "'Fatura de fornecedor'", "VALID_FOR_START_DATE_TIME": "o.SINCE_DATE::TIMESTAMP_NTZ"},
                  label="settlement specification of the field contractors' invoices"))
    rates = f"{W}.L_PARTNERS_CONTRACTOR_RATE r"
    s.append(Entity(
        "APPLIED_PARTY_BILLING_RATE_SPEC", rates, sid("PARTNER_RATE_SPEC", "r.RATE_N"),
        {"STATUS": "'Em vigor'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "'<% start_date %>'::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'PST-' || LPAD(r.CONTRACTOR_N::VARCHAR, 2, '0') || '-' || r.SERVICE",
         "ROOT_ENTITY.NAME": "r.NAME || ': ' || TO_VARCHAR(r.EUR_VISIT, 'FM990.00') || ' EUR por visita'",
         "ROOT_ENTITY.DESCRIPTION": "'Preço do contrato de prestação de serviços com ' || r.CONTRACTOR_NAME"},
        label="field contractors' prices per visit"))
    bills = f"{W}.L_PARTNERS_CONTRACTOR_BILL b"
    s.append(Entity(
        "BUSINESS_PARTNER_ACCOUNT", f"(SELECT DISTINCT CONTRACTOR_N FROM {W}.L_PARTNERS_CONTRACTOR_BILL) b JOIN {W}.W_EXT_ORG o ON o.ORG_N = {CONTRACTOR_ORG}",
        sid("BP_ACCOUNT", "o.ORG_N"),
        {"ACCOUNT.ID": "'CP' || LPAD(o.ORG_N::VARCHAR, 8, '0')", "ACCOUNT.NAME": "o.NAME", "ACCOUNT.STATUS": "'Ativa'",
         "ACCOUNT.TYPE": "'Conta de fornecedor'", "PAYMENT_METHOD_ID": sid("PARTNER_PM", "1"), "SERVICE_PROVIDER_ID": sid("SERVICE_PROVIDER", "1")},
        label="supplier accounts of the field contractors"))
    s.append(Link("PARTY_ROLE_POSSESES_BP_ACCOUNT", f"(SELECT DISTINCT CONTRACTOR_N FROM {W}.L_PARTNERS_CONTRACTOR_BILL) b",
                  {"PARTY_ROLE_ID": sid("SUPPLIER_ROLE", CONTRACTOR_ORG), "PARTY_ACCOUNT_ID": sid("BP_ACCOUNT", CONTRACTOR_ORG)},
                  label="contractor (supplier role) -> its account"))
    s.append(Link(
        "PARTY_SETTLEMENT", bills,
        {"PARTY_SETTLEMENT_ID": sid("SETTLEMENT", "b.SK"), "AMOUNT": "-(b.NET + b.VAT)", "AMOUNT_CURRENCY": "'EUR'",
         "SETTLEMENT_DATE": "b.INVOICE_DATE::TIMESTAMP_NTZ", "SETTLEMENT_NUMBER": "b.NUMBER",
         "PARTY_ACCOUNT_ID": sid("BP_ACCOUNT", CONTRACTOR_ORG), "AGREEMENT_ID": sid("PARTNER_AGREEMENT", CONTRACTOR_ORG),
         "PARTY_SETTLEMENT_SPECIFICATION_ID": sid("SETTLEMENT_SPEC", "5")},
        label="field contractors' monthly invoices (SnowTelco's view: negative, SnowTelco pays)"))
    s.append(Link(
        "PARTY_SETTLEMENT_ROLE", f"{bills} CROSS JOIN (SELECT 1 AS K UNION ALL SELECT 2) k",
        {"PARTY_SETTLEMENT_ROLE_ID": sid("SETTLEMENT_ROLE", "b.SK * 10 + k.K"),
         "PARTY_SETTLEMENT_ROLE_TYPE": "IFF(k.K = 1, 'Responsável pelo pagamento', 'Beneficiário do pagamento')",
         "PARTY_ROLE_ID": f"IFF(k.K = 1, {sid('SERVICE_PROVIDER', '1')}, {sid('SUPPLIER_ROLE', CONTRACTOR_ORG)})",
         "PARTY_SETTLEMENT_ID": sid("SETTLEMENT", "b.SK")},
        label="who pays the invoice (SnowTelco) and who is paid (the contractor)"))
    lines = f"""(SELECT i.*, b.SK, b.INVOICE_DATE, 400 + i.CONTRACTOR_N * 10 + DECODE(i.SERVICE, 'INSTALACAO', 1, 'REPARACAO', 2, 3) AS RATE_N
 FROM {W}.W_CONTRACTOR_INVOICE i
 JOIN {W}.L_PARTNERS_CONTRACTOR_BILL b ON b.CONTRACTOR_N = i.CONTRACTOR_N AND b.MONTH_START = i.MONTH_START) l"""
    s.append(Entity(
        "APPLIED_PARTY_BILLING_CREDIT", lines, sid("SETTLEMENT_RATE", "32000000 + l.INVOICE_LINE_N"),
        {"APPLIED_PARTY_BILLING_RATE.DATE": "l.INVOICE_DATE::TIMESTAMP_NTZ",
         "APPLIED_PARTY_BILLING_RATE.DESCRIPTION": "DECODE(l.SERVICE, 'INSTALACAO', 'Instalações concluídas', 'REPARACAO', 'Reparações concluídas', "
                                                   "'Deslocações sem sucesso') || ' - ' || TO_VARCHAR(l.MONTH_START, 'YYYY-MM') || ' (' || l.VISITS "
                                                   "|| ' x ' || TO_VARCHAR(l.EUR_VISIT, 'FM990.00') || ' EUR)'",
         "QUANTITY": "-l.AMOUNT_NET", "QUANTITY_CURRENCY": "'EUR'", "PARTY_SETTLEMENT_ID": sid("SETTLEMENT", "l.SK"),
         "APPLIED_PARTY_BILLING_RATE_SPEC_ID": sid("PARTNER_RATE_SPEC", "l.RATE_N")},
        label="invoice lines: visits by kind (payable, negative)"))
    s.append(Entity(
        "APPLIED_PARTY_BILLING_TAX_RATE", f"{bills} JOIN {W}.L_VAT v ON v.REGION_TYPE = 'mainland' AND v.VAT_RATE = 0.23",
        sid("SETTLEMENT_RATE", "34000000 + b.SK"),
        {"APPLIED_PARTY_BILLING_RATE.DATE": "b.INVOICE_DATE::TIMESTAMP_NTZ",
         "APPLIED_PARTY_BILLING_RATE.DESCRIPTION": "'IVA 23% - ' || b.NUMBER", "QUANTITY": "-b.VAT", "QUANTITY_CURRENCY": "'EUR'",
         "PARTY_SETTLEMENT_ID": sid("SETTLEMENT", "b.SK"), "TAX_DEFINITION_ID": sid("TAX_DEFINITION", "v.TAX_N")},
        label="VAT on the field contractors' invoices"))
    paid = "b.PAID_DATE IS NOT NULL"
    s.append(Entity(
        "BUSINESS_PARTNER_PAYMENT", f"{bills} JOIN {W}.W_EXT_ORG o ON o.ORG_N = {CONTRACTOR_ORG}", sid("PARTNER_PAYMENT", "b.SK"),
        {"BUSINESS_PARTNER_PAYMENT.PAYMENT_METHOD_ID": sid("PARTNER_PM", "1"), "PARTY_PAYMENT.PAYMENT_METHOD_ID": sid("PARTNER_PM", "1"),
         "AMOUNT": "b.NET + b.VAT", "AMOUNT_CURRENCY": "'EUR'", "REMAINING_AMOUNT": "0", "REMAINING_AMOUNT_CURRENCY": "'EUR'",
         "PARTY_PAYMENT.DATE": "b.PAID_DATE::TIMESTAMP_NTZ",
         "PARTY_PAYMENT.DESCRIPTION": "'Pagamento a ' || o.NAME || ' - fatura ' || b.NUMBER",
         "DIRECTION": "'Pagamento'", "PARTY_PAYMENT.ID": "'TRF-' || TO_VARCHAR(b.PAID_DATE, 'YYYYMMDD') || '-' || LPAD(b.SK::VARCHAR, 7, '0')",
         "PARTY_PAYMENT.STATUS": "'Confirmado'",
         "PARTY_ROLE_ID": sid("SUPPLIER_ROLE", CONTRACTOR_ORG), "PARTY_ROLE_ID_2": sid("SERVICE_PROVIDER", "1")},
        where=paid, label="payments of the field contractors' invoices (bank transfer at 30 days)"))
    s.append(Link("PARTY_SETTLEMENT_PAYMENT", bills,
                  {"PARTY_SETTLEMENT_PAYMENT_ID": sid("PARTNER_PAYMENT", "b.SK"), "PARTY_SETTLEMENT_ID": sid("SETTLEMENT", "b.SK")},
                  where=paid, label="payment -> invoice it pays"))
    s.append(Link("BP_PAYMENT_MADE_TO_BP_ACC", bills,
                  {"PARTY_PAYMENT_ID": sid("PARTNER_PAYMENT", "b.SK"), "PARTY_ACCOUNT_ID": sid("BP_ACCOUNT", CONTRACTOR_ORG)},
                  where=paid, label="payment -> the contractor's account"))
    return s
