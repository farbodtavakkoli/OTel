"""Written complaints: the complaints book (electronic, or paper in the shops) and ANACOM's
complaint service. Each is a customer problem raised by the customer, typed as a written
complaint and filed under ANACOM's complaint subject, with the complainant and the regulator
that registers it, the tasks it sets (reply within 15 working days; for the paper book, send
the original sheet to ANACOM within 15 working days), the reply that closes it, and the
interaction it is about (fault ticket, technician work order, contested bill, cancellation
request or price-update letter)."""
from __future__ import annotations

from sidload import Entity, Link

from . import disputes  # noqa: F401  (registers BILL_INQUIRY, which complaints refer to)
from .ids import W, register, sid

register("complaints", {
    "COMPLAINT": 640, "COMPLAINT_ROLE": 641, "COMPLAINT_REGULATOR_ROLE": 642, "COMPLAINT_TASK": 643, "COMPLAINT_CLOSE": 644,
})

COMPLAINTS = f"""(SELECT k.*, c.IS_ORGANIZATION, a.ORG_N AS ANACOM_N,
        CASE k.CHANNEL WHEN 'LIVRO_ELETRONICO' THEN 'Livro de Reclamações Eletrónico'
                       WHEN 'LIVRO_PAPEL' THEN 'Livro de Reclamações em papel' ELSE 'Serviço de reclamações da ANACOM' END AS CHANNEL_PT,
        CASE k.CHANNEL WHEN 'LIVRO_ELETRONICO' THEN 'LRE' WHEN 'LIVRO_PAPEL' THEN 'LRF' ELSE 'ANACOM' END
          || '-' || YEAR(k.FILED_TS) || '-' || LPAD(k.COMPLAINT_N::VARCHAR, 7, '0') AS REF_ID,
        CASE k.SOURCE_KIND WHEN 'CONTESTACAO' THEN IFF(k.TOPIC_K = 14, 'fatura emitida depois de terminado o contrato', 'contestação de fatura')
                           WHEN 'TEMPESTADE' THEN 'serviço fixo ainda não reposto depois da tempestade'
                           WHEN 'AVARIA_REPETIDA' THEN 'avaria repetida em menos de 30 dias'
                           WHEN 'APAGAO' THEN 'falha do serviço no apagão de 28 de abril de 2025'
                           WHEN 'AVARIA_LONGA' THEN 'avaria por resolver há mais de três dias'
                           WHEN 'VISITA_FALHADA' THEN 'visita técnica que não se realizou'
                           WHEN 'INSTALACAO_LENTA' THEN 'atraso na instalação do serviço'
                           WHEN 'VENDA_PORTA_A_PORTA' THEN 'condições contratadas numa venda porta a porta'
                           WHEN 'ATUALIZACAO_PRECO' THEN 'atualização de preços'
                           WHEN 'CESSACAO' THEN 'processo de cessação do contrato'
                           WHEN 'ATENDIMENTO' THEN 'demora e repetição de contactos com o apoio ao cliente'
                           ELSE 'portabilidade do número' END AS SUBJECT_PT
 FROM {W}.W_COMPLAINT k
 JOIN {W}.W_CUSTOMER c ON c.CUST_N = k.CUST_N
 CROSS JOIN (SELECT MIN(ORG_N) AS ORG_N FROM {W}.W_EXT_ORG WHERE ORG_KIND = 'REGULADOR') a) k"""
REFERENCED = (f"CASE k.REF_KIND WHEN 'TICKET' THEN {sid('TICKET', 'k.REF_N')} WHEN 'INQUIRY' THEN {sid('BILL_INQUIRY', 'k.REF_N')} "
              f"WHEN 'WORK_ORDER' THEN {sid('WORK_ORDER', 'k.REF_N')} WHEN 'NOTIFICATION' THEN {sid('NOTIFICATION', 'k.REF_N')} "
              f"WHEN 'REQUEST' THEN {sid('REQUEST', 'k.REF_N')} END")
EUR = "REPLACE(TO_VARCHAR(k.DISPUTE_CREDIT, 'FM999990.00'), '.', ',') || ' € sem IVA'"
REPLY_PT = (f"CASE WHEN k.SOURCE_KIND = 'CONTESTACAO' THEN CASE WHEN k.DISPUTE_OUTCOME = 'PROCEDENTE' THEN 'Procedente: valor creditado (' || {EUR} || ')' "
            f"WHEN k.DISPUTE_OUTCOME = 'PARCIAL' THEN 'Parcialmente procedente: crédito de ' || {EUR} "
            f"WHEN k.DISPUTE_GOODWILL THEN 'Improcedente; bonificação comercial de ' || {EUR} "
            "ELSE 'Improcedente: valores faturados de acordo com o tarifário contratado' END "
            "WHEN k.SOURCE_KIND = 'TEMPESTADE' THEN 'Serviço reposto com a reconstrução da rede; crédito por indisponibilidade nos termos do art. 129.º da Lei 16/2022' "
            "WHEN k.SOURCE_KIND = 'APAGAO' THEN 'Falha geral de energia alheia à SnowTelco; serviço reposto com o regresso da energia' "
            "WHEN k.SOURCE_KIND = 'VISITA_FALHADA' THEN 'Visita reagendada com o cliente; o cliente foi informado do motivo da falha' "
            "WHEN k.SOURCE_KIND = 'INSTALACAO_LENTA' THEN 'Pedido de desculpas pelo atraso; o cliente foi informado da data prevista de instalação' "
            "WHEN k.SOURCE_KIND = 'VENDA_PORTA_A_PORTA' THEN 'Esclarecidas as condições contratadas e o direito de livre resolução (14 dias)' "
            "WHEN k.SOURCE_KIND = 'ATUALIZACAO_PRECO' THEN 'Esclarecida a atualização anual de preços prevista no contrato e a forma como foi comunicada' "
            "WHEN k.TOPIC_K IN (11, 13) THEN 'Avaria analisada e resolvida; o cliente foi informado das medidas tomadas' "
            "WHEN k.TOPIC_K = 12 THEN 'Esclarecidas as condições do contrato e os direitos do cliente' "
            "WHEN k.TOPIC_K = 14 THEN 'Esclarecido o processo de cessação e os valores finais do contrato' "
            "WHEN k.TOPIC_K = 15 THEN 'Esclarecido o pedido de portabilidade e as datas da mudança' "
            "ELSE 'Pedido de desculpas e esclarecimento do pedido do cliente' END")


def party_sid(alias: str) -> str:
    return f"IFF({alias}.IS_ORGANIZATION, {sid('ORG', alias + '.CUST_N')}, {sid('PERSON', alias + '.CUST_N')})"


def specs() -> list:
    s: list = []
    s.append(Entity(
        "CUSTOMER_PROBLEM", COMPLAINTS, sid("COMPLAINT", "k.COMPLAINT_N"),
        {"CUSTOMER_PROBLEM.SEVERITY": "IFF(k.TOPIC_K IN (11, 13), 'Alta', 'Média')",
         "CUSTOMER_PROBLEM_DESCRIPTION_ID": sid("KNOWN_PROBLEM", "k.TOPIC_K"),
         "BUSINESS_INTERACTION.ID": "k.REF_ID", "START_DATE": "k.FILED_TS", "END_DATE": "k.REPLIED_TS",
         "BUSINESS_INTERACTION.STATUS": "IFF(k.REPLIED_TS IS NULL, 'Em análise', 'Respondida')",
         "BUSINESS_INTERACTION.DESCRIPTION": "'Reclamação escrita (' || k.CHANNEL_PT || ') - ' || LOWER(k.TOPIC) || ': ' || k.SUBJECT_PT",
         "BUSINESS_INTERACTION_TYPE_ID": sid("BI_TYPE", "3")},
        label="written complaints (complaints book, ANACOM)"))
    s.append(Entity(
        "PARTY_INTERACTION_ROLE", COMPLAINTS, sid("COMPLAINT_ROLE", "k.COMPLAINT_N"),
        {"BUSINESS_INTERACTION_ROLE.NAME": "'Reclamante'", "BUSINESS_INTERACTION_ID": sid("COMPLAINT", "k.COMPLAINT_N"),
         "PARTY_ID": party_sid("k"), "PARTY_ROLE_ID": sid("CUSTOMER", "k.CUST_N")},
        label="written complaint -> complainant"))
    s.append(Entity(
        "PARTY_INTERACTION_ROLE", COMPLAINTS, sid("COMPLAINT_REGULATOR_ROLE", "k.COMPLAINT_N"),
        {"BUSINESS_INTERACTION_ROLE.NAME": "'Entidade reguladora'", "BUSINESS_INTERACTION_ID": sid("COMPLAINT", "k.COMPLAINT_N"),
         "PARTY_ID": sid("EXT_ORG", "k.ANACOM_N"), "PARTY_ROLE_ID": sid("REGULATOR_ROLE", "k.ANACOM_N")},
        label="written complaint -> ANACOM"))
    snap = "DATEADD(day, 1, '<% end_date %>'::DATE)"
    s.append(Link(
        "CUSTOMER_PROBLEM_TASK", COMPLAINTS,
        {"CUSTOMER_PROBLEM_TASK_ID": sid("COMPLAINT_TASK", "k.COMPLAINT_N * 10 + 1"), "ID": "'RESP-' || k.REF_ID",
         "CREATION_DATE": "k.FILED_TS", "DUE_DATE": "DATEADD(second, 86399, k.REPLY_DUE::TIMESTAMP_NTZ)",
         "STATUS": f"CASE WHEN k.REPLIED_TS::DATE <= k.REPLY_DUE THEN 'Concluída' WHEN k.REPLIED_TS IS NOT NULL THEN 'Concluída fora do prazo' "
                   f"WHEN k.REPLY_DUE < {snap} THEN 'Em atraso' ELSE 'Em curso' END",
         "CUSTOMER_PROBLEM_ID": sid("COMPLAINT", "k.COMPLAINT_N")},
        label="written complaint -> reply task (15 working days)"))
    s.append(Link(
        "CUSTOMER_PROBLEM_TASK", COMPLAINTS,
        {"CUSTOMER_PROBLEM_TASK_ID": sid("COMPLAINT_TASK", "k.COMPLAINT_N * 10 + 2"), "ID": "'ORIG-' || k.REF_ID",
         "CREATION_DATE": "k.FILED_TS", "DUE_DATE": "DATEADD(second, 86399, k.FORWARD_DUE::TIMESTAMP_NTZ)",
         "STATUS": f"CASE WHEN k.FORWARDED_DATE <= k.FORWARD_DUE THEN 'Concluída' WHEN k.FORWARDED_DATE IS NOT NULL THEN 'Concluída fora do prazo' "
                   f"WHEN k.FORWARD_DUE < {snap} THEN 'Em atraso' ELSE 'Em curso' END",
         "CUSTOMER_PROBLEM_ID": sid("COMPLAINT", "k.COMPLAINT_N")},
        where="k.CHANNEL = 'LIVRO_PAPEL'", label="paper complaint -> send the original sheet to ANACOM"))
    s.append(Link(
        "CLOSE_CUSTOMER_PROBLEM_SUMMARY", COMPLAINTS,
        {"CLOSE_CUSTOMER_PROBLEM_SUMMARY_ID": sid("COMPLAINT_CLOSE", "k.COMPLAINT_N"), "ID": "'FECHO-' || k.REF_ID",
         "CLOSE_DATE": "k.REPLIED_TS", "DESCRIPTION": REPLY_PT, "CUSTOMER_PROBLEM_ID": sid("COMPLAINT", "k.COMPLAINT_N")},
        where="k.REPLIED_TS IS NOT NULL", label="written complaint -> reply"))
    s.append(Link(
        "BUSINESS_INTERACTION_REFERENCES", COMPLAINTS,
        {"BUSINESS_INTERACTION_ID": sid("COMPLAINT", "k.COMPLAINT_N"), "RELATED_BUSINESS_INTERACTION_ID": REFERENCED},
        where="k.REF_KIND IS NOT NULL", label="written complaint -> the interaction it is about"))
    return s
