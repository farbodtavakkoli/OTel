"""Policies: every business rule SnowTelco applies, broken down into the SID policy model. Each
rule has the event that triggers it, the conditions it evaluates (in conjunctive normal form:
groups are ANDed, conditions within a group ORed) and the actions it triggers, each a statement
of a variable, an operator and a value; some conditions are time periods (opening hours, the
night period, the roaming regulation's validity). Every rule applies in a policy domain, is
decided by a decision point (the system that evaluates it) and carried out at an enforcement
point. The 16 rules already loaded (dunning, Snow Pontos, the commission clawback, the data
allowance) keep their IDs; the customer rules (EU fair use and permanent roaming, early-exit
fees, the 24-hour outage credit), the contact-centre rules (DL 134/2009, approval limits) and
the labour rules are new policy rules, and so are the campaign rules (the target draw, consent per
channel and opt-outs of 02_world_30, with the outbound-call window: MKT_CAMPAIGN_RULE). Values come
from reference/policy_rules.csv and reference/care_rules.csv, or from the world layer that applies
the rule; each value and variable takes the subclass of its type (Boolean, string, standard).

A rule firing for a given customer is not a SID policy table; firings are the records they
produce (dunning cases, points, charges, credits, alerts, callbacks, shifts, pay slips)."""
from __future__ import annotations

import csv
import re
from pathlib import Path

from sidload import Entity, Link

from .catalog import vals
from .ids import register, sid

register("policy", {
    "POL_RULE": 680, "POL_RULE_SPEC": 681, "POL_EVENT": 682, "POL_TRIGGER": 683, "POL_CONDITION": 684,
    "POL_CONDITION_DETAIL": 685, "POL_ACTION": 686, "POL_ACTION_DETAIL": 687, "POL_STATEMENT": 688, "POL_VARIABLE": 689,
    "POL_VALUE": 690, "POL_OPERATOR": 691, "POL_DOMAIN": 692, "POL_APPLIES": 693, "POL_DECISION_POINT": 694,
    "POL_ENFORCEMENT_POINT": 695, "POL_PEP_DIRECTION": 696,
})

_REF = Path(__file__).resolve().parent.parent / "reference"


def _read(name: str) -> dict:
    with open(_REF / name, encoding="utf-8") as f:
        return {r["rule_code"]: r for r in csv.DictReader(f)}


REF = {**_read("policy_rules.csv"), **_read("care_rules.csv"), **_read("network_rules.csv")}


def num(code: str) -> str:
    """A reference value as text (integers without decimals)."""
    x = float(REF[code]["value"])
    return f"{x:g}"


def per_year(prefix: str, unit: str) -> str:
    """The value of each year (prefix_2024, _2025, ...) as one text."""
    years = sorted(c for c in REF if c.startswith(prefix + "_") and c[len(prefix) + 1:].isdigit())
    return "; ".join(f"{num(c)} {unit} ({c[-4:]})" for c in years)


def basis(*codes: str) -> str:
    return "; ".join(dict.fromkeys(REF[c]["legal_basis"] for c in codes if REF[c]["legal_basis"]))


SINCE = "'2024-10-01'::TIMESTAMP_NTZ"   # the policy catalogue as SnowTelco applies it in the data window

DOMAINS = [  # k, code, name, description
    (1, "DOM-FAT", "Faturação e cobranças", "Encargos, créditos e cobrança de faturas em atraso"),
    (2, "DOM-USO", "Utilização e roaming", "Plafonds de dados, pacotes adicionais e roaming na UE/EEE"),
    (3, "DOM-FID", "Fidelização", "Programa Snow Pontos: acumulação, resgate e anulação de pontos"),
    (4, "DOM-PARC", "Parceiros e comissões", "Comissões de agentes autorizados e de venda porta a porta"),
    (5, "DOM-ATEND", "Atendimento ao cliente", "Linha de apoio, chamadas de saída, respostas escritas e alçadas de aprovação"),
    (6, "DOM-RH-CC", "Recursos humanos do contact center", "Escalas, descansos e retribuição dos assistentes de apoio ao cliente"),
    (7, "DOM-MKT", "Marketing e campanhas", "Grupos alvo e de controlo, consentimentos e oposições nas campanhas de marketing"),
]
DECISION_POINTS = [  # k, code, name, description
    (1, "PDP-FAT", "Faturação (fecho de ciclo)", "Sistema de faturação: encargos, créditos e sobretaxas no fecho de cada ciclo mensal"),
    (2, "PDP-COB", "Gestão de cobranças", "Revisão diária das faturas vencidas e por pagar"),
    (3, "PDP-OCS", "Tarifação em tempo real (OCS)", "Débito dos plafonds, pacotes e limites de roaming durante a utilização"),
    (4, "PDP-SP", "Programa Snow Pontos", "Motor de regras do programa de fidelização"),
    (5, "PDP-COM", "Comissionamento de parceiros", "Cálculo mensal de comissões e estornos"),
    (6, "PDP-ACD", "Plataforma de contact center (ACD/IVR)", "Encaminhamento das chamadas, esperas e pedidos de chamada de retorno"),
    (7, "PDP-WFM", "Planeamento de efetivos (WFM)", "Previsão, dimensionamento e escalas dos assistentes"),
    (8, "PDP-CRM", "CRM de atendimento", "Registo e decisão de pedidos, contestações e reclamações"),
    (9, "PDP-RH", "Processamento salarial", "Processamento mensal das remunerações dos colaboradores SnowTelco"),
    (10, "PDP-CAMP", "Gestão de campanhas", "Sorteio dos grupos alvo e de controlo e listas de contactos de cada vaga"),
]
ENFORCEMENT_POINTS = [  # k, code, name, description
    (1, "PEP-FATURA", "Fatura ao cliente", "Linhas da fatura mensal ou final (encargos, créditos, sobretaxas)"),
    (2, "PEP-AVISOS", "Envio de SMS e e-mail", "Avisos e alertas enviados ao cliente"),
    (3, "PEP-PROV", "Provisionamento de serviços", "Suspensão, reativação e desativação de serviços na rede"),
    (4, "PEP-PCF", "Controlo de políticas da rede de dados (PCRF/PCF)", "Velocidade e acesso da sessão de dados móvel"),
    (5, "PEP-SALDO-SP", "Saldo Snow Pontos", "Créditos e débitos de pontos na conta do membro"),
    (6, "PEP-EXTRATO", "Extrato de comissões", "Comissões e estornos no extrato mensal do parceiro"),
    (7, "PEP-IVR", "Fila e IVR da linha de apoio", "Oferta de chamada de retorno e mensagens do IVR"),
    (8, "PEP-MARCADOR", "Marcador de chamadas de saída", "Chamadas de retorno e de televendas"),
    (9, "PEP-ESCALA", "Escala de turnos", "Turnos, folgas e pausas publicados aos assistentes"),
    (10, "PEP-RECIBO", "Recibo de vencimento", "Componentes da remuneração mensal"),
    (11, "PEP-APROV", "Fluxo de aprovação do CRM", "Aprovação das bonificações dentro da alçada de cada perfil"),
    (12, "PEP-LISTA", "Listas de contactos das campanhas", "Clientes a contactar em cada vaga e o canal de cada um"),
]
# How each decision point directs the enforcement point: method code (1 batch file, 2 asynchronous
# message, 3 synchronous API, 4 network signalling) and description.
PEP_METHOD = {1: (1, "Processamento em lote no fecho do ciclo"), 2: (2, "Mensagem assíncrona"), 3: (3, "API de provisionamento"),
              4: (4, "Diameter Gx / Npcf, em tempo real"), 5: (3, "API, em tempo real"), 6: (1, "Processamento em lote mensal"),
              7: (3, "CTI, em tempo real"), 8: (3, "CTI, em tempo real"), 9: (2, "Publicação da escala"),
              10: (1, "Processamento em lote mensal"), 11: (2, "Fluxo de trabalho do CRM"), 12: (1, "Processamento em lote por vaga")}
OPERATORS = [(1, "=", "Igual a"), (2, ">", "Maior que"), (3, ">=", "Maior ou igual a"), (4, "<", "Menor que"),
             (5, "<=", "Menor ou igual a"), (6, "IN", "Pertence a"), (7, "DURING", "Dentro do período"), (8, ":=", "Atribuir")]
OP = {o[1]: o[0] for o in OPERATORS}

# Variables (code: name, allowed value types, description); time periods are their own kind.
VARIABLES = {
    "dias_desde_vencimento": ("Dias desde o vencimento", "inteiro", "Dias decorridos desde a data de vencimento da fatura"),
    "valor_em_divida": ("Valor em dívida", "decimal (EUR)", "Valor da fatura ainda por pagar"),
    "segmento": ("Segmento do cliente", "texto", "Residencial ou empresarial"),
    "contestacao_escrita_pendente": ("Contestação escrita em análise", "booleano",
                                     "A fatura tem uma contestação por escrito ainda sem decisão (Lei 16/2022, art. 128.º)"),
    "aviso_pagamento": ("Aviso de pagamento", "texto", "Aviso enviado ao cliente"),
    "estado_servicos": ("Estado dos serviços", "texto", "Ativo, suspenso ou desativado"),
    "estado_contrato": ("Estado do contrato", "texto", "Em vigor ou rescindido"),
    "divida": ("Tratamento da dívida", "texto", "Em cobrança ou abatida ao ativo"),
    "membro_programa": ("Membro do Snow Pontos", "booleano", "O cliente aderiu ao programa"),
    "mes_aniversario": ("Mês de aniversário de cliente", "booleano", "A fatura é do mês de aniversário da adesão à SnowTelco"),
    "amigo_cliente": ("Amigo indicado tornou-se cliente", "booleano", "O amigo indicado aderiu a um tarifário SnowTelco"),
    "pontos_pedidos": ("Pontos pedidos no resgate", "inteiro", "Pontos que o membro quer usar"),
    "saldo_pontos": ("Saldo de pontos", "inteiro", "Pontos disponíveis do membro"),
    "pontos": ("Pontos creditados", "inteiro", "Pontos creditados ao membro"),
    "desconto_resgate": ("Valor do resgate", "decimal (EUR)", "Valor do vale ou desconto obtido com os pontos"),
    "dias_desde_ativacao": ("Dias desde a ativação", "inteiro", "Dias entre a ativação e a cessação do contrato vendido pelo parceiro"),
    "estorno_comissao": ("Estorno da comissão", "percentagem", "Parte da comissão paga que o parceiro devolve"),
    "zona_utilizacao": ("Zona da utilização", "texto", "Portugal, UE/EEE (roam like at home) ou fora da UE"),
    "saldo_plafond": ("Saldo do plafond", "decimal (MB)", "Dados ainda disponíveis no ciclo"),
    "pacote_comprado": ("Pacote adicional comprado", "booleano", "O cliente comprou um pacote adicional no ciclo"),
    "debito_plafond": ("Débito no plafond", "decimal (MB)", "Dados descontados no saldo do ciclo"),
    "velocidade_dados": ("Velocidade da sessão de dados", "texto", "Velocidade máxima da navegação"),
    "saldo_ciclo": ("Saldo no início do ciclo", "decimal (MB)", "Saldo reposto no início do ciclo mensal"),
    "preco_pacote": ("Preço do pacote", "decimal (EUR)", "Preço do pacote adicional de 5 GB"),
    "consumo_ue_vs_limite": ("Consumo na UE/EEE face ao limite", "percentagem",
                             "Dados usados em roaming na UE/EEE no ciclo em percentagem do limite de utilização razoável"),
    "limite_utilizacao_razoavel": ("Limite de utilização razoável", "decimal (GB)",
                                   "Volume de dados na UE/EEE ao preço nacional: multiplicador x mensalidade sem IVA / preço grossista máximo por GB"),
    "aviso_enviado": ("Aviso enviado", "booleano", "O cliente recebeu o aviso por SMS"),
    "alerta_roaming": ("Alerta de roaming", "texto", "SMS enviado ao cliente"),
    "preco_sobretaxa_mb": ("Sobretaxa por MB", "decimal (EUR)", "Preço por MB acima do limite: o preço grossista máximo regulado do ano"),
    "presenca_estrangeiro": ("Presença no estrangeiro", "percentagem", "Dias com presença ou consumo fora de Portugal no período de observação"),
    "consumo_estrangeiro": ("Consumo no estrangeiro", "percentagem", "Consumo em roaming face ao consumo total no período de observação"),
    "periodo_observacao": ("Período de observação", "meses", "Meses avaliados no teste de roaming permanente"),
    "lacos_estaveis": ("Laços estáveis com Portugal comprovados", "booleano",
                       "O cliente provou residência ou laços estáveis (trabalhador fronteiriço ou destacado, estudante, família)"),
    "dias_desde_aviso": ("Dias desde o aviso", "inteiro", "Dias desde o aviso de roaming permanente"),
    "padrao_mantido": ("Padrão de utilização mantido", "booleano", "A presença e o consumo no estrangeiro continuam acima dos limites"),
    "meses_fidelizacao_restantes": ("Meses de fidelização por cumprir", "inteiro", "Meses até ao fim do período de fidelização"),
    "motivo_cessacao": ("Motivo da cessação", "texto", "Motivo registado do fim do contrato"),
    "encargo_cessacao": ("Encargo de cessação antecipada", "decimal (EUR)", "Valor cobrado na fatura final"),
    "minutos_indisponibilidade": ("Minutos de indisponibilidade no mês", "inteiro",
                                  "Minutos sem serviço no mês, consecutivos ou acumulados, por causa não imputável ao cliente"),
    "causa_imputavel_cliente": ("Causa imputável ao cliente", "booleano", "A falta de serviço deveu-se ao cliente"),
    "credito_indisponibilidade": ("Crédito por indisponibilidade", "decimal (EUR)", "Crédito na fatura seguinte"),
    "espera_prevista": ("Espera prevista na fila", "segundos", "Tempo de espera previsto pelo ACD depois da escolha no IVR"),
    "oferta_chamada_retorno": ("Oferta de chamada de retorno", "texto", "O IVR regista o contacto e o motivo da chamada"),
    "prazo_chamada_retorno": ("Prazo da chamada de retorno", "dias úteis", "Prazo para ligar ao cliente que deixou o contacto"),
    "consentimento_marketing": ("Consentimento para contactos de marketing", "booleano", "O cliente aceitou chamadas comerciais"),
    "marcacao": ("Marcação da chamada", "texto", "Permitida ou adiada para o período seguinte"),
    "tempo_transferencia": ("Tempo máximo de transferência", "segundos", "Desde que o assistente informa o cliente até atender o departamento"),
    "resposta_imediata": ("Questão respondida na chamada", "booleano", "O assistente respondeu de imediato"),
    "prazo_resposta": ("Prazo de resposta", "texto", "Prazo para responder a uma questão ou pedido escrito"),
    "confirmacao_cessacao": ("Confirmação da cessação", "dias úteis", "Prazo para enviar a confirmação em suporte duradouro"),
    "valor_bonificacao": ("Valor da bonificação", "decimal (EUR)", "Crédito de boa vontade proposto"),
    "aprovador": ("Aprovador", "texto", "Perfil que aprova a bonificação"),
    "horas_dia": ("Horas de trabalho por dia", "horas", "Período normal de trabalho diário do turno"),
    "horas_semana": ("Horas de trabalho por semana", "horas", "Período normal de trabalho semanal"),
    "descanso_entre_turnos": ("Descanso entre turnos", "horas", "Horas entre o fim de um turno e o início do seguinte"),
    "dias_descanso_semana": ("Dias de descanso por semana", "dias", "Dias sem turno em cada semana"),
    "escala": ("Escala", "texto", "Estado da escala publicada"),
    "trabalho_consecutivo": ("Trabalho consecutivo", "horas", "Horas seguidas de trabalho desde o início do turno ou da última pausa"),
    "pausa_refeicao": ("Pausa para refeição", "minutos", "Intervalo de descanso não remunerado"),
    "pausa_ecra": ("Pausas de trabalho com ecrã", "minutos por hora", "Pausas incluídas no tempo de trabalho"),
    "acrescimo_noturno": ("Acréscimo por trabalho noturno", "percentagem", "Acréscimo sobre a retribuição horária"),
    "retribuicao_base": ("Retribuição base a tempo inteiro", "decimal (EUR)", "Retribuição base mensal do contrato"),
    "pagamentos_ano": ("Pagamentos por ano", "inteiro", "Meses pagos por ano, incluindo os subsídios de férias e de Natal"),
}
# The campaign rules' variables, numbered after the time periods so the earlier variables keep their IDs.
CAMPAIGN_VARIABLES = {
    "cliente_elegivel": ("Cliente elegível para a campanha", "booleano",
                         "Cliente antes do início da campanha, do perfil que ela visa (fora do período de fidelização, nas de retenção)"),
    "probabilidade_alvo": ("Probabilidade de ficar no grupo alvo", "percentagem",
                           "Sorteio de cada cliente elegível; os restantes formam o grupo de controlo da campanha"),
    "consentimento_canal": ("Consentimento para o canal", "booleano",
                            "O cliente aceitou contactos comerciais pelo canal da vaga (e-mail, SMS ou telefone) no dia do contacto"),
    "canal_contacto": ("Canal do contacto", "texto", "Canal pelo qual o cliente do grupo alvo é contactado"),
    "oposicao_canal": ("Oposição ao canal", "booleano", "O cliente opôs-se aos contactos por esse canal depois de uma campanha anterior"),
    "contacto_canal": ("Contacto pelo canal", "texto", "Se o cliente pode ser contactado pelo canal"),
}
# The share of a campaign's eligible customers drawn as targets: the world's value (02_world_30,
# W_CHURN_RULE CAMPAIGN_TARGET_SHARE), read from the layer so the two cannot drift apart.
_W30 = next((_REF.parent / "sql").glob("02_world_30_*.sql")).read_text(encoding="utf-8")
_SHARE = re.search(r"\('CAMPAIGN_TARGET_SHARE', NULL, ([0-9.]+),", _W30)
TARGET_SHARE_PCT = f"{100 * float(_SHARE.group(1)):g}"
# Time-period variables (CIM PolicyTimePeriodCondition masks: time of day Thhmmss/Thhmmss; days of
# the week as 8 bits, Sunday first, the 8th ignored; a validity period yyyymmddThhmmss/...).
TIME_PERIODS = {
    "horario_linha_apoio": ("Horário da linha de apoio", f"T{int(float(REF['CARE_HELPLINE_OPEN_H']['value'])):02d}0000/T"
                            f"{int(float(REF['CARE_HELPLINE_CLOSE_H']['value'])):02d}0000", "11111110", None,
                            "Atendimento por assistente todos os dias (avarias 24 horas)"),
    "janela_chamadas_saida": ("Janela das chamadas de saída", f"T{int(float(REF['CARE_OUTBOUND_FROM_H']['value'])):02d}0000/T"
                              f"{int(float(REF['CARE_OUTBOUND_TO_H']['value'])):02d}0000", "11111110", None,
                              "Hora local do consumidor; fora dela só com acordo prévio (DL 134/2009, art. 7.º)"),
    "periodo_noturno": ("Período noturno", f"T{int(float(REF['LAB_NIGHT_FROM_H']['value'])):02d}0000/T"
                        f"{int(float(REF['LAB_NIGHT_TO_H']['value'])):02d}0000", "11111110", None, "Trabalho noturno (Código do Trabalho, art. 223.º)"),
    "vigencia_roaming": ("Vigência do Regulamento (UE) 2022/612", None, None, "20220701T000000/20320630T235959",
                         "Roam like at home e utilização razoável até 30 de junho de 2032"),
}

EXIT_CHARGED = [c[len("EXIT_FEE_REASON_"):] for c in REF if c.startswith("EXIT_FEE_REASON_") and num(c) == "1"]
EXIT_FREE = [c[len("EXIT_FEE_REASON_"):] for c in REF if c.startswith("EXIT_FEE_REASON_") and num(c) != "1"]


# The subscription end reasons of the world model (W_SUBSCRIPTION.END_REASON) by reference code.
REASON_NAMES = {"MUDANCA_DE_OPERADOR": "Mudança de operador", "ALTERACAO_DE_TARIFARIO": "Alteração de tarifário",
                "AUMENTO_DE_PRECO": "Aumento de preço", "MUDANCA_DE_RESIDENCIA": "Mudança de residência",
                "QUALIDADE_DE_SERVICO": "Qualidade de serviço", "FALECIMENTO_DO_TITULAR": "Falecimento do titular",
                "MIGRACAO_PARA_FLOCO": "Migração para Floco", "CESSACAO_POR_INCUMPRIMENTO": "Cessação por incumprimento"}
assert set(EXIT_CHARGED + EXIT_FREE) == set(REASON_NAMES), "an exit-fee reason code has no name"


def reasons(codes: list[str]) -> str:
    return ", ".join(REASON_NAMES[c] for c in codes)


# Events (k, name, description, trigger period); rules name their event by k.
EVENTS = [
    (1, "Revisão diária de cobranças", "Fecho diário das faturas vencidas e por pagar", "Diária"),
    (2, "Pagamento de fatura", "Fatura paga pelo cliente", "Em tempo real"),
    (3, "Carregamento pré-pago", "Carregamento de saldo num tarifário pré-pago", "Em tempo real"),
    (4, "Adesão ao programa", "O cliente adere ao Snow Pontos", "Em tempo real"),
    (5, "Novo cliente indicado", "Ativação do contrato de um amigo indicado por um membro", "Em tempo real"),
    (6, "Abertura do programa no sistema", "Migração dos saldos para o novo programa em 1 de outubro de 2024", "Única"),
    (7, "Pedido de resgate", "O membro pede um vale, um desconto ou um donativo", "Em tempo real"),
    (8, "Cessação do contrato", "Fim do contrato do cliente", "Em tempo real"),
    (9, "Sessão de dados", "Utilização de dados móveis registada pela rede", "Em tempo real"),
    (10, "Plafond esgotado", "O saldo de dados do ciclo chega a zero", "Em tempo real"),
    (11, "Compra de pacote adicional", "O cliente compra um pacote de 5 GB", "Em tempo real"),
    (12, "Início do ciclo mensal", "Primeiro dia do ciclo de faturação", "Mensal"),
    (13, "Dados em roaming na UE/EEE", "Utilização de dados em roaming regulado na UE/EEE", "Em tempo real"),
    (14, "Revisão mensal do roaming", "Avaliação da presença e do consumo no estrangeiro nos últimos meses", "Mensal"),
    (15, "Fim do prazo após o aviso de roaming permanente", "Prazo para alterar a utilização depois do aviso", "Diária"),
    (16, "Cessação no período de fidelização", "Fim do contrato antes do fim do período de fidelização", "Em tempo real"),
    (17, "Fecho do ciclo de faturação", "Cálculo da fatura do ciclo seguinte", "Mensal"),
    (18, "Chamada em fila de espera", "O cliente escolheu falar com um assistente no IVR", "Em tempo real"),
    (19, "Pedido de chamada de retorno", "O cliente deixou o contacto e o motivo (IVR ou chat fora de horas)", "Em tempo real"),
    (20, "Chamada de saída", "Chamada de retorno ou de televendas a marcar", "Em tempo real"),
    (21, "Transferência de chamada", "O assistente vê que outro departamento tem de resolver o pedido", "Em tempo real"),
    (22, "Questão ou pedido escrito", "Questão que não foi respondida de imediato, ou e-mail recebido", "Em tempo real"),
    (23, "Pedido de cessação na linha de apoio", "O cliente pede a cessação do contrato por telefone", "Em tempo real"),
    (24, "Proposta de bonificação", "Bonificação comercial na resposta a uma contestação", "Em tempo real"),
    (25, "Publicação da escala", "Escala de turnos publicada duas semanas antes", "Semanal"),
    (26, "Processamento salarial mensal", "Cálculo dos recibos de vencimento do mês", "Mensal"),
    (27, "Preparação de uma campanha", "Seleção dos clientes elegíveis à data de início da campanha", "Por campanha"),
    (28, "Contacto de campanha", "Contacto planeado de um cliente do grupo alvo numa vaga", "Por vaga"),
]


def C(var, op, value, descr, group=None, negated=False, code=None):
    """A condition statement; group defaults to its own (ANDed); code: the reference rule it reads."""
    return {"var": var, "op": op, "value": value, "descr": descr, "group": group, "neg": negated, "code": code}


def A(var, value, descr, code=None):
    return {"var": var, "op": ":=", "value": value, "descr": descr, "code": code}


FUP_LIMIT = (f"{num('FUP_DATA_MULTIPLIER')} x mensalidade sem IVA / preço grossista por GB "
             f"({per_year('FUP_WHOLESALE_DATA_EUR_GB', 'EUR/GB')})")
SURCHARGE = per_year("FUP_WHOLESALE_DATA_EUR_GB", "EUR/GB")
EXIT_FEE = (f"min(benefício x meses por cumprir / duração, {num('EXIT_FEE_CAP_YEAR1_PCT')}% das mensalidades por cumprir no 1.º ano "
            f"ou {num('EXIT_FEE_CAP_YEAR2_PCT')}% no 2.º ano e nas refidelizações); benefício de instalação "
            f"{num('EXIT_FEE_INSTALL_BENEFIT_EUR')} EUR no primeiro contrato com acesso fixo")

# Rules: n (local number of the rule's parts), the SID rule (existing: code and local number;
# new: None, loaded as POL_RULE n), code, name, description, domain, decision point, enforcement
# point, event, legal basis, conditions, actions.
RULES = [
    # --- dunning (billing.py; 02_world_72) ---
    dict(n=1, ref=("DUNNING_RULE", 1), code="DR-LEMBRETE", dom=1, pdp=2, pep=2, ev=1, basis="02_world_72; Lei 16/2022, art. 127.º e 128.º, n.º 2",
         conds=[C("dias_desde_vencimento", ">=", "10", "Fatura por pagar 10 dias após o vencimento"),
                C("segmento", "=", "Residencial", "Cliente residencial ...", group=2),
                C("dias_desde_vencimento", ">=", "15", "... ou 15 dias para empresas", group=2),
                C("valor_em_divida", ">", "0", "Ainda há valor em dívida")],
         acts=[A("aviso_pagamento", "Pré-aviso por SMS e e-mail com referência Multibanco e mais 30 dias para pagar (carta registada a empresas)",
                 "Enviar o pré-aviso de pagamento")]),
    dict(n=2, ref=("DUNNING_RULE", 2), code="DR-SUSPENSAO", dom=1, pdp=2, pep=3, ev=1, basis="02_world_72; Lei 16/2022, art. 127.º e 128.º, n.º 3",
         conds=[C("dias_desde_vencimento", ">=", "50", "Dívida por regularizar 50 dias após o vencimento"),
                C("segmento", "=", "Residencial", "Cliente residencial ...", group=2),
                C("dias_desde_vencimento", ">=", "90", "... ou 90 dias para empresas", group=2),
                C("contestacao_escrita_pendente", "=", "Sim", "Sem contestação escrita em análise", negated=True)],
         acts=[A("estado_servicos", "Suspenso até ao pagamento, sem faturação", "Suspender os serviços")]),
    dict(n=3, ref=("DUNNING_RULE", 3), code="DR-ABATE", dom=1, pdp=2, pep=3, ev=1, basis="02_world_72; Lei 16/2022, art. 128.º, n.º 7",
         conds=[C("dias_desde_vencimento", ">=", "80", "Dívida por regularizar 80 dias após o vencimento (30 dias de suspensão)"),
                C("segmento", "=", "Residencial", "Cliente residencial ...", group=2),
                C("dias_desde_vencimento", ">=", "120", "... ou 120 dias para empresas", group=2)],
         acts=[A("estado_contrato", "Rescindido", "Rescindir o contrato"), A("divida", "Abatida ao ativo", "Abater a dívida ao ativo")]),
    # --- Snow Pontos (loyalty.py) ---
    dict(n=4, ref=("LOYALTY_RULE", 1), code="SP-R01", dom=3, pdp=4, pep=5, ev=2, basis="Regulamento Snow Pontos",
         conds=[C("membro_programa", "=", "Sim", "O cliente é membro do programa")],
         acts=[A("pontos", "10 x valor pago sem IVA (EUR)", "Creditar 10 pontos por euro na data de pagamento")]),
    dict(n=5, ref=("LOYALTY_RULE", 2), code="SP-R02", dom=3, pdp=4, pep=5, ev=2, basis="Regulamento Snow Pontos",
         conds=[C("membro_programa", "=", "Sim", "O cliente é membro do programa"),
                C("mes_aniversario", "=", "Sim", "Fatura do mês de aniversário de cliente")],
         acts=[A("pontos", "2 x pontos da fatura", "Creditar os pontos da fatura a dobrar")]),
    dict(n=6, ref=("LOYALTY_RULE", 3), code="SP-R03", dom=3, pdp=4, pep=5, ev=3, basis="Regulamento Snow Pontos",
         conds=[C("membro_programa", "=", "Sim", "O cliente é membro do programa")],
         acts=[A("pontos", "10 x valor carregado (EUR)", "Creditar 10 pontos por euro carregado")]),
    dict(n=7, ref=("LOYALTY_RULE", 4), code="SP-R04", dom=3, pdp=4, pep=5, ev=4, basis="Regulamento Snow Pontos",
         conds=[], acts=[A("pontos", "1000", "Creditar o bónus de adesão")]),
    dict(n=8, ref=("LOYALTY_RULE", 5), code="SP-R05", dom=3, pdp=4, pep=5, ev=5, basis="Regulamento Snow Pontos",
         conds=[C("amigo_cliente", "=", "Sim", "O amigo indicado tornou-se cliente")],
         acts=[A("pontos", "2500", "Creditar o bónus por indicação ao membro que indicou")]),
    dict(n=9, ref=("LOYALTY_RULE", 6), code="SP-R06", dom=3, pdp=4, pep=5, ev=6, basis="Regulamento Snow Pontos",
         conds=[], acts=[A("saldo_pontos", "Pontos acumulados antes de outubro de 2024 e ainda por utilizar", "Abrir o saldo transitado")]),
    dict(n=10, ref=("LOYALTY_RULE", 7), code="SP-R07", dom=3, pdp=4, pep=5, ev=7, basis="Regulamento Snow Pontos",
         conds=[C("pontos_pedidos", "IN", "Múltiplos de 1000", "Resgate em múltiplos de 1.000 pontos"),
                C("pontos_pedidos", "<=", "saldo_pontos", "Nunca acima do saldo disponível")],
         acts=[A("desconto_resgate", "5 EUR por 1000 pontos", "Emitir o vale, o desconto ou o donativo"),
               A("saldo_pontos", "saldo - pontos pedidos", "Debitar os pontos")]),
    dict(n=11, ref=("LOYALTY_RULE", 8), code="SP-R08", dom=3, pdp=4, pep=5, ev=8, basis="Regulamento Snow Pontos",
         conds=[], acts=[A("saldo_pontos", "0", "Anular o saldo remanescente (os pontos não expiram enquanto o cliente se mantiver)")]),
    # --- commission clawback (partners.py) ---
    dict(n=12, ref=("COMMISSION_RULE", 1), code="REGRA-ESTORNO", dom=4, pdp=5, pep=6, ev=8, basis="Contrato de agência",
         conds=[C("dias_desde_ativacao", "<=", "180", "Cessação até 180 dias após a ativação")],
         acts=[A("estorno_comissao", "100% até 90 dias; 50% entre 91 e 180 dias", "Estornar a comissão no extrato seguinte")]),
    # --- data allowance (rating.py) ---
    dict(n=13, ref=("CHARGING_RULE", 1), code="RC-DEBITO", dom=2, pdp=3, pep=4, ev=9, basis="Condições do tarifário",
         conds=[C("zona_utilizacao", "IN", "Portugal, UE/EEE", "Dados em Portugal ou em roaming na UE/EEE (roam like at home)")],
         acts=[A("debito_plafond", "Volume da sessão (MB)", "Descontar no plafond do ciclo")]),
    dict(n=14, ref=("CHARGING_RULE", 2), code="RC-128KBPS", dom=2, pdp=3, pep=4, ev=10, basis="Condições do tarifário",
         conds=[C("saldo_plafond", "<=", "0", "Plafond esgotado"),
                C("pacote_comprado", "=", "Sim", "Sem pacote adicional comprado", negated=True)],
         acts=[A("velocidade_dados", "128 kbps até ao fim do ciclo, sem custos", "Reduzir a velocidade")]),
    dict(n=15, ref=("CHARGING_RULE", 3), code="RC-PACOTE", dom=2, pdp=3, pep=1, ev=11, basis="Condições do tarifário",
         conds=[], acts=[A("saldo_plafond", "saldo + 5 GB até ao fim do ciclo", "Acrescentar 5 GB ao saldo"),
                         A("preco_pacote", "4.63 EUR sem IVA", "Faturar o pacote")]),
    dict(n=16, ref=("CHARGING_RULE", 4), code="RC-RENOVACAO", dom=2, pdp=3, pep=4, ev=12, basis="Condições do tarifário",
         conds=[], acts=[A("saldo_ciclo", "Plafond do tarifário; o saldo não usado não transita", "Repor o saldo")]),
    # --- EU roaming: fair use and permanent roaming (02_world_60, 02_world_68) ---
    dict(n=17, ref=None, code="UE-AVISO", name="Aviso de limite de utilização razoável na UE/EEE", dom=2, pdp=3, pep=2, ev=13,
         descr="Ao atingir o limite de utilização razoável de dados na UE/EEE, o cliente recebe um SMS gratuito com o limite e o preço da sobretaxa",
         basis=basis("FUP_DATA_MULTIPLIER", "FUP_ALERT_AT_PCT"),
         conds=[C("consumo_ue_vs_limite", ">=", num("FUP_ALERT_AT_PCT"), "Consumo na UE/EEE no ciclo atinge o limite", code="FUP_ALERT_AT_PCT"),
                C("limite_utilizacao_razoavel", "=", FUP_LIMIT, "Limite do tarifário (componente móvel, sem IVA)", code="FUP_DATA_MULTIPLIER"),
                C("vigencia_roaming", "DURING", "20220701/20320630", "Dentro da vigência do regulamento de roaming")],
         acts=[A("alerta_roaming", "SMS de limite de utilização razoável (gratuito)", "Avisar o cliente")]),
    dict(n=18, ref=None, code="UE-SOBRETAXA", name="Sobretaxa acima do limite de utilização razoável", dom=2, pdp=3, pep=1, ev=13,
         descr="Depois do aviso, os dados usados na UE/EEE acima do limite pagam a sobretaxa ao preço grossista máximo do ano",
         basis=basis("FUP_WHOLESALE_DATA_EUR_GB_2025"),
         conds=[C("aviso_enviado", "=", "Sim", "O cliente já recebeu o aviso"),
                C("consumo_ue_vs_limite", ">", "100", "Consumo acima do limite")],
         acts=[A("preco_sobretaxa_mb", SURCHARGE, "Tarifar cada MB acima do limite", code="FUP_WHOLESALE_DATA_EUR_GB_2025")]),
    dict(n=19, ref=None, code="RP-AVISO", name="Aviso de roaming permanente", dom=2, pdp=3, pep=2, ev=14,
         descr="Presença e consumo maioritariamente no estrangeiro nos últimos meses, sem laços estáveis com Portugal: aviso por SMS",
         basis=basis("PRT_OBSERVATION_MONTHS", "PRT_PRESENCE_ABROAD_PCT"),
         conds=[C("periodo_observacao", "=", num("PRT_OBSERVATION_MONTHS"), "Período de observação", code="PRT_OBSERVATION_MONTHS"),
                C("presenca_estrangeiro", ">", num("PRT_PRESENCE_ABROAD_PCT"), "Presença no estrangeiro na maioria dos dias",
                  code="PRT_PRESENCE_ABROAD_PCT"),
                C("consumo_estrangeiro", ">", num("PRT_CONSUMPTION_ABROAD_PCT"), "Consumo no estrangeiro acima do nacional",
                  code="PRT_CONSUMPTION_ABROAD_PCT"),
                C("lacos_estaveis", "=", "Sim", "Sem prova de laços estáveis com Portugal", negated=True)],
         acts=[A("alerta_roaming", "SMS de aviso de roaming permanente", "Avisar o cliente")]),
    dict(n=20, ref=None, code="RP-SOBRETAXA", name="Sobretaxa de roaming permanente", dom=2, pdp=3, pep=1, ev=15,
         descr="Se o padrão se mantiver depois do prazo do aviso, os dados na UE/EEE pagam a sobretaxa até o padrão mudar",
         basis=basis("PRT_ALERT_DAYS"),
         conds=[C("dias_desde_aviso", ">=", num("PRT_ALERT_DAYS"), "Prazo do aviso cumprido", code="PRT_ALERT_DAYS"),
                C("padrao_mantido", "=", "Sim", "O padrão de utilização mantém-se")],
         acts=[A("preco_sobretaxa_mb", SURCHARGE, "Tarifar os dados usados na UE/EEE", code="FUP_WHOLESALE_DATA_EUR_GB_2025")]),
    # --- early-exit fees (02_world_70) ---
    dict(n=21, ref=None, code="CESS-ENCARGO", name="Encargo por cessação antecipada", dom=1, pdp=1, pep=1, ev=16,
         descr="Cessação durante a fidelização por um motivo com encargo: encargo na fatura final dentro dos limites da lei",
         basis=basis("EXIT_FEE_CAP_YEAR1_PCT", "EXIT_FEE_BENEFIT_PRORATA"),
         conds=[C("meses_fidelizacao_restantes", ">", "0", "Ainda há meses de fidelização por cumprir"),
                C("motivo_cessacao", "IN", reasons(EXIT_CHARGED), "Motivo com encargo")],
         acts=[A("encargo_cessacao", EXIT_FEE, "Cobrar o encargo na fatura final", code="EXIT_FEE_CAP_YEAR1_PCT")]),
    dict(n=22, ref=None, code="CESS-ISENCAO", name="Cessação sem encargo", dom=1, pdp=1, pep=1, ev=16,
         descr="Motivos sem encargo: por lei (mudança de residência sem oferta, falta de qualidade, falecimento) ou por prática "
               "da SnowTelco (alteração de tarifário, aumento de preço, migração de marca)",
         basis=basis("EXIT_FEE_REASON_MUDANCA_DE_RESIDENCIA", "EXIT_FEE_REASON_AUMENTO_DE_PRECO"),
         conds=[C("motivo_cessacao", "IN", reasons(EXIT_FREE), "Motivo isento")],
         acts=[A("encargo_cessacao", "0", "Não cobrar encargo")]),
    # --- 24-hour outage credit (02_world_70) ---
    dict(n=23, ref=None, code="CRED-24H", name="Crédito por indisponibilidade superior a 24 horas", dom=1, pdp=1, pep=1, ev=17,
         descr="Serviço indisponível mais de 24 horas no mês, seguidas ou acumuladas, sem culpa do cliente: crédito automático na fatura seguinte",
         basis="Lei 16/2022, art. 129.º",
         conds=[C("minutos_indisponibilidade", ">", f"{float(REF['OUTAGE_CREDIT_HOURS']['value']) * 60:g}",
                  f"Mais de {num('OUTAGE_CREDIT_HOURS')} horas sem serviço no mês"),
                C("causa_imputavel_cliente", "=", "Sim", "Causa não imputável ao cliente", negated=True)],
         acts=[A("credito_indisponibilidade", "mensalidade sem IVA x minutos sem serviço / minutos do mês",
                 "Creditar na fatura seguinte, sem pedido do cliente")]),
    # --- contact centre (DL 134/2009; 02_world_98, 02_world_99) ---
    dict(n=24, ref=None, code="CC-ESPERA-60S", name="Espera máxima de 60 segundos", dom=5, pdp=6, pep=7, ev=18,
         descr="Se a chamada não puder ser atendida em 60 s, o IVR oferece registar o contacto e o motivo para uma chamada de retorno",
         basis=basis("CARE_MAX_WAIT_S"),
         conds=[C("espera_prevista", ">", num("CARE_MAX_WAIT_S"), "Espera prevista acima do máximo", code="CARE_MAX_WAIT_S"),
                C("horario_linha_apoio", "DURING", "T080000/T240000", "Dentro do horário de atendimento")],
         acts=[A("oferta_chamada_retorno", "Registar o contacto e o motivo", "Oferecer a chamada de retorno")]),
    dict(n=25, ref=None, code="CC-RETORNO", name="Chamada de retorno em 2 dias úteis", dom=5, pdp=6, pep=8, ev=19,
         descr="O cliente que deixou o contacto recebe a chamada até ao fim do segundo dia útil, dentro da janela das chamadas de saída",
         basis=basis("CARE_CALLBACK_WORKING_DAYS"),
         conds=[C("janela_chamadas_saida", "DURING", "T090000/T220000", "Dentro da janela das chamadas de saída")],
         acts=[A("prazo_chamada_retorno", num("CARE_CALLBACK_WORKING_DAYS"), "Ligar ao cliente dentro do prazo",
                 code="CARE_CALLBACK_WORKING_DAYS")]),
    dict(n=26, ref=None, code="CC-SAIDA", name="Chamadas de saída das 9 às 22 horas", dom=5, pdp=6, pep=8, ev=20,
         descr="Chamadas de saída só entre as 9 e as 22 horas na hora local do consumidor; as de televendas só com consentimento",
         basis=basis("CARE_OUTBOUND_FROM_H", "CARE_OUTBOUND_TO_H"),
         conds=[C("janela_chamadas_saida", "DURING", "T090000/T220000", "Dentro da janela", code="CARE_OUTBOUND_FROM_H"),
                C("consentimento_marketing", "=", "Sim", "Consentimento para televendas")],
         acts=[A("marcacao", "Permitida", "Marcar a chamada")]),
    dict(n=27, ref=None, code="CC-TRANSFERENCIA", name="Transferência de chamada em 60 segundos", dom=5, pdp=6, pep=7, ev=21,
         descr="A transferência para o departamento competente não pode demorar mais de 60 s (ou o assistente dá o contacto direto)",
         basis=basis("CARE_TRANSFER_MAX_S"),
         conds=[], acts=[A("tempo_transferencia", num("CARE_TRANSFER_MAX_S"), "Transferir dentro do prazo", code="CARE_TRANSFER_MAX_S")]),
    dict(n=28, ref=None, code="CC-RESPOSTA", name="Resposta a questões e pedidos escritos", dom=5, pdp=8, pep=2, ev=22,
         descr="Questões sem resposta imediata: resposta em 3 dias úteis; objetivo da SnowTelco para e-mails: 24 horas",
         basis=basis("CARE_REPLY_WORKING_DAYS", "CC_EMAIL_REPLY_TARGET_H"),
         conds=[C("resposta_imediata", "=", "Sim", "Sem resposta na chamada", negated=True)],
         acts=[A("prazo_resposta", f"{num('CC_EMAIL_REPLY_TARGET_H')} horas (objetivo); {num('CARE_REPLY_WORKING_DAYS')} dias úteis (máximo)",
                 "Responder dentro do prazo", code="CARE_REPLY_WORKING_DAYS")]),
    dict(n=29, ref=None, code="CC-CONF-CESSACAO", name="Confirmação da cessação em 3 dias úteis", dom=5, pdp=8, pep=2, ev=23,
         descr="O pedido de cessação feito por telefone é confirmado em suporte duradouro no prazo", basis=basis("CARE_CANCEL_CONFIRM_WORKING_DAYS"),
         conds=[], acts=[A("confirmacao_cessacao", num("CARE_CANCEL_CONFIRM_WORKING_DAYS"), "Enviar a confirmação por e-mail ou carta",
                           code="CARE_CANCEL_CONFIRM_WORKING_DAYS")]),
    dict(n=30, ref=None, code="CC-ALCADA", name="Alçada de aprovação das bonificações", dom=5, pdp=8, pep=11, ev=24,
         descr="Bonificações até 10 EUR aprovadas pelo assistente e até 30 EUR pelo supervisor (est.)",
         basis=basis("CC_GOODWILL_AGENT_MAX_EUR"),
         conds=[C("valor_bonificacao", "<=", num("CC_GOODWILL_SUPERVISOR_MAX_EUR"), "Dentro da alçada do supervisor",
                  code="CC_GOODWILL_SUPERVISOR_MAX_EUR")],
         acts=[A("aprovador", f"Assistente até {num('CC_GOODWILL_AGENT_MAX_EUR')} EUR; supervisor até {num('CC_GOODWILL_SUPERVISOR_MAX_EUR')} EUR",
                 "Aprovar a bonificação", code="CC_GOODWILL_AGENT_MAX_EUR")]),
    # --- labour rules of the contact-centre rosters and pay (02_world_98) ---
    dict(n=31, ref=None, code="RH-JORNADA", name="Limites do período normal de trabalho", dom=6, pdp=7, pep=9, ev=25,
         descr="Turnos até 8 horas por dia e 40 horas por semana", basis=basis("LAB_MAX_DAY_H", "LAB_MAX_WEEK_H"),
         conds=[C("horas_dia", "<=", num("LAB_MAX_DAY_H"), "Horas por dia", code="LAB_MAX_DAY_H"),
                C("horas_semana", "<=", num("LAB_MAX_WEEK_H"), "Horas por semana", code="LAB_MAX_WEEK_H")],
         acts=[A("escala", "Publicada", "Publicar a escala")]),
    dict(n=32, ref=None, code="RH-DESCANSO", name="Descanso diário e semanal", dom=6, pdp=7, pep=9, ev=25,
         descr="Pelo menos 11 horas entre turnos e um dia de descanso por semana", basis=basis("LAB_MIN_DAILY_REST_H", "LAB_WEEKLY_REST_DAYS"),
         conds=[C("descanso_entre_turnos", ">=", num("LAB_MIN_DAILY_REST_H"), "Descanso diário", code="LAB_MIN_DAILY_REST_H"),
                C("dias_descanso_semana", ">=", num("LAB_WEEKLY_REST_DAYS"), "Descanso semanal", code="LAB_WEEKLY_REST_DAYS")],
         acts=[A("escala", "Publicada", "Publicar a escala")]),
    dict(n=33, ref=None, code="RH-PAUSA", name="Pausa para refeição e pausas de ecrã", dom=6, pdp=7, pep=9, ev=25,
         descr="Pausa de 1 hora antes de 5 horas seguidas de trabalho; pausas de ecrã incluídas no tempo de trabalho",
         basis=basis("LAB_MAX_CONSECUTIVE_WORK_H", "LAB_SCREEN_PAUSE_MIN_PER_HOUR"),
         conds=[C("trabalho_consecutivo", ">=", num("LAB_MAX_CONSECUTIVE_WORK_H"), "Horas seguidas de trabalho",
                  code="LAB_MAX_CONSECUTIVE_WORK_H")],
         acts=[A("pausa_refeicao", num("LAB_MEAL_BREAK_MIN"), "Marcar a pausa para refeição (não remunerada)", code="LAB_MEAL_BREAK_MIN"),
               A("pausa_ecra", num("LAB_SCREEN_PAUSE_MIN_PER_HOUR"), "Pausas de ecrã", code="LAB_SCREEN_PAUSE_MIN_PER_HOUR")]),
    dict(n=34, ref=None, code="RH-NOTURNO", name="Acréscimo por trabalho noturno", dom=6, pdp=9, pep=10, ev=26,
         descr="Horas trabalhadas entre as 22 e as 7 horas pagas com um acréscimo de 25%", basis=basis("LAB_NIGHT_PREMIUM_PCT"),
         conds=[C("periodo_noturno", "DURING", "T220000/T070000", "Hora trabalhada no período noturno", code="LAB_NIGHT_FROM_H")],
         acts=[A("acrescimo_noturno", num("LAB_NIGHT_PREMIUM_PCT"), "Pagar o acréscimo", code="LAB_NIGHT_PREMIUM_PCT")]),
    dict(n=35, ref=None, code="RH-RMMG", name="Retribuição mínima mensal garantida", dom=6, pdp=9, pep=10, ev=26,
         descr="A retribuição base a tempo inteiro nunca fica abaixo da retribuição mínima do ano, paga 14 vezes",
         basis=basis("LAB_MIN_WAGE_EUR_2024", "LAB_MIN_WAGE_EUR_2025", "LAB_MIN_WAGE_EUR_2026", "LAB_PAY_MONTHS_PER_YEAR"),
         conds=[C("retribuicao_base", ">=", per_year("LAB_MIN_WAGE_EUR", "EUR"), "Pelo menos a retribuição mínima", code="LAB_MIN_WAGE_EUR_2025")],
         acts=[A("pagamentos_ano", num("LAB_PAY_MONTHS_PER_YEAR"), "Pagar 14 vezes por ano", code="LAB_PAY_MONTHS_PER_YEAR")]),
    # --- campaign rules (02_world_30 W_CAMPAIGN_PLAN): the target draw, consent per channel and
    # opt-outs honoured; with CC-SAIDA they are the campaign rules (MKT_CAMPAIGN_RULE) ---
    dict(n=36, ref=None, code="MKT-GRUPO-CONTROLO", name="Sorteio do grupo alvo e do grupo de controlo", dom=7, pdp=10, pep=12, ev=27,
         descr=f"Cada cliente elegível fica no grupo alvo com probabilidade de {TARGET_SHARE_PCT}%; os restantes formam o grupo "
               "de controlo, que não é contactado e mede o efeito da campanha",
         basis="Regra interna de medição do efeito das campanhas (grupo de controlo aleatório)",
         conds=[C("cliente_elegivel", "=", "Sim", "Cliente elegível para a campanha")],
         acts=[A("probabilidade_alvo", TARGET_SHARE_PCT, "Sortear o cliente para o grupo alvo")]),
    dict(n=37, ref=None, code="MKT-CONSENTIMENTO", name="Contacto só por um canal consentido", dom=7, pdp=10, pep=12, ev=28,
         descr="Um cliente do grupo alvo só é contactado por e-mail, SMS ou telefone se, no dia do contacto, tiver dado o seu "
               "consentimento para esse canal; sem nenhum canal consentido, não é contactado",
         basis="Lei 41/2004, art. 13.º-A (comunicações não solicitadas); RGPD, art. 6.º e 7.º (consentimento)",
         conds=[C("consentimento_canal", "=", "Sim", "Consentimento para o canal no dia do contacto")],
         acts=[A("canal_contacto", "Canal consentido (e-mail, SMS ou telemarketing)", "Contactar pelo canal consentido")]),
    dict(n=38, ref=None, code="MKT-OPOSICAO", name="Oposição a um canal respeitada", dom=7, pdp=10, pep=12, ev=28,
         descr="Um cliente que se opôs a um canal depois de um contacto de campanha não volta a ser contactado por esse canal",
         basis="RGPD, art. 21.º, n.º 2 e 3 (oposição ao marketing direto); Lei 41/2004, art. 13.º-A",
         conds=[C("oposicao_canal", "=", "Sim", "Oposição registada depois de uma campanha anterior")],
         acts=[A("contacto_canal", "Excluído do canal", "Não contactar por esse canal")]),
]
# The rules SnowTelco's campaigns follow: their SID class is the campaign rule (MKT_CAMPAIGN_RULE).
CAMPAIGN_RULES = ("CC-SAIDA", "MKT-GRUPO-CONTROLO", "MKT-CONSENTIMENTO", "MKT-OPOSICAO")
# The actions that set a price (the add-on pack's, the EU fair-use and permanent-roaming surcharges)
# are product-offering-price policies, with their values and variables: variable -> the offering
# price it sets (catalog.py OFFER_PRICE 2001 add-on pack, rating.py 3016 surcharge per MB);
# catalog_links.py links them to those prices.
PRICE_VARIABLES = {"preco_pacote": 2001, "preco_sobretaxa_mb": 3016}
PRICE_ACTIONS = sorted(r["n"] * 10 + k for r in RULES for k, a in enumerate(r["acts"], start=1) if a["var"] in PRICE_VARIABLES)
PRICE_VALUES = sorted(r["n"] * 100 + 50 + k for r in RULES for k, a in enumerate(r["acts"], start=1) if a["var"] in PRICE_VARIABLES)
_EXISTING = {  # names and descriptions of the rules other modules load, for the catalogue's text
    1: "Lembrete de pagamento", 2: "Suspensão do serviço", 3: "Rescisão e abate ao ativo",
    4: "Pontos por fatura paga", 5: "Pontos a dobrar no mês de aniversário", 6: "Pontos por carregamento", 7: "Bónus de adesão",
    8: "Bónus por indicação de amigo", 9: "Saldo transitado", 10: "Resgate de pontos", 11: "Anulação de pontos na cessação do contrato",
    12: "Estorno de comissão por cessação nos primeiros 180 dias", 13: "Débito do plafond pelo consumo de dados",
    14: "Velocidade reduzida a 128 kbps ao esgotar o plafond", 15: "Pacote adicional de 5 GB", 16: "Renovação mensal do plafond",
}


def rule_id(r: dict) -> str:
    return sid(r["ref"][0], str(r["ref"][1])) if r["ref"] else sid("POL_RULE", str(r["n"]))


def _rows():
    """Flatten the catalogue into rows for the VALUES sources."""
    var_k = {code: k for k, code in enumerate(list(VARIABLES) + list(TIME_PERIODS) + list(CAMPAIGN_VARIABLES), start=1)}
    rules, conds, acts, stmts = [], [], [], []
    for r in RULES:
        name = r.get("name") or _EXISTING[r["n"]]
        rules.append((r["n"], r["code"], name, r.get("descr"), r["dom"], r["pdp"], r["pep"], r["ev"], r["basis"], r["ref"] is None))
        for k, c in enumerate(r["conds"], start=1):
            grp = c["group"] or 10 + k   # ungrouped conditions each form their own ANDed group
            conds.append((r["n"], k, r["n"] * 10 + k, c["descr"], grp, c["neg"]))
            stmts.append((r["n"] * 100 + k, r["n"], "C", r["n"] * 10 + k, var_k[c["var"]], OP[c["op"]], str(c["value"]),
                          c["code"] or "", c["descr"]))
        for k, a in enumerate(r["acts"], start=1):
            acts.append((r["n"], k, r["n"] * 10 + k, a["descr"]))
            stmts.append((r["n"] * 100 + 50 + k, r["n"], "A", r["n"] * 10 + k, var_k[a["var"]], OP[":="], str(a["value"]),
                          a["code"] or "", a["descr"]))
    # A text variable's allowed strings: the values its statements use.
    used: dict[str, list[str]] = {}
    for r in RULES:
        for c in r["conds"] + r["acts"]:
            used.setdefault(c["var"], []).append(str(c["value"]))
    named = {**VARIABLES, **CAMPAIGN_VARIABLES}
    variables = [(var_k[c], c, *named[c], "; ".join(dict.fromkeys(used.get(c, [])))) for c in named]
    periods = [(var_k[c], c, *TIME_PERIODS[c]) for c in TIME_PERIODS]
    return rules, conds, acts, stmts, variables, periods


def _sources() -> dict:
    rules, conds, acts, stmts, variables, periods = _rows()
    units = {code: REF[code]["unit"] for code in REF}
    stmts = [s + (units.get(s[7], ""), REF[s[7]]["legal_basis"] if s[7] else "") for s in stmts]
    return {
        "rules": vals(["N", "CODE", "NAME", "DESCR", "DOM", "PDP", "PEP", "EV", "BASIS", "IS_NEW"], rules),
        "conds": vals(["RULE_N", "K", "N", "DESCR", "GRP", "NEG"], conds),
        "acts": vals(["RULE_N", "K", "N", "DESCR"], acts),
        "stmts": vals(["N", "RULE_N", "KIND", "PART_N", "VAR_K", "OP_K", "VALUE", "REF_CODE", "DESCR", "UNIT", "REF_BASIS"], stmts),
        "vars": vals(["K", "CODE", "NAME", "TYPE", "DESCR", "STRINGS"], variables),
        "periods": vals(["K", "CODE", "NAME", "TIME_OF_DAY", "DAYS_OF_WEEK", "PERIOD", "DESCR"], periods),
        "ops": vals(["K", "OP", "NAME"], OPERATORS),
        "events": vals(["K", "NAME", "DESCR", "PERIOD"], EVENTS),
        "domains": vals(["K", "CODE", "NAME", "DESCR"], DOMAINS),
        "pdps": vals(["K", "CODE", "NAME", "DESCR"], DECISION_POINTS),
        "peps": vals(["K", "CODE", "NAME", "DESCR"], ENFORCEMENT_POINTS),
    }


def _rule_case(col: str) -> str:
    """SQL CASE giving the SID ID of rule n (existing rules keep the IDs their modules load)."""
    return "CASE " + " ".join(f"WHEN {col} = {r['n']} THEN {rule_id(r)}" for r in RULES) + " END"


def specs() -> list:
    v = _sources()
    s: list = []
    rid = _rule_case("v.N")
    # --- the rule specification every rule follows ------------------------------------------------
    s.append(Entity(
        "POLICY_RULE_SPEC", "(SELECT 1 AS N) x", sid("POL_RULE_SPEC", "1"),
        # CIM PolicyRule/PolicySet codes: execution strategy 2 = do all, sequenced actions 1 = mandatory,
        # decision strategy 2 = all applicable rules
        {"EXECUTION_STRATEGY": "2", "SEQUENCED_ACTIONS": "1",
         "POLICY_EVENT_SELECT_CRITERIA": "'O evento que dispara a regra'",
         "POLICY_CONDITION_SELECT_CRITERIA": "'Todas as condições (forma normal conjuntiva: grupos com E, condições do grupo com OU)'",
         "POLICY_ACTION_SELECT_CRITERIA": "'Todas as ações, pela ordem definida'", "DECISION_STRATEGY": "2",
         "STATUS": "'Ativo'", "VALID_FOR_START_DATE_TIME": SINCE, "ROOT_ENTITY.ID": "'ESP-REGRA-ECA'",
         "ROOT_ENTITY.NAME": "'Regra evento-condição-ação'",
         "ROOT_ENTITY.DESCRIPTION": "'Um evento dispara a regra; se as condições forem verdadeiras, as ações são executadas'"},
        label="policy rule specification (event-condition-action)"))
    # --- the new rules: customer, contact-centre and labour rules ---------------------------------
    rule_cols = {"POLICY_RULE_SPEC_ID": sid("POL_RULE_SPEC", "1"), "POLICY_SET_SPEC_ID": sid("POL_RULE_SPEC", "1"),
                 "HAS_SUB_RULES": "FALSE", "IS_CNF": "TRUE", "IS_MANDATORY_EVALUATION": "TRUE",
                 "USAGE": "CASE v.DOM WHEN 1 THEN 'Faturação' WHEN 2 THEN 'Roaming na UE/EEE' WHEN 5 THEN 'Atendimento ao cliente' "
                          "WHEN 7 THEN 'Campanhas de marketing' ELSE 'Recursos humanos do contact center' END",
                 "KEY_WORDS": "v.BASIS", "ROOT_ENTITY.ID": "v.CODE", "ROOT_ENTITY.NAME": "v.NAME",
                 "ROOT_ENTITY.DESCRIPTION": "v.DESCR || ' (' || v.BASIS || ')'"}
    campaign = "v.CODE IN (" + ", ".join(f"'{c}'" for c in CAMPAIGN_RULES) + ")"
    s.append(Entity("POLICY_RULE", v["rules"], sid("POL_RULE", "v.N"), rule_cols, where=f"v.IS_NEW AND NOT {campaign}",
                    label="customer, contact-centre and labour rules"))
    # The outbound-call window (telesales only with consent) and the target draw, consent and opt-out
    # rules govern the campaigns' waves (interactions_links.py links each campaign to them).
    s.append(Entity("MKT_CAMPAIGN_RULE", v["rules"], sid("POL_RULE", "v.N"), rule_cols, where=f"v.IS_NEW AND {campaign}",
                    label="campaign rules (outbound calls, target draw, consent, opt-outs)"))
    s.append(Link("SPECIFIES_POLIC_RULE", v["rules"], {"POLICY_RULE_BASE_ID": rid, "POLICY_RULE_SPEC_ID": sid("POL_RULE_SPEC", "1")},
                  label="every rule -> the event-condition-action specification"))

    # --- events ------------------------------------------------------------------------------------
    s.append(Entity(
        "POLICY_EVENT_ATOMIC", v["events"], sid("POL_EVENT", "v.K"),
        {"EVENT_SEQUENCE_NUMBER": "1", "HAS_EVENT_EVALUATED": "1",
         "ROOT_ENTITY.ID": "'EV-' || LPAD(v.K::VARCHAR, 2, '0')", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
        label="policy events"))
    s.append(Link("POLICY_RULE_IS_TRIGGERED_BY", v["rules"], {"POLICY_EVENT_ID": sid("POL_EVENT", "v.EV"), "POLICY_RULE_BASE_ID": rid},
                  label="rule -> the event that triggers it"))
    # The details classes are entities (ENTITY -> ROOT_ENTITY), not plain links.
    s.append(Entity(
        "EVENT_TRIGGER_DETAILS", f"{v['rules']} JOIN (SELECT * FROM {v['events']}) e ON e.K = v.EV", sid("POL_TRIGGER", "v.N"),
        {"TRIGGER_PERIOD": "e.PERIOD", "TRIGGER_CONSTRAINTS": "'Avaliada a cada ' || LOWER(e.NAME)", "RETRY_NUMBER": "0",
         "POLICY_RULE_BASE_ID": rid, "POLICY_EVENT_BASE_ID": sid("POL_EVENT", "v.EV"),
         "ROOT_ENTITY.ID": "'DSP-' || v.CODE", "ROOT_ENTITY.NAME": "'Disparo de ' || v.CODE || ': ' || e.NAME"},
        label="when each event is evaluated for the rule"))

    # --- variables, time periods, operators -------------------------------------------------------
    var_cols = {"ALLOWED_VALUE_TYPES": "v.TYPE", "ROOT_ENTITY.ID": "'VAR-' || v.CODE", "ROOT_ENTITY.NAME": "v.NAME",
                "ROOT_ENTITY.DESCRIPTION": "v.DESCR"}
    s.append(Entity("STRING_VARIABLE", v["vars"], sid("POL_VARIABLE", "v.K"), {**var_cols, "VARIABLE_STRING_LIST": "NULLIF(v.STRINGS, '')"},
                    where="v.TYPE = 'texto'", label="text policy variables (string variables, with the strings their statements use)"))
    price_vars = "(" + ", ".join(f"'{c}'" for c in PRICE_VARIABLES) + ")"
    s.append(Entity("VARIABLE_STANDARD", v["vars"], sid("POL_VARIABLE", "v.K"), var_cols,
                    where=f"v.TYPE <> 'texto' AND v.CODE NOT IN {price_vars}", label="the other policy variables (numbers, amounts, yes/no)"))
    s.append(Entity("PROD_OFFER_PRICE_POLICY_VARIABLE", v["vars"], sid("POL_VARIABLE", "v.K"),
                    {**{c: e for c, e in var_cols.items() if c != "ALLOWED_VALUE_TYPES"},
                     "PRODUCT_OFFERING_PRICE_ID": "CASE v.CODE " + " ".join(f"WHEN '{c}' THEN {sid('OFFER_PRICE', str(n))}"
                                                                            for c, n in PRICE_VARIABLES.items()) + " END"},
                    where=f"v.CODE IN {price_vars}", label="price variables (the offering price each sets)"))
    s.append(Entity(
        "POLICY_CONDITION_TIME_PERIOD", v["periods"], sid("POL_VARIABLE", "v.K"),
        {"TIME_OF_DAY_MASK": "v.TIME_OF_DAY", "DAY_OF_WEEK_MASK": "v.DAYS_OF_WEEK", "TIME_PERIOD": "v.PERIOD", "IS_LOCAL_TIME": "TRUE",
         "ALLOWED_VALUE_TYPES": "'Período de tempo'", "ROOT_ENTITY.ID": "'VAR-' || v.CODE", "ROOT_ENTITY.NAME": "v.NAME",
         "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
        label="time-period variables (opening hours, outbound window, night period, regulation validity)"))
    s.append(Entity("POLICY_OPERATOR", v["ops"], sid("POL_OPERATOR", "v.K"),
                    {"OP_TYPE": "v.K", "ROOT_ENTITY.ID": "v.OP", "ROOT_ENTITY.NAME": "v.NAME"}, label="policy operators"))

    # --- conditions and actions -----------------------------------------------------------------------
    crid = _rule_case("v.RULE_N")
    s.append(Entity(
        "POLICY_CONDITION_ATOMIC", v["conds"], sid("POL_CONDITION", "v.N"),
        {"CONDITION_SEQUENCE_NUMBER": "v.K", "HAS_EVALUATED": "1", "ROOT_ENTITY.ID": "'CND-' || v.RULE_N || '-' || v.K",
         "ROOT_ENTITY.NAME": "v.DESCR", "ROOT_ENTITY.DESCRIPTION": "IFF(v.NEG, 'Condição negada (NÃO): ', 'Condição: ') || v.DESCR"},
        label="policy conditions"))
    s.append(Link("POLICY_RULE_EVALUATES", v["conds"], {"POLICY_CONDITION_ID": sid("POL_CONDITION", "v.N"), "POLICY_RULE_ID": crid},
                  label="rule -> its conditions"))
    s.append(Entity("POLICY_CONDITION_RULE_DETAILS", v["conds"], sid("POL_CONDITION_DETAIL", "v.N"),
                    {"GROUP_NUMBER": "v.GRP", "IS_NEGATED": "v.NEG", "POLICY_RULE_BASE_ID": crid,
                     "POLICY_CONDITION_ID": sid("POL_CONDITION", "v.N"), "ROOT_ENTITY.ID": "'CND-' || v.RULE_N || '-' || v.K || '-G'",
                     "ROOT_ENTITY.NAME": "'Grupo ' || v.GRP || IFF(v.NEG, ' (negada)', '')"},
                    label="condition groups (CNF) and negation"))
    price_acts = "(" + ", ".join(str(n) for n in PRICE_ACTIONS) + ")"
    for leaf, where, label in (("POLICY_ACTION_ATOMIC", f"v.N NOT IN {price_acts}", "policy actions"),
                               ("PROD_OFFER_PRICE_ACTION", f"v.N IN {price_acts}", "policy actions that set a price")):
        s.append(Entity(
            leaf, v["acts"], sid("POL_ACTION", "v.N"),
            {"ACTION_SEQUENCE_NUMBER": "v.K", "HAS_EXECUTED": "1", "HAS_SUB_ACTIONS": "FALSE",
             "ROOT_ENTITY.ID": "'ACT-' || v.RULE_N || '-' || v.K", "ROOT_ENTITY.NAME": "v.DESCR"},
            where=where, label=label))
    s.append(Link("POLICY_RULE_TRIGGERS", v["acts"], {"POLICY_ACTION_ID": sid("POL_ACTION", "v.N"), "POLICY_RULE_ID": crid},
                  label="rule -> its actions"))
    s.append(Entity("POLICY_ACTION_RULE_DETAILS", v["acts"], sid("POL_ACTION_DETAIL", "v.N"),
                    {"ORDER_VALUE": "v.K", "POLICY_RULE_BASE_ID": crid, "POLICY_ACTION_ID": sid("POL_ACTION", "v.N"),
                     "ROOT_ENTITY.ID": "'ACT-' || v.RULE_N || '-' || v.K || '-O'", "ROOT_ENTITY.NAME": "'Ação ' || v.K"},
                    label="action order"))

    # --- statements: variable, operator, value ---------------------------------------------------------
    stm = f"{v['stmts']} JOIN (SELECT * FROM {v['ops']}) o ON o.K = v.OP_K"
    var_name = f"(SELECT K, CODE FROM {v['vars']} UNION ALL SELECT K, CODE FROM {v['periods']}) w"
    stm = f"{stm} JOIN {var_name} ON w.K = v.VAR_K"
    s.append(Entity(
        "POLICY_STATEMENT", stm, sid("POL_STATEMENT", "v.N"),
        {"POLICY_CONDITION_ATOMIC_ID": f"IFF(v.KIND = 'C', {sid('POL_CONDITION', 'v.PART_N')}, NULL)",
         "POLICY_ACTION_ATOMIC_ID": f"IFF(v.KIND = 'A', {sid('POL_ACTION', 'v.PART_N')}, NULL)",
         "POLICY_OPERATOR_ID": sid("POL_OPERATOR", "v.OP_K"), "KEY_WORDS": "NULLIF(v.REF_CODE, '')",
         "ROOT_ENTITY.ID": "'STM-' || v.N", "ROOT_ENTITY.NAME": "w.CODE || ' ' || o.OP || ' ' || v.VALUE",
         "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
        label="policy statements (variable operator value)"))
    s.append(Link("USES_VARIABLE", v["stmts"], {"POLICY_VARIABLE_ID": sid("POL_VARIABLE", "v.VAR_K"), "POLICY_STATEMENT_ID": sid("POL_STATEMENT", "v.N")},
                  label="statement -> variable"))
    # Each value takes the class of its variable: the yes/no variables' values are Boolean values, the
    # text variables' string values, the prices the price actions set product-offering-price values;
    # time periods, numbers and amounts stay standard values.
    val_src = f"{v['stmts']} LEFT JOIN (SELECT K, TYPE FROM {v['vars']}) t ON t.K = v.VAR_K"
    val_cols = {"KEY_WORDS": "NULLIF(v.REF_CODE, '')", "ROOT_ENTITY.ID": "'VAL-' || v.N", "ROOT_ENTITY.NAME": "LEFT(v.VALUE, 250)",
                "ROOT_ENTITY.DESCRIPTION": "IFF(v.REF_CODE = '', NULL, 'reference/' || IFF(v.REF_CODE LIKE 'FUP%' OR v.REF_CODE LIKE 'PRT%' "
                                           "OR v.REF_CODE LIKE 'EXIT%', 'policy_rules.csv', 'care_rules.csv') || ' ' || v.REF_CODE || ' [' || v.UNIT "
                                           "|| ']: ' || v.REF_BASIS)"}
    price_vals = "(" + ", ".join(str(n) for n in PRICE_VALUES) + ")"
    for leaf, typed, where, label in (
            ("BOOLEAN_VALUE", {"VALUE_BOOLEAN_LIST": "v.VALUE = 'Sim'"}, "t.TYPE = 'booleano'", "policy values of the yes/no variables"),
            ("STRING_VALUE", {"VALUE_STRING_LIST": "v.VALUE"}, "t.TYPE = 'texto'", "policy values of the text variables"),
            ("VALUE_STANDARD", {}, f"COALESCE(t.TYPE NOT IN ('booleano', 'texto'), TRUE) AND v.N NOT IN {price_vals}",
             "the other policy values (numbers, amounts, time periods), from the reference rules where they come from one"),
            ("PROD_OFFER_PRICE_POLICY_VALUE", {}, f"v.N IN {price_vals}", "the prices the price actions set")):
        s.append(Entity(leaf, val_src, sid("POL_VALUE", "v.N"), {**val_cols, **typed}, where=where, label=label))
    s.append(Link("USES_VALUE", v["stmts"], {"POLICY_VALUE_ID": sid("POL_VALUE", "v.N"), "POLICY_STATEMENT_ID": sid("POL_STATEMENT", "v.N")},
                  label="statement -> value"))

    # --- domains, decision and enforcement points ----------------------------------------------------
    s.append(Entity("POLICY_DOMAIN", v["domains"], sid("POL_DOMAIN", "v.K"),
                    {"ROOT_ENTITY.ID": "v.CODE", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
                    label="policy domains"))
    s.append(Entity("POLICY_APPLIES_TO_DETAILS", f"{v['rules']} JOIN (SELECT * FROM {v['domains']}) d ON d.K = v.DOM",
                    sid("POL_APPLIES", "v.N"),
                    {"OPERATOR_ACCESS": "'Leitura e alteração pela área ' || d.NAME",
                     "RESOURCE_ACCESS": "'Clientes, faturas e registos da área ' || d.NAME", "POLICY_ID": rid,
                     "POLICY_DOMAIN_ID": sid("POL_DOMAIN", "v.DOM"), "ROOT_ENTITY.ID": "'DOM-' || v.CODE",
                     "ROOT_ENTITY.NAME": "v.CODE || ' no domínio ' || d.NAME"},
                    label="rule -> its domain"))
    for leaf, code, src, label in (("POLICY_DECISION_POINT", "POL_DECISION_POINT", "pdps", "decision points (systems that evaluate rules)"),
                                   ("POLICY_ENFORCEMENT_POINT", "POL_ENFORCEMENT_POINT", "peps", "enforcement points (where actions take effect)")):
        s.append(Entity(leaf, v[src], sid(code, "v.K"),
                        {"ROOT_ENTITY.ID": "v.CODE", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"}, label=label))
    s.append(Link("POLICY_APP_USES_POLICY", v["rules"], {"POLICY_ID": rid, "POLICY_APPLICATION_ID": sid("POL_DECISION_POINT", "v.PDP")},
                  label="decision point -> rules it evaluates"))
    s.append(Link("POLICY_APP_USES_POLICY", v["rules"], {"POLICY_ID": rid, "POLICY_APPLICATION_ID": sid("POL_ENFORCEMENT_POINT", "v.PEP")},
                  label="enforcement point -> rules it carries out"))
    pairs = f"(SELECT DISTINCT PDP, PEP FROM {v['rules']}) p"
    s.append(Entity("PEP_DIRECTION_DETAILS", pairs, sid("POL_PEP_DIRECTION", "p.PDP * 100 + p.PEP"),
                  {"ROOT_ENTITY.ID": "'PDP' || p.PDP || '-PEP' || p.PEP",
                   "PEP_COM_M_METHOD": "CASE p.PEP " + " ".join(f"WHEN {k} THEN {m[0]}" for k, m in PEP_METHOD.items()) + " END",
                   "PEP_REQUEST_TIME_PERIOD": "IFF(p.PEP IN (1, 6, 10), 'No fecho do período', 'Imediato') || ' - ' || CASE p.PEP "
                                              + " ".join(f"WHEN {k} THEN '{m[1]}'" for k, m in PEP_METHOD.items()) + " END",
                   "POLICY_DECISION_POINT_ID": sid("POL_DECISION_POINT", "p.PDP"),
                   "POLICY_ENFORCEMENT_POINT_ID": sid("POL_ENFORCEMENT_POINT", "p.PEP")},
                  label="decision point -> enforcement point it directs"))
    return s
