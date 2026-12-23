"""Turtle (TM Forum Intent Ontology v3: TR290 v3.8.0, TR292 v3.6.0) for the intents and reports of
intent.py: SQL building the load-time tables L_INTENT_TTL (one expression per intent) and
L_INTENT_REPORT_TTL (one expression and one summary per report).

The shapes follow the validated templates of TR290: an intent is log:allOf its expectations; a
property expectation tests every member of its icm:Target with set:forAll over
icm:valuesOfTargetProperty; reports carry icm:intentHandlingState and icm:intentUpdateState (the
appendix's names, p60), an icm:result per element, icm:Reason for every false one and met:observed
observations on the condition reports. TR290 has no term for an intent derived from another, so a
remediation names its parent through icm:Information with SnowTelco's own st:parentIntent.
SnowTelco's own terms (metrics, member classes, intent managers) use st: <https://snowtelco.example/>;
SID entities are <https://snowtelco.example/{kind}/{SID id}>. Labels quote the SID wording
(Portuguese); report summaries start with the outcome in English (Compliant, Degraded, Accepted),
as the TMF921 handler and the portal's intent monitor expect.
"""
from __future__ import annotations

import re

from .ids import W, sid

PREFIXES = """@prefix icm:  <http://models.tmforum.org/TIO/v3/IntentCommonModel/> .
@prefix imo:  <http://models.tmforum.org/TIO/v3/IntentManagementOntology/> .
@prefix log:  <http://models.tmforum.org/TIO/v3/LogicalOperators/> .
@prefix quan: <http://models.tmforum.org/TIO/v3/QuantityOntology/> .
@prefix set:  <http://models.tmforum.org/TIO/v3/SetOperators/> .
@prefix met:  <http://models.tmforum.org/TIO/v3/MetricsAndObservations/> .
@prefix time: <http://models.tmforum.org/TIO/v3/TimeOntology/> .
@prefix t:    <http://www.w3.org/2006/time#> .
@prefix rdf:  <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd:  <http://www.w3.org/2001/XMLSchema#> .
@prefix st:   <https://snowtelco.example/> .
"""
BASE = "https://snowtelco.example"
# The metric each KPI reports, as a property of the target member (icm:valuesOfTargetProperty).
METRIC = {1: "cellAvailability", 2: "dropRate", 3: "dlUserThroughput", 4: "busyHourPrbOccupancy", 6: "oltAvailability",
          7: "ponPeakOccupancy", 8: "oltBngLatency", 10: "backhaulBusyHourUtilisation", 14: "serviceLevel60s", 17: "abandonRate"}
# Per measured source: the member class, its IRI kind, the SID type code of its key, and its English noun.
MEMBER = {1: ("RadioCell", "cell", "CELL_EQUIPMENT", "cells"), 3: ("Olt", "olt", "OLT_EQUIPMENT", "OLTs"),
          4: ("BackhaulLink", "backhaulLink", "PHYS_LINK", "backhaul links"), 6: ("ContactCentreQueue", "queue", "WF_ORG_ROLE", "queues")}
TECH_EN = {"4G": "LTE", "5G n78": "NR 3.5 GHz", "5G n28": "NR 700 MHz"}
SEP = "\n"


def cat(template: str, **tokens: str) -> str:
    """A Turtle template as a SQL string expression: the text quoted, each {{TOKEN}} replaced by
    the SQL expression given for it (which must not be NULL)."""
    parts = re.split(r"\{\{(\w+)\}\}", template)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 0:
            if part:
                out.append("'" + part.replace("\\", "\\\\").replace("'", "''") + "'")
        else:
            out.append(f"({tokens[part]})")
    return " || ".join(out) or "''"


def lit(expr: str) -> str:
    """A SQL text value made safe inside a Turtle "..." literal (backslash and quote escaped)."""
    return f"REPLACE(REPLACE(COALESCE({expr}, ''), '\\\\', '\\\\\\\\'), '\"', '\\\\\"')"


def num(expr: str) -> str:
    """A number as Turtle wants it in a literal: decimal point, no thousands separator."""
    return f"TO_VARCHAR({expr})"


def stamp(expr: str) -> str:
    """xsd:dateTimeStamp of a Lisbon wall-clock time (TIMESTAMP_NTZ), in UTC."""
    return f"TO_VARCHAR(CONVERT_TIMEZONE('Europe/Lisbon', 'UTC', {expr}), 'YYYY-MM-DD\"T\"HH24:MI:SS\"Z\"')"


def iri(kind: str, sid_expr: str) -> str:
    return f"'<{BASE}/{kind}/' || {sid_expr} || '>'"


def intent_prefix(intent_n: str) -> str:
    return cat(PREFIXES + "@prefix it:   <" + BASE + "/intent/{{ID}}#> .\n\n", ID=sid("INTENT", intent_n))


def member_case(column: str, value: str, what: int) -> str:
    """CASE over the source column picking the MEMBER field `what` (0 class, 1 IRI kind, 3 noun)."""
    whens = " ".join(f"WHEN {s} THEN '{m[what]}'" for s, m in MEMBER.items())
    return f"CASE {column} {whens} END" if value is None else f"CASE {column} {whens} ELSE {value} END"


def member_iri(src: str, obj: str) -> str:
    whens = " ".join(f"WHEN {s} THEN '<{BASE}/{m[1]}/' || {sid(m[2], ('300 + ' + obj) if s == 6 else obj)} || '>'"
                     for s, m in MEMBER.items())
    return f"CASE {src} {whens} END"


def metric_case(kpi: str) -> str:
    return "CASE " + kpi + " " + " ".join(f"WHEN {k} THEN 'st:{v}'" for k, v in METRIC.items()) + " END"


# The condition each KPI expectation states, worded from SID (rule and member).
COND_LABEL = ("e.KPI_NAME || IFF(e.OP = '<', ' de pelo menos ', ' até ') || e.LIMIT_TXT || e.UNIT_TXT || "
              "CASE e.TECHNOLOGY WHEN '4G' THEN ' em cada célula LTE' WHEN '5G n78' THEN ' em cada célula NR 3,5 GHz' "
              "WHEN '5G n28' THEN ' em cada célula NR 700 MHz' ELSE ' em ' || k.TARGET_TXT END || ', todos os dias'")
QUANTITY = "e.LIMIT_TXT || REPLACE(e.UNIT_TXT, ' ', '')"   # "80%", "10Mbit/s", "5ms"
TARGET_TTL = ("CASE WHEN e.TECHNOLOGY = '4G' THEN 'set:resourcesOfType ( st:LteCell )' "
              "WHEN e.TECHNOLOGY LIKE '5G %' THEN 'set:intersection ( [ set:resourcesOfType ( st:NrCell ) ] "
              "[ set:resourcesWithPropertyObject ( st:band st:' || SPLIT_PART(e.TECHNOLOGY, ' ', 2) || ' ) ] )' "
              f"ELSE 'set:resourcesOfType ( st:' || {member_case('e.SRC', None, 0)} || ' )' END")

MONTHLY_REPORTING = """it:reporting a icm:ReportingExpectation , icm:ObservationReportingExpectation ;
    icm:target it:reportingScope ;
    icm:reportDestination st:{{OWNER}} ;
    icm:reportTriggers [ a rdfs:Container ;
                         rdfs:member imo:IntentAccepted , imo:IntentRejected , imo:Complies , imo:Degrades ,
                                     it:MonthWithoutReport ] .
it:reportingScope a icm:Target ;
    icm:intentElements ( it:intent ) .
it:lastReport a t:Instant ;
    t:inXSDDateTime [ imo:timeOfLastReport ( it:intent ) ] .
it:oneMonth a t:Interval ;
    t:hasDuration "P1M"^^xsd:duration .
it:MonthWithoutReport a rdfs:Class ;
    rdfs:subClassOf imo:Event ;
    time:delay ( it:lastReport it:oneMonth ) ;
    imo:eventFor it:intent .
"""
EVENT_REPORTING = """it:reporting a icm:ReportingExpectation , icm:ObservationReportingExpectation ;
    icm:target it:reportingScope ;
    icm:reportDestination st:{{OWNER}} ;
    icm:reportTriggers [ a rdfs:Container ;
                         rdfs:member imo:IntentAccepted , imo:IntentRejected , imo:Complies , imo:Degrades , st:ActionExecuted ] .
it:reportingScope a icm:Target ;
    icm:intentElements ( it:intent ) .
"""

KPI_EXPECTATION = """it:e{{K}} a icm:PropertyExpectation ;
    icm:target it:t{{K}} ;
    log:allOf ( it:c{{K}} ) .
it:t{{K}} a icm:Target ;
    {{TARGET}} .
it:c{{K}} a log:Condition ;
    rdfs:label "{{LABEL}}" ;
    set:forAll ( _:v{{K}}
                 [ icm:valuesOfTargetProperty ( {{METRIC}} ) ]
                 [ quan:{{OPERATOR}} ( _:v{{K}} "{{QUANTITY}}"^^quan:quantity ) ] ) ;
    icm:information it:rule{{K}} .
it:rule{{K}} a icm:Information ;
    rdfs:label "Regra de limiar SID {{RULE_N}} ({{SEVERITY}}): {{RULE_NAME}}" ;
    rdfs:seeAlso <""" + BASE + """/thresholdRule/{{RULE_ID}}> .
"""
KPI_INTENT = """it:intent a icm:Intent ;
    rdfs:label "{{NAME}}" ;
    imo:owner st:{{OWNER}} ;
    imo:handler st:{{HANDLER}} ;
    log:allOf ({{EXPECTATIONS}} it:reporting ) .

{{EXPECTATION_TTL}}
"""
SLA_INTENT = """it:intent a icm:Intent ;
    rdfs:label "{{NAME}}" ;
    imo:owner st:{{OWNER}} ;
    imo:handler st:{{HANDLER}} ;
    log:allOf ( it:assurance it:reporting ) ;
    icm:information it:customers , it:slaSpecification .

it:assurance a icm:PropertyExpectation ;
    icm:target it:services ;
    log:allOf ( it:availability it:restoreTime ) .
it:services a icm:Target ;
    set:intersection ( [ set:resourcesOfType ( st:CustomerFacingService ) ]
                       [ set:resourcesWithPropertyObject ( st:slaSpecification <""" + BASE + """/slaSpec/{{SPEC_ID}}> ) ] ) .
it:availability a log:Condition ;
    rdfs:label "Disponibilidade mensal de cada acesso de pelo menos {{TARGET_PCT}}% (sem força maior)" ;
    set:forAll ( _:availabilityValue
                 [ icm:valuesOfTargetProperty ( st:monthlyAvailability ) ]
                 [ quan:atLeast ( _:availabilityValue "{{TARGET_PCT}}%"^^quan:quantity ) ] ) .
it:restoreTime a log:Condition ;
    rdfs:label "Reposição mais longa de cada acesso no mês até {{RESTORE_H}} h" ;
    set:forAll ( _:restoreValue
                 [ icm:valuesOfTargetProperty ( st:longestRestoreTime ) ]
                 [ quan:atMost ( _:restoreValue "{{RESTORE_H}}h"^^quan:quantity ) ] ) .
it:customers a icm:Information ;
    rdfs:label "{{CUSTOMERS}} clientes com SLA {{TIER_NAME}}" ;
    rdfs:seeAlso <""" + BASE + """/slaSpec/{{SPEC_ID}}> .
it:slaSpecification a icm:Information ;
    rdfs:label "Especificação de SLA {{TIER_NAME}}: objetivos de disponibilidade e reposição" ;
    rdfs:seeAlso <""" + BASE + """/slaSpec/{{SPEC_ID}}> .
"""
CAP_INTENT = """it:intent a icm:Intent ;
    rdfs:label "{{NAME}}" ;
    imo:owner st:{{OWNER}} ;
    imo:handler st:{{HANDLER}} ;
    log:allOf ( it:e1 it:reporting ) ;
    icm:information it:origin .

it:e1 a icm:PropertyExpectation ;
    icm:target it:t1 ;
    log:allOf ( it:c1 ) .
it:t1 a icm:Target ;
    rdfs:member {{MEMBERS}} .
it:c1 a log:Condition ;
    rdfs:label "{{LABEL}}" ;
    set:forAll ( _:v1
                 [ icm:valuesOfTargetProperty ( {{METRIC}} ) ]
                 [ quan:atMost ( _:v1 "{{QUANTITY}}"^^quan:quantity ) ] ) .
it:origin a icm:Information ;
    rdfs:label "Alerta de capacidade {{ALERT_NUMBER}}: {{HOT_DAYS}} dias acima do limite no trimestre revisto" ;
    st:parentIntent <""" + BASE + """/intent/{{PARENT_ID}}#intent> ;
    st:raisedBy <""" + BASE + """/capacityAlert/{{ALERT_ID}}> ;
    rdfs:seeAlso <""" + BASE + """/thresholdRule/{{RULE_ID}}> .
"""


def intent_ttl_sql() -> str:
    exp_block = cat(KPI_EXPECTATION, K="e.EXP_K", TARGET=TARGET_TTL, LABEL=lit(COND_LABEL), METRIC=metric_case("e.KPI_N"),
                    OPERATOR="IFF(e.OP = '<', 'atLeast', 'atMost')", QUANTITY=QUANTITY, RULE_N="e.RULE_N",
                    SEVERITY="r.SEVERITY", RULE_NAME=lit("r.NAME"), RULE_ID=sid("METRIC_THRESHOLD_RULE", "e.RULE_N"))
    kpi = cat(KPI_INTENT + MONTHLY_REPORTING, NAME=lit("i.NAME"), OWNER="i.OWNER", HANDLER="i.HANDLER",
              EXPECTATIONS="x.EXP_LIST", EXPECTATION_TTL="x.EXP_TTL")
    sla = cat(SLA_INTENT + "\n" + MONTHLY_REPORTING, NAME=lit("i.NAME"), OWNER="i.OWNER", HANDLER="i.HANDLER",
              SPEC_ID=sid("SLA_AGREEMENT_SPEC", "i.TIER_N"), TARGET_PCT=num("i.TARGET_PCT"), RESTORE_H=num("i.RESTORE_TARGET_H"),
              CUSTOMERS=num("COALESCE(c.CUSTOMERS, 0)"), TIER_NAME=lit("i.TIER_NAME"))
    cap = cat(CAP_INTENT + "\n" + EVENT_REPORTING, NAME=lit("i.NAME"), OWNER="i.OWNER", HANDLER="i.HANDLER",
              MEMBERS="COALESCE(m.MEMBERS, '')", LABEL=lit("a.KPI_NAME || ' até ' || a.LIMIT_TXT || a.UNIT_TXT || "
                                                       "IFF(a.KIND = 'CELULA', ' nas células 800/1800 MHz do site ', ' na ligação de backhaul do site ') "
                                                       "|| a.SITE_CODE || ', todos os dias'"),
              METRIC="IFF(a.KIND = 'CELULA', 'st:busyHourPrbOccupancy', 'st:backhaulBusyHourUtilisation')",
              QUANTITY="a.LIMIT_TXT || REPLACE(a.UNIT_TXT, ' ', '')", ALERT_NUMBER="a.ALERT_NUMBER", HOT_DAYS=num("a.HOT_DAYS"),
              PARENT_ID=sid("INTENT", "i.PARENT_N"), ALERT_ID=sid("CAPACITY_ALERT", "a.ALERT_N"), RULE_ID=sid("METRIC_THRESHOLD_RULE", "a.RULE_N"))
    member = (f"CASE l.TARGET_KIND WHEN 'CELL' THEN {iri('cell', sid('CELL_EQUIPMENT', 'l.TARGET_N'))} "
              f"ELSE {iri('backhaulLink', sid('PHYS_LINK', 'l.TARGET_N'))} END")
    return f"""
-- The intents' Turtle (TIO v3).
CREATE OR REPLACE TABLE {W}.L_INTENT_TTL AS
WITH x AS (
  SELECT e.INTENT_N, LISTAGG(' it:e' || e.EXP_K, '') WITHIN GROUP (ORDER BY e.EXP_K) AS EXP_LIST,
         LISTAGG({exp_block}, '\\n') WITHIN GROUP (ORDER BY e.EXP_K) AS EXP_TTL
  FROM {W}.L_INTENT_EXPECTATION e
  JOIN {W}.L_INTENT_KPI k ON k.SET_N = e.SET_N
  JOIN {W}.L_PERFORMANCE_RULE r ON r.RULE_N = e.RULE_N
  GROUP BY 1
), m AS (
  SELECT l.INTENT_N, LISTAGG({member}, ' , ') WITHIN GROUP (ORDER BY l.TARGET_N) AS MEMBERS
  FROM {W}.L_INTENT_LINK l WHERE l.TARGET_KIND IN ('CELL', 'LINK') GROUP BY 1
), c AS (
  SELECT t.TIER_N, COUNT(DISTINCT s.CUST_N) AS CUSTOMERS FROM {W}.W_SLA s JOIN {W}.L_PERFORMANCE_TIER t ON t.TIER = s.TIER GROUP BY 1
)
SELECT i.INTENT_N,
       {intent_prefix("i.INTENT_N")} || CASE i.KIND WHEN 'KPI' THEN {kpi} WHEN 'SLA' THEN {sla} ELSE {cap} END AS TTL
FROM {W}.L_INTENT i
LEFT JOIN x ON x.INTENT_N = i.INTENT_N
LEFT JOIN m ON m.INTENT_N = i.INTENT_N
LEFT JOIN c ON c.TIER_N = i.TIER_N
LEFT JOIN {W}.L_INTENT_CAPACITY a ON 100000 + a.ALERT_N = i.INTENT_N;
"""


# --- reports -----------------------------------------------------------------------------------
REPORT_HEAD = """@prefix ir:   <""" + BASE + """/intent/{{ID}}/intentReport/{{SEQ}}#> .

ir:report a icm:IntentReport ;
    icm:about it:intent ;
    icm:reportNumber "{{SEQ}}"^^xsd:positiveInteger ;
    icm:reportGenerated [ a t:Instant ; t:inXSDDateTimeStamp "{{GENERATED}}"^^xsd:dateTimeStamp ] ;
{{STATE}}    icm:intentUpdateState imo:StateNoUpdate ;
    imo:event {{EVENTS}} ;
    imo:owner st:{{OWNER}} ;
    imo:handler st:{{HANDLER}}{{RESULT}} .
{{EVENT_TTL}}
"""
# The intent-level result and its parts, for an evaluated report.
RESULT = """ ;
    icm:result {{RESULT}} ;{{REASON}}
    icm:resultFrom {{PARTS}} , ir:reporting ;
    icm:information ir:period"""
PERIOD = """ir:period a icm:Information , t:Interval ;
    rdfs:label "{{PERIOD_LABEL}}" ;
    t:hasBeginning [ a t:Instant ; t:inXSDDateTimeStamp "{{FROM}}"^^xsd:dateTimeStamp ] ;
    t:hasEnd [ a t:Instant ; t:inXSDDateTimeStamp "{{TO}}"^^xsd:dateTimeStamp ] .
ir:reporting a icm:ReportingExpectationReport ;
    icm:about it:reporting ;
    icm:result true .
"""
OBS = """[ a met:Observation ; met:observedMetric {{METRIC}} ; rdf:value "{{VALUE}}"^^{{TYPE}} ]"""
CONDITION_REPORT = """ir:e{{K}} a icm:PropertyExpectationReport ;
    icm:about it:e{{K}} ;
    icm:result {{RESULT}} ;{{REASON}}
    icm:resultFrom ir:c{{K}} ;
    icm:targetReport ir:t{{K}} .
ir:t{{K}} a icm:TargetReport ;
    icm:about it:t{{K}} ;
    icm:targetCount "{{MEMBERS}}"^^xsd:nonNegativeInteger .
ir:c{{K}} a icm:ConditionReport ;
    icm:about it:{{CONDITION}} ;
    icm:result {{RESULT}} ;{{REASON}}
    rdfs:comment "{{COMMENT}}" ;
    met:observed {{OBSERVATIONS}} .
{{REASON_TTL}}"""
REASON = """ir:r{{K}} a icm:Reason ;
    rdfs:label "{{LABEL}}" ;
    rdfs:comment "{{COMMENT}}" .
"""


def obs(metric: str, value: str, kind: str = "count") -> str:
    """One met:Observation: a count (xsd:nonNegativeInteger) or a quantity with its unit."""
    if kind == "count":
        return cat(OBS, METRIC=f"'{metric}'", VALUE=value, TYPE="'xsd:nonNegativeInteger'")
    return cat(OBS, METRIC=metric if metric.startswith("CASE") or metric.startswith("IFF") else f"'{metric}'",
               VALUE=value, TYPE="'quan:quantity'")


def tf(expr: str) -> str:
    return f"IFF({expr}, 'true', 'false')"


def reason_ref(ok: str, k: str) -> str:
    return f"IFF({ok}, '', '\\n    icm:reason ir:r' || {k} || ' ;')"


def report_ttl_sql() -> str:
    # KPI months: one expectation report per expectation, observations on its condition report.
    share = "ROUND(100 * (m.MEMBERS - m.AFFECTED) / NULLIF(m.MEMBERS, 0), 2)"
    worst = (cat(""" ,
        [ a met:Observation ; met:observedMetric {{METRIC}} ; st:statistic st:worstMemberDay ;
          st:observedResource {{RESOURCE}} ; rdf:value "{{VALUE}}"^^quan:quantity ]""",
                 METRIC=metric_case("e.KPI_N"), RESOURCE=member_iri("e.SRC", "m.WORST_OBJ"),
                 VALUE="TO_VARCHAR(m.WORST_V) || REPLACE(e.UNIT_TXT, ' ', '')"))
    kpi_obs = (obs("st:thresholdCrossings", num("m.CROSSINGS")) + " || ' ,\\n        ' || " +
               obs("st:membersAffected", num("m.AFFECTED")) + " || ' ,\\n        ' || " +
               obs("st:membersCompliantShare", f"{num(share)} || '%'", "quantity") +
               f" || IFF(m.WORST_OBJ IS NULL, '', {worst})")
    noun = ("CASE WHEN e.TECHNOLOGY IS NOT NULL THEN " + "CASE e.TECHNOLOGY " +
            " ".join(f"WHEN '{t}' THEN '{n} cells'" for t, n in TECH_EN.items()) + " END "
            f"ELSE {member_case('e.SRC', None, 3)} END")
    kpi_reason = cat(REASON, K="m.EXP_K", LABEL=lit(COND_LABEL + " || ': não cumprido'"),
                     COMMENT=f"{num('m.AFFECTED')} || ' of ' || {num('m.MEMBERS')} || ' ' || {noun} || ' broke the limit on ' "
                             f"|| {num('m.CROSSINGS')} || ' days; worst ' || TO_VARCHAR(m.WORST_V) || REPLACE(e.UNIT_TXT, ' ', '')")
    kpi_part = cat(CONDITION_REPORT, K="m.EXP_K", RESULT=tf("m.RESULT"), REASON=reason_ref("m.RESULT", "m.EXP_K"),
                   MEMBERS=num("m.MEMBERS"), CONDITION="'c' || m.EXP_K",
                   COMMENT=lit(COND_LABEL + " || IFF(m.RESULT, ': met', ': not met')"), OBSERVATIONS=kpi_obs,
                   REASON_TTL=f"IFF(m.RESULT, '', {kpi_reason})")
    kpi_summary = (f"{noun} || ' ' || {num('m.AFFECTED')} || ' of ' || {num('m.MEMBERS')} || ' affected (' || "
                   f"{num('m.CROSSINGS')} || ' crossings)'")

    # SLA tier months: one expectation, its two conditions (availability, restore time).
    sla_cond = """ir:{{NAME}} a icm:ConditionReport ;
    icm:about it:{{NAME}} ;
    icm:result {{RESULT}} ;{{REASON}}
    rdfs:comment "{{COMMENT}}" ;
    met:observed {{OBSERVATIONS}} .
"""
    sla_parts = []
    for name, aff, worst_v, unit, metric, label in (
            ("availability", "s.AV_AFFECTED", "s.WORST_AV", "%", "st:monthlyAvailability",
             "'Disponibilidade mensal de cada acesso de pelo menos ' || TO_VARCHAR(r.TARGET_PCT) || '%'"),
            ("restoreTime", "s.RS_AFFECTED", "COALESCE(s.WORST_RS, 0)", "h", "st:longestRestoreTime",
             "'Reposição mais longa de cada acesso no mês até ' || TO_VARCHAR(r.RESTORE_TARGET_H) || ' h'")):
        ok = f"{aff} = 0"
        observations = (obs("st:membersAffected", num(aff)) + " || ' ,\\n        ' || " +
                        obs("st:membersCompliantShare", f"{num(f'ROUND(100 * (s.MEMBERS - {aff}) / NULLIF(s.MEMBERS, 0), 2)')} || '%'",
                            "quantity") + " || ' ,\\n        ' || " +
                        cat(OBS.replace("met:observedMetric {{METRIC}}", "met:observedMetric {{METRIC}} ; st:statistic st:worstMemberDay"),
                            METRIC=f"'{metric}'", VALUE=f"TO_VARCHAR(ROUND({worst_v}, 3)) || '{unit}'", TYPE="'quan:quantity'"))
        sla_parts.append(cat(sla_cond, NAME=f"'{name}'", RESULT=tf(ok), REASON=f"IFF({ok}, '', '\\n    icm:reason ir:rSla ;')",
                             COMMENT=lit(label + f" || IFF({ok}, ': met', ': not met')"), OBSERVATIONS=observations))
    sla_reason = cat(REASON, K="'Sla'", LABEL="'SLA não cumprido'",
                     COMMENT=f"{num('s.AFFECTED')} || ' of ' || {num('s.MEMBERS')} || ' SLAs missed availability or restore time ('"
                             f" || {num('s.AV_AFFECTED')} || ' availability, ' || {num('s.RS_AFFECTED')} || ' restore time); credits EUR '"
                             " || TO_VARCHAR(ROUND(s.CREDIT_EUR, 2))")
    sla_ok = "s.AFFECTED = 0"
    sla_body = cat("""ir:assurance a icm:PropertyExpectationReport ;
    icm:about it:assurance ;
    icm:result {{RESULT}} ;{{REASON}}
    icm:resultFrom ir:availability , ir:restoreTime ;
    icm:targetReport ir:services .
ir:services a icm:TargetReport ;
    icm:about it:services ;
    icm:targetCount "{{MEMBERS}}"^^xsd:nonNegativeInteger .
{{AV}}{{RS}}{{REASON_TTL}}""", RESULT=tf(sla_ok), REASON=f"IFF({sla_ok}, '', '\\n    icm:reason ir:rSla ;')",
                   MEMBERS=num("s.MEMBERS"), AV=sla_parts[0], RS=sla_parts[1], REASON_TTL=f"IFF({sla_ok}, '', {sla_reason})")

    # Capacity remediations: the alert's hot days (accepted), the go-live, and the check after 30 days.
    cap_ok = "COALESCE(r.COMPLIANT, FALSE)"
    cap_obs = (f"CASE r.STAGE WHEN 'VERIFICACAO' THEN " +
               obs("IFF(a.KIND = 'CELULA', 'st:busyHourPrbOccupancy', 'st:backhaulBusyHourUtilisation')",
                   "TO_VARCHAR(a.BEFORE_V) || '%'", "quantity").replace("met:observedMetric", "st:statistic st:mean30DaysBefore ; met:observedMetric")
               + " || ' ,\\n        ' || " +
               obs("IFF(a.KIND = 'CELULA', 'st:busyHourPrbOccupancy', 'st:backhaulBusyHourUtilisation')",
                   "TO_VARCHAR(a.AFTER_V) || '%'", "quantity").replace("met:observedMetric", "st:statistic st:mean30DaysAfter ; met:observedMetric")
               + " || ' ,\\n        ' || " + obs("st:daysOverLimitAfter", num("COALESCE(a.HOT_AFTER, 0)")) +
               " ELSE " + obs("st:daysOverLimitInReview", num("a.HOT_DAYS")) + " END")
    cap_comment = ("CASE r.STAGE WHEN 'VERIFICACAO' THEN 'Most days over the limit in the 30 days after go-live: ' || "
                   "TO_VARCHAR(COALESCE(a.HOT_AFTER, 0)) || ' (the review orders an upgrade at ' || TO_VARCHAR(a.REVIEW_HOT_DAYS) || ')' "
                   "WHEN 'EXECUCAO' THEN 'Upgrade live on ' || TO_VARCHAR(a.LIVE_ON) || '; checked after 30 days in service' "
                   "ELSE TO_VARCHAR(a.HOT_DAYS) || ' days over the limit in the quarter reviewed' END")
    cap_part = cat(CONDITION_REPORT, K="1", RESULT=tf(cap_ok), REASON=reason_ref(cap_ok, "1"),
                   MEMBERS=f"(SELECT COUNT(*) FROM {W}.L_INTENT_LINK l WHERE l.INTENT_N = r.INTENT_N AND l.TARGET_KIND IN ('CELL', 'LINK'))",
                   CONDITION="'c1'", COMMENT=lit(f"{cap_comment} || IFF({cap_ok}, ': met', ': not met')"), OBSERVATIONS=cap_obs,
                   REASON_TTL=f"IFF({cap_ok}, '', {cat(REASON, K='1', LABEL=chr(39) + 'Capacidade ainda não reposta' + chr(39), COMMENT=lit(cap_comment))})")

    events = ("CASE WHEN r.STAGE = 'ACEITE' THEN 'ir:accepted' "
              "WHEN r.STAGE = 'EXECUCAO' THEN 'ir:executed' "
              "WHEN r.STAGE = 'VERIFICACAO' THEN IFF(r.COMPLIANT, 'ir:complies', 'ir:degrades') "
              "WHEN r.PREV_COMPLIANT IS DISTINCT FROM r.COMPLIANT THEN 'ir:timer , ' || IFF(r.COMPLIANT, 'ir:complies', 'ir:degrades') "
              "ELSE 'ir:timer' END")
    event_ttl = ("CASE WHEN r.STAGE = 'ACEITE' THEN 'ir:accepted a imo:IntentAccepted .\\n' "
                 "WHEN r.STAGE = 'EXECUCAO' THEN 'ir:executed a st:ActionExecuted .\\nst:ActionExecuted rdfs:subClassOf imo:Event .\\n' "
                 "WHEN r.STAGE = 'VERIFICACAO' THEN IFF(r.COMPLIANT, 'ir:complies a imo:Complies .\\n', 'ir:degrades a imo:Degrades .\\n') "
                 "ELSE 'ir:timer a it:MonthWithoutReport .\\n' || CASE WHEN r.PREV_COMPLIANT IS DISTINCT FROM r.COMPLIANT "
                 "THEN IFF(r.COMPLIANT, 'ir:complies a imo:Complies .\\n', 'ir:degrades a imo:Degrades .\\n') ELSE '' END END")
    state = ("CASE WHEN r.COMPLIANT IS NULL THEN '' "
             "ELSE '    icm:intentHandlingState ' || IFF(r.COMPLIANT, 'imo:StateCompliant', 'imo:StateDegraded') || ' ;\\n' END")
    parts = "CASE r.KIND WHEN 'KPI' THEN k.PARTS WHEN 'SLA' THEN 'ir:assurance' ELSE 'ir:e1' END"
    result = f"IFF(r.COMPLIANT IS NULL, '', {cat(RESULT, RESULT=tf('r.COMPLIANT'), REASON=chr(39) * 2, PARTS=parts)})"
    period_label = ("CASE WHEN r.STAGE = 'MENSAL' THEN 'Mês observado: ' || TO_VARCHAR(r.MONTH_START, 'YYYY-MM') "
                    "WHEN r.STAGE = 'VERIFICACAO' THEN '30 dias depois da entrada em serviço' ELSE 'Trimestre revisto' END")
    p_from = ("CASE WHEN r.STAGE = 'MENSAL' THEN r.MONTH_START::TIMESTAMP_NTZ "
              "WHEN r.STAGE = 'VERIFICACAO' THEN a.LIVE_ON::TIMESTAMP_NTZ ELSE a.ORDER_Q::TIMESTAMP_NTZ END")
    p_to = ("CASE WHEN r.STAGE = 'MENSAL' THEN DATEADD(month, 1, r.MONTH_START)::TIMESTAMP_NTZ "
            "WHEN r.STAGE = 'VERIFICACAO' THEN DATEADD(day, 30, a.LIVE_ON)::TIMESTAMP_NTZ "
            "ELSE DATEADD(quarter, 1, a.ORDER_Q)::TIMESTAMP_NTZ END")
    period = f"IFF(r.COMPLIANT IS NULL, '', {cat(PERIOD, PERIOD_LABEL=lit(period_label), FROM=stamp(p_from), TO=stamp(p_to))})"
    body = ("CASE WHEN r.COMPLIANT IS NULL THEN '' WHEN r.KIND = 'KPI' THEN k.BODY WHEN r.KIND = 'SLA' THEN " + sla_body +
            " ELSE " + cap_part + " END")
    head = cat(REPORT_HEAD, ID=sid("INTENT", "r.INTENT_N"), SEQ=num("r.SEQ"), GENERATED=stamp("r.TS"), STATE=state, EVENTS=events,
               OWNER="r.OWNER", HANDLER="r.HANDLER", RESULT=result, EVENT_TTL=event_ttl)
    month = "TO_VARCHAR(r.MONTH_START, 'YYYY-MM')"
    outcome = "CASE WHEN r.STAGE = 'ACEITE' AND r.COMPLIANT IS NULL THEN 'Accepted' WHEN r.COMPLIANT THEN 'Compliant' ELSE 'Degraded' END"
    descr = (f"{outcome} || ': ' || CASE "
             "WHEN r.STAGE = 'ACEITE' AND r.KIND IN ('KPI', 'SLA') THEN 'intent accepted; monthly reports follow' "
             f"WHEN r.KIND = 'KPI' THEN {month} || ': ' || k.SUMMARY "
             f"WHEN r.KIND = 'SLA' THEN {month} || ': ' || {num('s.AFFECTED')} || ' of ' || {num('s.MEMBERS')} || "
             "' SLAs missed availability or restore time' "
             f"WHEN r.STAGE = 'ACEITE' THEN 'accepted from capacity alert ' || a.ALERT_NUMBER || ', ' || {num('a.HOT_DAYS')} || "
             "' days over the limit in the quarter reviewed' "
             "WHEN r.STAGE = 'EXECUCAO' THEN 'upgrade live on ' || TO_VARCHAR(a.LIVE_ON) || ', checked after 30 days' "
             f"ELSE 'mean ' || TO_VARCHAR(a.BEFORE_V) || '% before, ' || TO_VARCHAR(a.AFTER_V) || '% after; at most ' || "
             f"{num('COALESCE(a.HOT_AFTER, 0)')} || ' days over the limit in 30 days' END")
    return f"""
-- The reports' Turtle (TIO v3) and summaries.
CREATE OR REPLACE TABLE {W}.L_INTENT_REPORT_TTL AS
WITH r AS (
  SELECT r.*, i.KIND, i.OWNER, i.HANDLER, i.TARGET_PCT, i.RESTORE_TARGET_H,
         LAG(r.COMPLIANT) OVER (PARTITION BY r.INTENT_N ORDER BY r.SEQ) AS PREV_COMPLIANT
  FROM {W}.L_INTENT_REPORT r JOIN {W}.L_INTENT i ON i.INTENT_N = r.INTENT_N
), k AS (
  SELECT m.INTENT_N, m.MONTH_START,
         LISTAGG('ir:e' || m.EXP_K, ' , ') WITHIN GROUP (ORDER BY m.EXP_K) AS PARTS,
         LISTAGG({kpi_part}, '\\n') WITHIN GROUP (ORDER BY m.EXP_K) AS BODY,
         LISTAGG({kpi_summary}, '; ') WITHIN GROUP (ORDER BY m.EXP_K) AS SUMMARY
  FROM {W}.L_INTENT_KPI_MONTH m
  JOIN {W}.L_INTENT_EXPECTATION e ON e.INTENT_N = m.INTENT_N AND e.EXP_K = m.EXP_K
  JOIN {W}.L_INTENT_KPI k ON k.SET_N = e.SET_N
  GROUP BY 1, 2
)
SELECT r.INTENT_N, r.SEQ,
       {intent_prefix("r.INTENT_N")} || {head} || {period} || {body} AS TTL,
       {descr} AS DESCR
FROM r
LEFT JOIN k ON k.INTENT_N = r.INTENT_N AND k.MONTH_START = r.MONTH_START AND r.STAGE = 'MENSAL'
LEFT JOIN {W}.L_INTENT_SLA_MONTH s ON s.INTENT_N = r.INTENT_N AND s.MONTH_START = r.MONTH_START AND r.STAGE = 'MENSAL'
LEFT JOIN {W}.L_INTENT_CAPACITY a ON 100000 + a.ALERT_N = r.INTENT_N;
"""
