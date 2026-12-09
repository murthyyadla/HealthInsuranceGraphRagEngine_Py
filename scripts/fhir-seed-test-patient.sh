#!/usr/bin/env bash
# Creates a SYNTHETIC test member on a FHIR R4 server (default: the public HAPI test server), for
# local development of the FHIR member-record lookup. Safe to re-run: both resources are created
# only if absent (FHIR conditional create).
#
#   Patient   identifier urn:myhealthinsure:member|M-1001 (the dev token's member_id)
#   Condition active, ICD-10-CM M23.26 Lateral Meniscus Tear (seeded in the graph as C001)
#
# The public HAPI server is world-readable and periodically wiped: put made-up data only on it,
# and re-run this script when lookups stop finding the condition.
set -euo pipefail

BASE="${FHIR_BASE_URL:-https://hapi.fhir.org/baseR4}"
SYSTEM="${FHIR_MEMBER_IDENTIFIER_SYSTEM:-urn:myhealthinsure:member}"
MEMBER="${1:-M-1001}"
CURL=(curl -sS --fail-with-body --max-time 20 -H 'Content-Type: application/fhir+json' -H 'Accept: application/fhir+json')

"${CURL[@]}" -X POST "$BASE/Patient" -o /dev/null \
  -H "If-None-Exist: identifier=$SYSTEM|$MEMBER" \
  -d @- <<JSON
{"resourceType":"Patient","active":true,
 "identifier":[{"system":"$SYSTEM","value":"$MEMBER"}],
 "name":[{"family":"Synthetic","given":["Test"],"text":"Synthetic Test Member (not a real person)"}],
 "meta":{"tag":[{"system":"urn:myhealthinsure:tag","code":"synthetic-test-data"}]}}
JSON
# A conditional create of an existing resource may return an empty body: look the patient up.
patient_id=$("${CURL[@]}" "$BASE/Patient?identifier=$SYSTEM%7C$MEMBER&_elements=id" \
  | python3 -I -c 'import json,sys; e=json.load(sys.stdin).get("entry") or []; print(e[0]["resource"]["id"] if e else "")')
[ -n "$patient_id" ] || { echo "Patient $MEMBER not found after create" >&2; exit 1; }

"${CURL[@]}" -X POST "$BASE/Condition" \
  -H "If-None-Exist: subject=Patient/$patient_id&code=http://hl7.org/fhir/sid/icd-10-cm|M23.26" \
  -d @- >/dev/null <<JSON
{"resourceType":"Condition",
 "clinicalStatus":{"coding":[{"system":"http://terminology.hl7.org/CodeSystem/condition-clinical","code":"active"}]},
 "code":{"coding":[{"system":"http://hl7.org/fhir/sid/icd-10-cm","code":"M23.26","display":"Lateral Meniscus Tear"}]},
 "subject":{"reference":"Patient/$patient_id"},
 "meta":{"tag":[{"system":"urn:myhealthinsure:tag","code":"synthetic-test-data"}]}}
JSON

echo "Synthetic member $MEMBER is Patient/$patient_id on $BASE, with an active M23.26 Condition."
