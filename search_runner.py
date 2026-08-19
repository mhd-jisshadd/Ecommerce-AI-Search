import json
import sys

from query_engine import (
    search_database,
    get_unique_values
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


question = sys.argv[1]

results = search_database(
    question,
    top_k=5
)

values = []

if results:

    best = results[0]

    values = get_unique_values(
        best["table"],
        best["column"],
        limit=20
    )


response = {
    "results": results,
    "values": values
}


print("RESULT_JSON_START")

print(
    json.dumps(
        response,
        ensure_ascii=False
    )
)

print("RESULT_JSON_END")