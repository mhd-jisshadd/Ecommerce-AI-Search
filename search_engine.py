import json
import re

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# =====================================================
# PATHS
# =====================================================

INDEX_PATH = "models/erp_search.index"
RECORDS_PATH = "models/search_records.json"


# =====================================================
# LOAD MODEL
# =====================================================

print("\nLoading AI model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("✅ Model loaded")


# =====================================================
# LOAD FAISS
# =====================================================

print("Loading FAISS index...")

index = faiss.read_index(
    INDEX_PATH
)

print(
    f"✅ FAISS index loaded: {index.ntotal} records"
)


# =====================================================
# LOAD RECORDS
# =====================================================

with open(
    RECORDS_PATH,
    "r",
    encoding="utf-8"
) as file:

    records = json.load(file)


print(
    f"✅ Search records loaded: {len(records)}"
)


# =====================================================
# TEXT NORMALIZATION
# =====================================================

def normalize_text(text):

    text = text.lower()

    # Replace underscore with space
    text = text.replace("_", " ")

    # Remove special characters
    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    # Remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# =====================================================
# KEYWORD SCORE
# =====================================================

def keyword_score(question, record):

    question_text = normalize_text(
        question
    )

    column_text = normalize_text(
        record["column"]
    )

    table_text = normalize_text(
        record["table"]
    )

    # ---------------------------------------------
    # Exact column match
    # ---------------------------------------------

    if question_text == column_text:

        return 1.0


    question_words = set(
        question_text.split()
    )

    column_words = set(
        column_text.split()
    )


    # ---------------------------------------------
    # Column word matching
    # ---------------------------------------------

    if len(column_words) > 0:

        column_match = (
            len(
                question_words &
                column_words
            )
            /
            len(column_words)
        )

    else:

        column_match = 0


    # ---------------------------------------------
    # Table word matching
    # ---------------------------------------------

    table_match = 0

    if table_text in question_words:

        table_match = 0.2


    return min(
        column_match + table_match,
        1.0
    )


# =====================================================
# HYBRID SEARCH
# =====================================================

def search_database(
    question,
    top_k=5
):

    # ---------------------------------------------
    # AI embedding
    # ---------------------------------------------

    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )


    # ---------------------------------------------
    # FAISS search
    # ---------------------------------------------

    search_k = len(records)

    scores, indices = index.search(
        question_embedding.astype(
            np.float32
        ),
        search_k
    )


    candidates = []


    # ---------------------------------------------
    # Calculate hybrid scores
    # ---------------------------------------------

    for semantic_score, idx in zip(
        scores[0],
        indices[0]
    ):

        if idx == -1:
            continue


        record = records[idx]


        # AI semantic score
        semantic_score = float(
            semantic_score
        )


        # Keyword score
        exact_score = keyword_score(
            question,
            record
        )


        # -----------------------------------------
        # Hybrid score
        # -----------------------------------------

        final_score = (
            0.55 * semantic_score
            +
            0.45 * exact_score
        )


        result = {

            "score": final_score,

            "semantic_score":
                semantic_score,

            "keyword_score":
                exact_score,

            "table":
                record["table"],

            "column":
                record["column"],

            "data_type":
                record["data_type"],

            "path":
                record["path"],

            "sample_values":
                record["sample_values"]

        }


        candidates.append(
            result
        )


    # ---------------------------------------------
    # Sort by final score
    # ---------------------------------------------

    candidates.sort(
        key=lambda x: x["score"],
        reverse=True
    )


    return candidates[:top_k]


# =====================================================
# DISPLAY RESULTS
# =====================================================

def display_results(
    question,
    results
):

    print("\n")

    print("=" * 70)

    print(
        f"QUESTION: {question}"
    )

    print("=" * 70)


    for number, result in enumerate(
        results,
        start=1
    ):

        print(
            "\n" + "-" * 70
        )

        print(
            f"RESULT {number}"
        )

        print(
            "-" * 70
        )


        print(
            f"Final Score     : "
            f"{result['score']:.4f}"
        )

        print(
            f"AI Score        : "
            f"{result['semantic_score']:.4f}"
        )

        print(
            f"Keyword Score   : "
            f"{result['keyword_score']:.4f}"
        )

        print(
            f"Table           : "
            f"{result['table']}"
        )

        print(
            f"Column          : "
            f"{result['column']}"
        )

        print(
            f"Data Type       : "
            f"{result['data_type']}"
        )

        print(
            f"Path            : "
            f"{result['path']}"
        )

        print(
            f"Sample Values   : "
            f"{result['sample_values']}"
        )


# =====================================================
# INTERACTIVE SEARCH
# =====================================================

print("\n")

print("=" * 70)

print("🔎 HYBRID AI DATABASE SEARCH")

print("=" * 70)

print(
    "Ask where a field/information is located."
)

print(
    "Type 'exit' to stop."
)


while True:

    question = input(
        "\nYour question: "
    ).strip()


    # ---------------------------------------------
    # Exit
    # ---------------------------------------------

    if question.lower() == "exit":

        print(
            "\n👋 Search ended."
        )

        break


    # ---------------------------------------------
    # Empty question
    # ---------------------------------------------

    if not question:

        print(
            "⚠️ Please enter a question."
        )

        continue


    # ---------------------------------------------
    # Search
    # ---------------------------------------------

    results = search_database(
        question,
        top_k=5
    )


    # ---------------------------------------------
    # Display
    # ---------------------------------------------

    display_results(
        question,
        results
    )