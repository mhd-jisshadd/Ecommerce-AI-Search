import json
import os
import re

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


# =====================================================
# BASE PATH
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CLEANED_PATH = os.path.join(
    BASE_DIR,
    "data",
    "cleaned"
)

INDEX_PATH = os.path.join(
    BASE_DIR,
    "models",
    "erp_search.index"
)

RECORDS_PATH = os.path.join(
    BASE_DIR,
    "models",
    "search_records.json"
)


# =====================================================
# TABLE FILES
# =====================================================

TABLE_FILES = {
    "CUSTOMERS": "df_Customers.csv",
    "ORDERS": "df_Orders.csv",
    "ORDER_ITEMS": "df_OrderItems.csv",
    "PAYMENTS": "df_Payments.csv",
    "PRODUCTS": "df_Products.csv"
}


# =====================================================
# GLOBAL CACHE
# =====================================================

_MODEL = None
_INDEX = None
_RECORDS = None
_DATAFRAMES = None


# =====================================================
# LOAD AI MODEL
# =====================================================

def load_model():

    global _MODEL

    if _MODEL is None:

        print("\n🤖 Loading AI model...")

        _MODEL = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        print("✅ AI model loaded")

    return _MODEL


# =====================================================
# LOAD FAISS INDEX
# =====================================================

def load_index():

    global _INDEX

    if _INDEX is None:

        print("\n🔎 Loading FAISS index...")

        if not os.path.exists(INDEX_PATH):

            raise FileNotFoundError(
                f"FAISS index not found:\n{INDEX_PATH}"
            )

        _INDEX = faiss.read_index(
            INDEX_PATH
        )

        print(
            f"✅ FAISS index loaded: "
            f"{_INDEX.ntotal} records"
        )

    return _INDEX


# =====================================================
# LOAD SEARCH RECORDS
# =====================================================

def load_records():

    global _RECORDS

    if _RECORDS is None:

        print("\n📄 Loading search records...")

        if not os.path.exists(RECORDS_PATH):

            raise FileNotFoundError(
                f"Search records not found:\n{RECORDS_PATH}"
            )

        with open(
            RECORDS_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            _RECORDS = json.load(file)

        print(
            f"✅ Search records loaded: "
            f"{len(_RECORDS)} records"
        )

    return _RECORDS


# =====================================================
# LOAD DATAFRAMES
# =====================================================

def load_dataframes():

    global _DATAFRAMES

    if _DATAFRAMES is None:

        print("\n📊 Loading database tables...")

        _DATAFRAMES = {}

        for table_name, file_name in TABLE_FILES.items():

            file_path = os.path.join(
                CLEANED_PATH,
                file_name
            )

            if not os.path.exists(file_path):

                raise FileNotFoundError(
                    f"Database CSV not found:\n{file_path}"
                )

            _DATAFRAMES[table_name] = pd.read_csv(
                file_path
            )

            print(
                f"✅ {table_name}: "
                f"{len(_DATAFRAMES[table_name])} rows"
            )

    return _DATAFRAMES


# =====================================================
# NORMALIZE TEXT
# =====================================================

def normalize_text(text):

    text = str(text).lower()

    text = text.replace(
        "_",
        " "
    )

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# =====================================================
# KEYWORD SCORE
# =====================================================

def keyword_score(
    question,
    record
):

    question_text = normalize_text(
        question
    )

    column_text = normalize_text(
        record["column"]
    )

    table_text = normalize_text(
        record["table"]
    )

    question_words = set(
        question_text.split()
    )

    column_words = set(
        column_text.split()
    )

    # Exact column match
    if question_text == column_text:

        return 1.0

    # Column word matching
    if column_words:

        matched_words = (
            question_words &
            column_words
        )

        column_match = (
            len(matched_words)
            /
            len(column_words)
        )

    else:

        column_match = 0.0

    # Phrase matching
    if column_text in question_text:

        column_match = max(
            column_match,
            0.95
        )

    # Table matching
    if table_text in question_words:

        column_match += 0.10

    return min(
        column_match,
        1.0
    )


# =====================================================
# SEARCH DATABASE
# =====================================================

def search_database(
    question,
    top_k=5
):

    if not question or not question.strip():

        return []

    # -------------------------------------------------
    # Load resources
    # -------------------------------------------------

    model = load_model()

    index = load_index()

    records = load_records()


    # -------------------------------------------------
    # Encode question
    # -------------------------------------------------

    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    question_embedding = np.asarray(
        question_embedding,
        dtype=np.float32
    )


    # -------------------------------------------------
    # FAISS SEARCH
    # -------------------------------------------------

    search_limit = min(
        max(top_k * 10, 20),
        len(records),
        index.ntotal
    )

    scores, indices = index.search(
        question_embedding,
        search_limit
    )


    # -------------------------------------------------
    # BUILD CANDIDATES
    # -------------------------------------------------

    candidates = []

    for semantic_score, idx in zip(
        scores[0],
        indices[0]
    ):

        if idx == -1:

            continue

        if idx >= len(records):

            continue

        record = records[idx]

        semantic_score = float(
            semantic_score
        )

        exact_score = keyword_score(
            question,
            record
        )

        # Hybrid score
        final_score = (
            0.55 * semantic_score
            +
            0.45 * exact_score
        )

        candidates.append({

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
                record["path"]

        })


    # -------------------------------------------------
    # SORT
    # -------------------------------------------------

    candidates.sort(
        key=lambda x: x["score"],
        reverse=True
    )


    return candidates[:top_k]


# =====================================================
# GET COLUMN DATA
# =====================================================

def get_column_data(
    table_name,
    column_name
):

    dataframes = load_dataframes()

    if table_name not in dataframes:

        return None

    df = dataframes[
        table_name
    ]

    if column_name not in df.columns:

        return None

    return df[column_name]


# =====================================================
# GET UNIQUE VALUES
# =====================================================

def get_unique_values(
    table_name,
    column_name,
    limit=20
):

    column_data = get_column_data(
        table_name,
        column_name
    )

    if column_data is None:

        return []

    values = (
        column_data
        .dropna()
        .astype(str)
        .drop_duplicates()
        .tolist()
    )

    return values[:limit]


# =====================================================
# COMMAND LINE TEST
# =====================================================

if __name__ == "__main__":

    print("\n")
    print("=" * 70)
    print("🚀 ERP AI QUERY ENGINE")
    print("=" * 70)

    question = input(
        "\nYour question: "
    ).strip()

    if question:

        results = search_database(
            question,
            top_k=5
        )

        if results:

            print("\n")
            print("=" * 70)
            print("✅ MATCHING DATABASE FIELD")
            print("=" * 70)

            best = results[0]

            print(
                f"\nTable        : {best['table']}"
            )

            print(
                f"Column       : {best['column']}"
            )

            print(
                f"Type         : {best['data_type']}"
            )

            print(
                f"AI Score     : "
                f"{best['semantic_score']:.4f}"
            )

            print(
                f"Keyword Score: "
                f"{best['keyword_score']:.4f}"
            )

            print(
                f"Final Score  : "
                f"{best['score']:.4f}"
            )

            print(
                f"Path         : "
                f"{best['path']}"
            )

        else:

            print(
                "\n❌ No matching field found."
            )