import json
import os

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# =====================================================
# PATHS
# =====================================================

metadata_path = "data/metadata.json"

model_path = "models/all-MiniLM-L6-v2"

index_path = "models/erp_search.index"

records_path = "models/search_records.json"


# =====================================================
# CREATE MODELS FOLDER
# =====================================================

os.makedirs("models", exist_ok=True)


# =====================================================
# LOAD METADATA
# =====================================================

print("\n" + "=" * 70)
print("LOADING METADATA")
print("=" * 70)

with open(
    metadata_path,
    "r",
    encoding="utf-8"
) as file:

    metadata = json.load(file)


records = metadata["tables"]

print(
    f"✅ Loaded {len(records)} searchable columns"
)


# =====================================================
# LOAD AI MODEL
# =====================================================

print("\n" + "=" * 70)
print("LOADING AI MODEL")
print("=" * 70)

print("Model: all-MiniLM-L6-v2")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("✅ AI model loaded")


# =====================================================
# CREATE SEARCH TEXT
# =====================================================

search_texts = []

for record in records:

    text = (
        f"Table: {record['table']}. "
        f"Column: {record['column']}. "
        f"Data type: {record['data_type']}. "
        f"Sample values: "
        f"{', '.join(record['sample_values'])}. "
        f"Path: {record['path']}."
    )

    search_texts.append(text)


print("\n" + "=" * 70)
print("CREATING EMBEDDINGS")
print("=" * 70)

print(
    f"Creating embeddings for {len(search_texts)} columns..."
)


# =====================================================
# GENERATE EMBEDDINGS
# =====================================================

embeddings = model.encode(
    search_texts,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)


print(
    f"\n✅ Embeddings created"
)

print(
    f"Embedding shape: {embeddings.shape}"
)


# =====================================================
# CREATE FAISS INDEX
# =====================================================

print("\n" + "=" * 70)
print("BUILDING FAISS INDEX")
print("=" * 70)


dimension = embeddings.shape[1]


index = faiss.IndexFlatIP(
    dimension
)


index.add(
    embeddings.astype(
        np.float32
    )
)


print(
    f"✅ FAISS index created"
)

print(
    f"Number of indexed records: {index.ntotal}"
)


# =====================================================
# SAVE FAISS INDEX
# =====================================================

faiss.write_index(
    index,
    index_path
)

print(
    f"✅ Index saved to: {index_path}"
)


# =====================================================
# SAVE SEARCH RECORDS
# =====================================================

with open(
    records_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        records,
        file,
        indent=4,
        ensure_ascii=False
    )


print(
    f"✅ Search records saved to: {records_path}"
)


# =====================================================
# FINAL RESULT
# =====================================================

print("\n" + "=" * 70)
print("🎉 AI SEARCH INDEX CREATED SUCCESSFULLY")
print("=" * 70)

print(
    f"Model          : all-MiniLM-L6-v2"
)

print(
    f"Columns indexed: {index.ntotal}"
)

print(
    f"Vector size    : {dimension}"
)

print(
    f"FAISS index    : {index_path}"
)

print(
    f"Records        : {records_path}"
)

print("=" * 70)