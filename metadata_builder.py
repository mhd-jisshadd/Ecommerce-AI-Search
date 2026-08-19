import pandas as pd
import os
import json


# =====================================================
# PATHS
# =====================================================

data_path = "data/cleaned"

output_path = "data/metadata.json"


# =====================================================
# TABLE INFORMATION
# =====================================================

tables = {

    "CUSTOMERS": "df_Customers.csv",

    "ORDERS": "df_Orders.csv",

    "ORDER_ITEMS": "df_OrderItems.csv",

    "PAYMENTS": "df_Payments.csv",

    "PRODUCTS": "df_Products.csv"

}


# =====================================================
# RELATIONSHIPS
# =====================================================

relationships = {

    "CUSTOMERS → ORDERS":
        "customer_id",

    "ORDERS → PAYMENTS":
        "order_id",

    "ORDERS → ORDER_ITEMS":
        "order_id",

    "ORDER_ITEMS → PRODUCTS":
        "product_id"

}


# =====================================================
# CREATE METADATA
# =====================================================

metadata = []


print("\n")
print("=" * 70)
print("BUILDING SEARCH METADATA")
print("=" * 70)


for table_name, file_name in tables.items():

    file_path = os.path.join(
        data_path,
        file_name
    )


    # ---------------------------------------------
    # Load dataframe
    # ---------------------------------------------

    df = pd.read_csv(file_path)


    print(
        f"\nProcessing table: {table_name}"
    )


    # ---------------------------------------------
    # Process columns
    # ---------------------------------------------

    for column in df.columns:

        # Get data type
        data_type = str(
            df[column].dtype
        )


        # Get sample values
        sample_values = (
            df[column]
            .dropna()
            .astype(str)
            .head(5)
            .tolist()
        )


        # Create searchable text
        searchable_text = (
            f"Table {table_name}. "
            f"Column {column}. "
            f"Data type {data_type}. "
            f"Sample values "
            f"{', '.join(sample_values)}."
        )


        # Full path
        full_path = (
            f"Ecommerce Dataset "
            f"→ {table_name} "
            f"→ {column}"
        )


        # Create metadata record
        record = {

            "table": table_name,

            "column": column,

            "data_type": data_type,

            "sample_values": sample_values,

            "path": full_path,

            "searchable_text": searchable_text

        }


        metadata.append(record)


# =====================================================
# ADD RELATIONSHIPS
# =====================================================

print("\n")
print("Adding table relationships...")


relationship_records = []


for relationship, key in relationships.items():

    relationship_records.append({

        "relationship": relationship,

        "key": key

    })


# =====================================================
# FINAL METADATA
# =====================================================

final_metadata = {

    "tables": metadata,

    "relationships": relationship_records

}


# =====================================================
# SAVE JSON
# =====================================================

with open(
    output_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        final_metadata,
        file,
        indent=4,
        ensure_ascii=False
    )


# =====================================================
# RESULT
# =====================================================

print("\n")
print("=" * 70)

print(
    f"Total searchable columns: {len(metadata)}"
)

print(
    f"Total relationships: {len(relationship_records)}"
)

print(
    f"Metadata saved to: {output_path}"
)

print("=" * 70)

print("\n✅ METADATA BUILD COMPLETED")