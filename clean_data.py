import pandas as pd
import os


# =====================================================
# PATHS
# =====================================================

base_path = "data/dataset/Ecommerce Order Dataset"

train_path = os.path.join(base_path, "train")

cleaned_path = "data/cleaned"

os.makedirs(cleaned_path, exist_ok=True)


# =====================================================
# FILES
# =====================================================

files = [
    "df_Customers.csv",
    "df_OrderItems.csv",
    "df_Orders.csv",
    "df_Payments.csv",
    "df_Products.csv"
]


# =====================================================
# CLEAN EACH FILE
# =====================================================

for file_name in files:

    print("\n" + "=" * 60)

    print("Processing:", file_name)

    print("=" * 60)


    # -------------------------------------------------
    # Load CSV
    # -------------------------------------------------

    file_path = os.path.join(
        train_path,
        file_name
    )

    df = pd.read_csv(file_path)


    print(
        "Original rows:",
        len(df)
    )


    # =================================================
    # PRODUCTS CLEANING
    # =================================================

    if file_name == "df_Products.csv":

        # Remove exact duplicate rows
        df = df.drop_duplicates()

        print(
            "After removing exact duplicates:",
            len(df)
        )


        # Fill missing category
        df["product_category_name"] = (
            df["product_category_name"]
            .fillna("unknown")
        )


        # Fill numeric missing values
        numeric_columns = [
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm"
        ]


        for column in numeric_columns:

            df[column] = df[column].fillna(
                df[column].median()
            )


        # Make product_id unique
        df = df.drop_duplicates(
            subset=["product_id"],
            keep="first"
        )


        print(
            "After unique product_id:",
            len(df)
        )


    # =================================================
    # ORDERS CLEANING
    # =================================================

    elif file_name == "df_Orders.csv":

        # Convert date columns
        date_columns = [
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_timestamp",
            "order_estimated_delivery_date"
        ]


        for column in date_columns:

            if column in df.columns:

                df[column] = pd.to_datetime(
                    df[column],
                    errors="coerce"
                )


        print(
            "Missing values handled using NaT "
            "for unavailable dates."
        )


    # =================================================
    # CUSTOMERS
    # =================================================

    elif file_name == "df_Customers.csv":

        # Remove exact duplicate rows
        df = df.drop_duplicates()


    # =================================================
    # ORDER ITEMS
    # =================================================

    elif file_name == "df_OrderItems.csv":

        # Remove exact duplicate rows
        df = df.drop_duplicates()


    # =================================================
    # PAYMENTS
    # =================================================

    elif file_name == "df_Payments.csv":

        # Remove exact duplicate rows
        df = df.drop_duplicates()


    # =================================================
    # SAVE CLEAN DATA
    # =================================================

    output_path = os.path.join(
        cleaned_path,
        file_name
    )


    df.to_csv(
        output_path,
        index=False
    )


    print(
        "Final rows:",
        len(df)
    )

    print(
        "Saved to:",
        output_path
    )


# =====================================================
# COMPLETE
# =====================================================

print("\n" + "=" * 60)

print("✅ DATA CLEANING COMPLETED")

print("=" * 60)