import pandas as pd
import os


# ==========================================
# DATASET PATH
# ==========================================

base_path = "data/dataset/Ecommerce Order Dataset"

train_path = os.path.join(base_path, "train")
test_path = os.path.join(base_path, "test")


# ==========================================
# FILES
# ==========================================

files = [
    "df_Customers.csv",
    "df_OrderItems.csv",
    "df_Orders.csv",
    "df_Payments.csv",
    "df_Products.csv"
]


# ==========================================
# CHECK FUNCTION
# ==========================================

def check_file(folder_path, file_name):

    file_path = os.path.join(
        folder_path,
        file_name
    )

    df = pd.read_csv(file_path)

    print("\n")
    print("=" * 70)
    print(f"FILE: {file_name}")
    print("=" * 70)

    # -------------------------------
    # Basic information
    # -------------------------------

    print("\nRows:", len(df))
    print("Columns:", len(df.columns))


    # -------------------------------
    # Missing values
    # -------------------------------

    print("\nMISSING VALUES")
    print("-" * 40)

    missing = df.isnull().sum()

    for column, value in missing.items():

        if value > 0:

            percentage = (
                value / len(df)
            ) * 100

            print(
                f"{column}: "
                f"{value} "
                f"({percentage:.2f}%)"
            )


    # -------------------------------
    # Exact duplicate rows
    # -------------------------------

    duplicate_rows = df.duplicated().sum()

    print("\nEXACT DUPLICATE ROWS")
    print("-" * 40)

    print(
        "Duplicate rows:",
        duplicate_rows
    )


    # -------------------------------
    # Product ID duplicates
    # -------------------------------

    if "product_id" in df.columns:

        unique_products = (
            df["product_id"].nunique()
        )

        total_products = len(df)

        print("\nPRODUCT ID CHECK")
        print("-" * 40)

        print(
            "Total rows:",
            total_products
        )

        print(
            "Unique product IDs:",
            unique_products
        )

        print(
            "Repeated product IDs:",
            total_products - unique_products
        )


    # -------------------------------
    # Order ID duplicates
    # -------------------------------

    if "order_id" in df.columns:

        unique_orders = (
            df["order_id"].nunique()
        )

        total_orders = len(df)

        print("\nORDER ID CHECK")
        print("-" * 40)

        print(
            "Total rows:",
            total_orders
        )

        print(
            "Unique order IDs:",
            unique_orders
        )

        print(
            "Repeated order IDs:",
            total_orders - unique_orders
        )


# ==========================================
# CHECK TRAIN DATA
# ==========================================

print("\n")
print("#" * 70)
print("TRAIN DATA CHECK")
print("#" * 70)

for file_name in files:

    check_file(
        train_path,
        file_name
    )


# ==========================================
# CHECK TEST DATA
# ==========================================

print("\n")
print("#" * 70)
print("TEST DATA CHECK")
print("#" * 70)

for file_name in files:

    check_file(
        test_path,
        file_name
    )


print("\n")
print("#" * 70)
print("CHECK COMPLETED")
print("#" * 70)