import pandas as pd
import os


# =====================================================
# CLEANED DATA PATH
# =====================================================

base_path = "data/cleaned"


# =====================================================
# LOAD TABLES
# =====================================================

customers = pd.read_csv(
    os.path.join(base_path, "df_Customers.csv")
)

orders = pd.read_csv(
    os.path.join(base_path, "df_Orders.csv")
)

order_items = pd.read_csv(
    os.path.join(base_path, "df_OrderItems.csv")
)

payments = pd.read_csv(
    os.path.join(base_path, "df_Payments.csv")
)

products = pd.read_csv(
    os.path.join(base_path, "df_Products.csv")
)


# =====================================================
# DISPLAY BASIC INFORMATION
# =====================================================

print("\n")
print("=" * 70)
print("DATABASE TABLE RELATIONSHIPS")
print("=" * 70)


# =====================================================
# CUSTOMERS → ORDERS
# =====================================================

print("\nCUSTOMERS → ORDERS")

print("-" * 50)

customer_ids = set(
    customers["customer_id"].dropna()
)

order_customer_ids = set(
    orders["customer_id"].dropna()
)

common_customer_ids = (
    customer_ids &
    order_customer_ids
)

print(
    "Customer IDs:",
    len(customer_ids)
)

print(
    "Order Customer IDs:",
    len(order_customer_ids)
)

print(
    "Common IDs:",
    len(common_customer_ids)
)


# =====================================================
# ORDERS → ORDER ITEMS
# =====================================================

print("\nORDERS → ORDER ITEMS")

print("-" * 50)

order_ids = set(
    orders["order_id"].dropna()
)

item_order_ids = set(
    order_items["order_id"].dropna()
)

common_order_ids_items = (
    order_ids &
    item_order_ids
)

print(
    "Order IDs:",
    len(order_ids)
)

print(
    "Order Item Order IDs:",
    len(item_order_ids)
)

print(
    "Common IDs:",
    len(common_order_ids_items)
)


# =====================================================
# ORDERS → PAYMENTS
# =====================================================

print("\nORDERS → PAYMENTS")

print("-" * 50)

payment_order_ids = set(
    payments["order_id"].dropna()
)

common_order_ids_payments = (
    order_ids &
    payment_order_ids
)

print(
    "Order IDs:",
    len(order_ids)
)

print(
    "Payment Order IDs:",
    len(payment_order_ids)
)

print(
    "Common IDs:",
    len(common_order_ids_payments)
)


# =====================================================
# ORDER ITEMS → PRODUCTS
# =====================================================

print("\nORDER ITEMS → PRODUCTS")

print("-" * 50)

product_ids = set(
    products["product_id"].dropna()
)

item_product_ids = set(
    order_items["product_id"].dropna()
)

common_product_ids = (
    product_ids &
    item_product_ids
)

print(
    "Product IDs:",
    len(product_ids)
)

print(
    "Order Item Product IDs:",
    len(item_product_ids)
)

print(
    "Common IDs:",
    len(common_product_ids)
)


# =====================================================
# RELATIONSHIP SUMMARY
# =====================================================

print("\n")
print("=" * 70)
print("RELATIONSHIP SUMMARY")
print("=" * 70)

print("""
CUSTOMERS
    |
    | customer_id
    ↓
ORDERS
    |
    | order_id
    ├──────────────→ PAYMENTS
    |
    └──────────────→ ORDER ITEMS
                         |
                         | product_id
                         ↓
                      PRODUCTS
""")


print("=" * 70)
print("✅ RELATIONSHIP CHECK COMPLETED")
print("=" * 70)