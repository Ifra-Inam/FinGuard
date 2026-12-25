boolean_features = ["is_international", "is_weekend", "is_new_merchant_for_customer", "risky_merchant_category", "is_country_atypical", "is_fraud"]
numeric_features = ["transaction_amount", "hour_of_day", "day_of_week", "time_since_prev_transaction_seconds", "transaction_count_1h", "transaction_count_24h", "transaction_count_7d", "distinct_merchants_7d", "distinct_countries_7d", "avg_amount_7d", "customer_age", "average_monthly_spending", "average_transaction_amount", "account_age_days", "amount_vs_customer_avg_ratio", "amount_vs_7d_avg_ratio"]
one_hot_features = ["account_type", "account_status", "merchant_category", "transaction_type", "payment_method", "device_type", "channel", "currency", "transaction_country", "home_country", "typical_transaction_country"]

binary_features = [c for c in boolean_features if c != "is_fraud"]
one_hot_encoded_features = [f"{c}_encoded" for c in one_hot_features]
feature_columns = binary_features + numeric_features + one_hot_encoded_features + ["risk_segment_encoded"]