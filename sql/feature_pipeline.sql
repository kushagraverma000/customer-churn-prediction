-- feature_pipeline.sql
-- ---------------------------------------------------------------
-- Transforms raw customer + transaction logs into a single
-- model-ready feature table (customer_features). This mirrors a
-- production SQL feature pipeline: aggregate transactional history,
-- compute RFM/behavioral signals, and join back to account attributes.
-- ---------------------------------------------------------------

DROP TABLE IF EXISTS customer_features;

CREATE TABLE customer_features AS
WITH tx_agg AS (
    SELECT
        customer_id,
        AVG(usage_units)                                   AS avg_usage,
        MIN(usage_units)                                    AS min_usage,
        MAX(usage_units)                                    AS max_usage,
        AVG(support_calls)                                  AS avg_support_calls,
        SUM(support_calls)                                  AS total_support_calls,
        SUM(late_payment_flag)                              AS late_payments,
        AVG(late_payment_flag) * 1.0                        AS late_payment_rate,
        AVG(data_overage_charge)                            AS avg_overage_charge,
        SUM(amount_billed)                                  AS total_billed,
        AVG(amount_billed)                                  AS avg_monthly_billed,
        COUNT(*)                                            AS n_billing_cycles
    FROM transactions_raw
    GROUP BY customer_id
),
tx_trend AS (
    -- Recent vs. early usage, a simple recency-weighted engagement signal
    SELECT
        customer_id,
        AVG(CASE WHEN month_index >= 3 THEN usage_units END) AS recent_avg_usage,
        AVG(CASE WHEN month_index < 3 THEN usage_units END)  AS early_avg_usage
    FROM transactions_raw
    GROUP BY customer_id
)
SELECT
    c.customer_id,
    c.tenure_months,
    c.contract_type,
    c.internet_service,
    c.payment_method,
    c.monthly_charges,
    c.senior_citizen,
    c.partner,
    c.dependents,
    c.paperless_billing,
    c.tech_support,
    c.online_security,
    c.streaming_tv,
    c.streaming_movies,
    c.multiple_lines,
    c.loyalty_survey_score,
    c.app_rating_given,
    c.referral_count,
    c.account_region_code,
    c.marketing_opt_in,
    t.avg_usage,
    t.min_usage,
    t.max_usage,
    (t.max_usage - t.min_usage)                              AS usage_volatility,
    t.avg_support_calls,
    t.total_support_calls,
    t.late_payments,
    t.late_payment_rate,
    t.avg_overage_charge,
    t.total_billed,
    t.avg_monthly_billed,
    (tr.recent_avg_usage - tr.early_avg_usage)                AS usage_trend_delta,
    (c.monthly_charges * c.tenure_months)                     AS estimated_ltv,
    (t.total_billed * 1.0 / NULLIF(c.tenure_months, 0))       AS billed_per_tenure_month,
    c.churn
FROM customers_raw c
JOIN tx_agg   t  ON c.customer_id = t.customer_id
JOIN tx_trend tr ON c.customer_id = tr.customer_id;
