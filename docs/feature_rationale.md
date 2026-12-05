# Feature rationale and leakage audit

**Caution:** None of the recorded variables automatically qualifies as a prospectively available churn predictor. Before using on real customers, the collection timestamp must precede the prediction timestamp. IBM's sample lacks the required event timestamps. The following are defensible hypotheses only.

| Input feature | Why useful | Leakage/ethics guardrail |
|---|---|---|
| `SeniorCitizen` | Subscription and service needs may vary by customer segment. | Age proxy; require fairness review and justification. |
| `tenure` | Long-tenured customers may have different switching behavior. | Only use tenure known at prediction time. |
| `MonthlyCharges` | Recurring expense may affect attrition risk. | Use billed current charges, not later adjustments. |
| `TotalCharges` | Represents accumulated billing and customer history. | Confirm the amount exists at scoring time; tenure correlation is not itself leakage. |
| `gender` | Included in published sample; possible historical association. | Protected-group proxy; fairness review or ablation needed prior to live use. |
| `Partner`, `Dependents` | Potential links with household-specific service needs. | Profile fields require a lawful basis and availability checks. |
| `PhoneService`, `MultipleLines` | Service coverage can influence switching. | Treat missing/no service categories as explicit categories. |
| `InternetService` | Fiber/DSL/no-internet product offerings may affect switching. | Check changes to product catalog after training. |
| `OnlineSecurity`, `OnlineBackup` | Bundled security/backup products can reflect engagement. | Need feature timestamp and product code mapping. |
| `DeviceProtection`, `TechSupport` | Support/protection subscriptions can affect retention. | Exclude any information recorded as a consequence of churn. |
| `StreamingTV`, `StreamingMovies` | Engagement with add-on services may affect switching. | Only include active services known before score time. |
| `Contract` | Commitment term is a plausible contributor to churn risk. | No post-cancellation changes or status updates. |
| `PaperlessBilling` | Billing preferences may correlate with customer behavior. | Check input schema and governance. |
| `PaymentMethod` | Friction, payment channels, autopay may relate to churn. | Payment details should be coarse categories, not bank identifiers. |

**Excluded:** `customerID` is a tracking identifier and may lead to spurious memorization; `Churn` is the label and is always excluded from X. There is no reliable `as_of_date`, cancellation event date, or prospective label window, so **do not claim a future-safe temporal split**. Imputation, encoding, scaling, model and threshold selection use training/validation only, never the untouched test partition.

## Possible validation with operational data

1. Define one feature snapshot per active subscriber at a fixed monthly score timestamp.
2. Define churn only after the next billing cycle, observing an appropriate label delay.
3. Prevent account cancellation codes or future refunds from entering the pre-score features.
4. Use historical train/validation cutoffs and a strictly later prospective test interval.
5. Perform subgroup performance and calibration reviews, plus explicit consent/privacy checks.
