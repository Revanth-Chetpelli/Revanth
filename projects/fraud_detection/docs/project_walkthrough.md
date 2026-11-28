# Project walkthrough

## What the project does

The model gives each transaction a score that can help an analyst decide which records to review first. The data contains a very small share of fraud labels, so the model ranking matters more than overall accuracy.

## What we did, in order

1. **Audited the data.** We checked rows, columns, missing values, duplicates, transaction types, and the fraud/non-fraud split. The dataset has 6,362,620 transactions and 8,213 fraud labels.
2. **Prepared a time-aware split.** Earlier time steps are used for training, the next period for validation, and the latest period for the final test. This better represents scoring future transactions than a random split.
3. **Compared tabular models.** Notebook 03 compares Random Forest and XGBoost using transaction fields such as amount, balances, step, and transaction type.
4. **Added account history.** Notebook 04 counts a sender's earlier outgoing/incoming activity and a receiver's earlier outgoing/incoming activity. The current transaction is added to history only after its features are created, so it cannot use future activity.
5. **Compared the graph features.** Tabular XGBoost scored 0.990076 average precision on the final test period. Graph-enhanced XGBoost scored 0.989810. The additional history features did not improve this holdout enough to justify a more complex deployed model.
6. **Connected the model to an API and dashboard.** FastAPI accepts transaction fields and returns a score. Streamlit provides a small screen for viewing the project results and submitting a sample transaction.

## Terms to explain

- **Class imbalance:** fraud cases are much less common than ordinary transactions.
- **Feature:** an input value the model uses, such as amount or earlier sender activity.
- **Time-aware split:** training and evaluation are separated by transaction step so the test period occurs later.
- **Average precision:** a ranking metric that summarizes precision across recall levels; it is useful when the positive class is rare.
- **Threshold:** a chosen score cutoff used to flag a transaction for review. Raising it generally produces fewer alerts and can miss more fraud.
- **Graph feature:** a summary of previous transactions connected to a sender or receiver account. This project uses counts, not a graph neural network.

## A short project explanation

“I used PaySim transaction data to build a fraud-risk ranking project. I checked the data first, then split it by time and compared Random Forest with XGBoost. I added four simple account-history counts and compared XGBoost with and without them. The graph features gave a slightly lower average-precision score on the final test period, so I chose the simpler tabular XGBoost model for the demo API. The API and dashboard demonstrate how a score could be reviewed; they do not make an automatic fraud decision.”
