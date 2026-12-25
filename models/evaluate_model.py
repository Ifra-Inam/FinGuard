import numpy as np
import mlflow
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.dbutils import DBUtils
from features import feature_columns
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)

def evalute_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "PR-AUC": average_precision_score(y_test, y_pred_proba)
    }

    return metrics

def check_model_performance(metrics):

    passed = (
        metrics["PR-AUC"] >= 0.70
        and metrics["Recall"] >= 0.70
        and metrics["Precision"] >= 0.70
    )

    return passed

def main():

    spark = SparkSession.builder.getOrCreate()
    dbutils = DBUtils(spark)

    run_id = dbutils.jobs.taskValues.get(taskKey="Train_Model", key="run_id")
    model_uri = dbutils.jobs.taskValues.get(taskKey="Train_Model", key="model_uri")

    test_df = spark.read.table("finguard.gold.fraud_test")

    assembler = VectorAssembler(inputCols=feature_columns, outputCol="features")

    # load test data
    test_df = assembler.transform(test_df)

    # Convert PySpark dataframes to Pandas (since SparkXGBClassifier isn't supported in Free Edition)
    test_pd = test_df.select(vector_to_array("features").alias("features"), "is_fraud").toPandas()

    X_test = np.stack(test_pd["features"].values)
    y_test = test_pd["is_fraud"].values

    xgb_model = mlflow.xgboost.load_model(model_uri)
    metrics = evalute_model(xgb_model, X_test, y_test)

    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metrics)

    passed = check_model_performance(metrics)
    
    dbutils.jobs.taskValues.set(key="passed", value=str(passed).lower())

if __name__ == "__main__":
    main()