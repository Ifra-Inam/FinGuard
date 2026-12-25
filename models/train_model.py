from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
import numpy as np
from xgboost import XGBClassifier
import mlflow
from mlflow.models import infer_signature 
from pyspark.dbutils import DBUtils
from features import feature_columns

def main():
    spark = SparkSession.builder.getOrCreate()

    train_df = spark.read.table("finguard.gold.fraud_train")

    assembler = VectorAssembler(inputCols=feature_columns, outputCol="features")

    train_df = assembler.transform(train_df)

    # Handle class imbalance by increasing the weight of fraudulent cases
    # fraud_count = train_df.filter(F.col("is_fraud") == 1).count()
    # legitimate_count = train_df.filter(F.col("is_fraud") == 0).count()
    # scale_pos_weight = legitimate_count / fraud_count 

    # Convert PySpark dataframe to Pandas (since SparkXGBClassifier isn't supported in Free Edition)
    train_pd = train_df.select(vector_to_array("features").alias("features"), "is_fraud").toPandas()

    X_train = np.stack(train_pd["features"].values)
    y_train = train_pd["is_fraud"].values

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    # Determined through hyperparameter tuning via notebook experiements 
    xgb_classifier = XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        max_depth=8,
        n_estimators=300,
        learning_rate=0.05,
        eval_metric="aucpr",
        subsample=0.8,
        n_jobs=-1,
        random_state=42
    )

    # Train model
    xgb_model = xgb_classifier.fit(X_train, y_train)

    # -- Log the model in an MLFlow experiment -- 
    mlflow.set_experiment("/Shared/finguard_fraud_detection")

    sample_predictions = xgb_model.predict(X_train[:5])
    signature = infer_signature(X_train[:5], sample_predictions)

    with mlflow.start_run(run_name="xgboost_fraud_detection_model") as run:
        mlflow.log_params(xgb_model.get_params())

        logged = mlflow.xgboost.log_model(
            xgb_model,
            name="fraud_detection",
            signature=signature
        )

        dbutils = DBUtils(spark)
        dbutils.jobs.taskValues.set(key="run_id", value=run.info.run_id)
        dbutils.jobs.taskValues.set(key="model_uri", value=logged.model_uri)

if __name__ == "__main__":
    main()