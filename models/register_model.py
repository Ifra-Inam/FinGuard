from pyspark.sql import SparkSession
from pyspark.dbutils import DBUtils
import mlflow
from mlflow.tracking import MlflowClient

def main():

    spark = SparkSession.builder.getOrCreate()
    dbutils = DBUtils(spark)
    
    model_uri = dbutils.jobs.taskValues.get(taskKey="Train_Model", key="model_uri")

    mlflow.set_registry_uri("databricks-uc")
    model_name = "finguard.gold.xgboost_fraud_detection"

    registered = mlflow.register_model(
        model_uri=model_uri,
        name=model_name
    )

    MlflowClient().set_registered_model_alias(
        name=model_name,
        alias="prod",
        version=registered.version,
    )

    print(f"Registered {model_name} v{registered.version} and set alias 'prod'.")

if __name__ == "__main__":
    main()