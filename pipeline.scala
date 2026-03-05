import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._
import org.apache.spark.ml.feature._
import org.apache.spark.ml.classification.DecisionTreeClassifier
import org.apache.spark.ml.Pipeline

object TitanicMLPipeline {

  def main(args: Array[String]): Unit = {

    // Start Spark
    val spark = SparkSession.builder()
      .appName("Titanic ML Pipeline")
      .getOrCreate()

    import spark.implicits._

    // Load dataset from S3
    val df = spark.read
      .option("header","true")
      .csv("s3a://spark-ml-project-netik/titanic.csv")

    // Select relevant columns and clean data
    val data = df.select(
      $"Survived".cast("double"),
      $"Pclass".cast("double"),
      $"Sex",
      $"Age".cast("double"),
      $"Fare".cast("double")
    ).na.drop()

    // Convert categorical feature (Sex) into numeric
    val indexer = new StringIndexer()
      .setInputCol("Sex")
      .setOutputCol("SexIndex")

    // Combine features into vector
    val assembler = new VectorAssembler()
      .setInputCols(Array("Pclass","SexIndex","Age","Fare"))
      .setOutputCol("features")

    // Decision Tree model
    val dt = new DecisionTreeClassifier()
      .setLabelCol("Survived")
      .setFeaturesCol("features")

    // Build pipeline
    val pipeline = new Pipeline()
      .setStages(Array(indexer, assembler, dt))

    // Train model
    val model = pipeline.fit(data)

    // Generate predictions
    val predictions = model.transform(data)

    // Show sample results
    predictions.select("Survived","prediction").show()

    // Save predictions to S3
    predictions.write
      .mode("overwrite")
      .option("header","true")
      .csv("s3a://spark-ml-project-netik/predictions/")

    spark.stop()
  }
}
