# Spark AWS ML Pipeline (Titanic Prediction)

This project demonstrates an end-to-end machine learning pipeline built using **Apache Spark MLlib on AWS EC2** with **Amazon S3 for storage**.

## Architecture

S3 (Titanic Dataset)
        ↓
AWS EC2 Instance
        ↓
Apache Spark ML Pipeline
        ↓
Feature Engineering (VectorAssembler)
        ↓
Machine Learning Model (Logistic Regression / Decision Tree)
        ↓
Predictions saved to S3

## Technologies Used

- Apache Spark 3.5
- Spark MLlib
- AWS EC2
- AWS S3
- Scala
- Git

## Dataset

Titanic passenger dataset stored in Amazon S3.

Example columns:

- PassengerId
- Survived
- Pclass
- Age
- Fare
- SibSp
- Parch

## ML Pipeline Steps

1. Load dataset from S3
2. Feature engineering using VectorAssembler
3. Train ML model
4. Generate predictions
5. Save predictions to S3


