import sys
import os
import json
from datetime import datetime
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.components.model_pusher import ModelPusher
from src.exception import CustomException
from src.logger import logging


class TrainingPipeline:
    """Main training pipeline that orchestrates data ingestion, transformation, model training, and S3 pushup"""
    
    def __init__(self):
        self.data_ingestion = DataIngestion()
        self.data_transformation = DataTransformation()
        self.model_trainer = ModelTrainer()
        self.model_pusher = ModelPusher()

    def run_training_pipeline(self):
        """Execute the complete training pipeline"""
        try:
            logging.info("="*50)
            logging.info("Starting Training Pipeline")
            logging.info("="*50)
            
            # Step 1: Data Ingestion
            logging.info("Step 1: Initiating Data Ingestion")
            train_data_path, test_data_path = self.data_ingestion.initiate_data_ingestion()
            logging.info(f"Data Ingestion completed. Train: {train_data_path}, Test: {test_data_path}")
            
            # Step 2: Data Transformation
            logging.info("Step 2: Initiating Data Transformation")
            train_arr, test_arr, preprocessor_path = self.data_transformation.initiate_data_transformation(
                train_data_path, test_data_path
            )
            logging.info(f"Data Transformation completed. Preprocessor saved at: {preprocessor_path}")
            
            # Step 3: Model Training
            logging.info("Step 3: Initiating Model Training")
            model_accuracy = self.model_trainer.initiate_model_training(train_arr, test_arr)
            logging.info(f"Model Training completed. Accuracy: {model_accuracy}")
            
            # Step 4: Push Model to S3
            logging.info("Step 4: Pushing Model to S3")
            model_path = os.path.join('artifacts', 'model.pkl')
            preprocessor_path_local = os.path.join('artifacts', 'preprocessor.pkl')
            
            s3_paths = self.model_pusher.push_model_to_s3(model_path, preprocessor_path_local)
            logging.info(f"Model and Preprocessor pushed to S3: {s3_paths}")
            
            # Step 5: Create and Push Results
            logging.info("Step 5: Pushing Results to S3")
            results = {
                'timestamp': datetime.now().isoformat(),
                'model_accuracy': float(model_accuracy),
                'model_s3_path': s3_paths['model_s3_path'],
                'preprocessor_s3_path': s3_paths['preprocessor_s3_path'],
                'status': 'success'
            }
            
            # Save results locally
            results_file = os.path.join('artifacts', 'training_results.json')
            os.makedirs(os.path.dirname(results_file), exist_ok=True)
            with open(results_file, 'w') as f:
                json.dump(results, f, indent=4)
            
            # Push results to S3
            results_s3_path = self.model_pusher.push_results_to_s3(results_file)
            logging.info(f"Training results pushed to S3: {results_s3_path}")
            
            logging.info("="*50)
            logging.info("Training Pipeline Completed Successfully!")
            logging.info("="*50)
            logging.info(f"\nResults Summary:")
            logging.info(f"  Model Accuracy: {results['model_accuracy']:.4f}")
            logging.info(f"  Model S3 Path: {results['model_s3_path']}")
            logging.info(f"  Preprocessor S3 Path: {results['preprocessor_s3_path']}")
            logging.info(f"  Results S3 Path: {results_s3_path}")
            
            return results
            
        except Exception as e:
            logging.error(f"Error in training pipeline: {str(e)}")
            raise CustomException(e, sys)


if __name__ == "__main__":
    # Load environment variables from .env file
    from dotenv import load_dotenv
    load_dotenv()
    
    pipeline = TrainingPipeline()
    results = pipeline.run_training_pipeline()
