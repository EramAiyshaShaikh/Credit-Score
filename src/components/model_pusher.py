import os
import sys
import boto3
from dataclasses import dataclass
from src.exception import CustomException
from src.logger import logging


@dataclass
class ModelPusherConfig():
    """Configuration for S3 model pusher"""
    s3_bucket_name = os.getenv('AWS_S3_BUCKET_NAME', 'credit-score-ml-bucket')
    aws_access_key_id = os.getenv('AWS_ACCESS_KEY_ID')
    aws_secret_access_key = os.getenv('AWS_SECRET_ACCESS_KEY')
    aws_region = os.getenv('AWS_REGION', 'us-east-1')
    
    model_s3_key = 'models/model.pkl'
    preprocessor_s3_key = 'models/preprocessor.pkl'


class ModelPusher:
    """Pushes trained model and preprocessor to S3"""
    
    def __init__(self):
        self.model_pusher_config = ModelPusherConfig()
        
        # Initialize S3 client
        try:
            self.s3_client = boto3.client(
                's3',
                aws_access_key_id=self.model_pusher_config.aws_access_key_id,
                aws_secret_access_key=self.model_pusher_config.aws_secret_access_key,
                region_name=self.model_pusher_config.aws_region
            )
            logging.info("S3 client initialized successfully")
        except Exception as e:
            logging.error(f"Failed to initialize S3 client: {str(e)}")
            raise CustomException(e, sys)

    def push_model_to_s3(self, model_file_path, preprocessor_file_path):
        """
        Push model and preprocessor files to S3
        
        Args:
            model_file_path: Local path to model.pkl
            preprocessor_file_path: Local path to preprocessor.pkl
            
        Returns:
            dict: Contains S3 paths of uploaded files
        """
        try:
            logging.info("Starting model push to S3")
            
            # Verify files exist locally
            if not os.path.exists(model_file_path):
                raise FileNotFoundError(f"Model file not found: {model_file_path}")
            if not os.path.exists(preprocessor_file_path):
                raise FileNotFoundError(f"Preprocessor file not found: {preprocessor_file_path}")
            
            # Upload model to S3
            logging.info(f"Uploading model from {model_file_path} to S3...")
            self.s3_client.upload_file(
                model_file_path,
                self.model_pusher_config.s3_bucket_name,
                self.model_pusher_config.model_s3_key
            )
            logging.info(f"Model uploaded successfully to s3://{self.model_pusher_config.s3_bucket_name}/{self.model_pusher_config.model_s3_key}")
            
            # Upload preprocessor to S3
            logging.info(f"Uploading preprocessor from {preprocessor_file_path} to S3...")
            self.s3_client.upload_file(
                preprocessor_file_path,
                self.model_pusher_config.s3_bucket_name,
                self.model_pusher_config.preprocessor_s3_key
            )
            logging.info(f"Preprocessor uploaded successfully to s3://{self.model_pusher_config.s3_bucket_name}/{self.model_pusher_config.preprocessor_s3_key}")
            
            return {
                'model_s3_path': f"s3://{self.model_pusher_config.s3_bucket_name}/{self.model_pusher_config.model_s3_key}",
                'preprocessor_s3_path': f"s3://{self.model_pusher_config.s3_bucket_name}/{self.model_pusher_config.preprocessor_s3_key}"
            }
            
        except Exception as e:
            logging.error(f"Error pushing model to S3: {str(e)}")
            raise CustomException(e, sys)

    def pull_model_from_s3(self, local_model_path, local_preprocessor_path):
        """
        Pull model and preprocessor from S3 to local
        
        Args:
            local_model_path: Local path where model.pkl will be saved
            local_preprocessor_path: Local path where preprocessor.pkl will be saved
        """
        try:
            logging.info("Starting model pull from S3")
            
            # Create directories if needed
            os.makedirs(os.path.dirname(local_model_path), exist_ok=True)
            os.makedirs(os.path.dirname(local_preprocessor_path), exist_ok=True)
            
            # Download model from S3
            logging.info(f"Downloading model from S3 to {local_model_path}...")
            self.s3_client.download_file(
                self.model_pusher_config.s3_bucket_name,
                self.model_pusher_config.model_s3_key,
                local_model_path
            )
            logging.info(f"Model downloaded successfully to {local_model_path}")
            
            # Download preprocessor from S3
            logging.info(f"Downloading preprocessor from S3 to {local_preprocessor_path}...")
            self.s3_client.download_file(
                self.model_pusher_config.s3_bucket_name,
                self.model_pusher_config.preprocessor_s3_key,
                local_preprocessor_path
            )
            logging.info(f"Preprocessor downloaded successfully to {local_preprocessor_path}")
            
        except Exception as e:
            logging.error(f"Error pulling model from S3: {str(e)}")
            raise CustomException(e, sys)

    def push_results_to_s3(self, results_file_path, results_s3_key=None):
        """
        Push training results/metrics to S3
        
        Args:
            results_file_path: Local path to results file
            results_s3_key: S3 key for results (optional)
        """
        try:
            if results_s3_key is None:
                results_s3_key = 'results/training_results.json'
            
            if not os.path.exists(results_file_path):
                raise FileNotFoundError(f"Results file not found: {results_file_path}")
            
            logging.info(f"Uploading results from {results_file_path} to S3...")
            self.s3_client.upload_file(
                results_file_path,
                self.model_pusher_config.s3_bucket_name,
                results_s3_key
            )
            logging.info(f"Results uploaded successfully to s3://{self.model_pusher_config.s3_bucket_name}/{results_s3_key}")
            
            return f"s3://{self.model_pusher_config.s3_bucket_name}/{results_s3_key}"
            
        except Exception as e:
            logging.error(f"Error pushing results to S3: {str(e)}")
            raise CustomException(e, sys)
