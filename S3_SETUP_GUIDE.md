# S3 Integration Setup Guide

## Overview
This project now supports pushing trained models to AWS S3 and loading them for predictions. Here's how to set it up:

## Prerequisites
- AWS Account with S3 access
- AWS Access Key ID and Secret Access Key

## Step 1: Get AWS Credentials

1. Go to AWS Console: https://console.aws.amazon.com
2. Navigate to IAM → Users → Your Username
3. Click "Security Credentials" tab
4. Click "Create Access Key"
5. Copy the Access Key ID and Secret Access Key

## Step 2: Create S3 Bucket

```bash
aws s3 mb s3://credit-score-ml-bucket --region us-east-1
```

Or create it via AWS Console:
- Go to S3 → Create Bucket
- Name: `credit-score-ml-bucket`
- Region: `us-east-1`
- Keep everything else default

## Step 3: Set Up Environment Variables

### Option A: Using .env file (Recommended)

1. Create a `.env` file in the project root:
```bash
cp .env.example .env
```

2. Edit `.env` and add your AWS credentials:
```
AWS_ACCESS_KEY_ID=your_access_key_here
AWS_SECRET_ACCESS_KEY=your_secret_key_here
AWS_REGION=us-east-1
AWS_S3_BUCKET_NAME=credit-score-ml-bucket
```

3. Install python-dotenv if not already installed:
```bash
pip install python-dotenv
```

### Option B: Using Environment Variables (Windows PowerShell)

```powershell
$env:AWS_ACCESS_KEY_ID = "your_access_key"
$env:AWS_SECRET_ACCESS_KEY = "your_secret_key"
$env:AWS_REGION = "us-east-1"
$env:AWS_S3_BUCKET_NAME = "credit-score-ml-bucket"
```

### Option C: Using Environment Variables (Command Prompt)

```cmd
set AWS_ACCESS_KEY_ID=your_access_key
set AWS_SECRET_ACCESS_KEY=your_secret_key
set AWS_REGION=us-east-1
set AWS_S3_BUCKET_NAME=credit-score-ml-bucket
```

## Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- `boto3` - AWS SDK for Python
- `python-dotenv` - For loading .env files
- All other required packages

## Step 5: Run Training Pipeline with S3

### Using the new train_pipeline.py:

```bash
# Using venv
.\venv\python.exe -m src.pipeline.train_pipeline

# Or directly
python src/pipeline/train_pipeline.py
```

This will:
1. Ingest data
2. Transform data
3. Train models
4. **Push model.pkl to S3**
5. **Push preprocessor.pkl to S3**
6. **Push training_results.json to S3**

### Expected S3 Structure:
```
s3://credit-score-ml-bucket/
├── models/
│   ├── model.pkl
│   └── preprocessor.pkl
└── results/
    └── training_results.json
```

## Step 6: Using Predictions with S3

### Option A: Load from Local (Default)

```python
# application.py - models load from local artifacts folder
from src.pipeline.predict_pipeline import PredictPipeline

predict_pipeline = PredictPipeline(use_s3=False)  # Default: local
results = predict_pipeline.predict(features)
```

### Option B: Load from S3

```python
# Load models from S3
from src.pipeline.predict_pipeline import PredictPipeline

predict_pipeline = PredictPipeline(use_s3=True)  # Load from S3
results = predict_pipeline.predict(features)
```

## Updating application.py for S3 (Optional)

To make your Flask app load models from S3, update the predict route:

```python
from src.pipeline.predict_pipeline import CustomData, PredictPipeline
import os

# Determine if using S3 based on environment variable
USE_S3 = os.getenv('USE_S3', 'false').lower() == 'true'

@application.route('/predictData', methods=['GET','POST'])
def predict_datapoint():
    if request.method == 'GET':
        return render_template('home.html')
    else:
        # ... collect form data ...
        
        predict_pipeline = PredictPipeline(use_s3=USE_S3)
        results = predict_pipeline.predict(pred_df)
        
        return render_template('home.html', results=results[0])
```

Then add to .env:
```
USE_S3=true
```

## File Structure

### New Files Created:
- `src/components/model_pusher.py` - Handles S3 uploads/downloads
- `src/pipeline/train_pipeline.py` - Complete training pipeline with S3 integration
- `.env.example` - Template for environment variables
- `S3_SETUP_GUIDE.md` - This file

### Modified Files:
- `src/pipeline/predict_pipeline.py` - Added S3 loading capability
- `requirements.txt` - Added boto3 and python-dotenv

## Troubleshooting

### Error: "The provided role does not have the elasticbeanstalk:CreateApplicationVersion permission"
- This is only if you try to deploy to Elastic Beanstalk
- Not required for S3 operations

### Error: "Unable to locate credentials"
- Make sure .env file exists and has correct credentials
- Or set environment variables using PowerShell/CMD
- Verify AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY are set

### Error: "NoSuchBucket"
- Verify bucket name in S3_BUCKET_NAME matches exactly
- Check bucket exists in AWS S3 console
- Check region is correct

### Error: "Access Denied"
- Verify AWS credentials are correct
- Check AWS IAM user has S3 permissions:
  - `s3:GetObject`
  - `s3:PutObject`
  - `s3:ListBucket`

## Viewing Results in S3

### Via AWS Console:
1. Go to https://console.aws.amazon.com/s3/
2. Click your bucket name
3. Navigate to `results/` folder
4. Click `training_results.json` to view contents

### Via AWS CLI:
```bash
# List all files
aws s3 ls s3://credit-score-ml-bucket/ --recursive

# Download results
aws s3 cp s3://credit-score-ml-bucket/results/training_results.json ./training_results.json

# View contents
cat training_results.json
```

### Via Python:
```python
import boto3
import json

s3 = boto3.client('s3')
obj = s3.get_object(Bucket='credit-score-ml-bucket', Key='results/training_results.json')
results = json.loads(obj['Body'].read())
print(results)
```

## Production Deployment

For production, never commit `.env` file. Use AWS IAM Roles:
- AWS Lambda / EC2: Use IAM Role attached to the service
- Docker: Use AWS credential helpers
- CI/CD: Use GitHub Secrets / GitLab Variables

Example for GitHub Actions:
```yaml
env:
  AWS_ACCESS_KEY_ID: ${{ secrets.AWS_ACCESS_KEY_ID }}
  AWS_SECRET_ACCESS_KEY: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
  AWS_REGION: us-east-1
```

## Next Steps

1. Set up AWS credentials
2. Create S3 bucket
3. Create `.env` file with your credentials
4. Install requirements: `pip install -r requirements.txt`
5. Run training: `python src/pipeline/train_pipeline.py`
6. Check S3 bucket for trained models and results
7. Deploy with S3 integration!
