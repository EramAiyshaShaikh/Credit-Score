import os
import sys
import pandas as pd
from src.exception import CustomException
from src.utils import load_object
from src.logger import logging


class PredictPipeline:
    def __init__(self, use_s3=False):
        """
        Initialize prediction pipeline
        
        Args:
            use_s3 (bool): If True, load models from S3. Otherwise load from local.
        """
        self.use_s3 = use_s3
        if use_s3:
            from src.components.model_pusher import ModelPusher
            self.model_pusher = ModelPusher()

    def predict(self, features):
        try:
            if self.use_s3:
                return self._predict_from_s3(features)
            else:
                return self._predict_from_local(features)
        
        except Exception as e:
            raise CustomException(e, sys)
    
    def _predict_from_local(self, features):
        """Load models from local artifacts folder"""
        try:
            logging.info("Loading models from local artifacts")
            model_path = os.path.join('artifacts', 'model.pkl')
            preprocessor_path = os.path.join('artifacts', 'preprocessor.pkl')
            
            logging.info('Loading model and preprocessor from local')
            model = load_object(file_path=model_path)
            preprocessor = load_object(file_path=preprocessor_path)
            
            logging.info('Models loaded. Making predictions')
            data_scaled = preprocessor.transform(features)
            preds = model.predict(data_scaled)
            
            return preds
        
        except Exception as e:
            logging.error(f"Error in local prediction: {str(e)}")
            raise CustomException(e, sys)
    
    def _predict_from_s3(self, features):
        """Load models from S3"""
        try:
            logging.info("Loading models from S3")
            
            # Create local temp paths
            temp_model_path = os.path.join('artifacts', 'model_temp.pkl')
            temp_preprocessor_path = os.path.join('artifacts', 'preprocessor_temp.pkl')
            
            # Download from S3
            self.model_pusher.pull_model_from_s3(temp_model_path, temp_preprocessor_path)
            
            logging.info('Models loaded from S3. Making predictions')
            model = load_object(file_path=temp_model_path)
            preprocessor = load_object(file_path=temp_preprocessor_path)
            
            data_scaled = preprocessor.transform(features)
            preds = model.predict(data_scaled)
            
            # Clean up temp files
            if os.path.exists(temp_model_path):
                os.remove(temp_model_path)
            if os.path.exists(temp_preprocessor_path):
                os.remove(temp_preprocessor_path)
            
            return preds
        
        except Exception as e:
            logging.error(f"Error in S3 prediction: {str(e)}")
            raise CustomException(e, sys)    
        
class CustomData:
    def __init__(self, 
                 Delay_from_due_date,
                 Num_of_Delayed_Payment,
                 Num_Credit_Inquiries,
                 Credit_Utilization_Ratio,
                 Credit_History_Age,
                 Amount_invested_monthly,
                 Monthly_Balance,
                 Age,
                 Annual_Income,
                 Num_Bank_Accounts,
                 Num_Credit_Card,
                 Interest_Rate,
                 Num_of_Loan,
                 Monthly_Inhand_Salary,
                 Changed_Credit_Limit,
                 Outstanding_Debt,
                 Total_EMI_per_month,
                 Payment_of_Min_Amount,
                 Credit_Mix,
                 Payment_Behaviour
                 ):
        self.Delay_from_due_date=Delay_from_due_date
        self.Num_of_Delayed_Payment=Num_of_Delayed_Payment
        self.Num_Credit_Inquiries=Num_Credit_Inquiries
        self.Credit_Utilization_Ratio=Credit_Utilization_Ratio
        self.Credit_History_Age=Credit_History_Age
        self.Amount_invested_monthly=Amount_invested_monthly
        self.Monthly_Balance=Monthly_Balance
        self.Age=Age
        self.Annual_Income=Annual_Income
        self.Num_Bank_Accounts=Num_Bank_Accounts
        self.Num_Credit_Card=Num_Credit_Card
        self.Interest_Rate=Interest_Rate
        self.Num_of_Loan=Num_of_Loan
        self.Monthly_Inhand_Salary=Monthly_Inhand_Salary
        self.Changed_Credit_Limit=Changed_Credit_Limit
        self.Outstanding_Debt=Outstanding_Debt
        self.Total_EMI_per_month=Total_EMI_per_month
        self.Payment_of_Min_Amount=Payment_of_Min_Amount
        self.Credit_Mix=Credit_Mix
        self.Payment_Behaviour=Payment_Behaviour    

    def get_data_as_data_frame(self):
        try:
            custom_data={
             'Delay_from_due_date':[self.Delay_from_due_date],
                'Num_of_Delayed_Payment':[self.Num_of_Delayed_Payment],
                 'Num_Credit_Inquiries':[self.Num_Credit_Inquiries],
                 'Credit_Utilization_Ratio':[self.Credit_Utilization_Ratio],
                 'Credit_History_Age':[self.Credit_History_Age],
                 'Amount_invested_monthly':[self.Amount_invested_monthly],
                 'Monthly_Balance':[self.Monthly_Balance],
                 'Age':[self.Age],
                 'Annual_Income':[self.Annual_Income],
                 'Num_Bank_Accounts':[self.Num_Bank_Accounts],
                 'Num_Credit_Card':[self.Num_Credit_Card],
                 'Interest_Rate':[self.Interest_Rate],
                 'Num_of_Loan':[self.Num_of_Loan],
                 'Monthly_Inhand_Salary':[self.Monthly_Inhand_Salary],
                 'Changed_Credit_Limit':[self.Changed_Credit_Limit],
                 'Outstanding_Debt':[self.Outstanding_Debt],
                 'Total_EMI_per_month':[self.Total_EMI_per_month],
                 'Payment_of_Min_Amount':[self.Payment_of_Min_Amount],
                 'Credit_Mix':[self.Credit_Mix],
                 'Payment_Behaviour':[self.Payment_Behaviour]   
            }  
            return pd.DataFrame(custom_data)

        except Exception as e:    
            raise CustomException(e,sys)      