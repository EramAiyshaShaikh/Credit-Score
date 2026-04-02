import os
import sys
from src.exception import CustomException
from src.logger import logging
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
from dataclasses import dataclass

from src.utils import save_obj

@dataclass
class DataTransformationConfig():
    preprocessor_obj_file_path=os.path.join('artifacts','preprocessor.pkl')

class DataTransformation():
    def __init__(self):
        self.data_transformation_config=DataTransformationConfig()  

    def get_data_transformer_object(self):
        try:
            numerical_cols=['Delay_from_due_date','Num_of_Delayed_Payment','Num_Credit_Inquiries','Credit_Utilization_Ratio','Credit_History_Age','Amount_invested_monthly','Monthly_Balance','Age','Annual_Income','Num_Bank_Accounts','Num_Credit_Card','Interest_Rate','Num_of_Loan','Monthly_Inhand_Salary','Changed_Credit_Limit','Outstanding_Debt','Total_EMI_per_month']
            categorical_cols=['Payment_of_Min_Amount','Credit_Mix','Payment_Behaviour']

            num_pipeline=Pipeline(
                steps=[
                    ('Imputer',SimpleImputer(strategy='median')),
                    ('Scaler',StandardScaler())
                    ]
            )

            cat_pipeline=Pipeline(
                steps=[
                    ('Imputer',SimpleImputer(strategy='most_frequent')),
                    ('Encoder',OneHotEncoder())
                    ]
            )

            preprocessor=ColumnTransformer(
                [
                ('numerical_column',num_pipeline,numerical_cols),
                ('categorical_column',cat_pipeline,categorical_cols)
            ])
            return preprocessor
            

        except Exception as e:
            raise CustomException(e,sys)
        
    def initiate_data_transformation(self,train_data,test_data):
        try:
            train_df = pd.read_csv(train_data)
            test_df= pd.read_csv(test_data)

            print("Train duplicates:", train_df.duplicated().sum())
            print('Test_duplicates:',test_df.duplicated().sum())

            train_df=train_df.drop_duplicates()
            test_df=test_df.drop_duplicates()

            target_col='Credit_Score'

            input_col_train_df=train_df.drop(columns=[target_col],axis=1)
            target_col_train_df=train_df[target_col]

            input_col_test_df=test_df.drop(columns=[target_col],axis=1)
            target_col_test_df=test_df[target_col]

            preprocessing_obj=self.get_data_transformer_object()

            input_col_train_arr=preprocessing_obj.fit_transform(input_col_train_df)
            input_col_test_arr=preprocessing_obj.transform(input_col_test_df)

            train_arr=np.c_[input_col_train_arr,np.array(target_col_train_df)]
            test_arr=np.c_[input_col_test_arr,np.array(target_col_test_df)]

            save_obj(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj
            )

            return(
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path
            )
        except Exception as e:
            raise CustomException(e,sys)
        