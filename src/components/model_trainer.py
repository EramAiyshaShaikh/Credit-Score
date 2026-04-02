import os,sys
from src.exception import CustomException
from src.logger import logging

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score, classification_report,confusion_matrix
from dataclasses import dataclass

from src.utils import save_obj,evaluate_model

@dataclass
class ModelTrainerConfig():
    model_obj_file_path=os.path.join('artifacts','model.pkl')

class ModelTrainer():
    def __init__(self): 
        self.model_trainer_config=ModelTrainerConfig()

    def initiate_model_training(self,train_array,test_array):
        try:
            X_train,y_train,X_test,y_test=(
            train_array[:,:-1],
            train_array[:,-1],
            test_array[:,:-1],
            test_array[:,-1]
            )

            models={
                'Logistic Regression': LogisticRegression(),
                "RandomForestClassifier": RandomForestClassifier(),
                "GradientBoostingClassifier": GradientBoostingClassifier(),
                "AdaBoostClassifier": AdaBoostClassifier(),
                "XGBClassifier": XGBClassifier(),
                "CatBoostClassifier": CatBoostClassifier(),
                "DecisionTreeClassifier": DecisionTreeClassifier(),
                "SVC": SVC(),
                "KNeighborsClassifier": KNeighborsClassifier()
            }
            params={
                "Logistic Regression": {},
                "RandomForestClassifier": {
                    "n_estimators": [8, 16, 32, 64, 128, 256]
                },
                "GradientBoostingClassifier": {
                    "learning_rate": [0.1, 0.01, 0.5, 0.001],
                    "n_estimators": [8, 16, 32, 64, 128, 256],
                },
                "AdaBoostClassifier": {
                    "learning_rate": [0.1, 0.01, 0.5, 0.001],
                    "n_estimators": [8, 16, 32, 64, 128, 256],
                },
                "XGBClassifier": {
                    "learning_rate": [0.1, 0.01, 0.5, 0.001],
                    "n_estimators": [8, 16, 32, 64, 128, 256],
                },
                "CatBoostClassifier": {
                    "depth": [6, 8, 10],
                    "learning_rate": [0.01, 0.05, 0.1],
                    "iterations": [30, 50, 100],
                },
                "DecisionTreeClassifier": {
                    "criterion": ["gini", "entropy"],
                    "splitter": ["best", "random"],
                    "max_depth": [3, 5, 7, 10],
                },
                "SVC": {
                    "C": [0.1, 1, 10, 100],
                    "kernel": ["linear", "poly", "rbf", "sigmoid"],
                },
                "KNeighborsClassifier": {
                    "n_neighbors": [3, 5, 7, 9],
                    "weights": ["uniform", "distance"],
                    "algorithm": ["auto", "ball_tree", "kd_tree", "brute"],
                }
            }

            model_report,tunned_model=evaluate_model(
                model=models,
                param=params,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test
            )

            best_model_name=max(model_report, key=model_report.get)
            best_model_score=model_report[best_model_name]
            best_model=tunned_model[best_model_name]

            if best_model_score<0.6:
                raise CustomException('no model found',sys)
            logging.info('model found')

            save_obj(
                file_path=self.model_trainer_config.model_obj_file_path,
                obj=best_model
            )

            y_pred=best_model.predict(X_test)
            accuracy=accuracy_score(y_test,y_pred)

            return accuracy

        
        except Exception as e:
            raise CustomException(e,sys)    
             
