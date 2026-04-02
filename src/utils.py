import os
import sys
import dill
import pickle
from src.exception import CustomException
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score


def save_obj(file_path,obj):
    try:
        dir_path=os.path.dirname(file_path)
        os.makedirs(dir_path,exist_ok=True)

        with open(file_path,'wb') as file:    
            pickle.dump(obj,file)

    except Exception as e:
        raise CustomException(e,sys)        


def evaluate_model(X_train,y_train,X_test,y_test,model,param):
    report={}
    best_estimator={}
    try:
        for model_name,models in model.items():
            params=param.get(model_name,{})

            gs=GridSearchCV(models,params,cv=3)
            gs.fit(X_train,y_train)

            tuned_model=gs.best_estimator_
            tuned_model.fit(X_train,y_train)

            y_pred_train=tuned_model.predict(X_train)
            y_pred_test=tuned_model.predict(X_test)

            train_score=accuracy_score(y_train,y_pred_train)
            test_score=accuracy_score(y_test,y_pred_test)

            report[model_name]=test_score
            best_estimator[model_name]=tuned_model

            return report,best_estimator
        
    except Exception as e:
        raise CustomException(e,sys)
    

def load_object(file_path):
    try:
        with open(file_path,'rb') as file:
            return pickle.load(file)

    except Exception as e:
        raise CustomException(e,sys)        
