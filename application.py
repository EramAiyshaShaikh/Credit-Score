import pandas as pd
from flask import Flask,request,render_template
from src.pipeline.predict_pipeline import CustomData, PredictPipeline

application=Flask(__name__)

@application.route('/')
def index():
    return render_template('index.html')

@application.route('/predictData',methods=['GET','POST'])
def predict_datapoint():
    if request.method=='GET':
        return render_template('home.html')
    else:
        data=CustomData(
            Delay_from_due_date=request.form.get('Delay_from_due_date'),
                 Num_of_Delayed_Payment=request.form.get('Num_of_Delayed_Payment'),
                 Num_Credit_Inquiries=request.form.get('Num_Credit_Inquiries'),
                 Credit_Utilization_Ratio=request.form.get('Credit_Utilization_Ratio'),
                 Credit_History_Age=request.form.get('Credit_History_Age'),
                 Amount_invested_monthly=request.form.get('Amount_invested_monthly'),
                 Monthly_Balance=request.form.get('Monthly_Balance'),
                 Age=request.form.get('Age'),
                 Annual_Income=request.form.get('Annual_Income'),
                 Num_Bank_Accounts=request.form.get('Num_Bank_Accounts'),
                 Num_Credit_Card=request.form.get('Num_Credit_Card'),
                 Interest_Rate=request.form.get('Interest_Rate'),
                 Num_of_Loan=request.form.get('Num_of_Loan'),
                 Monthly_Inhand_Salary=request.form.get('Monthly_Inhand_Salary'),
                 Changed_Credit_Limit=request.form.get('Changed_Credit_Limit'),
                 Outstanding_Debt=request.form.get('Outstanding_Debt'),
                 Total_EMI_per_month=request.form.get('Total_EMI_per_month'),
                 Payment_of_Min_Amount=request.form.get('Payment_of_Min_Amount'),
                 Credit_Mix=request.form.get('Credit_Mix'),
                 Payment_Behaviour=request.form.get('Payment_Behaviour')
        )

        pred_df=data.get_data_as_data_frame()
        print(pred_df)
        print('Before predict')

        predict_pipeline=PredictPipeline()
        print('Mid Predict')

        results=predict_pipeline.predict(pred_df)
        print('After predict')

        return render_template('home.html',results=results[0])

if __name__=='__main__':
    application.run(debug=True, host='0.0.0.0')