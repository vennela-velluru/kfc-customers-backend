from flask import Flask,jsonify
import pandas as pd
from sklearn.cluster import KMeans
import joblib as jb

app=Flask(__name__)
data=pd.DataFrame([
    ["sai",4,600, 1],
    ["vinni",4,600, 1],
    ["ravi",3,450,2],
    ["sita",5,700,1],
    ["rahul",2,300,3],
    ["lata",4,650,1],
    ["arjun",3,400,2],
    ["meena",6,750,1],
    ["kiran",2,350,3],
    ["rohit",5,680,2],
    ["swati",4,620,1],
    ["manoj",1,280,3],
    ["nita",6,720,1],
    ["amit",3,410,2],
    ["tina",5,690,1],
    ["raj",2,330,3],
    ["rekha",4,640,1],
    ["deepak",3,390,2],
    ["anita",6,770,1],
    ["suresh",2,310,3],
    ["geeta",5,710,1]
],columns=["Names","Per_Month","payment_on_order","parllel_order"])
# print(data)
x=data[["Per_Month","payment_on_order","parllel_order"]]
model=KMeans(n_clusters=2)

jb.dump(model,"KFC_Users.pkl")



@app.route('/predict',methods=["GET"])
def vinni():
    model=jb.load("KFC_Users.pkl")
    data["clusters"]=model.fit_predict(x)
    regular_customers=data[data["clusters"]==0]
    occasionally_customers=data[data["clusters"]==1]
    count=data["clusters"].value_counts()
    return jsonify({"message":"the regular and occasional customers","count":list(count),"regular_customers":regular_customers.to_dict(orient='records'),"occasionally_customers":occasionally_customers.to_dict(orient="records"),"labels":["regular","occasionally"]})

app.run(debug=True,host="localhost")