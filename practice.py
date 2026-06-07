import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn import svm
import numpy as np
from sklearn.model_selection import  train_test_split
from sklearn.metrics import accuracy_score
#read data
data=pd.read_csv("diabetes.csv")
#separate output and input data
x=data.drop(columns="Outcome",axis=1)
y=data["Outcome"]
#standarize
scaler=StandardScaler()
std_data=scaler.fit_transform(x)
x=std_data
#split data
X_train,X_test,Y_train,Y_test=train_test_split(x,y,test_size=0.2,random_state=2)
#train model
classifier=svm.SVC(kernel="linear")
#process apply on train data
classifier.fit(X_train,Y_train)
#predict
prediction=classifier.predict(X_test)
#accuracy
Accuracy=accuracy_score(Y_test,prediction)
print("Accuracy:",Accuracy)
#apply new data
Data=(5,166,72,19,175,25.8,0.587,51)
#convert in 2D array by using np
Data=np.asarray(Data)
#reshape used
Data=Data.reshape(1,-1)
#standarize
std_data=scaler.transform(Data)

#prediction
prediction=classifier.predict(std_data)
print(prediction)
if(prediction[0]==0):
    print("Not Diabetes")
else:
    print("Diabetes")    