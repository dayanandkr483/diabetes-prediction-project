import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn import svm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
#read data
data=pd.read_csv("diabetes.csv")
#print first 5 data
print(data.head())
#Separate input and output
x=data.drop(columns="Outcome",axis=1)
y=data["Outcome"]
print(x)
print(y)
#Standarize data
scaler=StandardScaler()
std_data=scaler.fit_transform(x)
x=std_data

print(std_data)
#split data
X_train,X_test,Y_train,Y_test=train_test_split(x,y,test_size=0.2,random_state=2)
print( "X training:",X_train)
print("X testing:",X_test)
print("Y trainig:",Y_train)
print("Y testing:",Y_test)
print(X_train.shape,Y_train.shape,X_test.shape,Y_test.shape)
#create model
classifier=svm.SVC(kernel='linear')
#train model
classifier.fit(X_train,Y_train)
#predict
prediction=classifier.predict(X_test)
#Accuracy
Accuracy=accuracy_score(Y_test,prediction)
print("Accuracy:",Accuracy)
#diabetes prediction


input_data = (5,166,72,19,175,25.8,0.587,51)

input_data = np.asarray(input_data)
input_data = input_data.reshape(1,-1)

Std_data = scaler.transform(input_data)
print(Std_data)

prediction = classifier.predict(Std_data)

print(prediction)

if(prediction[0] == 0):
    print("Not Diabetes")
else:
    print("Diabetes")

