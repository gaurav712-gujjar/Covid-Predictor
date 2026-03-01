import pandas as pd 
from sqlalchemy import create_engine
import mysql.connector 

engine = create_engine("mysql+pymysql://root:1234@localhost:3306/machine_learning")


df = pd.read_sql("select * from covid_toy", engine)
# print(df.isnull().sum())


from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

df['gender'] = le.fit_transform(df['gender'])
df['cough'] = le.fit_transform(df['cough'])
df['city'] = le.fit_transform(df['city'])
df['has_covid'] = le.fit_transform(df['has_covid'])


x = df.drop(columns=['has_covid'])
y = df['has_covid']

from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

from sklearn.linear_model import LogisticRegression

lr = LogisticRegression()

lr.fit(x_train, y_train)

import joblib
# save model 
joblib.dump(lr, 'lr_covid_toy.pkl')
print("model save")

