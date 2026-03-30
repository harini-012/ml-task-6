import streamlit as st 
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Lasso
st.title("SMS Spam Detection with Lasso Feature Selection")
@st.cache_data
def load_data():
    df=pd.read_csv("spam.csv",encoding='latin-1')[['v1','v2']]
    df.columns=['label','message']
    df['label']=df['label'].map({'ham':0,'spam':1})
    return df
df=load_data()
st.write("Data set Preview")
st.dataframe(df.head())
vectorizer=TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['message']) 
y=df['label']
total_features=X.shape[1]
st.write("Total:",total_features)
alpha=st.radio("Choose Alpha Value",[0.01,0.1,1.0])
model=Lasso(alpha=alpha)
model.fit(X,y)
coef=model.coef_
non_zero=np.sum(coef!=0)
zero=np.sum(coef==0)
st.write("### Feature Selection Results")
st.write(f"Selected Features (Non-zero): {non_zero}")
st.write(f"Eliminated Features (Zero): {zero}")
reduction=((total_features-non_zero)/total_features)*100
st.write(f"Feature Reduction: {reduction:.2f}%")
st.write("Alpha Comparison")
results={}
for a in [0.01, 0.1, 1]:
    m=Lasso(alpha=a)
    m.fit(X,y)
    results[a]=np.sum(m.coef_!=0)
st.write(results)