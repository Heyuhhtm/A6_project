import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

st.set_page_config(page_title="ML Student Performance", page_icon="🤖", layout="wide")
st.title("🤖 Student Performance Prediction")
st.caption("A6 Project | Supervised Machine Learning | Uttam Kumar Gupta | 24TEC2CS")
st.warning("Teaching demonstration only: the dataset is synthetic, not real student or university data. Do not use predictions for grading or disciplinary decisions.")

@st.cache_data
def make_data(n=500, seed=42):
    rng=np.random.default_rng(seed)
    attendance=rng.uniform(45,100,n)
    assignment=rng.uniform(30,100,n)
    practice=rng.uniform(25,100,n)
    noise=rng.normal(0,7,n)
    score=np.clip(0.25*attendance+0.30*assignment+0.40*practice+noise,0,100)
    at_risk=(score<50).astype(int)
    return pd.DataFrame({"attendance":attendance,"assignment_rate":assignment,
                         "practice_average":practice,"final_score":score,
                         "at_risk":at_risk})

df=make_data()
st.subheader("1. Demonstration dataset")
st.write("500 synthetic records generated with a fixed random seed so the demonstration is reproducible.")
st.dataframe(df.head(10), use_container_width=True)
st.write("Dataset summary")
st.dataframe(df.describe().round(2), use_container_width=True)

features=["attendance","assignment_rate","practice_average"]
X=df[features]
y=df["final_score"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=42)
reg=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LinearRegression())
reg.fit(X_train,y_train)
pred=reg.predict(X_test)

st.subheader("2. Regression model evaluation")
a,b,c=st.columns(3)
a.metric("MAE",f"{mean_absolute_error(y_test,pred):.2f} points")
b.metric("RMSE",f"{mean_squared_error(y_test,pred)**.5:.2f} points")
c.metric("R²",f"{r2_score(y_test,pred):.3f}")
st.caption("These metrics are computed on the held-out test split of the generated synthetic dataset.")
fig,ax=plt.subplots()
ax.scatter(y_test,pred,alpha=.55)
ax.plot([0,100],[0,100],linestyle="--")
ax.set_xlabel("Actual score"); ax.set_ylabel("Predicted score")
ax.set_title("Actual vs predicted (synthetic test set)")
st.pyplot(fig)

st.subheader("3. Classification: at-risk demonstration")
yc=df["at_risk"]
Xtr,Xte,ytr,yte=train_test_split(X,yc,test_size=.2,random_state=42,stratify=yc)
clf=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),
                  LogisticRegression(max_iter=1000,random_state=42))
clf.fit(Xtr,ytr)
cp=clf.predict(Xte)
p,r,f=st.columns(3)
p.metric("Accuracy",f"{accuracy_score(yte,cp):.3f}")
r.metric("Precision",f"{precision_score(yte,cp,zero_division=0):.3f}")
f.metric("Recall",f"{recall_score(yte,cp,zero_division=0):.3f}")
cm=confusion_matrix(yte,cp)
st.write("Confusion matrix (rows = actual, columns = predicted)")
st.dataframe(pd.DataFrame(cm,index=["Actual not at-risk","Actual at-risk"],
                          columns=["Predicted not at-risk","Predicted at-risk"]))

st.subheader("4. Try a sample prediction")
x1,x2,x3=st.columns(3)
att=x1.slider("Attendance (%)",0,100,80)
ass=x2.slider("Assignment completion (%)",0,100,75)
prac=x3.slider("Practice average (%)",0,100,70)
sample=pd.DataFrame([[att,ass,prac]],columns=features)
pred_score=float(reg.predict(sample)[0])
risk_prob=float(clf.predict_proba(sample)[0][1])
m1,m2=st.columns(2)
m1.metric("Estimated score",f"{pred_score:.1f}/100")
m2.metric("Model-estimated at-risk probability",f"{risk_prob*100:.1f}%")
st.caption("This is an educational prediction from synthetic data. It is not an assessment of any real student.")
