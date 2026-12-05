from pathlib import Path
from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import joblib
from catboost import CatBoostClassifier
app=Flask(__name__)
ROOT=Path(__file__).parent/'air_quality_outputs'
CATEGORIES=['Good','Moderate','Unhealthy','Very Unhealthy']
FIELDS=['SO2','NO','NO2','NOX','CO','O3','PM2.5','PM10','WindSpeed','WindDirection','Temperature','RelativeHumidity','SolarRadiation','Pressure','Rainfall']
ADVICE=['Enjoy normal outdoor activities.','Sensitive people should monitor symptoms and consider reducing prolonged exertion.','Reduce prolonged outdoor exertion, especially for sensitive groups.','Avoid strenuous outdoor activity; stay indoors with cleaner air where possible.']
def predict(form):
    vals={k:float(form[k]) for k in FIELDS}
    if not all(np.isfinite(list(vals.values()))): raise ValueError('Enter finite measurements.')
    for k,v in vals.items():
        lo,hi={'Temperature':(-50,60),'WindDirection':(0,360),'RelativeHumidity':(0,100)}.get(k,(0,float('inf')))
        if not lo<=v<=hi or (k=='Pressure' and v==0): raise ValueError(f'Invalid {k} measurement.')
    loc=form['Location'].strip(); current=form['Current_AQI']; dt=pd.Timestamp(form['DateTime'])
    if not loc or current not in CATEGORIES or pd.isna(dt): raise ValueError('Enter valid location, date and category.')
    pm=vals['PM2.5']; expected=CATEGORIES[0 if pm<=12 else 1 if pm<=35.4 else 2 if pm<=55.4 else 3]
    if current!=expected: raise ValueError(f'Current AQI must match PM2.5 under notebook rules: {expected}.')
    config=joblib.load(ROOT/'feature_configuration.pkl'); scaler=joblib.load(ROOT/'numeric_standard_scaler.pkl')
    model=CatBoostClassifier();model.load_model(str(ROOT/'catboost_air_quality.cbm'))
    row=vals.copy();row.update(Location=loc,Current_AQI=current,Hour=dt.hour,Month=dt.month,DayOfWeek=dt.dayofweek,IsWeekend=int(dt.dayofweek>=5),WindDirection_sin=np.sin(np.radians(vals['WindDirection'])),WindDirection_cos=np.cos(np.radians(vals['WindDirection'])))
    row.update({k+'_Missing':0 for k in FIELDS})
    x=pd.DataFrame([row])[config['feature_columns']]; nums=config['numeric_features'];x[nums]=scaler.transform(x[nums])
    raw=model.predict_proba(x)[0]; probs=np.zeros(4)
    for c,v in zip(model.classes_,raw):probs[int(c)]=v
    idx=int(np.argmax(probs)); danger=float(probs[2]+probs[3]); threshold_file=ROOT/'warning_threshold.pkl'; threshold=float(joblib.load(threshold_file)) if threshold_file.exists() else .4022
    deteriorate=idx-CATEGORIES.index(current)>=2; warning=danger>=threshold or deteriorate
    return dict(category=CATEGORIES[idx],location=loc,time=str(dt+pd.Timedelta(hours=1)),danger=round(danger*100,2),threshold=round(threshold*100,4),warning=warning,reason='Danger probability meets threshold' if danger>=threshold else 'Deterioration of at least two categories' if deteriorate else 'Neither warning rule triggered',advice=ADVICE[max(idx,2 if warning else 0)],probs=[(c,round(float(v)*100,2)) for c,v in zip(CATEGORIES,probs)],approx=not threshold_file.exists())
@app.route('/',methods=['GET','POST'])
def index():
    result=None;error=None
    if request.method=='POST':
        try:result=predict(request.form)
        except FileNotFoundError:error='Model files are missing. Follow the README to export and copy your trained model files.'
        except Exception as e:error=str(e)
    return render_template('index.html',fields=FIELDS,categories=CATEGORIES,result=result,error=error,form=request.form,ready=all((ROOT/f).exists() for f in ['catboost_air_quality.cbm','numeric_standard_scaler.pkl','feature_configuration.pkl']))
if __name__=='__main__':app.run(debug=False)
