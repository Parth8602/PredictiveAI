from contextlib import asynccontextmanager
from io import BytesIO
import csv, io
from typing import Literal
from fastapi import FastAPI, HTTPException, UploadFile, File, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
import pandas as pd
from . import ml, db

class Sensor(BaseModel):
    machine_type: Literal['L','M','H']='M'
    air_temperature: float=Field(ge=285,le=320)
    process_temperature: float=Field(ge=295,le=335)
    rotational_speed: float=Field(ge=1000,le=3000)
    torque: float=Field(ge=0,le=100)
    tool_wear: float=Field(ge=0,le=300)
    def record(self):
        values=self.model_dump()
        return dict(zip(ml.FIELDS,values.values()))

@asynccontextmanager
async def lifespan(app):
    db.init()
    app.state.bundle=ml.load()
    yield

app=FastAPI(title='PredictiveAI',version='1.0.0',lifespan=lifespan)
app.mount('/static',StaticFiles(directory=ml.ROOT/'app'/'static'),name='static')

@app.get('/',include_in_schema=False)
def index():
    return FileResponse(ml.ROOT/'app'/'static'/'index.html')

@app.get('/api/health')
def health():
    return {'status':'ok','model':app.state.bundle['metrics']['selected_model'],'database':'PostgreSQL' if db.PG else 'SQLite'}

@app.get('/api/metrics')
def metrics():
    return app.state.bundle['metrics']

def predict_one(sensor, save=True, detail=True):
    b=app.state.bundle
    r=sensor.record()
    score=ml.infer(b,r)
    threshold=b['threshold']
    explanation,base_score=ml.explain(b,r) if detail else ([],None)
    result={'input':sensor.model_dump(),'score':round(score,5),'threshold':threshold,
        'prediction':'Potential failure' if score>=threshold else 'No failure flagged',
        'risk':'High' if score>=threshold else ('Watch' if score>=threshold*.55 else 'Low'),
        'model':b['metrics']['selected_model'],
        'explanation':explanation,'baseline_score':base_score}
    if save: result['id']=db.insert(result)
    return result

@app.post('/api/predict')
def predict(sensor:Sensor):
    return predict_one(sensor)

@app.get('/api/history')
def history(limit:int=Query(100,ge=1,le=500)):
    return db.history(limit)

@app.post('/api/batch')
async def batch(file:UploadFile=File(...)):
    raw=await file.read(2_000_001)
    if len(raw)>2_000_000: raise HTTPException(413,'CSV file exceeds 2 MB')
    try: reader=csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
    except UnicodeError: raise HTTPException(422,'Upload UTF-8 CSV')
    rows=[]
    for i,row in enumerate(reader,2):
        if i>501: raise HTTPException(422,'Maximum 500 rows per upload')
        try:
            sensor=Sensor(**row)
        except ValidationError:
            raise HTTPException(422,f'Invalid sensor fields at CSV row {i}')
        rows.append(sensor)
    if not rows: raise HTTPException(422,'CSV is empty')
    out=[]
    for i,sensor in enumerate(rows,1):
        result=predict_one(sensor,detail=False)
        out.append({'row':i,**result})
    return {'count':len(out),'results':out}

@app.get('/api/sample.csv')
def sample():
    return FileResponse(ml.ROOT/'data'/'sample_input.csv',media_type='text/csv',filename='sample_input.csv')

@app.get('/api/report/{id}.pdf')
def report(id:int):
    r=db.get(id)
    if not r: raise HTTPException(404,'Prediction not found')
    buf=BytesIO(); c=canvas.Canvas(buf,pagesize=A4)
    w,h=A4
    c.setFillColorRGB(.04,.13,.22); c.rect(0,h-115,w,115,fill=1,stroke=0)
    c.setFillColorRGB(1,1,1); c.setFont('Helvetica-Bold',24); c.drawString(42,h-62,'PredictiveAI')
    c.setFont('Helvetica',12); c.drawString(42,h-86,'Machine assessment | Report '+str(id))
    y=h-150
    c.setFillColorRGB(.1,.15,.2)
    for line in [f"Date (UTC): {r['created'][:19]}",f"Model: {r['model']}",
        f"Model score: {r['score']:.2%}",f"Decision threshold: {r['threshold']:.2%}",f"Risk band: {r['risk']}",r['prediction']]:
        c.setFont('Helvetica',12); c.drawString(42,y,line); y-=22
    y-=12; c.setFont('Helvetica-Bold',14); c.drawString(42,y,'Sensor readings'); y-=24
    c.setFont('Helvetica',11)
    for k,v in r['input'].items(): c.drawString(42,y,f"{k.replace('_',' ').title()}: {v}"); y-=18
    y-=10; c.setFont('Helvetica-Bold',14); c.drawString(42,y,'Exact baseline Shapley explanation'); y-=22
    c.setFont('Helvetica',11)
    for e in r['explanation']: c.drawString(42,y,f"{e['feature']}: {e['contribution']:+.3f}"); y-=18
    c.setFont('Helvetica',9)
    c.drawString(42,60,'Demonstration based on synthetic AI4I data. Not validated for industrial safety decisions.')
    c.drawString(42,45,'Scores are not calibrated real-world failure probabilities. Physical inspection is required.')
    c.save(); buf.seek(0)
    return StreamingResponse(buf,media_type='application/pdf',headers={'Content-Disposition':f'attachment; filename="assessment-{id}.pdf"'})
