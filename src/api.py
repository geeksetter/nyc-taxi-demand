"""FastAPI: один локальный процесс для получения прогнозов и панели."""
from contextlib import closing
from datetime import datetime
from pathlib import Path
import os
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import AwareDatetime
import pandas as pd

from src.service import ROOT,active_version,connect,snapshot,stamp


def create_app(db,registry):
    web=FastAPI(title='Прогноз спроса на такси',version='1.0')

    @web.get('/',response_class=HTMLResponse,include_in_schema=False)
    def dashboard():
        return (ROOT/'src/dashboard.html').read_text(encoding='utf-8')

    @web.get('/health')
    def health():
        try:
            with closing(connect(db)) as c:
                last=c.execute('SELECT filename,last_utc,version FROM batches ORDER BY last_utc DESC LIMIT 1').fetchone()
                recent=c.execute('SELECT status,filename FROM runs ORDER BY seq DESC LIMIT 1').fetchone()
        except OSError as err:
            raise HTTPException(503,'Хранилище недоступно') from err
        except Exception as err:
            raise HTTPException(503,'Хранилище недоступно') from err
        return {'status':'ok','active_model':active_version(registry),'last_batch':dict(last) if last else None,
                'last_run':dict(recent) if recent else None}

    @web.get('/metrics')
    def read_metrics(before: Annotated[AwareDatetime|None,Query(description='Граница версии данных')]=None):
        with closing(connect(db)) as c:
            c.execute('BEGIN')
            out=snapshot(c,stamp(pd.Timestamp(before).tz_convert('UTC')) if before else None)
        out['active_model']=active_version(registry)
        return out

    @web.get('/predict')
    def predict(hour:Annotated[AwareDatetime,Query(description='ISO 8601 с часовым поясом')],
                zone:Annotated[int,Query(ge=0,le=265)]=0,
                horizon:Annotated[int|None,Query(ge=1,le=24)]=None):
        t=pd.Timestamp(hour).tz_convert('UTC')
        if t!=t.floor('h'):
            raise HTTPException(422,'Укажите начало часа')
        params=[stamp(t),zone]
        qry='SELECT batch_id,hour,origin,zone,horizon,version,method,prediction FROM forecasts WHERE hour=? AND zone=?'
        if horizon is not None:
            qry+=' AND horizon=?'
            params.append(horizon)
        with closing(connect(db)) as c:
            row=c.execute(qry+' ORDER BY origin DESC LIMIT 1',params).fetchone()
        if row is None:
            raise HTTPException(404,'Для указанного часа и зоны нет сохранённого прогноза')
        return dict(row)
    return web


app=create_app(Path(os.getenv('TIMO_DB','runtime/service.sqlite')),Path(os.getenv('TIMO_REGISTRY','runtime/registry')))
