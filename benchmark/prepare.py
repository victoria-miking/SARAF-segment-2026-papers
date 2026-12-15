import io,json,zipfile
from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[1]
data=root/'data'
data.mkdir(exist_ok=True)
info={}
def read(i,member=0,**kwargs):
    z=zipfile.ZipFile(root/'raw'/f'{i}.zip')
    return pd.read_csv(z.open(z.namelist()[member]),**kwargs)
def save(name,x,dates,freq='h'):
    x=x.copy()
    x.index=pd.DatetimeIndex(dates)
    x=x.groupby(level=0).mean().asfreq(freq)
    x.index.name='date'
    mask=x.notna()
    print(name,x.shape,x.index[0],x.index[-1],mask.mean().min())
    assert mask.iloc[:int(len(x)*.7)].mean().min()>.65 and len(x)>7300
    mask.astype(int).to_csv(data/(name+'_observed.csv'))
    x.ffill().fillna(0).to_csv(data/(name+'.csv'))
    info[name]=[x.columns[0],freq]
x=read(560,encoding='latin1')
save('seoul',x.iloc[:,[1,*range(3,11)]],pd.to_datetime(x.Date,dayfirst=True)+pd.to_timedelta(x.Hour,unit='h'))
x=read(275,2)
save('capital',x[['cnt','temp','hum','windspeed']],pd.to_datetime(x.dteday)+pd.to_timedelta(x.hr,unit='h'))
x=read(360,sep=';',decimal=',').dropna(subset=['Date'])
save('italy',x.iloc[:,2:15].drop(columns='NMHC(GT)').replace(-200,float('nan')),pd.to_datetime(x.Date+' '+x.Time,format='%d/%m/%Y %H.%M.%S'))
x=read(851)
save('steel',x.iloc[:,[1,2,3,5,6]],pd.to_datetime(x.date,dayfirst=True),'15min')
x=read(849)
save('tetouan',x.iloc[:,[6,7,8,1,2,3,4,5]],pd.to_datetime(x.DateTime),'10min')
z=zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(root/'raw/501.zip').read('PRSA2017_Data_20130301-20170228.zip')))
stations={}
for f in sorted(z.namelist()):
    if not f.endswith('.csv') or '__MACOSX' in f:continue
    x=pd.read_csv(z.open(f))
    stations[x.station.iloc[0]]=pd.Series(x['PM2.5'].values,index=pd.to_datetime(x[['year','month','day','hour']]))
x=pd.DataFrame(stations)
assert len(stations)==12
save('prsa12',x,x.index)
x=read('house',sep=';',na_values='?')
x.index=pd.to_datetime(x.Date+' '+x.Time,format='%d/%m/%Y %H:%M:%S')
g=x.iloc[:,2:].resample('h')
y=g.mean().where(g.count()>=48)
save('household',y,y.index)
(root/'benchmark/expanded_datasets.json').write_text(json.dumps(info,indent=2))
