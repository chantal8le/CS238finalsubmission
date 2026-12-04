import pandas as pd, numpy as np, sys
# Usage: python build_patient_weeks.py <path to AAMOS-00 folder>
# Builds a weekly asthma-control proxy (GINA-style, adapted to 1 week) and counts consecutive-week transitions.
R=sys.argv[1]
pd.set_option('display.width',200)
w=pd.read_csv(f'{R}/anonym_aamos00_weeklyquestionnaire.csv').sort_values(['user_key','date'])
env=pd.read_csv(f'{R}/anonym_aamos00_environment.csv')
for c in ['weekly_night_symp','weekly_day_symp','weekly_limit_activity']:
    w[c]=w[c].fillna(0)   # ASSUMPTION: no zeros ever recorded -> NaN encodes 0 days
flags=pd.DataFrame({'day':w.weekly_day_symp>2,'night':w.weekly_night_symp>=1,
    'reliever':w.weekly_relief_inhaler>=2,'limit':w.weekly_limit_activity>=1})
w['score']=flags.sum(axis=1)
w['control']=np.select([w.score==0,w.score<=2],[0,1],2)
print('flag rates', flags.mean().round(2).to_dict())
print('control counts', w.control.value_counts().sort_index().to_dict())
w['exac']=((w.weekly_oral==3)|(w.weekly_hospital!=0)|(w.weekly_er!=0)).astype(int)
w['doc']=(w.weekly_doc.astype(str)!='0').astype(int)
print('exacerbation-proxy weeks', w.exac.sum(), 'patients with any', w.groupby('user_key').exac.max().sum(), '| unscheduled doc weeks', w.doc.sum())
print(pd.crosstab(w.control,w.exac,margins=True))
# exposure over the 7 days before each questionnaire
pol={'Low':0,'Moderate':1,'High':2,'Very high':3}
for c in ['grass_pollen','tree_pollen','weed_pollen']: env[c+'_n']=env[c].map(pol)
env['pollen']=env[['grass_pollen_n','tree_pollen_n','weed_pollen_n']].max(axis=1)
rows=[]
for _,r in w.iterrows():
    e=env[(env.user_key==r.user_key)&(env.date>r.date-7)&(env.date<=r.date)]
    rows.append((e.pm2_5.mean(), e.pollen.mean(), len(e)))
w[['pm25','pollen','env_days']]=rows
print(w[['pm25','pollen']].describe().round(2))
# consecutive transitions
w['next_control']=w.groupby('user_key').control.shift(-1)
w['gap_next']=w.groupby('user_key').date.shift(-1)-w.date
ok=w.next_control.notna()&w.gap_next.between(5,9)
t=w[ok]
print('\nvalid consecutive transitions', len(t), 'from patients', t.user_key.nunique())
print('per patient', t.groupby('user_key').size().to_dict())
cnt=pd.crosstab(t.control,t.next_control); print(cnt); print((cnt.div(cnt.sum(axis=1),axis=0)).round(2))
t=t.assign(hi_pollen=(t.pollen>=1.5).astype(int), hi_pm=(t.pm25>t.pm25.median()).astype(int))
print('\nworse-next rate by pollen', t.assign(worse=t.next_control>t.control).groupby('hi_pollen').worse.agg(['mean','size']).round(2).to_dict())
print('worse-next rate by pm2.5', t.assign(worse=t.next_control>t.control).groupby('hi_pm').worse.agg(['mean','size']).round(2).to_dict())
# within-patient persistence: share of patients mostly in one state
print('\nper-patient control share:\n', pd.crosstab(w.user_key,w.control,normalize='index').round(2))
w.to_csv('patient_weeks.csv',index=False)
