#!/usr/bin/env python3
"""C routing: python run_c_routes.py --root PATH --out PATH (pandas/numpy/networkx/matplotlib)."""
import argparse, hashlib, json, math, sqlite3, struct
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
ALPHAS=[0,.25,.5,1,2,4,8,16]
ODS=[('upper_west',42428634,42442480),('midtown',42437358,42430371),('downtown',272195271,42442276)]
PERIODS=[('weekday_afternoon',False,'Afternoon (12–17)'),('weekend_night',True,'Night (00–05)')]
def lonlat(x,y):
    # Inverse WGS84 UTM zone 18N (EPSG:32618), Snyder series.
    a=6378137.; e2=.0066943799901413165; k=.9996
    ep=e2/(1-e2); e1=(1-math.sqrt(1-e2))/(1+math.sqrt(1-e2))
    mu=(y/k)/(a*(1-e2/4-3*e2**2/64-5*e2**3/256))
    p=mu+(3*e1/2-27*e1**3/32)*math.sin(2*mu)+(21*e1**2/16-55*e1**4/32)*math.sin(4*mu)+151*e1**3/96*math.sin(6*mu)+1097*e1**4/512*math.sin(8*mu)
    n=a/math.sqrt(1-e2*math.sin(p)**2); t=math.tan(p)**2; c=ep*math.cos(p)**2
    r=a*(1-e2)/(1-e2*math.sin(p)**2)**1.5; d=(x-500000)/(k*n)
    lat=p-n*math.tan(p)/r*(d*d/2-(5+3*t+10*c-4*c*c-9*ep)*d**4/24+(61+90*t+298*c+45*t*t-252*ep-3*c*c)*d**6/720)
    lon=(d-(1+2*t+c)*d**3/6+(5-2*c+28*t-3*c*c+8*ep+24*t*t)*d**5/120)/math.cos(p)
    return [math.degrees(lon)-75,math.degrees(lat)]
def geometry(blob):
    assert blob[:2]==b'GP'
    env=(blob[3]>>1)&7; offset=8+{0:0,1:32,2:48,3:48,4:64}[env]
    endian='<' if blob[offset]==1 else '>'
    typ,n=struct.unpack_from(endian+'II',blob,offset+1); assert typ==2,typ
    return [struct.unpack_from(endian+'dd',blob,offset+9+16*i) for i in range(n)]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    gpkg=next(args.root.rglob('modeling_streets_v1.gpkg'));scores=next(args.root.rglob('b1_b2_time_adjusted_scores.csv'))
    con=sqlite3.connect(gpkg.as_uri()+'?mode=ro',uri=True)
    assert con.execute('pragma quick_check').fetchone()[0]=='ok'
    assert con.execute("select srs_id from gpkg_geometry_columns where table_name='segments'").fetchone()[0]==32618
    streets=pd.read_sql_query('select segment_id,u,v,key,length_km from segments order by segment_id',con).set_index('segment_id')
    xy={sid:geometry(b) for sid,b in con.execute('select segment_id,geom from segments')};con.close()
    assert len(streets)==11667 and streets.index.is_unique and (streets.length_km>0).all()
    # Derive node coordinates from endpoints, accepting either stored geometry orientation.
    incidents={}
    for sid,r in streets.iterrows():
        for node in [int(r.u),int(r.v)]:incidents.setdefault(node,[]).append(sid)
    nodes={}
    for node,sids in incidents.items():
        if len(sids)>1:
            a,b=xy[sids[0]][0],xy[sids[0]][-1]
            dist=lambda p:sum(min(math.dist(p,xy[s][0]),math.dist(p,xy[s][-1])) for s in sids[1:])
            nodes[node]=min([a,b],key=dist)
    for sid,r in streets.iterrows():
        u,v=int(r.u),int(r.v); a,b=xy[sid][0],xy[sid][-1]
        if u in nodes and v not in nodes:nodes[v]=b if math.dist(nodes[u],a)<math.dist(nodes[u],b) else a
        if v in nodes and u not in nodes:nodes[u]=b if math.dist(nodes[v],a)<math.dist(nodes[v],b) else a
    G=nx.MultiGraph()
    for sid,r in streets.iterrows():G.add_edge(int(r.u),int(r.v),key=sid,segment_id=sid,length=float(r.length_km),source_key=int(r.key))
    frame=pd.read_csv(scores);frame=frame[frame.crime_category.isin(['Robbery','Felony assault'])].copy()
    assert not frame.duplicated(['fold','segment_id','crime_category','is_weekend','time_period']).any()
    def intensity(fold,weekend=None,period=None):
        d=frame[frame.fold==fold]
        if weekend is None:
            for col in ['eb_rate']:
                assert d.groupby(['segment_id','crime_category'])[col].nunique().max()==1
            d=d.drop_duplicates(['segment_id','crime_category']);col='eb_rate'
        else:d=d[(d.is_weekend==weekend)&(d.time_period==period)];col='time_adjusted_eb_rate'
        assert (d.groupby('segment_id').size()==2).all()
        s=d.groupby('segment_id')[col].mean().reindex(streets.index)
        assert s.notna().all() and np.isfinite(s).all() and (s>=0).all()
        return s.to_dict()
    def weighted_median(s):
        ix=sorted(streets.index,key=lambda sid:(s[sid],sid));w=streets.loc[ix,'length_km'].to_numpy();return float(s[ix[int(np.searchsorted(w.cumsum(),w.sum()/2))]])
    def path(origin,dest,s,alpha,ref):
        cost=lambda sid:float(streets.at[sid,'length_km'])*(1+alpha*s[sid]/ref)
        weight=lambda u,v,edges:min(cost(sid) for sid in edges)
        ns=nx.dijkstra_path(G,origin,dest,weight=weight)
        es=[min(G[u][v],key=lambda sid:(cost(sid),sid)) for u,v in zip(ns,ns[1:])]
        return ns,es
    def length(es):return sum(float(streets.at[sid,'length_km']) for sid in es)
    def exposure(es,s):return sum(float(streets.at[sid,'length_km'])*s[sid] for sid in es)
    summaries=[];edge_rows=[];features=[];scenarios=[];candidates=[];checks=[]
    # Smoke scenario first, followed by the remaining 17 paired scenarios.
    jobs=[(f,od,w) for f in ['F1','F2','F3'] for od in ODS for w in PERIODS]
    jobs.sort(key=lambda j:0 if (j[0]=='F3' and j[1][0]=='upper_west' and j[2][0]=='weekend_night') else 1)
    for fold,(od,u,v),(label,weekend,period) in jobs:
        scenario=f'{fold}_{od}_{label}';all_s=intensity(fold);time_s=intensity(fold,weekend,period)
        shortest=path(u,v,all_s,0,1);base=length(shortest[1]);cap=base*1.2
        if scenario=='F3_upper_west_weekend_night':assert abs(base-1.196)<.01,(scenario,base)
        scenarios.append(dict(scenario_id=scenario,od_id=od,origin_node=u,destination_node=v,fold=fold,is_weekend=weekend,time_period=period,detour_cap=.2,weight_scheme='violent_equal_0.5_each'))
        choices={'shortest':(*shortest,0.,1.)}
        for typ,s in [('all_day',all_s),('time_adjusted',time_s)]:
            ref=weighted_median(s);assert ref>0
            unique={}
            for alpha in ALPHAS:
                ns,es=path(u,v,s,alpha,ref);sig=tuple(es);feasible=length(es)<=cap+1e-10
                candidates.append(dict(scenario_id=scenario,route_type=typ,alpha=alpha,reference_intensity=ref,length_km=length(es),selection_exposure=exposure(es,s),feasible=feasible,duplicate=sig in unique))
                if feasible and sig not in unique:unique[sig]=(ns,es,alpha,ref)
            choices[typ]=min(unique.values(),key=lambda p:(exposure(p[1],s),length(p[1]),tuple(p[1])))
        for typ,(ns,es,alpha,ref) in choices.items():
            rid=f'{scenario}_{typ}';lk=length(es);assert lk<=cap+1e-10
            coords=[];maxgap=0.
            for order,(sid,a,b) in enumerate(zip(es,ns,ns[1:]),1):
                r=streets.loc[sid];assert {a,b}=={int(r.u),int(r.v)}
                pts=list(xy[sid]);assert a in nodes
                if math.dist(pts[-1],nodes[a])<math.dist(pts[0],nodes[a]):pts.reverse()
                if coords:maxgap=max(maxgap,math.dist(coords[-1],pts[0]))
                coords.extend(pts if not coords else pts[1:])
                edge_rows.append(dict(route_id=rid,edge_order=order,segment_id=sid,length_used_km=float(r.length_km),from_node=a,to_node=b,source_key=int(r.key)))
            assert maxgap<.1,(rid,maxgap)
            assert len(es)==len(set(es))
            props=dict(scenario_id=scenario,route_id=rid,route_type=typ,fold=fold,od_id=od,is_weekend=weekend,time_period=period,length_km=lk,detour_pct=(lk/base-1)*100,same_as_shortest=es==shortest[1],same_as_all_day=es==choices['all_day'][1],selected_alpha=alpha,reference_intensity=ref if typ!='shortest' else None,all_day_annualized_exposure=exposure(es,all_s),time_adjusted_annualized_exposure=exposure(es,time_s),time_adjusted_exposure_per_km=exposure(es,time_s)/lk,weight_scheme='violent_equal_0.5_each',origin_node=u,destination_node=v)
            summaries.append(props);features.append(dict(type='Feature',properties=props,geometry=dict(type='LineString',coordinates=[lonlat(*p) for p in coords])))
            checks.append(dict(route_id=rid,connected=True,within_cap=True,unique_segments=True,geometry_max_gap_m=maxgap,length_recomputed_km=lk))
    for name,rows in [('scenarios',scenarios),('route_summary',summaries),('route_edges',edge_rows),('candidate_scan',candidates),('validation_checks',checks)]:pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    (out/'routes.geojson').write_text(json.dumps(dict(type='FeatureCollection',features=features),ensure_ascii=False),encoding='utf8')
    assert len(summaries)==54 and len(scenarios)==18
    metadata=dict(input_files={p.name:dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [gpkg,scores]},street_count=len(streets),scenario_count=18,route_count=54,alphas=ALPHAS,coordinate_conversion='WGS84 UTM zone 18N inverse Snyder series',packages={m.__name__:m.__version__ for m in [pd,np,nx]})
    (out/'run_metadata.json').write_text(json.dumps(metadata,indent=2))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,6))
    for ax,(od,_,_) in zip(axes,ODS):
        fs=[f for f in features if f['properties']['scenario_id']==f'F3_{od}_weekend_night']
        allpts=[p for f in fs for p in f['geometry']['coordinates']];xs,ys=zip(*allpts);pad=.002
        for pts in xy.values():
            geo=[lonlat(*p) for p in pts]
            if any(min(xs)-pad<x<max(xs)+pad and min(ys)-pad<y<max(ys)+pad for x,y in geo):ax.plot(*zip(*geo),color='#dddddd',linewidth=.5,zorder=0)
        for f,color,width,style in zip(fs,['#333333','#e69f00','#0072b2'],[6,4,2],['-','--','-']):
            p=f['properties'];ax.plot(*zip(*f['geometry']['coordinates']),color=color,linewidth=width,linestyle=style,label=f"{p['route_type']} ({p['length_km']:.3f} km)")
        ax.set(xlim=(min(xs)-pad,max(xs)+pad),ylim=(min(ys)-pad,max(ys)+pad),title=od.replace('_',' ').title(),xlabel='Longitude',ylabel='Latitude');ax.set_aspect(1/math.cos(math.radians(40.78)));ax.legend(fontsize=8)
        from matplotlib.ticker import MaxNLocator, FormatStrFormatter
        ax.xaxis.set_major_locator(MaxNLocator(4));ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    fig.suptitle('F3 | Weekend 00:00–05:59 | Training-score route choices');fig.tight_layout();fig.savefig(out/'route_preview.png',dpi=180);plt.close(fig)
    print('All 54 routes passed checks. Outputs:',out)
if __name__=='__main__':main()
