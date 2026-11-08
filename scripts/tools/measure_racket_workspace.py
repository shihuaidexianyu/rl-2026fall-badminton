"""固定双腿站姿下的URDF几何工作空间；不把几何可达当动态可达。"""
import argparse,json,math,re,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
repo=Path(__file__).resolve().parents[2];tree=ET.parse(repo/'robots/T1/T1_23dof.urdf').getroot()
rng=np.random.default_rng(13251);n=65536
by_child={j.find('child').get('link'):j for j in tree.findall('joint')}
def rpy(values):
 r,p,y=values;cr,sr,cp,sp,cy,sy=math.cos(r),math.sin(r),math.cos(p),math.sin(p),math.cos(y),math.sin(y)
 return np.array(((cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr),(sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr),(-sp,cp*sr,cp*cr)))
def number(text):return [float(x) for x in text.split()]
def default(name):
 rules={'.*_Shoulder_Pitch':.2,'Left_Shoulder_Roll':-1.3,'Right_Shoulder_Roll':1.3,'Left_Elbow_Yaw':-.5,'Right_Elbow_Yaw':.5,'.*_Hip_Pitch':-.2,'.*_Knee_Pitch':.4,'.*_Ankle_Pitch':-.2}
 return next((v for pat,v in rules.items() if re.fullmatch(pat,name)),0.)
def fk(link,randomize):
 chain=[]
 while link!='Trunk':
  j=by_child[link];chain.append(j);link=j.find('parent').get('link')
 t=np.broadcast_to(np.eye(4),(n,4,4)).copy();angles={}
 for j in reversed(chain):
  origin=j.find('origin');o=np.eye(4);o[:3,:3]=rpy(number(origin.get('rpy','0 0 0')));o[:3,3]=number(origin.get('xyz','0 0 0'));t=t@o
  if j.get('type')=='fixed':continue
  name=j.get('name');axis=np.array(number(j.find('axis').get('xyz')));x,y,z=axis
  sk=np.array(((0,-z,y),(z,0,-x),(-y,x,0)))
  lim=j.find('limit');lo,hi=float(lim.get('lower')),float(lim.get('upper'));mid=(lo+hi)/2;half=(hi-lo)*.45
  q=rng.uniform(mid-half,mid+half,n) if randomize and ('Right_' in name or 'Waist' in name) else np.full(n,default(name))
  q[0]=default(name);angles[name]=q
  rot=np.eye(3)+np.sin(q)[:,None,None]*sk+(1-np.cos(q))[:,None,None]*(sk@sk)
  t[:,:3,:3]=t[:,:3,:3]@rot
 return t,angles
lowest=[]
for foot in ('left_foot_link','right_foot_link'):
 t,_=fk(foot,False);c=tree.find(f"link[@name='{foot}']/collision");o=c.find('origin');size=np.array(number(c.find('geometry/box').get('size')))
 import itertools
 corners=np.array(list(itertools.product((-.5,.5),repeat=3)))*size
 corners=corners@rpy(number(o.get('rpy','0 0 0'))).T+number(o.get('xyz','0 0 0'))
 lowest.append((t[0,:3,:3]@corners.T).T[:,2].min()+t[0,2,3])
root_height=-min(lowest)+.001
t,angles=fk('racket_sweet_spot',True);pos=t[:,:3,3];pos[:,2]+=root_height
best=int(np.argmax(pos[:,2]));report=dict(samples=n,seed=13251,root_height_m=root_height,default_sweet_xyz_m=pos[0].tolist(),
 height_quantiles_m=np.quantile(pos[:,2],[0,.1,.5,.9,.99,1]).tolist(),geometric_max_m=float(pos[best,2]),
 max_pose={k:float(v[best]) for k,v in angles.items()},net_height_m=[1.524,1.55],
 interpretation='固定双腿与躯干直立、持拍臂/腰在90%软限位内随机采样，未检查自碰/力矩/动态支撑；不是已学成高度',
 recommended_initial_dynamic_height_m=[.7,min(1.5,float(pos[best,2])-.15)])
a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False,indent=2))
