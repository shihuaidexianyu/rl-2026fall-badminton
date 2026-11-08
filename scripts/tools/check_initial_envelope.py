"""URDF collision shape conservative bounds under standing reset/yaw distribution."""
import argparse,itertools,json,math,re,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[2];tree=ET.parse(root/'robots/T1/T1_23dof.urdf').getroot()
rng=np.random.default_rng(90021);n=8192
links=tree.findall('link');parents={j.find('child').get('link'):j for j in tree.findall('joint')}
def rpy(v):
 r,p,y=v;cr,sr,cp,sp,cy,sy=math.cos(r),math.sin(r),math.cos(p),math.sin(p),math.cos(y),math.sin(y)
 return np.array(((cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr),(sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr),(-sp,cp*sr,cp*cr)))
def nums(t):return [float(x) for x in t.split()]
def default(name):
 rules={'.*_Shoulder_Pitch':.2,'Left_Shoulder_Roll':-1.3,'Right_Shoulder_Roll':1.3,'Left_Elbow_Yaw':-.5,'Right_Elbow_Yaw':.5,'.*_Hip_Pitch':-.2,'.*_Knee_Pitch':.4,'.*_Ankle_Pitch':-.2}
 return next((v for k,v in rules.items() if re.fullmatch(k,name)),0.)
yaw=rng.uniform(-math.pi,math.pi,n);angles={}
for joint in tree.findall('joint'):
 if joint.get('type')=='fixed':continue
 name=joint.get('name');spread=.03 if 'Shoulder' in name or 'Elbow' in name else .015
 angles[name]=default(name)+rng.uniform(-spread,spread,n)
cache={}
def fk(link):
 if link in cache:return cache[link]
 if link=='Trunk':
  t=np.broadcast_to(np.eye(4),(n,4,4)).copy();t[:,0,0]=t[:,1,1]=np.cos(yaw);t[:,0,1]=-np.sin(yaw);t[:,1,0]=np.sin(yaw);t[:,2,3]=.681
 else:
  j=parents[link];origin=j.find('origin');o=np.eye(4);o[:3,:3]=rpy(nums(origin.get('rpy','0 0 0')));o[:3,3]=nums(origin.get('xyz','0 0 0'))
  t=fk(j.find('parent').get('link'))@o
  if j.get('type')!='fixed':
   axis=np.array(nums(j.find('axis').get('xyz')));x,y,z=axis
   sk=np.array(((0,-z,y),(z,0,-x),(-y,x,0)));q=angles[j.get('name')]
   rot=np.eye(3)+np.sin(q)[:,None,None]*sk+(1-np.cos(q))[:,None,None]*(sk@sk)
   t[:,:3,:3]=t[:,:3,:3]@rot
 cache[link]=t;return t
mx=-math.inf;worst=None;details=[]
for link in links:
 for collision in link.findall('collision'):
  o=collision.find('origin');off=nums(o.get('xyz','0 0 0')) if o is not None else [0,0,0]
  rot=rpy(nums(o.get('rpy','0 0 0'))) if o is not None else np.eye(3)
  geom=collision.find('geometry')[0]
  if geom.tag=='box':half=np.array(nums(geom.get('size')))/2
  elif geom.tag=='cylinder':half=np.array([float(geom.get('radius'))]*2+[float(geom.get('length'))/2])
  elif geom.tag=='sphere':half=np.full(3,float(geom.get('radius')))
  else:raise RuntimeError(geom.tag)
  corners=np.array(list(itertools.product((-1,1),repeat=3)))*half
  local=corners@rot.T+off;t=fk(link.get('name'))
  pts=np.einsum('nij,kj->nki',t[:,:3,:3],local)+t[:,None,:3,3]
  # Conservative AABB: cylinder bounding box may overestimate.
  minz=pts[:,:,2].min(1);maxz=pts[:,:,2].max(1)
  extent=pts[:,:,0].max(1);overlap=(maxz>=.79)&(minz<=1.55)
  candidate=float(np.where(overlap,extent,-np.inf).max())
  details.append((link.get('name'),candidate if math.isfinite(candidate) else None))
  if candidate>mx:mx=candidate;worst=link.get('name')
report={'samples':n,'seed':90021,'yaw_range_rad':[-math.pi,math.pi],'geometry':'URDF collision conservative AABB; cylinders bounded by boxes','root_height_approx_m':.681,'max_x_relative_root_m':mx,'worst_link':worst,'net_near_x_m':-.04,'candidate_root_x_max_m':-1.25,'minimum_net_clearance_m':-1.25+(-.04-(-1.25)-mx),'by_link':details,'limitation':'sampled envelope not formal proof; reset physics check remains required'}
report['minimum_net_clearance_m']=-.04-(-1.25+mx)
a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False,indent=2))
