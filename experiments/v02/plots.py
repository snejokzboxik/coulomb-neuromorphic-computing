from summary import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Rectangle
from matplotlib.colors import ListedColormap
from scipy.signal import periodogram
from itertools import product
figdir=base/'figures/v02'
figdir.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42,'axes.prop_cycle':plt.cycler(color=['#1e5a83','#b6411e','#16816a','#755a89','#8d7430'])})
def panels2(n=2,h=2.75):
    fig,ax=plt.subplots(1,n,figsize=(7.5,h),layout='constrained')
    for j,a in enumerate(ax):a.text(.01,1.05,chr(97+j),weight='bold',transform=a.transAxes)
    return ax
def finish(name):
    for ext in ['png','pdf','svg']:plt.savefig(figdir/(name+'.'+ext),dpi=220,bbox_inches='tight')
    plt.close()
def pick(r,**ks):return [v for v in r if all(v[k]==str(val) for k,val in ks.items())]
def mean(r,k):return np.mean([float(i[k]) for i in r])
def line(ax,r,keys,x,y,label,err=True):
    X=sorted(set(float(i[x]) for i in r))
    val=np.array([stats([i[y] for i in r if float(i[x])==t]) for t in X])
    ax.plot(X,val[:,1],'.-',label=label)
    if err:ax.fill_between(X,val[:,2],val[:,3],alpha=.12)
a,b,c=panels2(3)
for i,(x,y) in enumerate([(3.45,0),(0,3.45),(-3.45,0),(0,-3.45)]):
    a.add_patch(Circle((x,y),.35,color=['#1e5a83','#b6411e'][i%2]))
    a.text(x,y,'+' if i%2==0 else '−',ha='center',va='center',color='white')
a.add_patch(Circle((0,0),1.4,color='.65'));a.add_patch(Circle((0,0),3.1,fill=False,ls=':'))
a.set(xlim=(-4,4),ylim=(-4,4),xlabel='x (mm)',ylabel='y (mm)',aspect='equal',title='Rods and end cap')
data=np.load(out/'nominal.npz');p,q=data['p'],data['q']
t=np.linspace(-2.4,2.4,65);X,Y=np.meshgrid(t,t);pts=np.c_[X.ravel(),Y.ravel(),np.full(X.size,1.74)]
V=potential(pts,p,q)@np.array([1.,-1,1,-1,0])
v=V.reshape(X.shape);v[X*X+Y*Y>6.25]=np.nan
plt.colorbar(b.contourf(X,Y,v,levels=18,cmap='RdBu_r'),ax=b,label='Φ / A',shrink=.7)
b.set(xlabel='x (mm)',ylabel='y (mm)',aspect='equal',title='RF, z = 1.74 mm')
x,z=np.meshgrid(t,np.linspace(.4,4,60));pts=np.c_[x.ravel(),np.zeros(x.size),z.ravel()]
v=potential(pts,p,q)[:,4].reshape(z.shape)
plt.colorbar(c.contourf(x,z,v,levels=16,cmap='viridis'),ax=c,label='Φ / DC',shrink=.7)
c.set(xlabel='x (mm)',ylabel='z (mm)',title='DC, y = 0',aspect='equal')
finish('01_field')
a,b,c=panels2(3,2.7)
names=['exit','contact','T','2T','4T','unresolved']
cols=['#bac3ca','#392f3d','#2a759f','#ed982c','#692f96','#b54924']
for n,ax in zip([1,2,8],[a,b,c]):
    y=np.array([names.index(i['regime']) for i in pick(read('regimes'),N=n)]).reshape(23,29)
    ax.imshow(y,origin='lower',extent=(437.5,4062.5,37.5,152.5),aspect='auto',vmin=-.5,vmax=5.5,cmap=ListedColormap(cols),interpolation='nearest')
    ax.set(xlabel='Peak (V)',title=f'N = {n}',ylabel='RF (Hz)' if n==1 else '')
a.figure.legend(handles=[Rectangle((0,0),1,1,fc=color,label=name) for name,color in zip(names,cols)],loc='outside lower center',ncol=6,fontsize=8)
finish('02_regimes')
a,b,c=panels2(3)
for n,ax in zip([8,128,512],[a,b,c]):
    r=np.load(out/f'large{n}_0.npz')['sample']
    ax.scatter(r[:,0],r[:,2],s=13 if n<256 else 5,c=r[:,1],cmap='RdBu_r',vmin=-1,vmax=1)
    ax.set(title=f'N = {n}',xlabel='x (mm)',ylabel='z (mm)' if n==8 else '',aspect='equal')
finish('03_clusters')
a,b,c=panels2(3)
y=np.load(out/'trace8_2343.75.npz')['trajectory']
j=np.argmax(np.std(y[7::8,:,0],0));v=y[:,j,0];dq=y[:,j,3]
a.plot(v[-49:]*1000,dq[-49:],lw=1)
a.scatter(v[-9::8]*1000,dq[-9::8],color='#b6411e')
a.set(xlabel='x (µm)',ylabel='vₓ (mm/s)',title='Orbit and strobes')
freq,sp=periodogram(v,440)
b.semilogy(freq,np.maximum(sp,1e-14));b.set(xlim=(0,120),ylim=(1e-14,1),xlabel='Frequency (Hz)',ylabel='PSD (mm²/Hz)',title='55 Hz drive')
r=np.loadtxt(out/'band.txt')
c.scatter(r[:,0],1000*r[:,3],s=12,label='T')
c.scatter(r[:,0],1000*r[:,4],s=9,label='2T')
c.set(xlabel='Peak (V)',ylabel='RMS difference (µm)',title='Recurrence');c.legend()
finish('04_orbit')
a,b=panels2()
D=np.load(out/'slip.npz')
for i,label in [(2,'Hold'),(3,'Extra cycle')]:
    z=D[str(i)][:,0];d=(z[::2]-z[1::2])*1e6
    a.plot(2*np.arange(len(d)),d,label=label)
a.axvspan(0,60,alpha=.08,color='k')
a.set(xlabel='Reference periods',ylabel='Alternating variance (µm²)');a.legend()
r=np.loadtxt(out/'oseen.csv',delimiter=',')
b.plot(r[:,0],r[:,2]*1000,'o-',label='T')
b.plot(r[:,0],r[:,3]*1000,'s-',label='2T')
b.set(xlabel='Peak (V)',ylabel='Oseen RMS difference (µm)');b.legend()
finish('05_switch')
a,b,c=panels2(3)
r=read('joint')
for n in [8,16]:
    g=pick(r,N=n)
    for ax,k,l in zip([a,b,c],['exponent','MC','IPC2'],['Conditional rate (1/s)','MC₁₀','IPC₂ subset']):
        line(ax,g,[],'A',k,f'N = {n}',k!='exponent')
        ax.set(xlabel='Peak (V)',ylabel=l)
a.axhline(0,ls=':',color='.3');a.legend()
finish('06_joint')
m=read('memory')+read('large')
a,b,c=panels2(3)
for ax,k in zip([a,b],['MC','IPC2']):
    for mode,noise,label in [('coords',0,'3N'),('coords6',0,'PCA ≤6'),('coords',1,'3N, σ = 1 µm')]:
        line(ax,pick(m,readout=mode,noise_um=noise),[],'N',k,label)
    ax.set(xscale='log',xlabel='N',ylabel=k)
a.legend(fontsize=7)
line(c,read('big'),[],'N','MC','8 tracked')
c.set(xscale='log',xlabel='N',ylabel='MC₁₀, 8 tracked',title='3400 V, 285 V DC')
finish('07_scaling')
a,b=panels2()
for n in [1,2,8,16]:
    r=pick(m,N=n,readout='coords',noise_um=0)
    a.plot(range(1,11),[mean(r,'R%d'%j) for j in range(10)],'.-',label=str(n))
a.set(xlabel='Lag (symbols)',ylabel='Held-out R²');a.legend(title='N',ncol=2,fontsize=8)
r=read('rc_check')
for name in ['refined','esn','delay','replicas']:
    x=pick(r,control=name)
    b.plot(range(3),[mean(x,k) for k in ['N2','N5','N10']],'o-',label=name)
b.set(xticks=[0,1,2],xticklabels=['NARMA2','NARMA5','NARMA10'],ylabel='NRMSE');b.legend(fontsize=7)
finish('08_benchmarks')
a,b=panels2()
for ax,temp in [(a,0),(b,296)]:
    r=pick(read('transfer'),temp=temp)
    keys=['labels','match_center','sorted','shape','centered']
    for j,init in enumerate(['same','new']):
        vals=[np.array([float(x['MC']) for x in pick(r,readout=k,init=init)]) for k in keys]
        ax.bar(np.arange(5)+(j-.5)*.38,[x.mean() for x in vals],width=.37,yerr=[x.std(ddof=1)/np.sqrt(len(x)) for x in vals],label=init)
    ax.set(xticks=np.arange(5),xticklabels=['ID','match','dist.','shape','centred'],ylabel='MC₁₀',title='Ideal' if temp==0 else '296 K, σ = 0.5 µm',ylim=(0,6.6))
    ax.tick_params(axis='x',labelsize=8)
a.legend()
finish('09_transfer')
a,b=panels2()
r=read('training')
for key in ['moons','spirals','regression']:
    x=pick(r,task=key,model='field')
    val=np.array([[float(i['val_error']) for i in pick(x,seed=j)] for j in range(5)])
    a.plot(np.arange(1,16),np.minimum.accumulate(val,axis=1).mean(0),'.-',label=key)
a.set(xlabel='Candidates evaluated',ylabel='Best validation loss',yscale='log');a.legend()
for key in ['fixed','tuned','gain_only','field_only']:
    line(b,pick(read('confirm'),model=key,steps=192),[],'noise','NRMSE',key)
b.set(xlabel='Coordinate noise (µm)',xscale='symlog',xlim=(-.001,1),ylabel='Regression NRMSE');b.set_xscale('symlog',linthresh=.01);b.legend(fontsize=8)
finish('10_training')
a,b=panels2()
r=read('jacobian')
for n in [2,4,8,16,128]:
    h=pick(r,N=n,channels=5)[0]
    a.semilogy(np.arange(1,6),[1e9*float(h['s'+str(k)]) for k in range(1,6)],'.-',label=str(n))
a.set(xlabel='Index',ylabel='σ (nN/m/V)',ylim=(1e-4,1e4),xticks=range(1,6));a.legend(title='N',fontsize=7)
r=pick(read('excitation'),N=8)
for j,k in enumerate(['com_um','relative_um']):b.bar(np.arange(len(r))+(j-.5)*.4,[float(i[k]) for i in r],width=.39,label=k.split('_')[0])
b.set(xticks=range(len(r)),xticklabels=[i['mode'] for i in r],ylabel='RMS shift (µm)');b.tick_params(axis='x',rotation=35);b.legend()
finish('11_control')
a,b,c=panels2(3)
for k in ['d','q','rho']:
    r=pick(read('phase_disorder'),variable=k)
    line(a,r,[],'sigma','success',k,False)
a.set(xlabel='Relative dispersion',ylabel='Switch pass fraction',xscale='log');a.legend()
for k in ['MC_frozen','MC_refit']:line(b,pick(read('robust'),key='d'),[],'level',k,k.split('_')[1])
b.set(xlabel='Diameter dispersion',ylabel='MC₁₀, pair',xscale='log');b.legend()
r=pick(read('wave_noise'),N=8,mode='both')
for k in ['xyz','xz','optical','digital_moments']:line(c,r,[],'um',k,k,False)
c.set(xlabel='Camera error (µm)',ylabel='Wave accuracy');c.set_xscale('symlog',linthresh=.1);c.legend(fontsize=7)
finish('12_robust')
a,b=panels2()
for ax,lines in zip((a,b),[['u(t) → rod bias + cap','RF-driven ensemble','Causal readout → prediction','12.5 ms / symbol'],['External 55 Hz clock','8 particles at 27.5 Hz','Two-frame shape difference','60 periods → 1.09 s command']]):
    ax.axis('off')
    for i,label in enumerate(lines):
        yy=.9-.265*i
        ax.text(.5,yy,label,ha='center',va='center',bbox=dict(boxstyle='square,pad=.45',edgecolor='#1e5a83',facecolor='white'))
        if i:ax.annotate('',(.5,yy+.075),(.5,yy+.19),arrowprops=dict(arrowstyle='->'))
finish('13_protocol')

