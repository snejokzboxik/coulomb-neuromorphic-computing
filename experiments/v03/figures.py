from stats_pnn import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titlelocation':'left','legend.frameon':False,'legend.fontsize':8,
                     'svg.fonttype':'none','svg.hashsalt':'v03','axes.prop_cycle':plt.cycler(color=['#194e78','#bb501b','#198675','#805297'])})
dest=ROOT/'figures/v03'
def save(fig,k):
    for ext in ('png','svg'):
        fig.savefig(dest/(k+'.'+ext),dpi=200,metadata={'Date':None} if ext=='svg' else None)
    plt.close(fig)
def avg(r,k='test',**kw):
    return np.mean([float(x[k]) for x in r if all(x[n]==str(v) for n,v in kw.items())])
def grid():return plt.subplots(2,2,figsize=(8.3,5.8),layout='constrained')
if __name__=='__main__':
    f,ax=grid()
    colors={'exit':'#c4c9ce','contact':'#9c292c','T':'#2a7495','2T':'#fdb03d','other':'#67bf9e'}
    for n,a in zip([1,2,4,8],ax.flat):
        r=[x for x in read('map') if int(x['N'])==n and float(x['ne'])==80000]
        a.scatter([float(x['f']) for x in r],[float(x['A']) for x in r],c=[colors[x['mode']] for x in r],s=45,marker='s')
        a.set(title=f'N = {n}',xlabel='RF frequency (Hz)',ylabel='Rod peak (V)')
    f.legend(handles=[Line2D([],[],marker='s',ls='',color=c,label=k) for k,c in colors.items()],loc='outside upper center',ncol=5)
    save(f,'map')
    f,(a,b)=plt.subplots(1,2,figsize=(9,4.1),layout='constrained')
    tasks=CFG['tasks'];r=read('paired')
    X=np.array([[avg(r,'gain',task=t,N=n) for n in CFG['counts']] for t in tasks])
    a.imshow(X,cmap='RdBu',vmin=-.25,vmax=.25,aspect='auto')
    for i,t in enumerate(tasks):
        for j,n in enumerate(CFG['counts']):
            star='*' if avg(r,'holm',task=t,N=n)<.05 else ''
            a.text(j,i,f'{X[i,j]:+.3f}'+star,ha='center',va='center',fontsize=8,color='white' if abs(X[i,j])>.135 else 'black')
    a.set(xticks=range(4),xticklabels=CFG['counts'],yticks=range(7),yticklabels=tasks,xlabel='Particles',title='(a) Gain-only loss minus joint loss')
    r=read('paired_ablate')
    labels=['best_gain','disconnected','tangent','tangent_readout']
    for i,t in enumerate(('xor','rings')):
        x,l,h=[np.array([avg(r,k,task=t,model=m) for m in labels]) for k in ('gain','lo','hi')]
        b.errorbar(x,np.arange(4)+i*.18,xerr=[x-l,h-x],fmt='o',capsize=3,label=t)
    b.set(yticks=np.arange(4)+.09,yticklabels=['Gain search','Separate cells','Linear motion','Linear + sensor'],xlabel='Control error minus tuned error',title='(b) Pair controls, 95% interval',xlim=(-.02,.57),ylim=(-.4,3.8))
    b.legend(ncol=2,loc='upper left')
    save(f,'comparison')
    f,axes=grid()
    a,b,c,e=axes.flat
    for t in ('xor','rings'):
        for h,k,vals in [(a,'camera',[.1,.5,1,2,5,10]),(b,'tau',[.1,.25,.5,1,2,5])]:
            h.semilogx(vals,[avg(read('stress_opt'),'error',task=t,change=k,level=v) for v in vals],'-o',ms=4,label=t)
            h.set(xticks=vals,xticklabels=vals,ylabel='Test error',ylim=(-.025,.56))
            h.legend(loc='upper left')
        w=[0,1,2,3,5,8,12,20]
        c.semilogy(w,[np.percentile([float(x['pos_um']) for x in read('reset') if x['task']==t and int(x['cycles'])==j],95) for j in w],'-o',ms=4,label=t)
    for name in ('end','trajectory'):
        e.plot([0,1,2,5],[avg(read('adapt'),task='xor',kind='charge',level=v,readout=name) for v in (0,.01,.02,.05)],'-o',ms=4,label=name)
    a.set(title='(a) Localization error',xlabel='Standard deviation (µm)')
    b.set(title='(b) Filtered RF envelope',xlabel='Time constant (ms)')
    c.set(title='(c) Dependence on previous example',xlabel='Idle periods',ylabel='95th percentile distance (µm)')
    e.set(title='(d) XOR after device calibration',xlabel='Charge dispersion (%)',ylabel='Test error')
    c.legend();e.legend()
    save(f,'limits')
    f,ax=plt.subplots(1,2,figsize=(8,3.2),layout='constrained')
    for a,t in zip(ax,('xor','rings')):
        z=np.load(OUT/f'check_{t}.npz')
        path=z['dop']; S=z['S']
        a.plot(range(1,len(path)+1),1000*np.linalg.norm(path[:,0,:3]-path[:,1,:3],axis=1),'-o',ms=3)
        for x in range(0,len(path),len(path)//8):a.axvline(x,color='.8',lw=.55,zorder=-1)
        a.set(title=t.upper(),xlabel='RF period',ylabel='Pair separation (µm)')
    save(f,'response')
    f,ax=plt.subplots(1,2,figsize=(8.2,3.3),layout='constrained')
    for m in ('fixed','gain','transfer'):
        ax[0].plot([6,48,192],[100*(1-avg(read('digits'),'error',model=m,sense=k)) for k in ('end','row','all')],'-o',label=m)
    ax[0].axhline(100*(1-avg(read('digits'),'error',model='digital',sense='pixels')),ls='--',color='.3',label='Digital (64)')
    ax[0].set(xticks=[6,48,192],ylabel='Accuracy (%)',xlabel='Readout features',title='(a) Handwritten digits',ylim=(20,100))
    ax[0].legend(loc='lower right')
    vals=[.15,.3,.45,.6,.8,.95]
    for name in ['frozen','refit']:
        ax[1].plot(vals,[avg(read('generalize'),name,amplitude=v) for v in vals],'-o',label=name)
    ax[1].set(xlabel='Absolute input level',ylabel='Error',title='(b) XOR amplitude transfer')
    ax[1].legend()
    save(f,'transfer')

