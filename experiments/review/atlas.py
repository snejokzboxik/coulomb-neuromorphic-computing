"""Rebuild all audit plates from immutable tables. Run from repository root."""
from plates import *
from scipy.stats import t as student
def rows(name,**kw):
    with (D/(name+'.csv')).open() as f:
        return pick(list(csv.DictReader(f)),**kw)
def pick(data,**kw):
    return [r for r in data if all(str(r[k])==str(v) for k,v in kw.items())]
def col(rr,k):
    return np.array([float(r[k]) for r in rr])
def two(a,b,h=2.9):
    fig,axes=plt.subplots(1,2,figsize=(7,h),layout='constrained')
    for ax,s,tag in zip(axes,[a,b],'ab'):
        ax.set_title('('+tag+')  '+s,fontsize=9,weight='bold',loc='left',pad=7)
    return fig,*axes
def curve(a,x,y,j,l=None,error=None):
    a.errorbar(x,y,yerr=error,marker='os^D'[j],ms=3.6,ls=['-','--','-.',':'][j],
               c=colors[j],mfc='white' if j%2 else colors[j],label=l,capsize=2,lw=1)
def means(a,data,x,y,j,label=None,scale=1):
    xx=sorted(set(col(data,x)))
    pairs=[col([r for r in data if float(r[x])==k],y) for k in xx]
    se=[np.std(z,ddof=1)*student.ppf(.975,len(z)-1)/np.sqrt(len(z)) if len(z)>1 else 0 for z in pairs]
    curve(a,np.array(xx)*scale,[z.mean() for z in pairs],j,label,se)
def points(a,labels,groups,xlabel,zero=False):
    for j,z in enumerate(groups):
        vals=np.array(z)
        a.scatter(vals,j+np.linspace(-.13,.13,len(vals)),c='#9eb6c5',s=8,lw=0)
        a.scatter(vals.mean(),j,c=K,s=22,marker='|',lw=1.8)
    a.set(yticks=range(len(labels)),yticklabels=labels,xlabel=xlabel,ylim=(len(labels)-.5,-.5))
    if zero:a.axvline(0,c=G,ls=':',lw=.75)
def old():
    fig,a,b=two('Pilot test set','Particle mismatch')
    for j,task in enumerate(['xor','rings']):
        z=np.load(D/'pilot/raw'/f'{task}.npz')
        x=z['T']
        for q in [0,1]:
            xx=x[z['b']==q]
            a.scatter(xx[:,0]+j*2.55,xx[:,1],c=[O,B][q],marker=['x','o'][q],s=3,alpha=.8,lw=.35)
        d=rows('pilot/processed/stress',task=task,perturb='diam')
        curve(b,col(d,'level')*100,col(d,'acc'),j,task.upper(),
              [col(d,'acc')-col(d,'low'),col(d,'high')-col(d,'acc')])
    a.set(xticks=[0,2.55],xticklabels=['XOR','Rings'],ylabel='Second input',xlabel='First input (offset by task)')
    b.set(xlabel='Diameter dispersion (%)',ylabel='Accuracy',ylim=(0,1.05));b.legend()
    export(fig,'05_pilot','Pilot Al₂O₃. Target classes in input space and archived accuracy intervals under diameter variation.','data/pilot/raw/xor.npz | data/pilot/raw/rings.npz | data/pilot/processed/stress.csv')
    fig,a,b=two('Axial field per volt','Interior field difference')
    for j,key in enumerate(['nominal','fine','shell','short']):
        r=rows('v02/bem',case=key)
        curve(a,col(r,'z_mm'),col(r,'Ez_cap_per_mm'),j,key)
    a.set(xlabel='Height (mm)',ylabel=r'$E_z/U_c$ (mm$^{-1}$)');a.legend()
    for j,case in enumerate(['bem_nominal','bem_fine']):
        r=rows('v02/fem_vs_bem',kind='interior100_mean',bem_case=case)
        b.bar(np.arange(3)+j*.36,col(r,'rel_diff_pct'),.35,fc=[B,'white'][j],ec=[B,O][j],hatch=['','///'][j],label=case[4:])
    b.set(xticks=np.arange(3)+.18,xticklabels=['RF','Cap','Dipole'],ylabel='Mean FEM vs BEM difference (%)',ylim=(0,1.25));b.legend()
    export(fig,'06_field','Boundary variants and 100 interior samples. Agreement between numerical fields does not establish the hardware transfer function.','data/v02/bem.csv | data/v02/fem_vs_bem.csv')
    fig,a,b=two('Radial stability at 55 Hz','Time discretization')
    r=rows('review/pseudo',f=55)
    for j,key in enumerate(['rho','pseudo_rho']):
        a.plot(col(r,'A')/1000,col(r,key),c=colors[j],ls=['-','--'][j],label=['RF monodromy','Averaged'][j])
    a.axhline(1,ls=':',c=K);a.set(xlabel='Rod peak (kV)',ylabel='Spectral radius per period',yscale='log');a.legend(loc='upper left')
    for j,n in enumerate([1,2,4,8]):
        r=rows('review/integrator_conv',N=n)[:-1]
        curve(b,col(r,'steps'),col(r,'max_pos_err_um'),j,'N = '+str(n))
    b.set(xlabel='Steps per RF period',ylabel='Max. position difference (µm)',yscale='log');b.legend(ncol=2)
    export(fig,'07_convergence','One-bead radial variational equation and full trajectory differences relative to 256 steps.','data/review/pseudo.csv | data/review/integrator_conv.csv')
def pnn():
    fig,a,b=two('Joint field tuning','Measurement dependence',3.25)
    r=rows('review/pnn')
    tasks=sorted({x['task'] for x in r})
    for i,n in enumerate([1,2,4,8]):
        for j,k in enumerate(tasks):
            d=pick(r,task=k,N=n)[0]
            v=float(d['gain'])
            a.scatter(v,j+.135*(i-1.5),marker='os^D'[i],s=19,lw=.9,edgecolor=colors[i],
                      facecolor=colors[i] if float(d['holm'])<.05 else 'white',label=f'N={n}' if j==0 else None)
    a.axvline(0,c=G,ls=':');a.set(yticks=range(7),yticklabels=tasks,xlabel='Gain-only loss − joint loss',ylim=(6.6,-.6))
    a.legend(ncol=2,loc='lower right',handletextpad=.2,columnspacing=.3)
    k=['center','xyz','pair_signed','pair_abs','shape','two_times','previous']
    points(b,['Centre','Coordinates','Signed pair','Absolute pair','Shape','Two times','Previous'],
           [col(rows('v03/observe',task='xor',key=v),'test') for v in k],'XOR error')
    export(fig,'08_pnn','Each task uses its own loss. Filled symbols pass Holm across 28 tests. Right panel shows independent runs and mean ticks.','data/review/pnn.csv | data/v03/observe.csv')
    fig,a,b=two('Response of pair couplings','Pair calibration')
    for j,n in enumerate([2,4,8]):
        r=rows('v03/links',N=n,eps=.00025)
        k=range(1,2 if n==2 else 4)
        curve(a,list(k),[np.median(col(r,'s'+str(i))) for i in k],j,'N = '+str(n))
    a.set(xlabel='Singular-value index',ylabel='Median singular value',yscale='log',xticks=[1,2,3]);a.legend()
    for j,kind in enumerate(['charge','diam']):
        means(b,rows('v03/device_test',kind=kind,size=18),'sigma','test',j,['Charge','Diameter'][j],100)
    b.set(xlabel='Dispersion (%)',ylabel='XOR error after calibration',xticks=[0,1,5]);b.legend()
    export(fig,'09_couplings','Relative link sensitivity to three common controls at step 0.00025. Right panel uses 18 features and pointwise 95% t intervals.','data/v03/links.csv | data/v03/device_test.csv')
    fig,a,b=two('Physical controls','Digit readout')
    keys=['learned','best_gain','disconnected','tangent','tangent_half','tangent_readout']
    points(a,['Tuned','Gain','Disconnected','Tangent','Half step','Linear readout'],
           [col(rows('v03/ablate',task='xor',model=k,failed=0),'test') for k in keys],'XOR error')
    d=rows('v03/digits',status=0)
    groups=[('digital','pixels'),('fixed','all'),('gain','all'),('transfer','all')]
    points(b,['Pixels','Fixed','Gain','Transfer'],[col(pick(d,model=m,sense=s),'error') for m,s in groups],'Digit error')
    export(fig,'10_transfer','Ablations and digit task. The pixel control uses 64 inputs, the full trajectories use 192. Points are trials, bars are means.','data/v03/ablate.csv | data/v03/digits.csv')
def pulses():
    fig,a,b=two('Relative trajectory','Pulse-pair timing')
    for j,g in enumerate([-1,1,12]):
        r=np.load(D/f'three/dop_2750_1_{g}.npz')['r']
        phi=np.degrees(np.unwrap(np.arctan2(r[:,1],r[:,0])))
        if g==1:
            a.plot(r[:,0]*1000,r[:,1]*1000,c=B,lw=.8)
            a.scatter(*r[0,:2]*1000,c=K,marker='o',s=22,label='Start')
            a.scatter(*r[-1,:2]*1000,c=O,marker='x',s=24,label='End')
        b.plot(np.linspace(0,70,len(r)),phi-phi[0],label=['Single','Gap 1 T','Gap 12 T'][j],c=colors[j],ls=['-','--',':'][j])
    a.set(xlabel='Relative x (µm)',ylabel='Relative y (µm)',aspect='equal');a.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.32))
    b.set(xlim=(0,21),xlabel='Time (RF periods)',ylabel='Unwrapped rotation (deg)');b.legend(loc='center right')
    export(fig,'11_pulse','DOP853, 55 Hz, 1800 to 2750 V for one period, two identical spheres. Gap measured from pulse end.','data/three/dop_2750_1_{-1,1,12}.npz')
    fig,a,b=two('Repeated pulse pairs','Recovery after 120 periods')
    for j,g in enumerate([-1,1,2,4]):
        r=rows('review/pulses',gap=g,interval=120,steps=256)
        curve(a,col(r,'event')+1,col(r,'angle'),j,['Single','1 T','2 T','4 T'][j])
    a.set(xticks=range(1,6),xlabel='Event',ylabel='Net rotation (deg)');a.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.29),columnspacing=.55,handletextpad=.25)
    for j,h in enumerate([128,256]):
        r=rows('review/pulses',interval=120,steps=h,event=0)
        curve(b,np.arange(len(r)),np.maximum(1.e-8,col(r,'reset_um')),j,f'{h} steps')
    b.set(xticks=np.arange(6),xticklabels=['One','0','1','2','4','12'],yscale='log',xlabel='Gap (periods)',ylabel='Reset residual (µm)');b.legend()
    export(fig,'12_recovery','One deterministic preparation, five events. Residual after best particle assignment, plotted floor 10⁻⁸ µm.','data/review/pulses.csv')
def reservoir():
    fig,a,b=two('Delayed reconstruction','Scaling and readout')
    for j,n in enumerate([1,2,4,8]):
        r=rows('review/memory_lags',N=n,readout='coords')
        means(a,[x for x in r if x['lag']!='0'],'lag','r2_corr',j,'N = '+str(n))
    a.set(xlabel='Delay (symbols)',ylabel='Screened test $R^2$',xticks=[1,3,6,9,12]);a.legend()
    for j,k in enumerate(['coords','coords_k3','moments']):
        means(b,rows('review/memory_readouts',readout=k,temp_K=296.,encoding='combined'),'N','MC_lin_corr',j,['3N coordinates','PCA, 3','Moments, 6'][j])
    b.set(xlabel='Particle count',ylabel='Linear memory (12 lags)',xticks=[1,2,4,8]);b.legend()
    export(fig,'13_memory','Combined drive. Twelve streams with 95% t intervals. PCA fit on training data only.','data/review/memory_lags.csv | data/review/memory_readouts.csv')
    fig,a,b=two('Equal dimension, four samples','Temporal prediction')
    for j,enc in enumerate(['combined','time_code']):
        for ax,k in [(a,'NL'),(b,'N10')]:
            means(ax,rows('review/matched',encoding=enc),'D',k,j,['Unmasked','Masked'][j])
            ax.set(xlabel='Retained features',xticks=[6,24,96])
    a.set_ylabel('Nonlinear partial IPC');b.set_ylabel('NARMA10 NRMSE')
    a.legend();b.legend()
    export(fig,'14_slots','Same eight particles, 320 samples/s, identical seeds. PCA below 96 features. Eight paired streams with 95% t intervals.','data/review/matched.csv')
    fig,a,b=two('One-step prediction','Five-step prediction')
    for ax,k in zip([a,b],['mg_1step','mg_5step']):
        labels=[];groups=[]
        for n in [1,2,4,8]:
            for version in ['v04','review']:
                labels.append(f'{n}  '+('original' if version=='v04' else 'fixed'))
                groups.append(col(rows(version+'/benchmarks_main',N=n,encoding='combined',readout='coords',task=k),'value'))
        points(ax,labels,groups,'Mackey–Glass NRMSE')
    export(fig,'15_forecast','Original split-dependent normalization versus fixed scaling. N denotes particle count. Each dot is one stream, ticks show means.','data/v04/benchmarks_main.csv | data/review/benchmarks_main.csv')
    fig,a,b=two('Nonlinear partial IPC','Delayed XOR')
    labs=['Full, PCA','Local FD','Moments','Offset traps','ESN','Delay line']
    for ax,k,l in [(a,'IPC_nl_corr','Screened sum'),(b,'dxor_12','Balanced accuracy')]:
        groups=[col(rows('review/controls_matched',dim_group='D=6',N_ref=8 if j<4 else 0,task=k,model=m),'value')
                for j,m in enumerate(['coulomb_full_lin','local_input_fd','coulomb_full_moments','uncoupled_pinned','esn_0.85','delay_line'])]
        points(ax,labs,groups,l)
    export(fig,'16_controls','Six features each. Offset traps use different drives. FD is the local derivative about a noisy trajectory. Dots indicate runs and ticks means.','data/review/controls_matched.csv')
    fig,a,b=two('Labelled versus matched states','Residual memory of preparation')
    for j,(n,k) in enumerate([(4,'labels_um'),(4,'assignment_um'),(8,'labels_um'),(8,'assignment_um')]):
        r=rows('review/fading',N=n)
        xx=sorted(set(col(r,'cycle')))
        curve(a,xx,[np.median(col(pick(r,cycle=int(i)),k)) for i in xx],j,f'{n}, '+['label','match'][j%2])
    a.set(xlabel='Common input (periods)',ylabel='Median RMS separation (µm)',xscale='log');a.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.29),handletextpad=.3,columnspacing=.45)
    for j,n in enumerate([1,2,4,8]):
        r=rows('review/fading',N=n,cycle=1500)
        b.scatter(np.arange(5)+1+j*.08,col(r,'assignment_um'),c=colors[j],marker='os^D'[j],s=20,label=f'N={n}')
    b.set(xlabel='Initial-state pair',ylabel='Matched RMS after 1500 T (µm)',xticks=range(1,6));b.legend(ncol=2,loc='center')
    export(fig,'17_fading','Same input without thermal noise. Positions are compared with and without optimal permutation. Five preparation pairs per N.','data/review/fading.csv')


def regimes():
    fig,a,b=two('Completed streams out of four','Screened partial IPC',3.1)
    d=rows('review/param_map_Af',N=8)
    xx=np.unique(col(d,'f_Hz'));yy=np.unique(col(d,'A_V'))
    good=[[pick(d,A_V=int(y),f_Hz=int(x),status=0) for x in xx] for y in yy]
    for ax in [a,b]:
        for i,r in enumerate(good):
            for j,c in enumerate(r):
                v=len(c) if ax==a else np.mean(col(c,'IPC_tot_corr')) if len(c)==4 else np.nan
                s=str(v) if ax==a else ('×' if np.isnan(v) else f'{v:.1f}')
                u=v/(4 if ax==a else 7)
                ax.add_patch(Rectangle((j-.5,i-.5),1,1,fc=mpl.colormaps['Blues'](.08+.88*min(u,1)) if np.isfinite(u) else '#f1f1f1',ec='white'))
                ax.text(j,i,s,ha='center',va='center',c='white' if u>.63 else K,fontsize=8)
        ax.set(xlim=(-.5,5.5),ylim=(-.5,5.5),xticks=range(6),xticklabels=xx.astype(int),yticks=range(6),
               yticklabels=yy.astype(int),xlabel='RF frequency (Hz)',ylabel='Rod peak (V)')
    export(fig,'18_map','Eight particles. Cell centres are sampled settings, not a continuous scale. Crosses mark fewer than four completed trials. Values above seven use the darkest shade.','data/review/param_map_Af.csv')
    fig,a,b=two('Stroboscopic section','Power spectrum')
    for f,A,j in [(55,1700,0),(80,3350,1)]:
        rr=rows('review/dynamics_spectra',N=8,A_V=float(A),f_Hz=float(f))
        q=col(rr,'power')[1:];x=col(rr,'freq_Hz')[1:]/f
        b.plot(x,np.maximum(q/q.sum(),1e-14),c=colors[j],ls=['-','--'][j],label=f'{A} V, {f} Hz')
    rr=rows('review/dynamics_bifurcation',N=8,f_Hz=55.)
    a.scatter(col(rr,'A_V'),col(rr,'x0_um'),s=4,c=B,lw=0)
    a.set(xlabel='Rod peak (V)',ylabel='Particle 1, x (µm)')
    b.set(yscale='log',xlabel='Frequency / RF frequency',ylabel='Fraction of AC power');b.legend(loc='upper center',bbox_to_anchor=(.5,-.29),ncol=2,columnspacing=.5)
    export(fig,'19_dynamics','Unforced, eight particles. Last 40 strobes at 55 Hz for completed windows. Spectra use 64 periods and four frames per period. Display floor 10⁻¹⁴.','data/review/dynamics_bifurcation.csv | data/review/dynamics_spectra.csv')
    fig,a,b=two('Short records','Window sensitivity')
    d=rows('review/stability')
    for j,dr in enumerate([0,1]):
        z=pick(d,driven=dr,cycles=120)
        a.scatter(np.arange(5)+.12*j,col(z,'ftle'),marker='os'[j],c=colors[j],s=20,label=['Autonomous','Driven'][j])
    a.axhline(0,ls=':',c=G)
    a.set(xticks=range(5),xticklabels=['I','II','III','IV','V'],xlabel='Operating point',ylabel='Finite-time exponent per T')
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.29),ncol=2)
    for j,dr in enumerate([0,1]):
        for i,A in enumerate([2500,3350,2150]):
            z=pick(d,driven=dr,A=A)
            b.scatter(np.arange(4)+i*.11,col(z,'ftle'),c=colors[j],marker='os'[j],s=17)
    b.axhline(0,ls=':',c=G)
    b.set(xticks=range(4),xticklabels=['120\n64','1200\n64','1200\n128','1200\n128*'],xlabel='Periods / steps per period',ylabel='Finite-time exponent per T')
    b.text(.96,.95,'II, III: contact by 1200 T',transform=b.transAxes,ha='right',va='top',fontsize=8)
    b.set_ylim(-.031,.022)
    b.text(.03,.08,'Left to right: I, IV, V',transform=b.transAxes,fontsize=7.8)
    export(fig,'20_lyapunov','I–V correspond to (N,V,Hz) = (8,2500,80), (8,2450,55), (4,2600,55), (8,3350,80), (8,2150,55). Asterisk denotes a new perturbation direction.','data/review/stability.csv')
def sensitivity():
    fig,a,b=two('Dispersion of charge','Dispersion of diameter')
    for ax,k in [(a,'charge'),(b,'diam')]:
        for j,l in enumerate(['frozen','recal300','recal900']):
            means(ax,rows('review/robustness_sweep',N=8,readout='coords',status=0,perturbation=k),'level','MC_'+l,j,
                  ['Frozen','Refit 300','Refit 900'][j],100)
        ax.set(xticks=[1,2,5,10],xlabel='Relative standard deviation (%)',ylabel='Memory (10 lags)',ylim=(-.2,5.6))
    a.legend(ncol=3,loc='upper center',bbox_to_anchor=(.55,-.29),columnspacing=.6)
    export(fig,'21_variation','N=8, coordinate readout. Raw clipped scores with pointwise 95% t intervals. One exit at 10% charge, 11 survivors there, 12 elsewhere.','data/review/robustness_sweep.csv')
    fig,a,b=two('Viscosity variation','Transfer of input changes')
    for j,n in enumerate([4,8]):
        means(a,rows('review/param_1d_sweeps',N=n,param='eta_scale',status=0),'value','MC_lin_corr',j,f'N = {n}')
    a.set(xlabel='Viscosity / reference viscosity',ylabel='Linear memory');a.legend()
    for j,enc in enumerate(['combined','am','cap','fm']):
        means(b,rows('review/param_bandwidth',N=8,encoding=enc),'tau_ms','narma10',j,['Joint','AM','Cap','FM'][j])
    b.set(xlabel='Filter time constant (ms)',ylabel='NARMA10 NRMSE')
    b.legend(loc='upper center',bbox_to_anchor=(.5,-.29),ncol=4,columnspacing=.5,handletextpad=.3)
    export(fig,'22_drag','Full RF, matched viscosity in Stokes coefficient and Reynolds number. Command lag is a first-order model. Pointwise 95% t intervals.','data/review/param_1d_sweeps.csv | data/review/param_bandwidth.csv')
    fig,a,b=two('Charge at fixed mass','Acquisition rate')
    for j,n in enumerate([4,8]):
        r=rows('review/param_1d_sweeps',N=n,param='qm_scale')
        means(a,pick(r,status=0),'value','MC_lin_corr',j,f'N = {n}')
        for x in set(col(pick(r,status=1),'value')):a.scatter(x,.1+.2*j,c=colors[j],marker='x')
    a.set(xlabel='Charge / nominal charge',ylabel='Linear memory');a.legend()
    means(b,rows('review/robustness_fps',kind='fps_decimation'),'param','MC_lin_corr',0)
    b.set(xlabel='Held-frame rate (Hz)',ylabel='Linear memory (10 lags)')
    export(fig,'23_sampling','Crosses denote exits at the indicated charge ratios. Vertical position of crosses is for display only. Camera decimation holds the last frame. Pointwise 95% t intervals.','data/review/param_1d_sweeps.csv | data/review/robustness_fps.csv')
    fig,a,b=two('Readout size','Preparation and loss')
    for j,k in enumerate(['MC_lin_corr','IPC_nl_corr']):
        means(a,rows('review/param_1d_sweeps',param='N_particles',status=0),'N',k,j,['Linear','Nonlinear'][j])
    a.set(xticks=[1,2,4,8,16],xlabel='Particles (3N features)',ylabel='Screened partial capacity');a.legend()
    z=rows('v02/size',scale=1.,A=2500)
    for j,label in enumerate(['Completed','Map exit','Contact']):
        q=pick(z,status=float(j))
        b.scatter(np.log2(col(q,'N')),col(q,'cycles'),c=colors[j],marker='osx'[j],label=label)
    b.set(xticks=[6,7,8,9],xticklabels=[64,128,256,512],xlabel='Particles',ylabel='Recorded RF periods',ylim=(-6,190))
    b.legend(loc='center left')
    export(fig,'24_size','Five streams at each small N with 95% t intervals. Separate V0.2 large loads at nominal size and 2500 V, two preparations each. Coincident markers may overlap.','data/review/param_1d_sweeps.csv | data/v02/size.csv')

def legacy():
    sys.path.insert(0,str(root/'src'))
    import model as pilot
    p=D/'pilot'
    fig,axes=plt.subplots(2,2,figsize=(7,4.4),layout='constrained',sharex=True,sharey=True)
    for a,k,j in zip(axes.flat,['line','zig','plane','cloud'],'abcd'):
        q=np.load(p/'raw'/f'{k}.npz')['x']*pilot.L*1000
        sc=a.scatter(q[:,2],q[:,0],c=q[:,1],cmap='cividis',vmin=-.45,vmax=.45,s=29,edgecolors=K,lw=.4)
        a.set_title('('+j+')   '+k.capitalize(),loc='left',fontsize=9)
        a.set(aspect='equal',xlim=(-1.,1.),ylim=(-.72,.72))
    for a in axes[:,0]:a.set_ylabel('x (mm)')
    for a in axes[1]:a.set_xlabel('z (mm)')
    fig.colorbar(sc,ax=axes,label='y (mm)',shrink=.8)
    export(fig,'25_shapes','V0.1 ideal field. Shared coordinate limits and height scale clipped at ±0.45 mm.','data/pilot/raw/{line,zig,plane,cloud}.npz | src/model.py')
    fig,a,b=two('Structural sweep','Pilot control rank')
    r=np.loadtxt(p/'processed/transition.txt')
    for j in [0,1]:
        q=r[r[:,0]==j]
        a.plot(q[:,1],q[:,2]*pilot.L*1e6,ls=['-','--'][j],color=colors[j],label=['Down','Up'][j])
    a.set(xlabel='Curvature ratio x / z',ylabel='Triplet width (µm)');a.legend()
    q=np.loadtxt(p/'processed/scale.csv',delimiter=',')
    for j in [0,1]:curve(b,q[:,0],q[:,5+j],j,['5 controls','12 controls'][j])
    b.set(xscale='log',xlabel='Particle count',ylabel='Local rank');b.legend()
    export(fig,'26_rank','Ideal pilot potential. Archived rank belongs to a different control space from the five-conductor model.','data/pilot/processed/transition.txt | data/pilot/processed/scale.csv')
    fig,a,b=two('V0.1 test accuracy','V0.2 nine-channel search')
    names=['fixedRF','linear','quadratic','RF']
    for j,t in enumerate(['xor','rings']):
        d=rows('pilot/processed/bench',task=t)
        curve(a,np.arange(4),[float(pick(d,model=k)[0]['acc']) for k in names],j,t.upper())
    a.set(xticks=range(4),xticklabels=['Fixed','Linear','Quadratic','RF'],ylabel='Accuracy');a.legend()
    d=rows('v02/pnn_deep_paired',noise_um=0.5,model='tuned')[:4]
    for j,k in enumerate(['gain_only_mean','model_mean']):
        b.bar(np.arange(4)+.35*j,col(d,k),.34,fc=[B,'white'][j],hatch=['','//'][j],ec=colors[j],label=['Gain','Tuned'][j])
    b.set(xticks=np.arange(4)+.175,xticklabels=['Moons','Spirals','Sectors','Reg.'],ylabel='Task loss');b.legend()
    export(fig,'27_previous','Historical protocols. Nine-channel trials at 0.5 µm measurement noise. Errors and regression loss must be compared within task only.','data/pilot/processed/bench.csv | data/v02/pnn_deep_paired.csv')
    fig,a,b=two('Earlier threshold scan','Passive propagation test')
    r=rows('v02/snn_threshold')
    a.scatter(col(r,'mult_Ith'),abs(col(r,'dtheta_deg')),s=13,c=B)
    a.set(xlabel='Pulse / reference threshold',ylabel='Absolute rotation (deg)')
    r=rows('v02/snn_cascade')
    b.scatter(col(r,'D_sep_mm'),abs(col(r,'N2_coulomb_kick_deg')),s=20,ec=O,fc='none')
    b.set(xlabel='Cell spacing (mm)',ylabel='Absolute kick (deg)',yscale='log')
    export(fig,'28_cascade','Earlier multichannel model. The receiving cell did not meet the cascade criterion in 30 settings.','data/v02/snn_threshold.csv | data/v02/snn_cascade.csv')
    fig,a,b=two('V0.2 periodic-state screen','V0.3 preparation screen')
    for ax,source,key in [(a,'v02/onn_2t_atlas','regime'),(b,'v03/map','mode')]:
        from collections import Counter
        counts=Counter(r[key] for r in rows(source))
        labels=sorted(counts,key=counts.get)
        ax.barh(labels,[counts[x]-.5 for x in labels],left=.5,color=[O if x in ['exit','contact'] else B for x in labels])
        ax.set_xscale('log');ax.set_xlim(.5,1400);ax.set_xlabel('Sampled cases')
    export(fig,'29_screen','Different sampling designs. Counts are not probabilities of physical states. Periodicity alone does not demonstrate computing.','data/v02/onn_2t_atlas.csv | data/v03/map.csv')


if __name__=='__main__':
    apparatus();electronics();timeplots();architecture()
    ports();legacy();old();pnn();pulses();reservoir();regimes();sensitivity()
    with (out/'manifest.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['stem','caption','source','provenance','regenerate'])
        w.writerows([*r,'python experiments/review/atlas.py runs/plates'] for r in index)

