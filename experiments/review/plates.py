"""Original vector apparatus plates in millimetres. No external artwork."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Ellipse, Circle, FancyArrowPatch
import csv,sys
root=Path(__file__).resolve().parents[2]
D=root/'data'
R=D/'review'
out=Path(sys.argv[1]) if len(sys.argv)>1 else root/'runs'/'plates'
out.mkdir(exist_ok=True,parents=True)
B,O,K,G='#12547d','#b4411b','#17252d','#52636d'
colors=[B,O,K,'#377468']
mpl.rcParams.update({'font.size':8.5,'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans',
'lines.linewidth':1.15,'svg.fonttype':'none','svg.hashsalt':'audit','pdf.fonttype':42,
'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
'xtick.labelsize':8,'ytick.labelsize':8,'axes.labelcolor':K,'text.color':K,'axes.edgecolor':K,
'legend.frameon':False,'legend.fontsize':8,'legend.handlelength':1.6,'legend.labelspacing':.25})
index=[]
def export(fig,key,what,source,kind='simulation'):
    fig.canvas.draw()
    for tx in fig.findobj(mpl.text.Text):
        if tx.get_visible() and tx.get_text() and tx.axes is not None:
            b=tx.get_window_extent()
            if b.x0<-.5 or b.x1>fig.bbox.width+.5 or b.y0<-.5 or b.y1>fig.bbox.height+.5:
                print(key,'check margin',tx.get_text()[:20])
    for ext in ['pdf','svg','png']:
        fig.savefig(out/(key+'.'+ext),dpi=400,metadata=({'CreationDate':None} if ext=='pdf' else {'Date':None} if ext=='svg' else {}))
    plt.close(fig)
    index.append([key,what,source,kind])
def page(h):
    global ax
    fig=plt.figure(figsize=(178/25.4,h/25.4))
    ax=fig.add_axes([0,0,1,1],xlim=(0,178),ylim=(0,h),aspect='equal')
    ax.axis('off')
    return fig
def txt(x,y,s,c=K,fs=8.5,align='center',**kw):
    ax.text(x,y,s,color=c,fontsize=fs,ha=align,va='center',**kw)
def pane(x,y,s):txt(x,y,s,fs=9,align='left',weight='bold')
def line(pts,c=K,ls='-',lw=.8):
    ax.plot(*zip(*pts),color=c,lw=lw,ls=ls,solid_capstyle='round')
def arrow(x,y,u,v,c=K,ls='-',sty='-|>',ms=8):
    ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle=sty,mutation_scale=ms,lw=.8,
                 color=c,linestyle=ls,shrinkA=0,shrinkB=0))
def block(x,y,w,h,s,c=K,fs=8.3):
    ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,facecolor='white',edgecolor=c,lw=.8))
    txt(x,y,s,c,fs)
def dot(x,y,r=.65,c=K):
    ax.add_patch(Circle((x,y),r,fc=c,ec='none'))
def rod(x,y,r,h,c,fill):
    ax.add_patch(Ellipse((x,y),2*r,.58*r,ec=c,fc=fill,lw=.8))
    ax.add_patch(Rectangle((x-r,y),2*r,h,fc=fill,ec='none'))
    for a in [-r,r]:line([(x+a,y),(x+a,y+h)],c)
    ax.add_patch(Ellipse((x,y+h),2*r,.58*r,ec=c,fc='white',lw=.8))
def apparatus():
    fig=page(139)
    pane(2,135,'(a)   Vertical trap   /   proposed imaging')
    xyz=np.loadtxt(D/'v04_exp/trap_eq8_coords.csv',delimiter=',',skiprows=1)[:,1:4]
    a=np.deg2rad(31)
    def proj(x,y,z):
        return (49+6*(x*np.cos(a)-y*np.sin(a)),29+6*(z*.957+.29*(x*np.sin(a)+y*np.cos(a))))
    rods=[(3.45,0), (0,3.45),(-3.45,0),(0,-3.45)]
    for i in (1,0,2,3):
        x,y=proj(*rods[i],-3)
        c=[B,O][i%2]
        rod(x,y,2.1,16*6*.957,c,['#dbeaf2','#f8e2d7'][i%2])
        line([(x,y+92),(x,y+98)],c)
        dot(x,y+98,.55,c)
        txt(x,y+101.7,'E'+str(i+1),c)
    rod(49,11.78,8.4,17.22,K,'#e6ebed')
    line([(49,9.4),(49,4.5),(63,4.5)])
    txt(65,4.5,'E5   DC',align='left')
    for x,y,z in xyz:dot(*proj(x,y,z),.64)
    # Beam and collection are a projection, not a surveyed optical path.
    block(11,39,17,10,'Light',G)
    arrow(19.5,39,46.3,39,G,'--')
    arrow(51.6,39,76,39,G,'--')
    ax.add_patch(Ellipse((76.6,39),2.5,13,fc='white',ec=G))
    block(88,39,17,10,'Camera',G,8)
    arrow(78,39,79.5,39,G)
    arrow(81,99,81,78)
    txt(85,88,r'$\mathbf{g}$',fs=10)
    arrow(17,89,17,104);arrow(17,89,23,91);arrow(17,89,10,92)
    for x,y,s in [(17,107,'z'),(23,94,'x'),(8,93,'y')]:txt(x,y,s)
    arrow(27,11,27,34,G,sty='<-')
    arrow(27,44,27,103,G)
    txt(23.4,69,'16 mm assumed',G,rotation=90)
    txt(4,22,'Beads enlarged',G,7.7,'left')
    txt(4,17,'View schematic',G,7.7,'left')
    pane(100,135,'(b)   End view   /   dimensions in mm')
    x,y,s=136,102,6.2
    for j,(u,v) in enumerate(rods):
        c=[B,O][j%2]
        ax.add_patch(Circle((x+s*u,y+s*v),s*.35,fc=['#dbeaf2','#f8e2d7'][j%2],ec=c,lw=1))
        txt(x+(s+2)*u,y+(s+2)*v,'E'+str(j+1),c)
    ax.add_patch(Circle((x,y),s*1.4,ec=G,fc='#f1f4f6',lw=.8))
    line([(x-1,y),(x+1,y)]);line([(x,y-1),(x,y+1)])
    arrow(x,y,x+3.1*s,y,sty='<->')
    txt(149,105,'3.1')
    line([(154,104),(151,114),(146,114)],B)
    txt(148,117,'Ø 0.7',B)
    line([(142,96),(149,89),(158,89)],G)
    txt(159,89,'Ø 2.8',G,align='left')
    pane(100,65,'(c)   Eight spheres   /   RF phase 0')
    q=fig.add_axes([.661,.104,.294,.315])
    q.scatter(xyz[:,0],xyz[:,1],s=62,c=xyz[:,2],cmap='cividis',edgecolors=K,lw=.6)
    q.set(xlim=(-.365,.365),ylim=(-.29,.29),xticks=[-.3,0,.3],yticks=[-.2,0,.2],xlabel='x (mm)',ylabel='y (mm)',aspect='equal')
    txt(143,60,'Height  1.63–1.86 mm  (dark to light)',G,7.8)
    export(fig,'01_trap','Four rods, end cap and simulated stroboscopic section at 2500 V peak, 80 Hz, 260 V DC. Optical path conceptual.','src/v02/field.py | data/v04_exp/trap_eq8_coords.csv','model + proposal')
def electronics():
    fig=page(128)
    pane(2,124,'(a)   Shared drive and acquisition   /   functional paths only')
    block(16,92,26,26,'Clocked\nencoder\n'+r'$u_k,\ m_j$')
    arrow(29,99,39,99,B);arrow(29,85,39,85,O)
    block(52,99,26,10,'DDS / DAC',B)
    block(52,85,26,10,'Bias DAC',O)
    arrow(65,99,75,99,B);arrow(65,85,75,85,O)
    ax.add_patch(Polygon([(75,93),(75,105),(89,99)],closed=True,fc='white',ec=B))
    txt(80,99,'G',B,8)
    txt(82,109,'RF amplifier',B,8)
    arrow(89,99,98,99,B)
    block(114,99,32,16,'Step-up\ncentre tap',B)
    block(102.5,85,55,9,'Modulatable HV bias',O)
    for yy,label in [(104,'E1, E3'),(94,'E2, E4'),(85,'E5')]:
        c=B if yy>85 else O
        arrow(130,yy,155,yy,c)
        txt(158,yy,label,c,align='left')
    txt(142,107.5,r'$+V(t)$',B);txt(142,97.5,r'$-V(t)$',B);txt(142,88.6,r'$U_c(t)$',O)
    line([(130,99),(134,99)],B)
    dot(134,99,.55,B)
    txt(123,111,'CT reference',G,7.8)
    line([(134,99),(134,111),(133,111)],G,':')
    line([(16,79),(16,68),(40,68)],G,'--')
    arrow(40,68,46,68,G,'--')
    txt(30,72,'Trigger',G)
    block(61,68,30,10,'Camera')
    arrow(76,68,95,68)
    block(111,68,32,10,'Tracking')
    arrow(127,68,141,68)
    block(157,68,32,10,'Readout')
    txt(86,71.5,'Frames',fs=7.6)
    line([(3,58),(175,58)],G,lw=.45)
    pane(2,53,'(b)   Six encoder settings   /   voltages in V, frequency in Hz')
    for x,s0 in zip([4,46,81,106,140],['Mode','RF peak','Frequency','End cap','Rod offset']):
        txt(x,46,s0,G,8,'left')
    for j,row in enumerate([
        ['AM','2500 + 125u','80','260','0'],
        ['FM','2500','80 + 2u','260','0'],
        ['End cap','2500','80','260 + 8u','0'],
        ['AM + cap','2500 + 125u','80','260 + 8u','0'],
        ['Time mask','2500 + 125v','80','260 + 8v','0'],
        ['Dipole + cap*','2500','80','260 + 8u','±5u  (E1, E3)']]):
        for x,s0 in zip([4,46,81,106,140],row):txt(x,40-5.25*j,s0,fs=8.2,align='left')
    txt(4,8,r'$v=m_j u_k,\quad V(t)=A(t)\cos\phi(t),\quad \dot\phi=2\pi f(t)$',align='left')
    txt(93,8,'*Separate E1/E3 bias paths required.',O,8,'left')
    txt(4,3,'Concept only. Isolation, protection, load and amplifier bandwidth require laboratory verification.',G,7.8,'left')
    export(fig,'02_control','RF and bias commands. CT is the documented transformer reference. Differential bias requires separate outputs.','configs/v04/prc.json | experiments/v04/prc04_core.py','functional proposal')
def timeplots():
    w=np.genfromtxt(D/'v04_exp/waveforms_v04_sample.csv',delimiter=',',names=True)
    fig,aa=plt.subplots(5,1,figsize=(7,5.2),layout='constrained',sharex=True)
    for i,(a,key,name) in enumerate(zip(aa,['u_step','A_am','U1_am','f_fm','U1_fm'],['Input','Peak (V)','AM (kV)','FM (Hz)','FM (kV)'])):
        for k in range(1,6):a.axvline(12.5*k,c='.78',lw=.6,ls=':')
        a.plot(w['t_ms'],w[key]/(1000 if i in [2,4] else 1),c=B,drawstyle='default' if i in [2,4] else 'steps-mid')
        a.set_ylabel(name);a.set_xlim(0,75)
        if i==2:
            for sign in (-1,1):a.plot(w['t_ms'],sign*w['A_am']/1000,c=O,ls='--',lw=.8)
    aa[-1].set(xlabel='Time (ms)',xticks=np.arange(7)*12.5)
    export(fig,'03_carriers','Separate AM and phase-continuous FM runs for the same six symbols. Dashed lines bound the carrier.','data/v04_exp/waveforms_v04_sample.csv')
    t=np.load(R/'timing.npz')
    m=t['mask']; u=t['u'][:5]; v=np.repeat(u,4)*np.tile(m,5)
    x=np.arange(21)*3.125
    z=t['y'][:5,:,:,2].mean(axis=2).ravel()*1000
    fig,aa=plt.subplots(7,1,figsize=(7,6.4),layout='constrained',sharex=True)
    for a in aa:
        for b in x:
            a.axvline(b,color='.68' if b%12.5==0 else '.86',lw=.6,ls='-' if b%12.5==0 else ':')
        a.set_xlim(-.3,63.1)
    for a,q,l in zip(aa[:4],[np.repeat(u,4),np.tile(m,5),2500+125*v,260+8*v],
                     [r'$u_k$',r'$m_j$','Peak (V)','Cap (V)']):
        a.stairs(q,x,baseline=None,color=B)
        a.set_ylabel(l)
        a.margins(y=.18)
    aa[4].vlines(x[1:],0,1,color=O,lw=1)
    aa[4].scatter(x[1:],np.ones(20),s=11,c=O)
    for i in range(20):aa[4].text(x[i]+1.52,.4,str(1+i%4),ha='center',fontsize=7.6)
    aa[4].set(yticks=[],ylabel='Slot',ylim=(0,1.25))
    aa[5].plot(x[1:],z-z.mean(),color=K,marker='o',ms=3,lw=.7)
    aa[5].set_ylabel(r'$\Delta \bar z$ (µm)')
    aa[6].plot(x[4::4],t['target'][:5],ls='--',marker='o',mfc='white',c=K,label='Previous input')
    aa[6].plot(x[4::4],t['predicted'][:5],marker='x',c=O,label='Ridge output')
    aa[6].legend(loc='upper left',bbox_to_anchor=(0,1.08),fontsize=7.4)
    aa[6].set(ylabel='Output',xlabel='Time from test window start (ms)',xticks=x[::2])
    export(fig,'03_slots','N=8. Four exposures per symbol. Centre height is centred for display only. The readout uses all 96 coordinates at symbol end.','data/review/timing.npz | experiments/review/probes.py')
def architecture():
    fig=page(91)
    for x,s in zip([31,76,119,159],['Drive','Physical state','Measurement','Decision']):
        txt(x,85,s,weight='bold')
    for k,(tag,words,note) in enumerate([
        ('PRC',['Input stream\nfixed mask','Driven ensemble\nfixed settings','Positions\nby slot','Fitted\nreadout'],'Training changes only the digital readout.'),
        ('PNN',['Features +\ntrained drive','Pair response\nat selected field','Centroid +\nvariances','Fitted\nreadout'],'External search selects voltage, frequency, gain and timing on validation data.'),
        ('Pair',['One or two\nRF pulses','Relative rotation\nof two beads','Unwrapped\nazimuth','Turn +\nrecovery'],'SNN candidate only. No demonstrated propagation between neurons.')]):
        y=72-k*26
        txt(7,y,tag,weight='bold')
        boxes=[(31,31),(76,39),(119,32),(159,30)]
        for j,((x,w),s) in enumerate(zip(boxes,words)):
            block(x,y,w,13,s,B if j==1 else K,8)
            if j:
                a,b=boxes[j-1]
                arrow(a+b/2,y,x-w/2,y)
        txt(15.5,y-10.6,note,G,8,'left')
    export(fig,'04_architectures','Location of physical processing, feature extraction and trained parameters.','data/three | data/v03 | data/review','functional comparison')
if __name__=='__main__':
    apparatus();electronics();timeplots();architecture()


def ports():
    fig=page(97)
    pane(3,92,'(a)   Common RF   /   compatible with two antiphase channels')
    block(18,73,28,13,'Carrier\n'+r'$V=A\cos\phi$')
    arrow(32,73,44,73)
    block(63,73,38,19,'RF power stage\n+ transformer')
    for y,lab,tag in [(78,r'$+V$','E1, E3'),(68,r'$-V$','E2, E4')]:
        line([(82,y),(112,y)],B)
        ax.add_patch(Circle((113,y),1,ec=B,fc='white'))
        txt(96,y+3,lab,B);txt(117,y,tag,B,align='left')
    block(155,75,30,10,'HV bias')
    arrow(155,70,155,63,O)
    txt(159,66,r'$U_c$  to E5',O,align='left')
    txt(155,85,'Bias DAC',O)
    arrow(155,83,155,80,O)
    line([(3,57),(175,57)],G,lw=.4)
    pane(3,52,'(b)   Differential bias   /   proposed independent outputs')
    block(18,28,28,24,'Encoder\n'+r'$u_k$')
    for y,s in [(36,r'$V(t)$'),(28,r'$5u_k$ V'),(20,r'$U_c(t)$')]:
        arrow(32,y,64,y)
        txt(48,y+2.8,s)
    block(87,28,46,33,'Synchronized\nHV stages\n\nTopology pending')
    for y,lab,tag,c in [(40,r'$V+5u_k$','E1',B),(32,r'$V-5u_k$','E3',B),
                        (24,r'$-V$','E2, E4',B),(16,r'$U_c$','E5',O)]:
        line([(110,y),(147,y)],c)
        ax.add_patch(Circle((148,y),1,ec=c,fc='white'))
        txt(128,y+2.8,lab,c);txt(152,y,tag,c,align='left')
    txt(3,5,'Port functions only. E1 and E3 must be isolated from one another in (b). All output labels are in volts.',G,8,'left')
    export(fig,'02_ports','Separate functional output requirements. No unverified summing circuit, common ground or isolation network is specified.','experiments/v04/prc04_core.py | docs/V02_FIELD.md','proposal')

