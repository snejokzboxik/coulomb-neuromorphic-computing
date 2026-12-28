from scale import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
blue='#205689';red='#b54924'
def finish(name):
 plt.tight_layout()
 for ext in ['pdf','svg','png']:plt.savefig('fig/'+name+'.'+ext,dpi=240,bbox_inches='tight')
 plt.close()
def pair():return plt.subplots(1,2,figsize=(7.2,2.85))[1]
def read(name):return list(csv.DictReader(open('data/'+name+'.csv')))
tasks=['xor','rings']
a,b=pair()
for ax,lines in zip([a,b],[['Два напряжения  xz, yz','Пара частиц  •  a, c','Среднее Δz за 6 периодов','Δz < 537,45 мкм'],['Генератор 180 Гц и DC','4 RF-сектора + DC-сегменты','Две камеры и синхронизация','Пороговый компаратор']]):
 ax.axis('off')
 for i,label in enumerate(lines):
  y=.9-.265*i
  ax.text(.5,y,label,ha='center',va='center',bbox=dict(boxstyle='square,pad=.45',edgecolor=blue,facecolor='white'))
  if i:ax.annotate('',(.5,y+.075),(.5,y+.19),arrowprops=dict(arrowstyle='->'))
finish('01_device')
fig,axs=plt.subplots(1,4,figsize=(8,2.35))
for ax,key in zip(axs,['line','zig','plane','cloud']):
 x=np.load('raw/'+key+'.npz')['x']*L*1000
 ax.scatter(x[:,2],x[:,0],c=x[:,1],vmin=-.45,vmax=.45,cmap='coolwarm',s=30)
 ax.set(xlabel='z (мм)',ylim=(-.6,.6),xlim=(-.95,.95),title=key)
axs[0].set_ylabel('x (мм)')
finish('02_shapes')
a,b=pair()
Y=np.loadtxt('data/lhs.csv',delimiter=',')
a.scatter(Y[:,8],Y[:,7],s=3,c=np.where(Y[:,-1]<1,blue,red),alpha=.5)
a.set(xscale='log',yscale='log',xlabel='QV / (mR²Ω²)',ylabel='γ / Ω')
z=np.loadtxt('data/transition.txt')
for i in [0,1]:
 r=z[z[:,0]==i];b.plot(r[:,1],r[:,2]*L*1e6,['-','--'][i],label=['вниз','вверх'][i])
b.set(xlabel='Кривизна x / кривизна z',ylabel='Ширина тройки (мкм)');b.legend()
finish('03_regimes')
d=np.load('raw/xor.npz');axs=pair()
for ax,p in zip(axs,[init,d['p']]):
 X=np.array([[1.,-1.]]);u=eq(X,p)[0];K=hess(np.stack([u,-u])/2,matrix(X,p)[0])*m*w*w*1e6
 im=ax.imshow(K,vmin=-1,vmax=1,cmap='RdBu_r')
 ax.set(xticks=range(6),yticks=range(6),xticklabels=list('xyzxyz'),yticklabels=list('xyzxyz'),title='a = %.3f, c = %.2f'%tuple(p))
 plt.colorbar(im,ax=ax,label='мкН/м')
finish('04_K')
a,b=pair()
for n in [2,4,8,32,128]:
 s=np.load('data/s%d.npz'%n)['s']*1e9
 a.semilogy(np.arange(len(s))+1,s,'o-',ms=3,label=str(n))
a.set(ylim=(.01,10000),xlabel='Номер',ylabel='σ (нН м⁻¹ В⁻¹)');a.legend(ncol=2,fontsize=7)
r=np.loadtxt('data/scale.csv',delimiter=',')
for j,label in [(5,'Квадруполи'),(6,'+ кубические')]:b.semilogx(r[:,0],r[:,j],'o-',label=label)
b.set(xlabel='N',ylabel='Ранг');b.legend(loc='lower right')
finish('05_rank')
a,b=pair()
v=np.linspace(-1.2,1.2,201)
for p,col,label in [(init,blue,'До'),(d['p'],red,'После')]:
 a.plot(v,eq(np.c_[v,np.ones_like(v)],p)[:,2]*L*1e6,color=col,label=label)
a.axhline(cut*L*1e6,color='k',ls=':');a.legend();a.set(xlabel='Вход 1 при входе 2 = 1',ylabel='Δz (мкм)')
for task in tasks:
 y=np.loadtxt('raw/'+task+'L-BFGS-B.txt')[:,2];b.semilogy(np.minimum.accumulate(y),label=task)
b.legend();b.set(xlabel='Вызов функции потерь',ylabel='Лучшая кросс-энтропия')
finish('06_learning')
a,b=pair()
for ax,task in zip([a,b],tasks):
 r=[i for i in read('bench') if i['task']==task];xx=np.arange(len(r))
 ax.barh(xx,[float(i['acc']) for i in r],color=[red]+[blue]*(len(r)-1))
 ax.set(yticks=xx,yticklabels=[i['model'] for i in r],xlabel='Доля верных ответов',title=task,xlim=(0,1))
finish('07_controls')
a,b=pair()
for ax,task in zip([a,b],tasks):
 for key in ['diam','charge','RF']:
  r=[i for i in read('stress') if i['task']==task and i['perturb']==key]
  ax.plot([float(i['level'])*100 for i in r],[float(i['acc']) for i in r],'o-',label=key)
 ax.legend();ax.set(xlabel='Разброс (%)',ylabel='Доля верных ответов',title=task,ylim=(0,1.05))
finish('08_noise')
a,b=pair()
for task in tasks:
 z=np.array([r.split()[1:] for r in open('data/transfer.txt') if r.startswith(task)],float)
 a.semilogx(z[:,0],z[:,3],'o-',label=task)
a.legend();a.set(xlabel='N',ylabel='Доля верных ответов',ylim=(.45,1.04))
b.loglog(r0:=np.loadtxt('data/scale.csv',delimiter=',')[:,0],np.loadtxt('data/scale.csv',delimiter=',')[:,3],'o-')
b.axhline(3,color=red,ls=':');b.set(xlabel='N',ylabel='Радиус кластера (мм)')
finish('09_size')
a,b=pair()
z=np.loadtxt('data/switch.txt')
for j in [2,5,15,300]:
 y=z[z[:,1]==j];a.plot(y[:,0],y[:,6]*L*1e6,label=str(j) if j<300 else 'один')
a.legend(fontsize=7);a.set(xlabel='Амплитуда импульса (отн. ед.)',ylabel='Итоговый изгиб (мкм)')
for j in [2,3]:
 y=np.load('raw/mode2_%d_0.npy'%j)[-46:,:,0]*L*1e6
 b.plot(np.arange(len(y))/f,y[:,0],label=['xz','x'][j-2]);b.plot(np.arange(len(y))/f,y[:,1],ls='--',color=b.lines[-1].get_color())
b.legend();b.set(xlabel='Время (с)',ylabel='x (мкм)')
finish('10_modes')

