from functools import lru_cache
from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib.pyplot as plt
R=tuple(range(1,11)); P=np.array([1]*9+[4])/13
def add(x,e,c):
    m=x-10*e+c; soft=int((e or c==1) and m+10<=21)
    return m+10*soft,soft
def hand(a,c): return add(*add(0,0,a),c)
def natural(a,c): return {a,c}=={1,10}

class Model:
    def __init__(self, p=P, h17=False, payout=1.5, das=True, splits=3):
        self.p = tuple(p)
        self.h17 = h17
        self.payout = payout
        self.das = das
        self.splits = splits
    def avg(self, f):
        return sum(p*f(c) for c,p in zip(R,self.p))
    def bj(self, u):
        return self.p[9] if u == 1 else self.p[0] if u == 10 else 0
    @lru_cache(None)
    def dealer(self, x, e):
        if x > 21:
            return np.array([0, 0, 0, 0, 0, 1.0])
        if x >= 17 and (not (x == 17 and e and self.h17)):
            return np.eye(6)[x - 17]
        return self.avg(lambda c: self.dealer(*add(x, e, c)))
    @lru_cache(None)
    def dist(self, u):
        return sum((p * self.dealer(*hand(u, c)) for c, p in zip(R, self.p) if not natural(u, c))) / (1 - self.bj(u))
    @lru_cache(None)
    def stand(self, x, u):
        if x > 21:
            return -1.0
        g = self.dist(u)
        return g[-1] + np.dot(g[:5], np.sign(x - np.arange(17, 22)))
    @lru_cache(None)
    def actions(self, x, e, u, two, allow_double, mode):
        s = self.stand(x, u)
        if x >= 21:
            return {'S': s}
        def hit(c):
            y, f = add(x, e, c)
            return -1.0 if y > 21 else self.value(y, f, u, False, allow_double, mode)
        d = {'S': s, 'H': self.avg(hit)}
        if two and allow_double and ('D' in mode):
            d['D'] = 2 * self.avg(lambda c: self.stand(add(x, e, c)[0], u))
        return d
    def choose(self, d, x, u, mode):
        thresholds = {'stand': 0, 'never12': 12, 'dealer': 17, 'hit19': 19, 'aware': 12 if 2 <= u <= 6 else 17}
        if mode in thresholds:
            return 'S' if x >= thresholds[mode] or 'H' not in d else 'H'
        return max(d, key=d.get)
    @lru_cache(None)
    def value(self, x, e, u, two, allow_double, mode):
        d = self.actions(x, e, u, two, allow_double, mode)
        return d[self.choose(d, x, u, mode)]
    @lru_cache(None)
    def queue(self, r, q, b, u, mode):
        if not q:
            return 0.0
        def draw(c):
            x, e = hand(r, c)
            v = self.value(x, e, u, True, self.das, mode) + self.queue(r, q - 1, b, u, mode)
            return max(v, self.queue(r, q + 1, b - 1, u, mode)) if c == r and b else v
        return self.avg(draw)
    def initial_actions(self, a, c, u, mode):
        x, e = hand(a, c)
        d = dict(self.actions(x, e, u, True, True, mode))
        if a == c and 'P' in mode and self.splits:
            d['P'] = 2 * self.avg(lambda z: self.stand(hand(1, z)[0], u)) if a == 1 else self.queue(a, 2, self.splits - 1, u, mode)
        return d
    def exact(self, mode):
        total = 0.0
        for a, c, u in product(R, repeat=3):
            b = self.bj(u)
            x, e = hand(a, c)
            if natural(a, c):
                v = self.payout * (1 - b)
            else:
                d = self.initial_actions(a, c, u, mode)
                v = -b + (1 - b) * d[self.choose(d, x, u, mode)]
            total += self.p[a - 1] * self.p[c - 1] * self.p[u - 1] * v
        return total
    def policy_iteration(self, u):
        states = [(x, 0) for x in range(4, 22)] + [(x, 1) for x in range(12, 22)]
        idx = {s: i for i, s in enumerate(states)}
        n = len(states)
        S = np.array([self.stand(x, u) for x, e in states])
        H = np.zeros(n)
        A = np.zeros((n, n))
        for i, (x, e) in enumerate(states):
            for c, p in zip(R, self.p):
                y, f = add(x, e, c)
                if y > 21:
                    H[i] -= p
                else:
                    A[i, idx[y, f]] += p
        policy = np.zeros(n, dtype=bool)
        while True:
            v = np.linalg.solve(np.eye(n) - A * policy[:, None], np.where(policy, H, S))
            new = (H + A @ v > S) & np.array([x < 21 for x, e in states])
            if np.array_equal(new, policy):
                break
            policy = new
        ref = np.array([self.value(x, e, u, False, False, 'HS') for x, e in states])
        return (np.max(abs(v - ref)), sum((('H' if h else 'S') == self.choose(self.actions(x, e, u, False, False, 'HS'), x, u, 'HS') for (x, e), h in zip(states, policy))))

def play(model, mode, initial, draw_player, draw_dealer):
    a, c, u, h = initial
    if natural(u, h):
        return 0.0 if natural(a, c) else -1.0
    if natural(a, c):
        return model.payout
    pending = [(a, c, False)]
    budget = model.splits
    settled = []
    while pending:
        a, c, split = pending.pop(0)
        x, e = hand(a, c)
        stake = 1
        two = True
        while True:
            m = model
            if x > 21:
                break
            if split and a == 1:
                break
            d = dict(m.actions(x, e, u, two, not split or model.das, mode))
            if two and a == c and ('P' in mode) and budget:
                if a == 1 and (not split):
                    d['P'] = 2 * m.avg(lambda z: m.stand(hand(1, z)[0], u))
                elif a != 1:
                    d['P'] = m.queue(a, len(pending) + 2, budget - 1, u, mode) - m.queue(a, len(pending), budget, u, mode)
            act = m.choose(d, x, u, mode)
            if act == 'P':
                budget -= 1
                pending = [(a, draw_player(), True), (a, draw_player(), True)] + pending
                stake = 0
                break
            if act == 'S':
                break
            x, e = add(x, e, draw_player())
            two = False
            if act == 'D':
                stake = 2
                break
        if stake:
            settled.append((x,stake))
    x,e=hand(u,h)
    while x<17 or (x==17 and e and model.h17):
        x,e=add(x,e,draw_dealer())
    return sum(stake*(-1 if total>21 else 1 if x>21 else np.sign(total-x)) for total,stake in settled)
def interval(a):
    a = np.asarray(a)
    mean = a.mean()
    half = t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))
    return (100 * mean, 100 * (mean - half), 100 * (mean + half))

base=Model()
modes=['stand','never12','dealer','hit19','aware','HS','HSD','HSP','HSDP']
cards=np.random.default_rng(5432026).choice(R,size=(5000,132),p=P)
def simulate(m,mode):
    out=[]
    for row in cards:
        p,d=iter(row[4:100]),iter(row[100:])
        out.append(play(m,mode,row[:4],lambda:next(p),lambda:next(d)))
    return np.array(out)
samples={m:simulate(base,m) for m in modes}
results=pd.DataFrame([(m,100*base.exact(m),*interval(samples[m])) for m in modes],columns=['strategy','exact_pct','sim_pct','lower','upper'])
print(results.to_string(index=False))
print('Policy iteration:',[base.policy_iteration(u) for u in R])
print('Paired difference:',interval(samples['HSDP']-samples['HSD']))
variants=[base,Model(h17=True),Model(payout=1.2),Model(das=False),Model(splits=1)]
rules=pd.DataFrame([(k,-100*m.exact('HSDP'),*interval(simulate(m,'HSDP'))) for k,m in zip(['base','H17','6:5','no DAS','one split'],variants)],columns=['rule','edge','sim_pct','lower','upper'])
print(rules.to_string(index=False))

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
blue='#285da0'
orange='#bf8033'
navy='#14284a'
colors=[blue,orange,'#188a75','#954c99']
plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':navy,'xtick.color':'#61718a','ytick.color':'#61718a','axes.edgecolor':'#b4c1d2'})

def strategy_graph(df):
    order=['hit19','stand','never12','dealer','aware','HS','HSP','HSD','HSDP']
    names=['Hit to 19','Stand immediately','Never hit on 12+','Mimic the dealer','Simple upcard rule','Optimal hit/stand','+ split','+ double','+ double and split']
    edges=-df.set_index('strategy').loc[order,'exact_pct']
    fig,ax=plt.subplots(figsize=(10,5.8))
    ax.barh(names,edges,color=[blue]*8+[navy],height=.65)
    ax.invert_yaxis()
    ax.set(xlim=(0,20.5),xticks=range(0,21,5),xlabel='Exact house edge (% of the original bet)')
    ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.grid(axis='x',color='#dce5ef');ax.set_axisbelow(True)
    for i,e in enumerate(edges):ax.text(e+.35,i,f'{e:.2f}%',va='center',color=navy,weight='bold' if i==8 else 'normal')
    fig.tight_layout();plt.show()

def policy_tables(base):
    fig,axes=plt.subplots(1,3,figsize=(13,4.5))
    up=list(range(2,11))+[1]
    codes={'S':0,'H':1,'D':2,'P':3}
    for ax,title,items in zip(axes,['Hard totals','Soft totals (one ace as 11)','Pairs'],[list(range(17,7,-1)),list(range(9,1,-1)),[1,10,9,8,7,6,5,4,3,2]]):
        grid=[]
        for x in items:
            row=[]
            for u in up:
                if title=='Hard totals':d=base.actions(x,0,u,True,True,'HSDP')
                elif title.startswith('Soft'):d=base.initial_actions(1,x,u,'HSDP')
                else:d=base.initial_actions(x,x,u,'HSDP')
                row.append(max(d,key=d.get))
            grid.append(row)
        ax.imshow([[codes[z] for z in row] for row in grid],cmap=ListedColormap(colors),vmin=0,vmax=3,aspect='equal')
        labels=[str(x) if title=='Hard totals' else 'A,'+str(x) if title.startswith('Soft') else 'A,A' if x==1 else f'{x},{x}' for x in items]
        ax.set_xticks(range(10),[str(x) for x in up[:-1]]+['A']);ax.xaxis.tick_top()
        ax.set_yticks(range(len(items)),labels);ax.set_title(title,pad=28,color=navy)
        ax.set_xlabel('Dealer upcard');ax.xaxis.set_label_position('top')
        ax.tick_params(length=0,labelsize=9)
        ax.set_xticks(np.arange(-.5,10,1),minor=True);ax.set_yticks(np.arange(-.5,len(items),1),minor=True)
        ax.grid(which='minor',color='white',linewidth=.5);ax.tick_params(which='minor',length=0)
        for spine in ax.spines.values():spine.set_visible(False)
        for i,row in enumerate(grid):
            for j,z in enumerate(row):ax.text(j,i,z,ha='center',va='center',color='white',fontsize=9)
    fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,['Stand','Hit','Double','Split'])],loc='lower center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.1,1,1));plt.show()

def action_graph(base):
    fig,ax=plt.subplots(figsize=(9,5))
    xs=list(range(12,18))
    for act,c,label in [('S',blue,'Stand'),('H',orange,'Hit')]:ax.plot(xs,[base.actions(x,0,10,False,False,'HS')[act] for x in xs],marker='o',color=c,label=label,linewidth=2.5)
    split=base.initial_actions(8,8,10,'HSDP')['P']
    hit=base.actions(16,0,10,False,False,'HS')['H']
    stand=base.stand(16,10)
    ax.scatter(16,split,marker='*',s=240,color=colors[3],label='Split (only if 8,8)',zorder=5)
    ax.annotate(f'8,8 splits to {split:.3f}:\n{split-hit:.3f} better than hitting',(16,split),xytext=(14.4,-.35),color=colors[3],arrowprops={'arrowstyle':'->','color':colors[3]})
    ax.annotate(f'hit and stand cross here:\nthe gap at 16 is {hit-stand:.4f} units',(16,hit),xytext=(13.2,-.64),arrowprops={'arrowstyle':'->','color':navy},color=navy)
    ax.set(xlabel='Player hard total against a dealer 10',ylabel='Expected units',xticks=xs,ylim=(-.72,-.31));ax.grid(axis='y',color='#dce5ef');ax.set_axisbelow(True)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=3,frameon=False)
    fig.tight_layout();plt.show()

def rule_graph(v):
    fig,ax=plt.subplots(figsize=(8,5))
    edge=v.set_index('rule').edge
    b=edge['base'];changes=edge.loc[['6:5','H17','no DAS','one split']]-b
    labels=['Natural pays\n6:5','Dealer hits\nsoft 17','No double\nafter split','Only one\nsplit allowed']
    ax.bar(labels,[b]*4,color='#c5d5e9',label=f'Base edge {b:.3f}%')
    ax.bar(labels,changes,bottom=b,color=orange,label='Added by the rule change')
    ax.axhline(b,color=navy,linestyle='--')
    for i,e in enumerate(changes):ax.text(i,b+e+.04,f'+{e:.3f}',ha='center',color=orange)
    ax.set(ylabel='House edge after re-optimizing',ylim=(0,2.1));ax.yaxis.set_major_formatter(PercentFormatter(100));ax.grid(axis='y',color='#dce5ef');ax.set_axisbelow(True);ax.legend(frameon=False)
    fig.tight_layout();plt.show()

# Reference decisions from the published infinite-deck action-value tables.
# Columns: dealer 2 through 10, then ace.
# https://wizardofodds.com/games/blackjack/expected-return-infinite-deck/
def benchmark():
    hard=['HHHHHHHHHH']*5+['HDDDDHHHHH','DDDDDDDDHH','DDDDDDDDDH','HHSSSHHHHH']+['SSSSSHHHHH']*4+['SSSSSSSSSS']*4
    soft=['HHHH DHHHHH'.replace(' ',''),'HHHDDHHHHH','HHHDDHHHHH','HHDDDHHHHH','HDDDDHHHHH','SDDD DSSHHH'.replace(' ',''),'SSSSSSSSSS','SSSSSSSSSS']
    pairs=['PPPPPPHHHH','PPPPPPHHHH','HHHPPHHHHH','DDDDDDDDHH','PPPPPHHHHH','PPPPPPHHHH','PPPPPPPPPP','PPPPP SPPSS'.replace(' ',''),'SSSSSSSSSS','PPPPPPPPPP']
    rows=[]
    for kind,values,reference in [('hard',range(4,21),hard),('soft',range(2,10),soft),('pair',range(2,11),pairs[:9])]:
        for x,ref in zip(values,reference):
            for u,expected in zip([2,3,4,5,6,7,8,9,10,1],ref):
                d=base.actions(x,0,u,True,True,'HSDP') if kind=='hard' else base.initial_actions(1,x,u,'HSDP') if kind=='soft' else base.initial_actions(x,x,u,'HSDP')
                rows.append((kind,x,u,expected,max(d,key=d.get)))
    for u in R:
        d=base.initial_actions(1,1,u,'HSDP');rows.append(('pair',1,u,'P',max(d,key=d.get)))
    df=pd.DataFrame(rows,columns=['type','hand','dealer','reference','computed'])
    print('Benchmark:',sum(df.reference==df.computed),'/',len(df),'matched')
    print(df[df.reference!=df.computed].to_string(index=False))
    return df

def finite_deck(n=5000):
    rng=np.random.default_rng(5432027)
    shoe=np.repeat(R,[24]*9+[96]); tags=np.array([-1,1,1,1,1,1,0,0,0,-1]); models={}
    def adjusted(count,unseen):
        tc=round(2*52*count/unseen)/2
        if tc not in models:
            from scipy.optimize import brentq
            target=np.clip(-tc/52,-.99,.99)
            def probs(z):
                w=P*np.exp(z*tags);return w/w.sum()
            z=brentq(lambda z:probs(z)@tags-target,-20,20)
            models[tc]=Model(p=probs(z))
        return models[tc]
    out=[]
    for _ in range(n):
        deck=rng.permutation(shoe); initial=deck[156:160]; a,c,u,h=initial
        count=tags[deck[:156]-1].sum()+tags[np.array([a,c,u])-1].sum()
        m=adjusted(count,153)
        pay=[]
        for model in [base,m]:
            stream=iter(deck[160:]); draw=lambda:next(stream)
            pay.append(play(model,'HSDP',initial,draw,draw))
        out.append(pay)
    arr=np.array(out)
    print('Six-deck baseline:',interval(arr[:,0]))
    print('Count-adjusted:',interval(arr[:,1]))
    print('Paired difference:',interval(arr[:,1]-arr[:,0]))
    return arr
