#!/usr/bin/env python3
"""Pointing error geometry and exact changes of the orbital plane.

Run: python3 11/images/overview_pointing.py
Two independent manoeuvres start from the same elliptic orbit.
A 100 m/s transverse impulse is inclined by 5 degrees toward the
positive normal. The first panel shows both complete vectors from
their common origin. The second compares the angle between nominal
and actual orbital planes, not the inclination element alone.
"""
from pathlib import Path
import json
import os

BASE=Path(__file__).resolve().parent
BUILD=BASE.parent/'build'
PREVIEW=BUILD/'overview-preview'
PREVIEW.mkdir(parents=True,exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR',str(BUILD/'mplconfig'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BLUE,GREEN,ORANGE='#187AA5','#087F78','#B57714'
GRAY,INK='#687582','#25323F'
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':14,
    'axes.labelsize':14,'legend.fontsize':12,
    'axes.spines.top':False,'axes.spines.right':False,
    'figure.facecolor':'white','axes.facecolor':'white',
    'pdf.fonttype':42,'ps.fonttype':42})

def main():
    mu,rp,ra,D=398600.4418,7000.,42164.,100.
    a=(rp+ra)/2
    vp,va=np.sqrt(mu*(2/np.array([rp,ra])-1/a))*1000
    theta=np.deg2rad(5.)
    tangential,normal=D*np.cos(theta),D*np.sin(theta)
    speeds=np.array([vp,va])
    alpha=np.rad2deg(np.arctan2(normal,speeds+tangential))
    # Independent vector check: the radius is parallel to x;
    # compare normals to the nominal and perturbed velocity planes.
    checked=[]
    for velocity in speeds:
        r=np.array([1.,0.,0.])
        nominal=np.array([0.,velocity+D,0.])
        actual=np.array([0.,velocity+tangential,normal])
        h_nom=np.cross(r,nominal)
        h_act=np.cross(r,actual)
        checked.append(np.rad2deg(np.arctan2(
            np.linalg.norm(np.cross(h_nom,h_act)),np.dot(h_nom,h_act))))
    assert np.allclose(alpha,checked,rtol=0.,atol=1e-12)
    d={'mu_km3_s2':mu,'rp_km':rp,'ra_km':ra,'D_m_s':D,
       'true_pointing_error_deg':5.,
       'actual_impulse_rtn_m_s':[0.,float(tangential),float(normal)],
       'speeds_perigee_apogee_m_s':speeds.tolist(),
       'plane_angle_perigee_apogee_deg':alpha.tolist(),
       'independent_plane_angle_deg':checked,
       'plane_angle_check_abs_tolerance_deg':1e-12,
       'note':'Separate manoeuvres from the same initial orbit; exact magnitude and epoch, error toward positive normal only. No attitude-estimation error is modelled.'}
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.4),
                          gridspec_kw={'width_ratios':[1.30,1.]})
    ax=axes[0]
    ax.annotate('',xy=(D,0),xytext=(0,0),
                arrowprops={'arrowstyle':'-|>','lw':2.4,'color':BLUE})
    ax.annotate('',xy=(tangential,normal),xytext=(0,0),
                arrowprops={'arrowstyle':'-|>','lw':2.4,'color':ORANGE})
    ax.annotate('',xy=(tangential,normal),xytext=(tangential,0),
                arrowprops={'arrowstyle':'-|>','lw':2.,'color':GREEN})
    ax.plot([tangential,tangential],[0,normal],color=GREEN,ls=':',lw=1.)
    ax.plot(0,0,'o',ms=4,color=INK)
    ax.annotate('Плановый импульс',xy=(60,0),xytext=(5,-11),
                fontsize=11.5,color=BLUE,
                arrowprops={'arrowstyle':'-','color':BLUE,'lw':.8})
    ax.annotate('Фактический импульс',xy=(46,46*np.tan(theta)),
                xytext=(5,21),fontsize=11.5,color=ORANGE,
                arrowprops={'arrowstyle':'-','color':ORANGE,'lw':.8})
    ax.annotate(r'$\Delta V_n=8{,}716$ м/с',xy=(tangential,normal*.5),
                xytext=(61,29),fontsize=11.5,color=GREEN,
                arrowprops={'arrowstyle':'-','color':GREEN,'lw':.8})
    ax.text(57,12,r'$\theta=5^\circ$',fontsize=12,color=INK)
    ax.set_xlim(-6,121)
    ax.set_ylim(-18,37)
    ax.set_aspect('equal',adjustable='box')
    ax.set_xlabel(r'$\Delta V_t$, м/с')
    ax.set_ylabel(r'$\Delta V_n$, м/с')
    ax.set_title('а) Импульс и его компоненты',loc='left',fontsize=13.5,pad=18)
    ax.grid(alpha=.16)
    ax=axes[1]
    xs=np.arange(2)
    ax.bar(xs,alpha,color=[BLUE,GREEN],width=.52,alpha=.8)
    for x,y in zip(xs,alpha):
        ax.text(x,y+.008,format(y,'.4f').replace('.',','),ha='center',fontsize=12)
    ax.set_xticks(xs,['Манёвр\nв перигее','Манёвр\nв апогее'],fontsize=12)
    ax.set_ylabel(r'Угол между плоскостями $\alpha$, град')
    ax.set_ylim(0,.35)
    ax.grid(axis='y',alpha=.16)
    ax.set_axisbelow(True)
    ax.set_title('б) Отклонение плоскости орбиты',loc='left',fontsize=13.5,pad=18)
    fig.subplots_adjust(left=.065,right=.985,bottom=.19,top=.87,wspace=.48)
    fig.savefig(BASE/'overview-pointing.pdf',bbox_inches='tight',pad_inches=.05)
    fig.savefig(PREVIEW/'overview-pointing.png',dpi=180,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
    (BASE/'overview-pointing-data.json').write_text(
        json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':
    main()
