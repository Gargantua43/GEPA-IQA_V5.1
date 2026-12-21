"""Self contained bias plots, including sample counts."""
from common import save
def plot(path,metrics):
    bins=metrics['bins']
    pts=[(int(k),v['bias']) for k,v in bins.items() if v['n']]
    scale=115/max(3,max(abs(y) for _,y in pts))
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="380"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" font-size="14" text-anchor="middle" fill="#173552">',
         '<text x="450" y="26">Mean signed error by true MOS interval</text><path d="M30 165H870" stroke="#677b87" stroke-dasharray="5 4"/>']
    coords=' '.join(f'{60+8.5*x},{165-scale*y}' for x,y in pts)
    svg.append(f'<polyline points="{coords}" fill="none" stroke="#007770" stroke-width="3"/>')
    for x,y in pts:
        u,v=60+8.5*x,165-scale*y
        svg.append(f'<circle cx="{u}" cy="{v}" r="4" fill="#007770"/><text x="{u}" y="{v-9}">{y:+.2f}</text><text x="{u}" y="320">{x}–{x+10}</text><text x="{u}" y="345">n={bins[str(x)]["n"]}</text>')
    save(path,''.join(svg)+'</g></svg>')
