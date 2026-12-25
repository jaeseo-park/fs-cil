"""Draw paired PPL deltas from checked evaluation records using only the standard library."""
from audit_moe import ROOT, verify, read_bundle, S, F, B, G

fore, muted, line, teal, orange = '#162d42', '#506278', '#d3dde6', '#00786b', '#b44711'


def draw(runs):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="414" viewBox="0 0 900 414">',
             '<title>Matched-seed changes in standalone prose and code perplexity</title>',
             '<desc>Both standalone PPL changes must be no more than one percent. Four of five 135M pairs and one of three 350M pairs pass.</desc>',
             '<rect width="900" height="414" fill="#ffffff" rx="12"/>',
             '<g font-family="DejaVu Sans,Arial,sans-serif" fill="#162d42">']
    def label(x, y, body, size=14, color=fore, weight=400, align='start'):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{align}">{body}</text>')
    label(24, 32, 'PPL change by matched seed', 19, weight=700)
    label(876, 32, 'Lower is better    /    dashed line = +1% limit', 14, muted, align='end')
    label(24, 71, 'MODEL', 13, muted, 700)
    label(106, 71, 'SEED', 13, muted, 700)
    for row in range(8):
        y = 106 + 33*row + (16 if row>=5 else 0)
        if row in (0,5):
            label(24, y+5, ('135M' if row==0 else '350M'), 15, weight=700)
        label(120,y+5,row if row<5 else row-5,14,muted,align='middle')
        parts.append(f'<path d="M155 {y} H426 M524 {y} H795" stroke="#e7edf2" stroke-width="1.4"/>')
    parts.append(f'<path d="M24 262 H876" stroke="{line}"/>')
    for col, metric in enumerate(('prose','code')):
        origin = 252 + col*369
        label(origin+60,71,metric.upper()+'   (%)',14,fore,700,'middle')
        for tick in (-1,0,1,2):
            x = origin + tick*70
            color = orange if tick==1 else line
            dash = '5 5' if tick==1 else 'none'
            parts.append(f'<path d="M{x} 83 V371" stroke="{color}" stroke-dasharray="{dash}"/>')
            label(x,393,('+' if tick>0 else '')+str(tick),13,orange if tick==1 else muted,align='middle')
        for row, (base, method) in enumerate(zip(S+B, F+G)):
            v = 100*(runs[method][metric]['val_ppl']/runs[base][metric]['val_ppl'] - 1)
            y = 106 + 33*row + (16 if row>=5 else 0)
            x = round(origin+70*v,2)
            c = teal if v<=1 else orange
            parts.append(f'<path d="M{origin} {y} H{x}" stroke="{c}" stroke-width="3"/>')
            parts.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{c}"/>')
            label(487+369*col,y+5,f'{v:+.2f}',14,c,700,'end')
    parts.append('</g></svg>')
    return '\n'.join(parts)+'\n'


if __name__ == '__main__':
    (ROOT/'paired.svg').write_text(draw(verify(read_bundle(None))), encoding='utf-8')
