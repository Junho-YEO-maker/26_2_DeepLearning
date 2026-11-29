"""발표용 그림 만들기 (denoising_SEM 덱).

    /home/jaehyun/micromamba/envs/deck/bin/python denoising_SEM/ppt_build/make_figures.py
결과: denoising_SEM/ppt_build/figs/
  - panel_{noisy,dncnn,gan,cyclegan,diffusion,clean}.png : results/figures/comparison_high_0000.png 을 칸별로 자른 것
  - data_{clean,low,medium,high}.png : 시험 0000 원본 · 노이즈 3단계 (가운데 128×128)
  - scatter.png : PSNR vs CD 오차 (12점) + 깨끗한 원본으로 잰 CD 오차 기준선
  - edge_high.png : results/figures/edge_profile_high.png 에서 제목을 뺀 것
  - floor.json : 깨끗한 원본 · 노이즈 입력을 그대로 쟀을 때의 CD/LER 오차, GAN-CycleGAN 짝 비교
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SEM = HERE.parent
RES = SEM / 'results'
DATA = SEM / 'data' / 'synthetic_sem_dataset' / 'test'
OUT = HERE / 'figs'
OUT.mkdir(exist_ok=True)
MODELS = ['dncnn', 'gan', 'cyclegan', 'diffusion']
NAMES = {'dncnn': 'DnCNN', 'gan': 'GAN', 'cyclegan': 'CycleGAN', 'diffusion': 'Diffusion'}
COLORS = {'dncnn': '#1F77B4', 'gan': '#FF7F0E', 'cyclegan': '#2CA02C', 'diffusion': '#D62728'}   # 결과 그림과 같은 색
LEVELS = ['low', 'medium', 'high']

# ---------------------------------------------------------------- 1. 비교 그림 칸 자르기
im = np.array(Image.open(RES / 'figures' / 'comparison_high_0000.png').convert('L'))
dark = im < 245                                   # 사진 칸은 흰 바탕이 아니다
cols = dark[150:].mean(axis=0) > 0.9
xs, inside = [], False
for x, c in enumerate(cols):
    if c and not inside:
        start, inside = x, True
    elif not c and inside:
        xs.append((start, x))
        inside = False
if inside:
    xs.append((start, len(cols)))
xs = [p for p in xs if p[1] - p[0] > 200]
if len(xs) == 5:                                  # Noisy 칸은 흰 점이 많아 놓친다 → 간격으로 채움
    step = xs[1][0] - xs[0][0]
    xs.insert(0, (xs[0][0] - step, xs[0][1] - step))
assert len(xs) == 6, xs
rows = dark[:, xs[1][0]:xs[1][1]].mean(axis=1) > 0.9
ys = np.where(rows)[0]
y0, y1 = ys.min(), ys.max() + 1
for name, (a, b) in zip(['noisy', 'dncnn', 'gan', 'cyclegan', 'diffusion', 'clean'], xs):
    Image.fromarray(im[y0:y1, a:b]).save(OUT / f'panel_{name}.png')

# ---------------------------------------------------------------- 2. 데이터 예시
for src, key in [('clean', 'clean'), ('noisy_low', 'low'), ('noisy_medium', 'medium'), ('noisy_high', 'high')]:
    a = np.array(Image.open(DATA / src / '0000.png'))
    Image.fromarray(a[64:192, 64:192]).resize((384, 384), Image.NEAREST).save(OUT / f'data_{key}.png')

# ---------------------------------------------------------------- 3. 측정 자체 오차 (깨끗한 원본 · 노이즈 입력)
spec = importlib.util.spec_from_file_location('metrology', SEM / 'metrics' / 'metrology.py')
met = importlib.util.module_from_spec(spec)
spec.loader.exec_module(met)
gt = json.loads((DATA / 'ground_truth.json').read_text())
floor = {}
for src in ['clean', 'noisy_low', 'noisy_medium', 'noisy_high']:
    cd, ler = [], []
    for g in gt:
        a = np.array(Image.open(DATA / src / g['filename'])).astype(float)
        r = met.MetrologyEvaluator(g).evaluate(a)
        cd.append(r['mean_cd_error'])
        ler.append(r['mean_ler_error'])
    floor[src] = dict(cd=float(np.mean(cd)), cd_median=float(np.median(cd)), cd_max=float(np.max(cd)), ler=float(np.mean(ler)))
res = {lv: json.loads((RES / f'results_{lv}.json').read_text()) for lv in LEVELS}
pair = {}
for lv in LEVELS:
    det = res[lv]['details']
    g_ = np.array([r['cd_error'] for r in det['gan']])
    c_ = np.array([r['cd_error'] for r in det['cyclegan']])
    diff = g_ - c_
    pair[lv] = dict(mean=float(diff.mean()), se=float(diff.std(ddof=1) / np.sqrt(len(diff))),
                    cyc_better=int((diff > 0).sum()), n=len(diff),
                    sd={m: float(np.std([r['cd_error'] for r in det[m]])) for m in MODELS})
floor['pair_gan_minus_cyclegan'] = pair
floor['n_test'] = len(gt)
floor['nominal_cd'] = [min(g['nominal_cd'] for g in gt), max(g['nominal_cd'] for g in gt)]
(OUT / 'floor.json').write_text(json.dumps(floor, indent=2, ensure_ascii=False))
print(json.dumps(floor, indent=1, ensure_ascii=False))

# ---------------------------------------------------------------- 4. 산점도 (덱 글꼴 · 색)
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

fd = Path.home() / '.local/share/fonts/pretendard'
for f in ('Pretendard-Regular.otf', 'Pretendard-Bold.otf'):
    if (fd / f).exists():
        font_manager.fontManager.addfont(str(fd / f))
plt.rcParams.update({'font.family': 'Pretendard', 'axes.edgecolor': '#ADB5BD', 'axes.labelcolor': '#343A40',
                     'xtick.color': '#868E96', 'ytick.color': '#868E96', 'axes.unicode_minus': False})
MARK = {'low': 'o', 'medium': 's', 'high': '^'}
fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=200)
ax.axhline(floor['clean']['cd'], color='#868E96', ls='--', lw=1.2, zorder=1)
ax.text(26.6, floor['clean']['cd'] + 0.008, f"깨끗한 원본을 그대로 재도 {floor['clean']['cd']:.2f}px", color='#495057', fontsize=10.5,
        va='bottom', fontweight='bold')
for lv in LEVELS:
    for m in MODELS:
        s = res[lv]['summary'][m]
        ax.scatter(s['psnr'], s['cd_error'], s=150 if lv == 'high' else 90, marker=MARK[lv], color=COLORS[m],
                   edgecolor='white' if lv != 'high' else '#212529', linewidth=1.2 if lv == 'high' else 0.8,
                   alpha=1 if lv == 'high' else 0.55, zorder=3)
hg, hc = res['high']['summary']['gan'], res['high']['summary']['cyclegan']
ax.annotate('PSNR 1위 GAN', (hg['psnr'], hg['cd_error']), xytext=(35.6, 4.335), fontsize=11, color='#E8590C', fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='#E8590C', lw=1.3))
ax.annotate('CD 1위 CycleGAN', (hc['psnr'], hc['cd_error']), xytext=(32.0, 4.105), fontsize=11, color='#3B5BDB', fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='#3B5BDB', lw=1.3))
ax.set_xlabel('PSNR (dB), 높을수록 보기 좋음', fontsize=12)
ax.set_ylabel('CD 오차 (px), 낮을수록 정확', fontsize=12)
ax.set_xlim(26.5, 40)
ax.set_ylim(4.08, 4.44)
ax.grid(color='#EEF0F3', lw=0.8)
ax.set_axisbelow(True)
for sp in ('top', 'right'):
    ax.spines[sp].set_visible(False)
from matplotlib.lines import Line2D  # noqa: E402
h1 = [Line2D([], [], marker='o', ls='', color=COLORS[m], markersize=9, label=NAMES[m]) for m in MODELS]
h2 = [Line2D([], [], marker=MARK[lv], ls='', color='#ADB5BD', markersize=9, label=f'노이즈 {lv}') for lv in LEVELS]
leg = ax.legend(handles=h1 + h2, ncol=2, fontsize=10, frameon=False, loc='upper center', columnspacing=1.0, handletextpad=0.3)
fig.tight_layout()
fig.savefig(OUT / 'scatter.png')
plt.close(fig)

# ---------------------------------------------------------------- 5. 에지 프로파일 (제목만 잘라냄)
e = Image.open(RES / 'figures' / 'edge_profile_high.png')
w_, h_ = e.size
e.crop((0, int(h_ * 0.075), w_, h_)).save(OUT / 'edge_high.png')
print('saved to', OUT)
