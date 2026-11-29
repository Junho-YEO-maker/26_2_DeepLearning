"""발표 pptx: 복원한 SEM 이미지로 치수를 재도 되는가.
디자인은 PCB 덱 v4(../../ppt_build/build_deck_v4.py)와 같다: 흰 바탕, 그림자 카드, 파랑 한 가지 강조, 나빠진 값만 주황,
왼쪽 위 장 이름 + 오른쪽 위 쪽 번호 네모, "주제 - 요점" 제목, 개조식 문장. 모델 색은 결과 그림(results/figures)과 같게 맞췄다.

    /home/jaehyun/micromamba/envs/adlab/bin/python denoising_SEM/ppt_build/make_figures.py   # 그림 · floor.json
    /home/jaehyun/micromamba/envs/deck/bin/python denoising_SEM/ppt_build/build_deck.py [--preview 폴더] [쪽,...]
결과: denoising_SEM/SEM_denoising_presentation.pptx, 미리보기 denoising_SEM/ppt_build/preview/slide-NN.png
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEM = HERE.parent
ROOT = SEM.parent
sys.path.insert(0, str(ROOT / 'ppt_build'))
import deck_lib  # noqa: E402
from pptx.enum.text import PP_ALIGN  # noqa: E402

_fd = Path(os.environ.get('PRETENDARD_DIR', Path.home() / '.local/share/fonts/pretendard'))
deck_lib.FONT = 'Pretendard'
if (_fd / 'Pretendard-Regular.otf').exists():
    deck_lib.PREVIEW_FONTS = (str(_fd / 'Pretendard-Regular.otf'), str(_fd / 'Pretendard-Bold.otf'))

# ---------------------------------------------------------------- 색 (v4와 같음)
ACC = '3B5BDB'
ACC_M = '748FFC'
ACC_T = 'EDF2FF'
INK = '212529'
BODY = '343A40'
MUTED = '868E96'
LINE = 'E9ECEF'
GRAY_F = 'F1F3F5'
GRAYS = 'ADB5BD'
BAD = 'E8590C'
BAD_T = 'FFF4E6'
WHITE = 'FFFFFF'
for k_, v_ in dict(INK=INK, MUTED=MUTED, LINE=LINE, COPPER='495057', COPPER_T=BAD_T, GREEN=ACC, GREEN_M=ACC_M, TINT=ACC_T,
                   GRAY_T=GRAY_F, GRAY_L=GRAYS, GRID='EEF0F3').items():
    setattr(deck_lib, k_, v_)
deck_lib.TITLE_Y, deck_lib.TITLE_H = 0.72, 0.75
deck_lib.PAGE_NUM = None
from deck_lib import Deck, Para  # noqa: E402

X0, XW = 0.55, 12.23
CY, CH = 1.85, 5.0
FIGS = HERE / 'figs'
OUT = SEM / 'SEM_denoising_presentation.pptx'
MODELS = ['dncnn', 'gan', 'cyclegan', 'diffusion']
NAME = {'dncnn': 'DnCNN', 'gan': 'GAN', 'cyclegan': 'CycleGAN', 'diffusion': 'Diffusion'}
MC = {'dncnn': '1F77B4', 'gan': 'FF7F0E', 'cyclegan': '2CA02C', 'diffusion': 'D62728'}
LEVELS = ['low', 'medium', 'high']
R = {lv: json.loads((SEM / 'results' / f'results_{lv}.json').read_text())['summary'] for lv in LEVELS}
FL = json.loads((FIGS / 'floor.json').read_text())
PAIR = FL['pair_gan_minus_cyclegan']
NTEST = FL['n_test']


def v(lv, m, k):
    return R[lv][m][k]


def _badge(self, num, label):
    self.text(X0, 0.3, 8, 0.3, label, size=11, color=ACC, bold=True, anchor='m')
    self.box(12.43, 0.29, 0.32, 0.32, str(self.number), fill=ACC, size=10, color=WHITE, bold=True, radius=0.07, margin=(0, 0))


_table = deck_lib.Slide.table


def _plain_table(self, *a, **k):
    k.setdefault('header_fill', WHITE)
    k.setdefault('header_color', INK)
    k.setdefault('header_line', INK)
    return _table(self, *a, **k)


deck_lib.Slide.badge = _badge
deck_lib.Slide.table = _plain_table

d = Deck()
SECTION = ['']


def new(title, notes=None, size=26):
    return d.new(title, SECTION[0], None, notes=notes, title_size=size)


def section(name, label):
    d.section(name)
    SECTION[0] = label


def card(s, x, y, w, h):
    s.box(x, y, w, h, '', fill=WHITE, radius=0.14, shadow=True)


def ctitle(s, x, y, w, text, sub=None, color=INK, size=14):
    s.text(x, y, w, 0.32, text, size=size, color=color, bold=True, anchor='m')
    if sub:
        s.text(x, y + 0.34, w, 0.3, sub, size=11, color=MUTED, anchor='m')
        return y + 0.72
    return y + 0.45


def item(s, x, y, w, n, head, body=None, nsize=18, hsize=15, bsize=12.5, gap=0.4, bh=0.7):
    s.text(x, y - 0.03, 0.45, 0.42, str(n), size=nsize, color=ACC, bold=True)
    s.text(x + 0.45, y, w - 0.45, 0.36, head, size=hsize, color=INK, bold=True, anchor='m')
    if body:
        s.text(x + 0.45, y + gap, w - 0.45, bh, body, size=bsize, color=BODY)
    return gap + (bh if body else 0)


def items(s, x, y, w, lst, step=None, **kw):
    for n, h, b in lst:
        used = item(s, x, y, w, n, h, b, **kw)
        y += (step if step else used + 0.12)
    return y


def stat(s, x, y, w, label, value, color=INK, vsize=28, lsize=12, sub=None):
    s.text(x, y, w, 0.3, label, size=lsize, color=INK, bold=True)
    s.text(x, y + 0.32, w, 0.6, value, size=vsize, color=color, bold=True)
    if sub:
        s.text(x, y + 0.32 + vsize / 72 * 1.35, w, 0.5, sub, size=11, color=MUTED)


def vline(s, x, y1, y2):
    s.line(x, y1, x, y2, color=LINE, width=1, arrow=False)


def hline(s, x1, x2, y):
    s.line(x1, y, x2, y, color=LINE, width=1, arrow=False)


def arrow(s, x1, y1, x2, y2):
    s.line(x1, y1, x2, y2, color=MUTED, width=1.5)


def bullets(s, x, y, w, h, lst, size=13, after=8, color=BODY):
    s.text(x, y, w, h, [Para(t, size, color, bullet=True, after=after) for t in lst])


def dot(s, x, y, m, size=0.16):
    s.box(x, y, size, size, '', fill=MC[m], radius=0.04)


def hbars(s, x, y, w, rows, vmin, vmax, fmt, label_w=1.35, row_h=0.62, bar_h=0.36, ticks=None, ref=None, tfmt='{:g}'):
    """손으로 그린 가로 막대. rows = [(모델, 값, 순위 글자)]. vmin부터 그린다 (축 시작을 글로 밝힌다)."""
    bw = w - label_w - 1.0
    x1 = x + label_w

    def px(val):
        return x1 + bw * (val - vmin) / (vmax - vmin)
    top = y
    for i, (m, val, rank) in enumerate(rows):
        yy = y + i * row_h
        dot(s, x, yy + (bar_h - 0.16) / 2 + 0.02, m)
        s.text(x + 0.25, yy, label_w - 0.25, bar_h + 0.04, NAME[m], size=13, color=INK, bold=True, anchor='m')
        s.box(x1, yy, max(0.02, px(val) - x1), bar_h, '', fill=MC[m], radius=0)
        s.text(px(val) + 0.08, yy, 0.95, bar_h + 0.04, fmt.format(val), size=13, color=INK, bold=True, anchor='m')
        if rank:
            s.text(x - 0.02, yy + bar_h, label_w, 0.22, rank, size=9.5, color=MUTED)
    bottom = y + len(rows) * row_h - 0.1
    s.line(x1, top - 0.08, x1, bottom, color=GRAYS, width=1, arrow=False)
    for t in (ticks or []):
        s.text(px(t) - 0.4, bottom + 0.02, 0.8, 0.25, tfmt.format(t), size=10, color=MUTED, align='c')
    if ref:
        val, label = ref
        s.line(px(val), top - 0.12, px(val), bottom, color='495057', width=1.25, arrow=False, dash=True)
        s.text(px(val) - 1.6, top - 0.42, 3.2, 0.28, label, size=10.5, color='495057', bold=True, align='c')
    return bottom


def fit_image(s, path, x, y, w, h, pad=0.0):
    from PIL import Image
    with Image.open(path) as im:
        iw, ih = im.size
    ww = min(w - 2 * pad, (h - 2 * pad) * iw / ih)
    s.image(path, x + (w - ww) / 2, y + (h - ww * ih / iw) / 2, w=ww)


hi = {m: R['high'][m] for m in MODELS}
cd_lo, cd_hi = min(x['cd_error'] for x in hi.values()), max(x['cd_error'] for x in hi.values())

# ================================================================ 표지 · 목차
d.section('표지')
s = d.new('복원한 SEM 이미지로\n치수를 재도 되는가', title_size=44,
          notes='안녕하십니까. 복원한 SEM 이미지로 치수를 재도 되는가를 주제로 발표하겠습니다. '
                '딥러닝으로 노이즈를 지운 SEM 이미지가 보기에는 깨끗해도, 그 이미지로 선 폭과 거칠기를 재도 되는지는 따로 확인해야 합니다. '
                '저희는 디노이징 모델 네 가지를 같은 조건에서 학습하고, 이미지 품질 순위와 측정 정확도 순위를 비교했습니다.')
t = d.slides[-1].pslide.shapes.title
t.top, t.height = int(2.05 * 914400), int(1.7 * 914400)
for p in t.text_frame.paragraphs:
    p.alignment = PP_ALIGN.CENTER
s.ops[0] = ('text', 0.6, 2.05, 12.13, 1.7, [Para(pp.text, 44, INK, True, align='c', after=0) for pp in s.ops[0][5]]) + s.ops[0][6:]
s.text(X0, 0.3, 6, 0.45, '2026-2 딥러닝\n팀 프로젝트', size=10, color=ACC, bold=True)
s.box(12.43, 0.29, 0.32, 0.32, '', fill=ACC, radius=0.07)
s.text(1.5, 3.95, 10.33, 0.4, '딥러닝 디노이징 4종: 이미지 품질 순위와 계측 정확도 순위는 같은가', size=16, color=MUTED, align='c')
s.box(3.42, 4.6, 6.5, 0.42, 'CD-SEM · 합성 라인 패턴   |   DnCNN · GAN · CycleGAN · Diffusion', fill=ACC, size=13, color=WHITE,
      bold=True, radius=0.21)

section('목차', '목차')
s = new('목차', notes='순서는 이렇습니다. 먼저 CD-SEM 계측에서 노이즈가 왜 문제인지와 저희가 풀 문제를 말씀드리고, '
                    '데이터와 모델, 평가 방법을 설명한 뒤 결과를 보여 드리겠습니다. 마지막으로 의의와 한계를 정리하겠습니다.')
parts = [('문제 정의', ['CD-SEM과 노이즈', '풀 문제와 가설']),
         ('방법론', ['합성 SEM 데이터', '모델 4종', '평가: 품질 vs 측정']),
         ('결과', ['디노이징 비교', '전체 결과', 'PSNR vs CD 오차', '순위가 뒤집힌 high', '에지 프로파일', '해석할 때 주의']),
         ('정리', ['의의', '한계 · 다음 실험'])]
cw = (XW - 3 * 0.2) / 4
for i, (h, subs) in enumerate(parts):
    x = X0 + i * (cw + 0.2)
    card(s, x, CY, cw, 3.9)
    s.text(x + 0.3, CY + 0.3, 1, 0.5, str(i + 1), size=26, color=ACC, bold=True)
    s.text(x + 0.3, CY + 0.95, cw - 0.5, 0.5, h, size=17, color=INK, bold=True)
    bullets(s, x + 0.3, CY + 1.6, cw - 0.5, 2.2, subs, size=13, after=6)

# ================================================================ 1. 문제 정의
section('1. 문제 정의', '1  문제 정의')
s = new('배경 - CD-SEM은 노이즈 때문에 선 폭과 거칠기를 정확히 재기 어렵다', size=24,
        notes='반도체 공정에서는 CD-SEM으로 회로 선의 폭, 즉 CD와 선 가장자리가 얼마나 들쭉날쭉한지, 즉 LER을 잽니다. 공정이 제대로 됐는지 판단하는 기준값입니다. '
              '그런데 SEM 이미지에는 노이즈가 많아서, 가장자리 위치가 행마다 흔들리고 CD와 LER 값이 틀어집니다. '
              '노이즈를 줄이려고 오래 스캔하면 측정 시간이 늘고, 전자빔 때문에 레지스트 같은 시료가 손상됩니다. '
              '그래서 짧게 찍고 딥러닝으로 복원하는 방법이 나왔는데, 딥러닝 복원은 선명해 보이는 대신 없던 가장자리를 지어낼 수 있어서 측정값이 틀어질 수 있습니다. '
              '합성 데이터로 학습하면 측정값이 편향된다는 지적도 있습니다.')
card(s, X0, CY, 5.6, CH)
y = ctitle(s, X0 + 0.3, CY + 0.25, 5.0, '같은 라인 패턴, 노이즈만 다르다', '합성 SEM 시험 사진 0번, 가운데 128×128 확대')
for i, (k, lab) in enumerate([('clean', '오래 스캔 (깨끗함)'), ('high', '짧게 스캔 (노이즈 high)')]):
    x = X0 + 0.3 + i * 2.55
    s.image(FIGS / f'data_{k}.png', x, y + 0.1, w=2.45)
    s.text(x, y + 2.6, 2.45, 0.3, lab, size=11.5, color=BODY, bold=True, align='c')
hline(s, X0 + 0.3, X0 + 5.3, CY + 3.85)
stat(s, X0 + 0.3, CY + 4.0, 2.4, 'CD (선 폭)', '두 가장자리 사이', vsize=17)
vline(s, X0 + 2.75, CY + 4.05, CY + 4.75)
stat(s, X0 + 2.95, CY + 4.0, 2.4, 'LER (가장자리 거칠기)', '흔들림의 3σ', vsize=17)
c2 = X0 + 5.8
card(s, c2, CY, XW - 5.8, CH)
items(s, c2 + 0.35, CY + 0.4, XW - 6.5, [
    (1, 'CD-SEM: 선 폭 · 거칠기를 잰다', '전자빔으로 회로 선을 찍어 CD · LER 측정 → 공정 관리의 기준값'),
    (2, '노이즈가 측정을 흔든다', '가장자리 위치가 행마다 흔들림 → CD · LER 값이 틀어짐'),
    (3, '오래 스캔하면 깨끗하지만', '측정 시간 증가, 전자빔에 시료 손상 (레지스트 수축 등)'),
    (4, '딥러닝 복원은 빠르지만 위험하다', '선명해 보이는 대신 가장자리를 지어낼 수 있음 → 측정값 왜곡. 합성 데이터로 학습하면 측정값이 편향된다는 지적도')],
    step=1.12)

s = new('문제 정의 - 보기 좋은 복원이 측정에도 쓸 수 있는 복원인가', size=25,
        notes='그래서 저희가 던진 질문은, 복원한 SEM 이미지로 치수를 재도 되는가입니다. '
              '디노이징 모델은 보통 PSNR이나 SSIM 같은 이미지 품질로 평가합니다. 그런데 계측에 필요한 건 이미지가 예쁜지가 아니라 측정값이 맞는지입니다. '
              '저희 가설은 이미지 품질 순위와 측정 정확도 순위가 다르다는 것입니다. 이게 맞다면 보기 좋은 복원과 측정에 쓸 수 있는 복원은 다르다는 분명한 결론이 나옵니다.')
card(s, X0, CY, 5.3, CH)
y = ctitle(s, X0 + 0.3, CY + 0.25, 4.7, '문제 설정', color=ACC, size=16)
for i, (h, b) in enumerate([('주어진 것', '짧게 찍은 노이즈 SEM 이미지 + 정답 치수를 정확히 아는 합성 데이터'),
                            ('할 일', '디노이징 모델 4종으로 복원한 뒤 CD · LER을 잰다'),
                            ('비교', '이미지 품질(PSNR · SSIM) 순위 vs 측정 정확도(CD 오차) 순위'),
                            ('조건', '노이즈 3단계 low · medium · high, 단계마다 따로 학습')]):
    yy = y + 0.1 + i * 1.02
    s.text(X0 + 0.3, yy, 4.7, 0.3, h, size=12, color=MUTED, bold=True)
    s.text(X0 + 0.3, yy + 0.32, 4.7, 0.62, b, size=14, color=INK)
c2 = X0 + 5.5
card(s, c2, CY, XW - 5.5, CH)
s.text(c2 + 0.4, CY + 0.4, XW - 6.3, 0.3, '질문', size=12, color=MUTED, bold=True)
s.text(c2 + 0.4, CY + 0.75, XW - 6.3, 0.6, '복원한 SEM 이미지로 치수를 재도 되는가?', size=22, color=INK, bold=True)
hline(s, c2 + 0.4, c2 + XW - 5.9, CY + 1.65)
s.text(c2 + 0.4, CY + 1.85, XW - 6.3, 0.3, '가설', size=12, color=MUTED, bold=True)
s.text(c2 + 0.4, CY + 2.2, XW - 6.3, 0.9, '이미지 품질 순위와 측정 정확도 순위는 다르다', size=19, color=ACC, bold=True)
s.text(c2 + 0.4, CY + 2.75, XW - 6.3, 0.9, '복원은 화소를 평균적으로 맞추도록 배우지만, 측정은 가장자리 몇 화소의 위치에 달려 있다. '
       '선명하게 만드는 모델은 가장자리를 지어내거나 지울 수 있다', size=13, color=BODY)
s.box(c2 + 0.4, CY + 3.85, XW - 6.3, 0.75, '맞다면 →  보기 좋은 복원 ≠ 측정에 쓸 수 있는 복원', fill=ACC_T, size=16, color=ACC,
      bold=True, radius=0.12, align='l', margin=(0.3, 0.05))

# ================================================================ 2. 방법론
section('2. 방법론', '2  방법론')
s = new('데이터 - 정답 치수를 정확히 아는 합성 SEM 라인 패턴',
        notes='실제 SEM 사진은 정답 치수를 정확히 알 수 없어서, 정답을 아는 합성 데이터를 만들었습니다. '
              '256 곱하기 256 크기에 세로 선을 3개에서 7개 그리고, 선 폭은 15에서 25화소, 가장자리 거칠기는 0.5에서 2.5화소로 사진마다 무작위로 정합니다. '
              'SEM처럼 가장자리가 밝게 빛나는 효과와 흐린 경계도 넣었습니다. 노이즈는 전자 수가 적을 때 생기는 포아송 노이즈, 가우시안 노이즈, 행마다 생기는 스캔 줄무늬를 섞었고, '
              '세 단계로 세기를 바꿨습니다. 사진은 학습 140장, 검증 30장, 시험 30장입니다.')
card(s, X0, CY, 6.2, CH)
y = ctitle(s, X0 + 0.3, CY + 0.25, 5.6, '같은 사진의 노이즈 3단계', '시험 0번, 가운데 128×128 확대')
for i, (k, lab) in enumerate([('clean', '깨끗함 (정답)'), ('low', 'low'), ('medium', 'medium'), ('high', 'high')]):
    x = X0 + 0.3 + i * 1.42
    s.image(FIGS / f'data_{k}.png', x, y + 0.1, w=1.32)
    s.text(x, y + 1.47, 1.32, 0.3, lab, size=11.5, color=ACC if k == 'clean' else BODY, bold=True, align='c')
s.table(X0 + 0.3, y + 1.95, [1.3, 1.45, 1.45, 1.4], [
    ['노이즈', '포아송 배율', '가우시안 σ', '스캔 줄 σ'],
    ['low', '0.8', '8', '2'], ['medium', '0.5', '15', '4'], ['high', '0.3', '25', '6']], size=12, row_h=0.38)
s.text(X0 + 0.3, CY + 4.55, 5.6, 0.3, '포아송 배율이 작을수록 전자 수가 적다 (= 짧게 스캔). 밝기 0–255 기준', size=10.5, color=MUTED)
c2 = X0 + 6.4
card(s, c2, CY, XW - 6.4, CH)
y = ctitle(s, c2 + 0.3, CY + 0.25, 5.2, '만드는 방법', '사진마다 값을 무작위로 정하고, 정답 가장자리 위치를 저장')
s.table(c2 + 0.3, y + 0.05, [1.75, 3.45], [
    ['항목', '값'],
    ['사진', '256×256 흑백, 세로 선 3–7개'],
    ['선 폭 CD', '15–25 px'],
    ['피치', 'CD의 2.0–3.5배'],
    ['가장자리 거칠기', 'LER 0.5–2.5 px, 상관 길이 20 px'],
    ['SEM 모양', '가장자리가 밝게 빛남 + 흐린 경계'],
    ['노이즈', '포아송 + 가우시안 + 행별 스캔 줄'],
    ['장수', '학습 140 · 검증 30 · 시험 30']], size=12, row_h=0.43, align=['l', 'l'])

s = new('모델 4종 - 성질이 정반대로 갈릴 것으로 예상했다',
        notes='비교한 모델은 네 가지입니다. DnCNN은 노이즈를 예측해서 빼는 모델로, MSE로 학습하기 때문에 평균을 내는 성질이 있습니다. 그래서 흐릿하지만 편향은 적을 것으로 예상했습니다. '
              'GAN은 pix2pix 방식으로 U-Net 생성기와 판별기를 씁니다. CycleGAN은 노이즈와 깨끗한 사진 사이를 오가는 생성기 두 개로, 짝 없이도 학습할 수 있습니다. '
              'Diffusion은 노이즈 사진을 조건으로 깨끗한 사진을 단계적으로 만들어 냅니다. '
              'GAN 계열과 Diffusion은 선명하지만, 거칠기를 지어내거나 지울 것으로 예상했습니다. 노이즈 단계마다 네 모델을 따로 학습해서 모두 12개 모델입니다.')
cols = [('dncnn', 'DnCNN', '잔차 블록 8개 · 노이즈를 예측해 뺌', 'MSE (짝 지은 사진)', '평균을 내는 성질', '흐릿하지만 편향은 적을 것', False),
        ('gan', 'GAN (pix2pix)', 'U-Net 생성기 + PatchGAN 판별기', '적대 손실 + 100 × L1 (짝)', '선명하게 만든다', '거칠기를 지어낼 수 있음', True),
        ('cyclegan', 'CycleGAN', 'ResNet 블록 6개 생성기 2개 (노이즈 ↔ 깨끗)', '적대 + 순환 일관성 ×10 + 동일성 ×5 (짝 없이)', '쌍 없이도 학습 가능', '선명하지만 거칠기 왜곡 가능', True),
        ('diffusion', 'Diffusion', '조건부 DDPM (U-Net, 500단계), 샘플 5개 평균', '더한 노이즈 예측 MSE, 노이즈 사진이 조건', '단계적으로 새로 그린다', '거칠기를 지어내거나 지울 것', True)]
cw = (XW - 3 * 0.2) / 4
for i, (m, h, arch, loss, prop, exp, risky) in enumerate(cols):
    x = X0 + i * (cw + 0.2)
    card(s, x, CY, cw, 4.15)
    s.box(x, CY + 0.25, 0.09, 0.45, '', fill=MC[m], radius=0)
    s.text(x + 0.3, CY + 0.25, cw - 0.5, 0.45, h, size=17, color=INK, bold=True, anchor='m')
    s.text(x + 0.3, CY + 0.85, cw - 0.5, 0.3, '구조', size=11, color=MUTED, bold=True)
    s.text(x + 0.3, CY + 1.13, cw - 0.5, 0.65, arch, size=12.5, color=BODY)
    s.text(x + 0.3, CY + 1.85, cw - 0.5, 0.3, '학습', size=11, color=MUTED, bold=True)
    s.text(x + 0.3, CY + 2.13, cw - 0.5, 0.65, loss, size=12.5, color=BODY)
    hline(s, x + 0.3, x + cw - 0.3, CY + 2.9)
    s.text(x + 0.3, CY + 3.0, cw - 0.5, 0.3, '예상', size=11, color=BAD if risky else ACC, bold=True)
    s.text(x + 0.3, CY + 3.28, cw - 0.5, 0.75, f'{prop}\n**{exp}**', size=13, color=INK)
s.box(X0, CY + 4.35, XW, 0.65, '노이즈 단계마다 4종을 따로 학습 → 12개 모델.  Adam(DnCNN · GAN · CycleGAN) / AdamW(Diffusion), 학습률 1e-4, 배치 8',
      fill=ACC_T, size=14, color=ACC, bold=True, radius=0.14, align='l', margin=(0.3, 0.05))

s = new('평가 - 같은 복원 사진에서 이미지 품질과 측정 정확도를 따로 잰다', size=24,
        notes='평가는 같은 복원 사진 하나에서 두 가지를 잽니다. 하나는 이미지 품질로, 정답인 깨끗한 사진과 비교한 PSNR과 SSIM입니다. '
              '다른 하나는 측정 정확도입니다. 복원 사진에서 행마다 가장자리 위치를 찾습니다. 정답 가장자리 근처 앞뒤 15화소 안에서 밝기가 최솟값과 최댓값의 중간을 지나는 지점을 화소보다 세밀하게 찾습니다. '
              '왼쪽과 오른쪽 가장자리 사이 거리를 평균하면 CD, 추세를 뺀 가장자리 흔들림의 3시그마가 LER입니다. 이것을 정답과 비교한 절대 오차를 화소 단위로 냅니다. '
              '그리고 노이즈 단계마다 PSNR 순위와 CD 오차 순위가 같은지 봅니다.')
card(s, X0, CY, 4.0, CH)
y = ctitle(s, X0 + 0.3, CY + 0.25, 3.4, '이미지 품질', '정답(깨끗한 사진)과 화소 비교', color=ACC, size=16)
for i, (h, b) in enumerate([('PSNR (dB)', '화소 오차가 작을수록 높다\n높을수록 좋음'), ('SSIM', '밝기 · 대비 · 구조가 닮은 정도\n1에 가까울수록 좋음')]):
    yy = y + 0.15 + i * 1.45
    s.text(X0 + 0.3, yy, 3.4, 0.4, h, size=16, color=INK, bold=True)
    s.text(X0 + 0.3, yy + 0.45, 3.4, 0.8, b, size=13, color=BODY)
s.text(X0 + 0.3, CY + 4.2, 3.4, 0.6, '"보기 좋은가"를 잰다. 가장자리 몇 화소가 틀려도 점수는 거의 안 변한다', size=11, color=MUTED)
c2 = X0 + 4.2
card(s, c2, CY, XW - 4.2, CH)
y = ctitle(s, c2 + 0.3, CY + 0.25, 7.4, '측정 정확도', '정답 가장자리 위치를 아는 합성 데이터라 가능', color=ACC, size=16)
steps = [('복원 사진', '256×256'), ('가장자리 찾기', '행마다 밝기 50% 지점\n(정답 ±15 px 안)'),
         ('CD · LER 계산', 'CD = 오른쪽 − 왼쪽\nLER = 흔들림의 3σ'), ('정답과 비교', '절대 오차 (px)\n선 · 사진 평균')]
sw = (XW - 4.2 - 0.6 - 3 * 0.3) / 4
for i, (h, b) in enumerate(steps):
    x = c2 + 0.3 + i * (sw + 0.3)
    s.box(x, y + 0.15, sw, 0.5, h, fill=ACC_T if i in (1, 2) else GRAY_F, size=13, color=INK, bold=True, radius=0.08)
    s.text(x, y + 0.75, sw, 0.9, b, size=11.5, color=BODY, align='c')
    if i < 3:
        arrow(s, x + sw + 0.03, y + 0.4, x + sw + 0.27, y + 0.4)
hline(s, c2 + 0.3, c2 + XW - 4.5, y + 1.85)
s.text(c2 + 0.3, y + 2.0, 7.4, 0.3, '가설 검증', size=12, color=MUTED, bold=True)
bullets(s, c2 + 0.3, y + 2.35, 7.6, 1.2, ['노이즈 단계마다 PSNR 순위와 CD 오차 순위를 비교',
                                         '순위가 다르면 → "보기 좋은 복원 ≠ 측정에 쓸 수 있는 복원"',
                                         f'시험 {NTEST}장 × 모델 4종 × 노이즈 3단계'], size=13, after=6)

# ================================================================ 3. 결과
section('3. 결과', '3  결과')
s = new('디노이징 비교 - GAN · CycleGAN이 깨끗한 원본과 가장 비슷해 보인다', size=24,
        notes='high 노이즈에서 네 모델이 복원한 사진입니다. 맨 왼쪽이 노이즈 입력, 맨 오른쪽이 정답인 깨끗한 원본입니다. '
              'DnCNN은 노이즈는 줄었지만 흐릿하고 선 가장자리가 뭉개졌습니다. GAN과 CycleGAN은 깨끗하고 선명해서 원본과 거의 비슷하게 보입니다. '
              'Diffusion은 그 중간으로, 노이즈가 조금 남아 있습니다. 눈으로 보면 GAN과 CycleGAN이 가장 좋아 보입니다.')
card(s, X0, CY, XW, 2.75)
pw, gap = 1.83, (XW - 0.5 - 6 * 1.83) / 5
for i, (k, lab) in enumerate([('noisy', '노이즈 입력'), ('dncnn', 'DnCNN'), ('gan', 'GAN'), ('cyclegan', 'CycleGAN'),
                              ('diffusion', 'Diffusion'), ('clean', '깨끗한 원본 (정답)')]):
    x = X0 + 0.25 + i * (pw + gap)
    s.text(x, CY + 0.15, pw, 0.35, lab, size=13, color=ACC if k == 'clean' else INK, bold=True, align='c', anchor='m')
    s.image(FIGS / f'panel_{k}.png', x, CY + 0.55, w=pw)
    if k in MC:
        s.box(x, CY + 0.55 + pw + 0.06, pw, 0.06, '', fill=MC[k], radius=0)
s.text(X0, CY + 2.8, XW, 0.3, '노이즈 high, 시험 사진 0번 (256×256 전체)', size=10.5, color=MUTED)
obs = [('dncnn', 'DnCNN', '노이즈는 줄었지만 흐릿하다', '선 가장자리가 뭉개짐'),
       ('gan', 'GAN · CycleGAN', '깨끗하고 선명하다', '깨끗한 원본과 거의 비슷하게 보임'),
       ('diffusion', 'Diffusion', '중간 정도', '선명하지만 노이즈가 약간 남음')]
cw = (XW - 2 * 0.2) / 3
for i, (m, h, head, body) in enumerate(obs):
    x = X0 + i * (cw + 0.2)
    card(s, x, CY + 3.15, cw, 1.85)
    dot(s, x + 0.3, CY + 3.5, m, 0.18)
    if m == 'gan':
        dot(s, x + 0.52, CY + 3.5, 'cyclegan', 0.18)
    s.text(x + (0.8 if m == 'gan' else 0.58), CY + 3.39, cw - 1.0, 0.4, h, size=14, color=INK, bold=True, anchor='m')
    s.text(x + 0.3, CY + 3.9, cw - 0.6, 0.4, head, size=15, color=ACC if m == 'gan' else INK, bold=True)
    s.text(x + 0.3, CY + 4.35, cw - 0.6, 0.5, body, size=12.5, color=BODY)

s = new('전체 결과 - 노이즈 3단계 × 모델 4종',
        notes='전체 결과입니다. 이미지 품질인 PSNR과 SSIM은 세 단계 모두 GAN과 CycleGAN이 가장 높고, Diffusion, DnCNN 순입니다. '
              'CD 오차도 대체로 비슷한 순서로, 모든 단계에서 DnCNN이 가장 크고 GAN이나 CycleGAN이 가장 작습니다. '
              '다만 high 노이즈에서는 PSNR 1위는 GAN인데 CD 오차 1위는 CycleGAN으로 순위가 갈렸습니다. 이 부분을 다음 장에서 자세히 보겠습니다. '
              '표 아래 두 줄은 복원하지 않은 사진을 그대로 잰 값입니다. 이건 뒤의 해석 주의 장에서 다시 말씀드리겠습니다.')
card(s, X0, CY, XW, CH)
cols_w = [2.25] + [1.05] * 9
rows = [['', 'PSNR', 'SSIM', 'CD 오차', 'PSNR', 'SSIM', 'CD 오차', 'PSNR', 'SSIM', 'CD 오차']]
colors = [[None] * 10]
best = {}
for lv in LEVELS:
    best[(lv, 'psnr')] = max(MODELS, key=lambda m: v(lv, m, 'psnr'))
    best[(lv, 'ssim')] = max(MODELS, key=lambda m: v(lv, m, 'ssim'))
    best[(lv, 'cd_error')] = min(MODELS, key=lambda m: v(lv, m, 'cd_error'))
for m in MODELS:
    row, col = [NAME[m]], [None]
    for lv in LEVELS:
        for k, f in (('psnr', '{:.1f}'), ('ssim', '{:.3f}'), ('cd_error', '{:.3f}')):
            b = best[(lv, k)] == m
            row.append(('**' + f.format(v(lv, m, k)) + '**') if b else f.format(v(lv, m, k)))
            col.append(ACC if b else None)
    rows.append(row)
    colors.append(col)
rows.append(['노이즈 입력 그대로', '–', '–', f"{FL['noisy_low']['cd']:.3f}", '–', '–', f"{FL['noisy_medium']['cd']:.3f}", '–', '–',
             f"{FL['noisy_high']['cd']:.3f}"])
rows.append(['깨끗한 원본 그대로'] + ['–', '–', f"{FL['clean']['cd']:.3f}"] * 3)
colors += [[MUTED] * 10, [MUTED] * 10]
tx = X0 + 0.35
for i, lv in enumerate(LEVELS):
    gx = tx + cols_w[0] + i * 3 * 1.05
    s.text(gx, CY + 0.25, 3 * 1.05, 0.32, f'노이즈 {lv}', size=13, color=ACC if lv == 'high' else INK, bold=True, align='c', anchor='m')
    s.line(gx + 0.1, CY + 0.6, gx + 3 * 1.05 - 0.1, CY + 0.6, color=ACC if lv == 'high' else GRAYS, width=1.5, arrow=False)
s.table(tx, CY + 0.7, cols_w, rows, size=13, row_h=0.44, colors=colors)
s.text(tx, CY + 3.95, 11.5, 0.3, f'시험 {NTEST}장 평균. CD 오차 단위 px (선 폭 15–25 px). 파랑 굵게 = 그 단계 1위. 아래 두 줄은 복원 없이 그대로 잰 값',
       size=10.5, color=MUTED)
s.box(tx, CY + 4.3, 11.5, 0.5, f"high에서만 순위가 갈림:  PSNR 1위 GAN ({v('high', 'gan', 'psnr'):.1f} dB)  ≠  CD 오차 1위 CycleGAN "
      f"({v('high', 'cyclegan', 'cd_error'):.3f} px)", fill=ACC_T, size=14, color=ACC, bold=True, radius=0.12, align='l', margin=(0.3, 0.03))

s = new('핵심 그래프 - PSNR이 가장 높다고 CD 오차가 가장 낮지는 않다', size=25,
        notes='이 발표의 핵심 그래프입니다. 가로축이 PSNR, 세로축이 CD 오차이고, 오른쪽 아래로 갈수록 보기도 좋고 측정도 정확한 이상적인 모델입니다. '
              '색은 모델, 모양은 노이즈 단계입니다. high 노이즈인 삼각형을 보면, GAN인 주황이 PSNR 1위지만 CD 오차는 초록인 CycleGAN이 1위입니다. 가설대로 순위가 갈렸습니다. '
              'DnCNN 파랑은 언제나 왼쪽 위, 즉 PSNR도 낮고 CD 오차도 큽니다. '
              '다만 전체로 보면 PSNR이 높을수록 CD 오차가 낮은 경향이 있고, low와 medium에서는 PSNR 1위와 CD 1위가 같았습니다. 점선은 깨끗한 원본을 그대로 쟀을 때의 오차입니다.')
card(s, X0, CY, 7.75, CH)
fit_image(s, FIGS / 'scatter.png', X0 + 0.15, CY + 0.15, 7.45, CH - 0.3)
c2 = X0 + 7.95
card(s, c2, CY, XW - 7.95, CH)
y = ctitle(s, c2 + 0.3, CY + 0.25, 3.7, '읽는 법', '오른쪽 아래 = PSNR 높고 CD 오차 낮음 (이상적)')
items(s, c2 + 0.3, y + 0.1, 3.75, [
    (1, 'high (삼각형): 순위가 갈림', f"PSNR 1위 GAN, CD 1위 CycleGAN\n→ 가설 성립"),
    (2, 'DnCNN은 항상 왼쪽 위', 'PSNR 낮고 CD 오차 큼 (세 단계 모두)'),
    (3, '전체 경향은 같은 방향', 'PSNR이 높을수록 CD 오차 낮음\nlow · medium은 1위가 같음')],
    step=1.3, nsize=16, hsize=13.5, bsize=12, gap=0.36, bh=0.8)

s = new('high 노이즈 - 이미지 품질 순위와 측정 순위가 뒤집혔다',
        notes='high 노이즈만 따로 보겠습니다. 왼쪽 PSNR은 GAN, CycleGAN, Diffusion, DnCNN 순이고, GAN과 CycleGAN이 다른 둘보다 크게 앞섭니다. '
              '오른쪽 CD 오차는 CycleGAN이 가장 작고, GAN, Diffusion, DnCNN 순입니다. 1위와 2위가 뒤집혔습니다. '
              'GAN이 더 선명해 보이지만, 치수 측정은 CycleGAN이 더 정확했습니다. '
              '오른쪽 막대는 4.0부터 그렸습니다. 차이는 0.3화소 안쪽으로 작습니다.')
cw = (XW - 0.2) / 2
order_p = sorted(MODELS, key=lambda m: -hi[m]['psnr'])
order_c = sorted(MODELS, key=lambda m: hi[m]['cd_error'])
card(s, X0, CY, cw, 3.95)
y = ctitle(s, X0 + 0.3, CY + 0.25, cw - 0.6, '이미지 품질 PSNR (dB)', '높을수록 보기 좋음, 축은 0부터')
hbars(s, X0 + 0.35, y + 0.2, cw - 0.6, [(m, hi[m]['psnr'], f'{i + 1}위') for i, m in enumerate(order_p)], 0, 40, '{:.1f}',
      ticks=[0, 10, 20, 30, 40])
c2 = X0 + cw + 0.2
card(s, c2, CY, cw, 3.95)
y = ctitle(s, c2 + 0.3, CY + 0.25, cw - 0.6, '측정 정확도 CD 오차 (px)', '낮을수록 정확, 축은 4.0부터 (차이가 작아 확대)')
hbars(s, c2 + 0.35, y + 0.2, cw - 0.6, [(m, hi[m]['cd_error'], f'{i + 1}위') for i, m in enumerate(order_c)], 4.0, 4.5, '{:.3f}',
      ticks=[4.0, 4.1, 4.2, 4.3, 4.4, 4.5], tfmt='{:.1f}')
s.box(X0, CY + 4.15, XW, 0.85, 'GAN이 더 선명해 보이지만 (PSNR 1위), 치수 측정은 CycleGAN이 더 정확하다 (CD 오차 1위)', fill=ACC_T, size=17,
      color=ACC, bold=True, radius=0.14, align='l', margin=(0.35, 0.05))

s = new('에지 프로파일 - 가장자리 위치를 직접 보면 모델마다 다르게 틀린다', size=24,
        notes='숫자 뒤에서 무슨 일이 일어나는지 가장자리 위치를 직접 그려 봤습니다. high 노이즈 사진 하나에서 선 하나의 왼쪽 가장자리를 행마다 잰 위치입니다. '
              '검정 선이 실제 가장자리입니다. DnCNN 파랑은 심하게 흔들려서 측정이 부정확합니다. GAN 주황과 CycleGAN 초록은 정답을 잘 따라가는데, GAN은 가끔 없는 거칠기를 만듭니다. '
              'Diffusion 빨강은 정답을 따라가지만 고주파 노이즈가 조금 있습니다. '
              '그리고 네 모델 모두 정답보다 0.3에서 0.5화소쯤 일정하게 아래에 있습니다. 모델과 상관없이 나타나므로, 측정 방식 자체의 치우침일 가능성이 큽니다.')
card(s, X0, CY, 7.75, CH)
s.text(X0 + 0.3, CY + 0.2, 7.2, 0.32, '왼쪽 가장자리 위치 (행마다), 노이즈 high', size=14, color=INK, bold=True, anchor='m')
fit_image(s, FIGS / 'edge_high.png', X0 + 0.15, CY + 0.6, 7.45, CH - 0.75)
c2 = X0 + 7.95
card(s, c2, CY, XW - 7.95, CH)
rows_ = [('k', '검정: 정답', '실제 선 가장자리'),
         ('dncnn', 'DnCNN: 심하게 흔들림', '행마다 튐 → 측정 부정확'),
         ('gan', 'GAN: 가끔 없는 거칠기', '정답을 따라가지만 지어낸 굴곡'),
         ('cyclegan', 'CycleGAN: 가장 매끈하게 따라감', '정답 모양을 잘 유지'),
         ('diffusion', 'Diffusion: 고주파 노이즈', '정답을 따르지만 잔떨림')]
for i, (m, h, b) in enumerate(rows_):
    yy = CY + 0.35 + i * 0.8
    if m == 'k':
        s.box(c2 + 0.3, yy + 0.09, 0.16, 0.16, '', fill='3D3D3D', radius=0.04)
    else:
        dot(s, c2 + 0.3, yy + 0.09, m)
    s.text(c2 + 0.6, yy, 3.5, 0.34, h, size=13.5, color=INK, bold=True, anchor='m')
    s.text(c2 + 0.6, yy + 0.34, 3.5, 0.34, b, size=12, color=BODY, anchor='m')
s.box(c2 + 0.3, CY + 4.2, XW - 8.55, 0.6, '네 모델 모두 정답보다 0.3–0.5 px 아래 → 측정 방식의 치우침?', fill=BAD_T, size=12, color=BAD,
      bold=True, radius=0.1, align='l', margin=(0.18, 0.03))

pg = PAIR['high']
s = new('해석 주의 - 측정 자체의 오차가 모델 간 차이보다 크다',
        notes='결과를 해석할 때 주의할 점이 있습니다. 정답인 깨끗한 원본을 복원 없이 그대로 재도 CD 오차가 4.13화소 나옵니다. '
              '선 폭이 15에서 25화소이니 20% 정도로, 측정 방식 자체의 오차입니다. high에서 모델 사이 차이는 많아야 0.3화소이므로, CD 오차 대부분은 복원이 아니라 측정 방식에서 옵니다. '
              'medium에서는 노이즈 입력을 그대로 잰 값이 4.16으로, 오히려 모든 복원 모델보다 작았습니다. '
              'high에서 GAN과 CycleGAN의 차이는 0.08화소, 표준오차가 0.04로 시험 30장 중 23장에서 CycleGAN이 나았지만, 시드 한 번, 30장이라 확정하기엔 이릅니다. '
              '또 순위가 뒤집힌 건 high에서만이고, low와 medium은 PSNR 1위가 CD도 1위였습니다. 그래서 지금 결론은 가능성을 확인한 수준이고, 측정 방식을 고친 뒤 다시 재야 확정할 수 있습니다.')
card(s, X0, CY, 4.6, CH)
y = ctitle(s, X0 + 0.3, CY + 0.25, 4.0, '숫자로 보면', color=ACC, size=16)
stat(s, X0 + 0.3, y + 0.05, 4.0, '깨끗한 원본을 그대로 재도', f"{FL['clean']['cd']:.2f} px", color=BAD, vsize=26,
     sub=f"선 폭의 약 20% (중앙값 {FL['clean']['cd_median']:.1f}, 최대 {FL['clean']['cd_max']:.1f})")
hline(s, X0 + 0.3, X0 + 4.3, y + 1.45)
stat(s, X0 + 0.3, y + 1.6, 4.0, 'high, 모델 4종 사이 차이', f'{cd_hi - cd_lo:.2f} px', vsize=26,
     sub=f'{cd_lo:.3f} (CycleGAN) – {cd_hi:.3f} (DnCNN)')
hline(s, X0 + 0.3, X0 + 4.3, y + 3.0)
stat(s, X0 + 0.3, y + 3.15, 4.0, 'high, GAN − CycleGAN (짝 비교)', f"{pg['mean']:.2f} ± {pg['se']:.2f} px", vsize=26,
     sub=f"평균 ± 표준오차, CycleGAN이 {pg['n']}장 중 {pg['cyc_better']}장에서 우세")
c2 = X0 + 4.8
card(s, c2, CY, XW - 4.8, CH)
items(s, c2 + 0.35, CY + 0.35, XW - 5.5, [
    (1, 'CD 오차의 대부분은 측정 방식에서', '깨끗한 원본도 4.13 px → 모델 차이(≤ 0.3 px)보다 훨씬 큼. 사진마다 편차도 커서 표준편차 약 4.3 px'),
    (2, 'medium: 복원 없이 재는 편이 더 정확', f"노이즈 입력 그대로 {FL['noisy_medium']['cd']:.2f} px < 모든 모델 "
     f"{min(v('medium', m, 'cd_error') for m in MODELS):.2f}–{max(v('medium', m, 'cd_error') for m in MODELS):.2f} px → 복원이 측정을 돕는지 아직 불분명"),
    (3, '순위 뒤집힘은 high에서만', 'low · medium은 PSNR 1위 = CD 1위. high의 차이 0.08 px는 표준오차의 2배, 시드 1번')],
    step=1.25, nsize=17, hsize=14, bsize=12.5, gap=0.38, bh=0.8)
s.box(c2 + 0.35, CY + 4.15, XW - 5.5, 0.62, '지금 결론은 "가능성 확인" 수준 → 측정 방식을 고친 뒤 다시 재야 확정', fill=BAD_T, size=14,
      color=BAD, bold=True, radius=0.12, align='l', margin=(0.25, 0.03))

# ================================================================ 4. 정리
section('4. 정리', '4  정리')
s = new('의의 - 복원 모델은 PSNR이 아니라 측정값으로 골라야 한다',
        notes='정리하겠습니다. 첫째, 정답 치수를 아는 합성 데이터에서 같은 복원 사진의 이미지 품질과 측정 정확도를 함께 재는 틀을 만들었습니다. '
              '둘째, high 노이즈에서 PSNR 1위인 GAN과 CD 1위인 CycleGAN이 달라, 보기 좋은 복원이 곧 측정에 쓸 수 있는 복원은 아니라는 근거를 얻었습니다. '
              '셋째, 에지 프로파일로 모델마다 가장자리를 흔들거나 지어내는 방식이 다르다는 걸 직접 봤습니다. '
              '넷째, 깨끗한 원본도 4.13화소 오차가 나와서, 복원을 평가하기 전에 측정 방식 자체의 오차부터 재야 한다는 점을 드러냈습니다.')
cw = (XW - 0.2) / 2
for i, (h, b, big) in enumerate([
        ('품질과 측정을 함께 재는 틀', '정답 치수를 아는 합성 SEM + 같은 복원 사진에서 PSNR · SSIM과 CD · LER을 함께 비교. 노이즈 3단계 × 모델 4종', '12개 모델'),
        ('순위가 갈리는 경우를 찾음', f"high 노이즈에서 PSNR 1위 GAN ({v('high', 'gan', 'psnr'):.1f} dB) ≠ CD 1위 CycleGAN ({v('high', 'cyclegan', 'cd_error'):.3f} px)",
         'PSNR 1위 ≠ CD 1위'),
        ('가장자리 수준에서 확인', 'DnCNN은 흔들리고, GAN은 없는 거칠기를 만들고, Diffusion은 잔떨림. 숫자만으로는 안 보이는 차이', '에지 프로파일'),
        ('측정 방식의 오차를 드러냄', '깨끗한 원본도 CD 오차 4.13 px → 복원을 평가하기 전에 측정 자체의 오차부터 재야 한다', f"{FL['clean']['cd']:.2f} px")]):
    x, y = X0 + (i % 2) * (cw + 0.2), CY + (i // 2) * 2.15
    card(s, x, y, cw, 1.95)
    s.text(x + 0.3, y + 0.25, 0.5, 0.42, str(i + 1), size=20, color=ACC, bold=True)
    s.text(x + 0.8, y + 0.27, cw - 3.3, 0.4, h, size=15, color=INK, bold=True, anchor='m')
    s.text(x + cw - 2.6, y + 0.2, 2.35, 0.5, big, size=17, color=BAD if i == 3 else ACC, bold=True, align='r', anchor='m')
    s.text(x + 0.8, y + 0.85, cw - 1.1, 1.0, b, size=13, color=BODY)
s.box(X0, CY + 4.3, XW, 0.7, '결론: 보기 좋은 복원 ≠ 측정에 쓸 수 있는 복원. 복원 모델은 측정값으로 검증해서 골라야 한다', fill=ACC_T, size=16,
      color=ACC, bold=True, radius=0.14, align='l', margin=(0.35, 0.05))

s = new('한계와 다음 실험',
        notes='한계입니다. 가장 큰 것은 측정 방식입니다. 깨끗한 원본도 4.13화소 오차가 나서 모델 차이를 가립니다. '
              'LER은 정답을 6시그마로, 측정은 3시그마로 계산하고 있어 정의가 맞지 않습니다. 그래서 LER 오차는 이번 비교에서 뺐습니다. '
              '시험은 30장, 학습은 시드 한 번이라 0.08화소 차이를 확정하기엔 부족합니다. 합성 데이터만 썼기 때문에 실제 SEM에서도 같은지는 모릅니다. '
              '가설에 쓰려던 LPIPS도 아직 재지 않았습니다. 오른쪽은 이를 메울 다음 실험입니다.')
card(s, X0, CY, 7.3, CH)
y = ctitle(s, X0 + 0.3, CY + 0.25, 6.7, '한계', color=BAD, size=15)
for i, (h, b) in enumerate([('측정 방식', '깨끗한 원본도 CD 오차 4.13 px → 모델 차이(≤ 0.3 px)를 가린다'),
                            ('LER 정의', '정답 LER은 6σ, 측정 LER은 3σ로 계산 → LER 오차는 해석 불가, 비교에서 뺌'),
                            ('표본 · 반복', f'시험 {NTEST}장, 학습 시드 1번 → 0.08 px 차이는 표준오차의 2배 수준'),
                            ('합성 데이터만', '실제 CD-SEM 사진 · 실제 노이즈로 확인 안 함. 합성 학습의 편향 문제도 남음'),
                            ('지표', 'LPIPS 등 지각 품질 지표 미측정. Diffusion 샘플 간 분산(불확실성)은 분석 안 함')]):
    yy = y + 0.05 + i * 0.8
    s.text(X0 + 0.3, yy, 1.7, 0.7, h, size=13.5, color=INK, bold=True, anchor='m')
    s.text(X0 + 2.05, yy, 4.95, 0.7, b, size=12.5, color=BODY, anchor='m')
    if i < 4:
        hline(s, X0 + 0.3, X0 + 7.0, yy + 0.76)
c2 = X0 + 7.5
card(s, c2, CY, XW - 7.5, CH)
y = ctitle(s, c2 + 0.3, CY + 0.25, 4.1, '다음 실험', color=ACC, size=15)
bullets(s, c2 + 0.3, y + 0.1, 4.1, 3.9, ['측정 기준 바꾸기: 복원 사진의 CD를 깨끗한 원본의 CD와 비교 → 측정 방식 오차를 뺀 복원 오차',
                                       'LER 정답을 측정과 같은 3σ로 맞춰 다시 계산',
                                       '시드 3–5번 반복 + 짝 비교 검정으로 순위 차이 확인',
                                       'LPIPS 추가, Diffusion 샘플 분산을 측정 불확실성으로',
                                       '실제 SEM 사진 (오래 스캔 = 정답)으로 확인'],
        size=13, after=12)

# ================================================================ 저장 · 미리보기
d.save(OUT)
args = sys.argv[1:]
preview_dir = HERE / 'preview'
if '--preview' in args:
    i = args.index('--preview')
    preview_dir = Path(args[i + 1])
    del args[i:i + 2]
d.preview(preview_dir, only=[int(a) for a in args[0].split(',')] if args else None)
print('저장:', OUT, f'({len(d.slides)}장)', '미리보기:', preview_dir)
for w in d.warnings:
    print('경고:', w)
