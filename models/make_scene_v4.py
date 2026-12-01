# 사용법: python models/make_scene_v4.py [models/orig/wheelchair_piper_lite.xml] [models/scene_v4.xml]
"""원본 XML -> scene_v4.xml : 주행 휠체어 + 아파트 복도 + 현관문 도어락(3x4 키패드) + 고정 장애물 + 라이다.

변경점 (발표에서 설명할 것)
 1. 주행: wheelchair_base 에 base_x / base_y (slide, 월드 축) + base_yaw (hinge z) 관절, 속도 액추에이터 3개.
    제어기가 (v, ω) -> (v cosθ, v sinθ, ω) 로 넣어 차동구동(옆 미끄러짐 없음) 제약을 건다. z 는 고정(바닥 접촉 없음).
    질량 120kg 근사 관성. 액추에이터 순서는 팔 7개 다음 -> ctrl[0:7] 의미는 v2 와 같다.
 2. 누름 스타일러스: link6 끝(손가락 패드 앞)에 캡슐 스타일러스(r 4mm, 패드보다 15mm 앞)를 달고 press_tip 을 그 끝으로 옮김.
    손가락 패드 면적(24x18mm)이 도어락 키 간격(20mm)보다 커서 옆 키를 함께 누르기 때문. 접촉력 touch 센서도 스타일러스 끝.
 3. 충돌 비트: 바닥 1 / 휠체어 2 / 벽·장애물 4.  휠체어는 바닥과 충돌하지 않고 벽·장애물과 충돌(충돌 수 집계).
 4. 아파트 복도: 우리 집 현관문(home_door: 문짝·문틀·손잡이·호수판·도어락이 한 몸) + 이웃집 문 3개(가짜 도어락),
    타일 줄눈·걸레받이·맞은편 벽 징두리·천장·천장등·복도 끝 창·소화전함 (모두 시각용, 충돌 없음).
    징두리·몰딩·걸레받이는 문 자리(문틀 바깥 +2cm)를 비운 구간으로 나눈다. 우리 집 문은 시드마다 움직이므로
    sim/world.py 가 near_trim_layout(door_x) 로 구간을 다시 놓는다 (문짝보다 앞에 있으면 문 아래쪽을 덮어 버림).
 4c. 휠체어·팔 외형(style_robot): 시각용 부품만 추가·교체 (충돌 형상·관절·질량·카메라·센서는 원본 그대로).
    휠체어: 림·스포크, 캐스터 포크, 시트·등받이 쿠션, 머리받침, 손잡이, 팔걸이 패드, 조이스틱, 발판, 범퍼, 전도방지 바퀴.
    팔: 밝은 링크 + 어두운 관절 하우징. 손목 끝 원본 캡슐(13.5cm)은 스타일러스 끝(10.9cm)보다 길어 누를 때 문을 파고들어
    보였으므로 플랜지·그리퍼 몸체를 스타일러스 뒤로 줄였다.
 4b. 출발 지점 뒤 끝 벽에 엘리베이터(시각용, 동작 없음): 스테인리스 문·문틀·문턱, 층 표시기(▲ 12), 호출 버튼, 층 안내판.
 5. 도어락: 하우징 80x170mm, 키 12개(1~9 / * 0 #, 실제 배열 고정) 15mm 정사각, 간격 20mm, 누름 깊이 4mm.
    키 앞면 라벨 텍스처(검은 키 + 흰 글씨)로만 구분. 상태 LED(sim 이 대기 회색 / 열림 초록 / 틀림 빨강으로 바꿈).
 6. 센서: 라이다(rangefinder 72빔, 5° 간격, 높이 0.25m: 택배 상자 0.36m 도 보이게), 키 jointpos 12개, 스타일러스 touch 1개.
 7. 장애물 풀 obs_0..5: 택배 상자(정육면체 36~42cm, 테이프 띠) 3개, 사람(원기둥 r 0.20~0.24m, 키 ~1.7m, 머리) 3개.
    쓰지 않는 것은 장면 밖(x=20)에 둔다.
 8. 카메라 near plane: <statistic extent=5>, znear 0.002 (=1cm) — 장면 밖 장애물 때문에 손목 카메라가 가까운 도어락을 잘라내던 문제.
 9. 원본의 테이블·큐브·엘리베이터 버튼은 제거.
"""
import math
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models" / "orig" / "wheelchair_piper_lite.xml"
DST = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "models" / "scene_v4.xml"
TEX_DIR = ROOT / "assets" / "textures"
FONT = ROOT / "assets" / "fonts" / "NanumGothic-Regular.ttf"

# ---- 배치 상수 (sim/world.py · perception 과 공유) ----
DOOR_NOMINAL_X = 5.0                    # 우리 집 현관문 중심 x (벽 앞면 y=0)
LOCK_REL_NOMINAL = (-0.33, 0.003, 1.14)  # 문 중심 기준 도어락 하우징 원점 (손잡이 쪽 가장자리, 높이)
HOUSING_HALF = (0.040, 0.011, 0.085)    # 하우징 반치수 (x, 두께, z)
HOUSING_FRONT = 2 * HOUSING_HALF[1]     # 도어락 원점 -> 하우징 앞면 (m)
KEY_HALF = 0.0075                       # 키 앞면 반폭 (15mm 정사각)
KEY_TRAVEL = 0.004                      # 누름 깊이 한도 (m)
KEY_PROTRUDE = 0.004                    # 하우징 앞면에서 키 앞면까지
KEY_FACE = HOUSING_FRONT + KEY_PROTRUDE  # 도어락 원점 -> 키 앞면 (y)
KEY_PITCH = 0.020
KEY_ROWS = [["1", "2", "3"], ["4", "5", "6"], ["7", "8", "9"], ["*", "0", "#"]]
KEY_ZS = [0.040, 0.020, 0.000, -0.020]  # 행별 키 중심 z (도어락 원점 기준)
KEY_XS = [KEY_PITCH, 0.0, -KEY_PITCH]   # 열별 키 중심 x: 문 앞에서(−y 를 보며) 왼쪽 -> 오른쪽 = +x -> −x
KEYS = [k for row in KEY_ROWS for k in row]
KEY_NAME = {k: {"*": "star", "#": "hash"}.get(k, k) for k in KEYS}   # 관절·몸체 이름용
LED_Z = -0.052
# 휠체어 기준 도어락 원점 위치: 키 앞면이 v2/v3 에서 검증된 버튼 앞면과 같은 '팔 기준' 자리에 오도록
#   (v3 버튼 앞면 = 휠체어 기준 (0.37, -0.79, 1.09)) -> y = -0.79 - KEY_FACE
DOCK_REL = (0.37, -0.79 - KEY_FACE, 1.08)
START_NOMINAL = (0.8, 1.8, 0.0)          # 출발 (x, y, yaw)
KEY_RGBA = ".10 .11 .12 1"
KEY_LIT_RGBA = (0.55, 0.75, 1.0, 1.0)    # 누른 키 백라이트(파랑)
LED_IDLE = (0.25, 0.26, 0.27, 1.0)
LED_OPEN = (0.10, 0.85, 0.30, 1.0)
LED_WRONG = (0.95, 0.15, 0.10, 1.0)
N_LIDAR = 72
LIDAR_POS = (0.06, -0.03, 0.25)
OBSTACLES = [  # (kind, size, rgba): 택배 상자(정육면체) / 사람(원기둥)
    ("parcel", ".20 .20 .20", ".62 .43 .24 1"),
    ("person", ".22 .80", ".24 .34 .50 1"),
    ("parcel", ".18 .18 .18", ".55 .38 .20 1"),
    ("person", ".20 .84", ".36 .30 .28 1"),
    ("parcel", ".21 .21 .21", ".70 .52 .30 1"),
    ("person", ".24 .78", ".20 .40 .32 1"),
]
PARK = (20.0, 20.0)
UNIT = "1203"
NEIGHBORS = [  # (호수, 벽 'near'(y=0) | 'far'(y=3.6), 문 중심 x)
    ("1202", "near", 2.0), ("1205", "far", 2.9), ("1204", "far", 5.9),
]


KEY_FONT_PX, KEY_STROKE = 92, 5        # 키 글자 크기·외곽선 두께 (128px 라벨 기준). perception/digits.py 템플릿도 같은 값

# ---- 벽 장식(징두리·몰딩·걸레받이): 문 자리는 비운다 (문짝보다 앞에 있으면 문 아래쪽을 덮어 버림) ----
WALL_X = (-0.5, 7.5)                    # 복도 긴 벽의 x 범위
DOOR_GAP = 0.56                         # 문 중심 -> 장식을 끊는 거리 (문틀 바깥 0.54 + 2cm)
ELEV_Y, ELEV_GAP = 1.8, 0.74            # 끝 벽(x=-0.5) 엘리베이터 중심 y, 장식을 끊는 반폭
# (이름, 벽 면에서 중심까지, 두께 반, z 중심, z 반, rgba). 몰딩은 1.0cm 만 튀어나오게: 도어락 인식의 돌출 범위(1.2~4.5cm) 밖
TRIM = [("wainscot", .003, .003, .45, .45, ".80 .76 .68 1"),
        ("chair_rail", .005, .005, .91, .012, ".58 .50 .40 1"),
        ("baseboard", .01, .01, .05, .05, ".42 .36 .30 1")]


def trim_segments(door_xs, lo=WALL_X[0], hi=WALL_X[1], gap=DOOR_GAP):
    """문 자리를 비운 장식 구간 [(a, b)]. 항상 len(door_xs)+1 개 (빈 구간은 a == b)."""
    edges = [lo] + [v for x in sorted(door_xs) for v in (x - gap, x + gap)] + [hi]
    return [(a, max(a, b)) for a, b in zip(edges[::2], edges[1::2])]


def near_trim_layout(door_x):
    """우리 집 문 x 에 맞춘 문 쪽 벽(y=0) 장식 구간 [(geom 이름, a, b)]. sim/world.py 가 시드마다 다시 놓는다."""
    segs = trim_segments([x for _, side, x in NEIGHBORS if side == "near"] + [door_x])
    return [(f"{name}_near_{i}", a, b) for name, *_ in TRIM for i, (a, b) in enumerate(segs)]


def _trim_xml(door_x) -> str:
    out = ""
    near = dict((n, (a, b)) for n, a, b in near_trim_layout(door_x))
    far = trim_segments([x for _, side, x in NEIGHBORS if side == "far"])
    end = trim_segments([ELEV_Y], lo=0.0, hi=3.6, gap=ELEV_GAP)
    for name, off, hy, z, hz, rgba in TRIM:
        for key, (a, b) in near.items():
            if key.startswith(name + "_near_"):
                out += (f'    <geom name="{key}" type="box" pos="{(a + b) / 2:.4f} {off} {z}" '
                        f'size="{max((b - a) / 2, 1e-4):.4f} {hy} {hz}" rgba="{rgba}" class="decor"/>\n')
        for i, (a, b) in enumerate(far):
            out += (f'    <geom name="{name}_far_{i}" type="box" pos="{(a + b) / 2:.4f} {3.6 - off} {z}" '
                    f'size="{max((b - a) / 2, 1e-4):.4f} {hy} {hz}" rgba="{rgba}" class="decor"/>\n')
        for i, (a, b) in enumerate(end):
            out += (f'    <geom name="{name}_end_{i}" type="box" pos="{-0.5 + off} {(a + b) / 2:.4f} {z}" '
                    f'size="{hy} {max((b - a) / 2, 1e-4):.4f} {hz}" rgba="{rgba}" class="decor"/>\n')
    return out


def elevator_xml() -> str:
    """출발 지점 뒤 끝 벽(x=-0.5, 복도 쪽 +x)의 엘리베이터 (시각용, 동작 없음).
    스테인리스 양개문·문틀·바닥 문턱, 위 층 표시기(▲ 12), 오른쪽 호출 버튼(▲▼), 왼쪽 층 안내판(12F).
    글자판은 +y 면에 텍스처가 붙으므로 z 축 -90° 회전해 +x 를 보게 한다 (compiler angle=radian)."""
    rot = 'euler="0 0 -1.5707963"'
    return f'''    <body name="elevator" pos="-0.5 {ELEV_Y} 0" childclass="decor">
      <geom name="elev_backing" type="box" pos=".002 0 1.07" size=".002 .56 1.07" rgba=".08 .08 .09 1"/>
      <geom name="elev_door_l" type="box" pos=".009 -.2765 1.07" size=".006 .2745 1.07" material="steel"/>
      <geom name="elev_door_r" type="box" pos=".009 .2765 1.07" size=".006 .2745 1.07" material="steel"/>
      <geom name="elev_jamb_l" type="box" pos=".018 -.62 1.10" size=".018 .065 1.10" material="steel_dark"/>
      <geom name="elev_jamb_r" type="box" pos=".018 .62 1.10" size=".018 .065 1.10" material="steel_dark"/>
      <geom name="elev_header" type="box" pos=".018 0 2.25" size=".018 .685 .05" material="steel_dark"/>
      <geom name="elev_sill" type="box" pos=".07 0 .002" size=".07 .62 .002" material="steel_dark"/>
      <geom name="elev_ind_box" type="box" pos=".012 0 2.42" size=".012 .17 .065" rgba=".10 .10 .11 1"/>
      <geom name="elev_ind" type="box" pos=".026 0 2.42" {rot} size=".14 .002 .05" material="elev_ind"/>
      <geom name="elev_call_plate" type="box" pos=".006 .86 1.06" size=".006 .055 .12" material="steel"/>
      <geom name="elev_call_up" type="cylinder" pos=".016 .86 1.10" euler="0 1.5707963 0" size=".019 .005" material="call_lit"/>
      <geom name="elev_call_dn" type="cylinder" pos=".016 .86 1.02" euler="0 1.5707963 0" size=".019 .005" rgba=".90 .90 .88 1"/>
      <geom name="elev_floor_sign" type="box" pos=".004 -.95 1.55" {rot} size=".12 .002 .055" material="floor_sign"/>
    </body>
'''


def _text_png(path, text, size, bg, fg, font_px, mirror=True, stroke=0):
    font = ImageFont.truetype(str(FONT), font_px)
    im = Image.new("RGB", size, bg)
    dr = ImageDraw.Draw(im)
    l, t, r, b = dr.textbbox((0, 0), text, font=font, stroke_width=stroke)
    dr.text(((size[0] - (r - l)) / 2 - l, (size[1] - (b - t)) / 2 - t), text, fill=fg, font=font,
            stroke_width=stroke, stroke_fill=fg)
    # MuJoCo 박스 +y 면에 2d 텍스처가 좌우 반전되어 입혀지므로 미리 뒤집어 저장 (렌더링에서 정상으로 보임)
    (im.transpose(Image.FLIP_LEFT_RIGHT) if mirror else im).save(path)


def make_textures():
    """키 라벨(검은 바탕 + 흰 글씨, 128px) · 호수판. 같은 폰트로 인식 템플릿도 만든다(perception/digits.py)."""
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    bg = tuple(int(float(v) * 255) for v in KEY_RGBA.split()[:3])
    for k in KEYS:
        _text_png(TEX_DIR / f"key_{KEY_NAME[k]}.png", k, (128, 128), bg, (240, 240, 240), KEY_FONT_PX, stroke=KEY_STROKE)
    for unit in [UNIT] + [n[0] for n in NEIGHBORS]:
        _text_png(TEX_DIR / f"unit_{unit}.png", unit, (256, 112), (200, 190, 160), (40, 35, 30), 84)
    _text_png(TEX_DIR / "fire.png", "소화전", (256, 112), (200, 30, 30), (250, 250, 250), 70)
    _text_png(TEX_DIR / "floor_12f.png", "12F", (256, 112), (225, 225, 222), (45, 45, 50), 80)
    # 엘리베이터 층 표시기: 검은 바탕 + 주황 ▲ 와 '12' (▲ 는 폰트에 기대지 않고 다각형으로 그림)
    font = ImageFont.truetype(str(FONT), 78)
    im = Image.new("RGB", (280, 100), (14, 14, 16))
    dr = ImageDraw.Draw(im)
    dr.polygon([(40, 78), (90, 78), (65, 26)], fill=(255, 130, 30))
    l, t, r, b = dr.textbbox((0, 0), "12", font=font)
    dr.text((175 - (r - l) / 2 - l, 50 - (b - t) / 2 - t), "12", fill=(255, 130, 30), font=font)
    im.transpose(Image.FLIP_LEFT_RIGHT).save(TEX_DIR / "elev_ind.png")


def door_geoms(prefix, unit, facing=1):
    """현관문 한 세트(시각용). facing=+1: 앞면이 +y (near 벽), -1: 앞면이 -y (far 벽). 좌표는 문 중심 기준."""
    s = facing
    plate_rot = "" if s > 0 else ' euler="0 0 3.1415927"'   # 글자 텍스처는 +y 면 기준 -> -y 를 보는 문은 180° 돌림
    return f'''      <geom name="{prefix}_leaf" type="box" pos="0 {s * -.005} 1.05" size=".46 .008 1.05" rgba=".36 .21 .12 1" contype="0" conaffinity="0"/>
      <geom name="{prefix}_inset_upper" type="box" pos="0 {s * .004} 1.62" size=".32 .002 .36" rgba=".41 .25 .15 1" contype="0" conaffinity="0"/>
      <geom name="{prefix}_inset_lower" type="box" pos="0 {s * .004} .58" size=".32 .002 .42" rgba=".41 .25 .15 1" contype="0" conaffinity="0"/>
      <geom name="{prefix}_frame_l" type="box" pos=".50 {s * .0} 1.08" size=".04 .02 1.08" rgba=".80 .77 .70 1" contype="0" conaffinity="0"/>
      <geom name="{prefix}_frame_r" type="box" pos="-.50 {s * .0} 1.08" size=".04 .02 1.08" rgba=".80 .77 .70 1" contype="0" conaffinity="0"/>
      <geom name="{prefix}_frame_t" type="box" pos="0 {s * .0} 2.14" size=".54 .02 .04" rgba=".80 .77 .70 1" contype="0" conaffinity="0"/>
      <geom name="{prefix}_peephole" type="cylinder" pos="0 {s * .006} 1.62" quat=".7071068 .7071068 0 0" size=".02 .004" rgba=".12 .13 .14 1" contype="0" conaffinity="0"/>
      <geom name="{prefix}_plate" type="box" pos="0 {s * .023} 2.30"{plate_rot} size=".09 .003 .04" material="unit_{unit}" contype="0" conaffinity="0"/>
'''


def neighbor_lock(prefix, facing):
    """이웃집 도어락(가짜: 키 없이 판만). 위치는 문 중심 기준 손잡이 쪽."""
    s = facing
    x = -0.33 * s
    return f'''      <geom name="{prefix}_lock" type="box" pos="{x} {s * .014} 1.15" size=".04 .011 .085" rgba=".14 .15 .16 1" contype="0" conaffinity="0"/>
      <geom name="{prefix}_lock_pad" type="box" pos="{x} {s * .026} 1.16" size=".032 .001 .045" rgba=".06 .07 .08 1" contype="0" conaffinity="0"/>
      <geom name="{prefix}_handle" type="box" pos="{x + .03 * s} {s * .045} .99" size=".06 .012 .012" rgba=".72 .70 .66 1" contype="0" conaffinity="0"/>
'''


# ---- 휠체어·로봇팔 외형 (시각용만: 충돌 형상·관절·질량·카메라·센서 위치는 원본 그대로) ----
def _rep(src, old, new):
    assert src.count(old) == 1, old
    return src.replace(old, new)


ARM_VISUAL = [   # (원본 armvisual geom, 새 geom 들) — 밝은 링크 + 어두운 관절 하우징 (협동로봇 형태)
    ('<geom class="armvisual" type="cylinder" pos="0 0 .055" size=".078 .055" material="piper_gray"/>',
     '<geom class="armvisual" type="cylinder" pos="0 0 .045" size=".075 .045" material="arm_dark"/>'
     '<geom class="armvisual" type="cylinder" pos="0 0 .087" size=".0755 .0025" material="arm_led"/>'
     '<geom class="armvisual" type="cylinder" pos="0 0 .097" size=".068 .008" material="arm_white"/>'),
    ('<geom class="armvisual" type="cylinder" pos="0 0 0" size=".065 .050" material="piper_red"/>',
     '<geom class="armvisual" type="cylinder" pos="0 0 -.012" size=".060 .045" material="arm_white"/>'),
    ('<geom class="armvisual" type="capsule" fromto="0 0 0 .28358 .028726 0" size=".045" material="piper_gray"/>',
     '<geom class="armvisual" type="cylinder" pos="0 0 0" size=".058 .064" material="arm_dark"/>'
     '<geom class="armvisual" type="cylinder" pos="0 0 0" size=".0585 .004" material="arm_white"/>'
     '<geom class="armvisual" type="capsule" fromto=".04 .004 0 .25 .025 0" size=".038" material="arm_white"/>'),
    ('<geom class="armvisual" type="capsule" fromto="0 0 0 -.24221 .068514 0" size=".038" material="piper_red"/>',
     '<geom class="armvisual" type="cylinder" pos="0 0 0" size=".048 .054" material="arm_dark"/>'
     '<geom class="armvisual" type="capsule" fromto="-.03 .009 0 -.215 .061 0" size=".031" material="arm_white"/>'),
    ('<geom class="armvisual" type="cylinder" size=".045 .064" material="piper_gray"/>',
     '<geom class="armvisual" type="cylinder" pos="0 0 -.01" size=".038 .052" material="arm_white"/>'
     '<geom class="armvisual" type="cylinder" pos="0 0 .046" size=".0385 .006" material="arm_dark"/>'),
    ('<geom class="armvisual" type="capsule" fromto="0 0 0 0 .091 0" size=".033" material="piper_gray"/>',
     '<geom class="armvisual" type="cylinder" pos="0 0 0" size=".040 .044" material="arm_dark"/>'
     '<geom class="armvisual" type="capsule" fromto="0 .03 0 0 .07 0" size=".027" material="arm_white"/>'),
    # 손목 끝: 원본 캡슐(0~13.5cm, 반경 2.7cm)은 스타일러스 끝(10.9cm)보다 길어 누를 때 문 안으로 파고들어 보였다.
    # 플랜지 -> 그리퍼 몸체 -> 스타일러스 홀더 순으로 모두 스타일러스 뒤(9.4cm 안)에 둔다.
    ('<geom class="armvisual" type="capsule" fromto="0 0 0 0 0 .13503" size=".027" material="piper_gray"/>',
     '<geom class="armvisual" type="cylinder" pos="0 0 .018" size=".031 .018" material="arm_dark"/>'
     '<geom class="armvisual" type="cylinder" pos="0 0 .037" size=".0315 .002" material="arm_led"/>'
     '<geom class="armvisual" type="box" pos="0 0 .058" size=".034 .022 .019" material="arm_grip"/>'
     '<geom class="armvisual" type="cylinder" pos="0 0 .085" size=".009 .009" material="arm_dark"/>'),
    ('<geom class="armvisual" type="capsule" fromto="0 0 0 0 -.075 0" size=".011" material="piper_gray"/>',
     '<geom class="armvisual" type="capsule" fromto="0 -.058 0 0 -.07 0" size=".006" material="arm_dark"/>'),
    ('<geom class="armvisual" type="capsule" fromto="0 0 0 0 .075 0" size=".011" material="piper_gray"/>',
     '<geom class="armvisual" type="capsule" fromto="0 .058 0 0 .07 0" size=".006" material="arm_dark"/>'),
]


def _wheel_decor(side, y):
    """뒷바퀴(반경 26.5cm) 림·스포크, 앞 캐스터 포크·축."""
    q = 'quat=".7071068 .7071068 0 0"'
    out = (f'      <geom name="{side}_rim" type="cylinder" pos="-.22 {y} .34" {q} size=".195 .0445" material="metal"/>\n'
           f'      <geom name="{side}_rim_well" type="cylinder" pos="-.22 {y} .34" {q} size=".175 .0450" material="rubber"/>\n')
    for k, a in enumerate((0, 1.0471976, 2.0943951)):
        out += (f'      <geom name="{side}_spoke_{k}" type="box" pos="-.22 {y} .34" euler="0 {a} 0" '
                f'size=".175 .0452 .011" material="metal"/>\n')
    cy = .27 if y > 0 else -.27
    out += (f'      <geom name="{side}_caster_hub" type="cylinder" pos=".38 {cy} .105" {q} size=".035 .033" material="metal"/>\n'
            f'      <geom name="{side}_fork_a" type="box" pos=".38 {cy + .038} .16" size=".028 .005 .065" material="metal_dark"/>\n'
            f'      <geom name="{side}_fork_b" type="box" pos=".38 {cy - .038} .16" size=".028 .005 .065" material="metal_dark"/>\n'
            f'      <geom name="{side}_fork_top" type="box" pos=".38 {cy} .228" size=".032 .043 .008" material="metal_dark"/>\n'
            f'      <geom name="{side}_caster_stem" type="cylinder" pos=".38 {cy} .255" size=".014 .022" material="metal"/>\n'
            f'      <geom name="{side}_caster_arm" type="box" pos=".335 {cy} .28" size=".05 .022 .014" material="metal_dark"/>\n'
            f'      <geom name="{side}_antitip_bar" type="capsule" fromto="-.30 {y * .53:.3f} .20 -.43 {y * .53:.3f} .08" size=".012" material="metal_dark"/>\n'
            f'      <geom name="{side}_antitip_wheel" type="cylinder" pos="-.44 {y * .53:.3f} .045" {q} size=".035 .014" material="rubber"/>\n')
    return out


CHAIR_DECOR = (
    # 시트 기둥·쿠션, 등받이 쿠션·프레임·손잡이·머리받침
    '      <geom name="seat_column" type="box" pos="-.06 0 .47" size=".11 .13 .105" material="metal_dark"/>\n'
    '      <geom name="seat_cushion" type="box" pos="-.07 0 .688" size=".255 .232 .026" material="cushion"/>\n'
    '      <geom name="seat_cushion_front" type="cylinder" pos=".185 0 .688" quat=".7071068 .7071068 0 0" size=".026 .232" material="cushion"/>\n'
    '      <geom name="back_cushion" type="box" pos="-.285 0 .90" size=".022 .228 .245" material="cushion"/>\n'
    '      <geom name="back_cane_l" type="capsule" fromto="-.375 .238 .62 -.375 .238 1.13" size=".013" material="metal"/>\n'
    '      <geom name="back_cane_r" type="capsule" fromto="-.375 -.238 .62 -.375 -.238 1.13" size=".013" material="metal"/>\n'
    '      <geom name="push_handle_l" type="capsule" fromto="-.375 .238 1.13 -.50 .238 1.11" size=".016" material="rubber"/>\n'
    '      <geom name="push_handle_r" type="capsule" fromto="-.375 -.238 1.13 -.50 -.238 1.11" size=".016" material="rubber"/>\n'
    '      <geom name="headrest" type="box" pos="-.355 0 1.235" size=".035 .125 .055" material="cushion"/>\n'
    '      <geom name="headrest_post" type="box" pos="-.37 0 1.165" size=".012 .03 .03" material="metal_dark"/>\n'
    # head 카메라 하우징: 렌즈(-.28 0 1.19) 바로 뒤, 시선 방향(.6,-.8,0)의 반대쪽 -> 카메라 화면에는 안 보임
    '      <geom name="head_cam_body" type="cylinder" pos="-.298 .024 1.19" zaxis=".6 -.8 0" size=".02 .019" material="arm_dark"/>\n'
    # 팔걸이 패드·기둥, 왼쪽 조이스틱 조종기
    '      <geom name="armpad_l" type="box" pos="-.03 .302 .836" size=".205 .036 .014" material="rubber"/>\n'
    '      <geom name="armpad_r" type="box" pos="-.155 -.302 .836" size=".08 .036 .014" material="rubber"/>\n'
    '      <geom name="armpost_lf" type="box" pos=".15 .302 .71" size=".014 .014 .05" material="metal"/>\n'
    '      <geom name="armpost_lr" type="box" pos="-.19 .302 .71" size=".014 .014 .05" material="metal"/>\n'
    '      <geom name="armpost_rr" type="box" pos="-.19 -.302 .71" size=".014 .014 .05" material="metal"/>\n'
    '      <geom name="joystick_box" type="box" pos=".175 .305 .842" size=".055 .038 .022" material="rubber"/>\n'
    '      <geom name="joystick_panel" type="box" pos=".155 .305 .8645" size=".028 .03 .0005" material="arm_dark"/>\n'
    '      <geom name="joystick_led" type="box" pos=".14 .29 .865" size=".006 .004 .0008" material="arm_led"/>\n'
    '      <geom name="joystick_stick" type="capsule" fromto=".195 .305 .864 .195 .305 .905" size=".006" material="metal"/>\n'
    '      <geom name="joystick_knob" type="sphere" pos=".195 .305 .915" size=".017" material="rubber"/>\n'
    # 발판 걸이·발판 패드
    '      <geom name="leg_hanger_l" type="capsule" fromto=".17 .16 .58 .30 .16 .215" size=".014" material="metal"/>\n'
    '      <geom name="leg_hanger_r" type="capsule" fromto=".17 -.16 .58 .30 -.16 .215" size=".014" material="metal"/>\n'
    '      <geom name="footpad_l" type="box" pos=".42 .11 .2105" size=".15 .095 .003" material="rubber"/>\n'
    '      <geom name="footpad_r" type="box" pos=".42 -.11 .2105" size=".15 .095 .003" material="rubber"/>\n'
    # 차체 앞뒤 범퍼·후미 반사판, 팔 마운트 기둥
    '      <geom name="bumper_front" type="box" pos=".305 0 .20" size=".008 .235 .035" material="rubber"/>\n'
    '      <geom name="bumper_rear" type="box" pos="-.305 0 .20" size=".008 .235 .035" material="rubber"/>\n'
    '      <geom name="reflector_l" type="box" pos="-.309 .19 .30" size=".003 .035 .014" material="reflector"/>\n'
    '      <geom name="reflector_r" type="box" pos="-.309 -.19 .30" size=".003 .035 .014" material="reflector"/>\n'
    '      <geom name="shroud_stripe" type="box" pos="0 0 .368" size=".302 .252 .004" material="metal_dark"/>\n'
    '      <geom name="mount_post" type="box" pos=".06 -.30 .57" size=".032 .032 .19" material="metal_dark"/>\n'
    '      <geom name="mount_bracket" type="box" pos=".06 -.27 .38" size=".04 .025 .025" material="metal_dark"/>\n'
    + _wheel_decor("left", .34) + _wheel_decor("right", -.34))

ROBOT_MATS = (
    '    <material name="arm_white" rgba=".86 .87 .88 1" specular=".35" shininess=".5"/>\n'
    '    <material name="arm_dark" rgba=".16 .17 .19 1" specular=".3" shininess=".4"/>\n'
    '    <material name="arm_grip" rgba=".30 .31 .33 1" specular=".3" shininess=".4"/>\n'
    '    <material name="arm_led" rgba=".25 .65 1 1" emission=".8"/>\n'
    '    <material name="metal" rgba=".66 .68 .71 1" specular=".8" shininess=".8"/>\n'
    '    <material name="metal_dark" rgba=".26 .27 .29 1" specular=".5" shininess=".6"/>\n'
    '    <material name="cushion" rgba=".13 .16 .24 1" specular=".05"/>\n'
    '    <material name="rubber" rgba=".06 .06 .07 1" specular=".1"/>\n'
    '    <material name="reflector" rgba=".85 .10 .08 1" emission=".3"/>\n')


def style_robot(src: str) -> str:
    for old, new in ARM_VISUAL:
        src = _rep(src, old, new)
    src = _rep(src, '<material name="seat_fabric" rgba="0.14 0.21 0.32 1"/>', '<material name="seat_fabric" rgba=".17 .18 .20 1"/>')
    src = _rep(src, '<material name="chair_frame" rgba="0.28 0.34 0.42 1"/>',
               '<material name="chair_frame" rgba=".22 .23 .25 1" specular=".4" shininess=".5"/>')
    src = _rep(src, '<material name="piper_gray" rgba="0.70 0.74 0.77 1"/>',
               '<material name="piper_gray" rgba=".70 .72 .75 1" specular=".8" shininess=".8"/>\n' + ROBOT_MATS.rstrip("\n"))
    return src


def build() -> str:
    src = style_robot(SRC.read_text())
    # 0) 텍스처 경로 · 장면 범위
    src = src.replace('<compiler angle="radian" autolimits="true"/>',
                      '<compiler angle="radian" autolimits="true" texturedir="../assets/textures"/>')
    src = src.replace('<mujoco model="wheelchair_piper_lite">', '<mujoco model="wheelchair_piper_v4">')
    src = src.replace('  <default>', '  <statistic extent="5" center="3.5 1.8 1"/>\n  <visual>\n    <map znear="0.002"/>\n'
                      '    <quality shadowsize="4096"/>\n    <global offwidth="1280" offheight="960"/>\n  </visual>\n  <default>', 1)
    # 1) 기본 클래스: 휠체어(충돌 비트 2), 벽·장애물(4)
    src = src.replace('    <default class="piper">',
                      '    <default class="chair">\n      <geom contype="2" conaffinity="2"/>\n    </default>\n'
                      '    <default class="wall">\n      <geom contype="4" conaffinity="2" rgba=".90 .88 .83 1"/>\n    </default>\n'
                      '    <default class="decor">\n      <geom contype="0" conaffinity="0" mass="0"/>\n    </default>\n'
                      '    <default class="piper">', 1)
    # 2) 누름 스타일러스 + press_tip (스타일러스 끝) + touch
    src = src.replace('<site name="ee_site"',
                      '<geom name="stylus" type="capsule" fromto="0 0 .094 0 0 .105" size=".004" rgba=".85 .85 .88 1" '
                      'contype="1" conaffinity="1" friction="0.8 0.005 0.0001"/>\n'
                      '                      <site name="press_tip" pos="0 0 .109" size=".004" rgba="1 0 1 .9"/>\n'
                      '                      <site name="touch_tip" type="sphere" pos="0 0 .105" size=".007" rgba="0 0 0 0"/>\n'
                      '                      <site name="ee_site"', 1)
    # 3) 주행 베이스 + 라이다
    lidar = ""
    for k in range(N_LIDAR):
        a = 2 * math.pi * k / N_LIDAR
        lidar += (f'      <site name="lidar_{k:02d}" pos="{LIDAR_POS[0]} {LIDAR_POS[1]} {LIDAR_POS[2]}" size=".005" '
                  f'zaxis="{math.cos(a):.5f} {math.sin(a):.5f} 0" rgba="1 0 0 .3" group="4"/>\n')
    base = (f'    <body name="wheelchair_base" pos="0 0 0" childclass="chair">\n'
            f'      <inertial pos=".02 0 .40" mass="120" diaginertia="7 9 11"/>\n'
            f'      <joint name="base_x" type="slide" axis="1 0 0" damping="5"/>\n'
            f'      <joint name="base_y" type="slide" axis="0 1 0" damping="5"/>\n'
            f'      <joint name="base_yaw" type="hinge" axis="0 0 1" damping="2"/>\n'
            f'      <site name="base_site" pos="0 0 .05" size=".02" rgba=".1 .5 1 .6"/>\n'
            f'{lidar}'
            # 외형 부품은 베이스 몸체 자체에 둔다 (충돌 없음·질량 0, 라이다 rangefinder 가 자기 몸체로 제외)
            + CHAIR_DECOR.replace('<geom ', '<geom class="decor" '))
    src = src.replace('    <body name="wheelchair_base" pos="0 0 0">\n', base, 1)
    # 4) 원본 패널·테이블·큐브·원래 조명/바닥 제거
    for name in ("elevator_panel", "side_table", "object_cube"):
        src = re.sub(rf'    <body name="{name}".*?\n    </body>\n', "", src, flags=re.S)
    src = re.sub(r'    <light name="keylight".*?/>\n', "", src)
    src = re.sub(r'    <light name="fill".*?/>\n', "", src)
    src = re.sub(r'    <geom name="floor" type="plane"[^\n]*\n',
                 '    <geom name="floor" type="plane" pos="3.5 1.8 0" size="4.5 2.5 .1" material="floor_tile"/>\n', src)
    # 5) 우리 집 현관문 + 도어락
    lx, ly, lz = LOCK_REL_NOMINAL
    keys = ""
    for row, kz in zip(KEY_ROWS, KEY_ZS):
        for k, kx in zip(row, KEY_XS):
            n = KEY_NAME[k]
            keys += f'''          <body name="key_{n}" pos="{kx} {HOUSING_FRONT + KEY_PROTRUDE - 0.004} {kz}">
            <joint name="key_{n}_slide" type="slide" axis="0 -1 0" range="0 {KEY_TRAVEL}" limited="true" stiffness="180" damping="0.4"/>
            <geom name="key_{n}_geom" type="box" size="{KEY_HALF} .004 {KEY_HALF}" rgba="{KEY_RGBA}" mass=".004" contype="1" conaffinity="1"/>
            <geom name="key_{n}_label" type="box" size="{KEY_HALF - 0.0006} .0004 {KEY_HALF - 0.0006}" pos="0 .0042 0" material="key_{n}" class="decor"/>
            <site name="key_{n}_target" pos="0 .02 0" size=".004" rgba="1 .85 .1 .8"/>
          </body>
'''
    hx, hy, hz = HOUSING_HALF
    home = f'''    <body name="home_door" pos="{DOOR_NOMINAL_X} 0 0" childclass="decor">
{door_geoms("home", UNIT)}      <body name="doorlock" pos="{lx} {ly} {lz}">
        <geom name="lock_housing" type="box" pos="0 {hy} 0" size="{hx} {hy} {hz}" rgba=".16 .17 .18 1" contype="1" conaffinity="1"/>
        <geom name="lock_glass" type="box" pos="0 {2 * hy + 0.0002} .01" size=".034 .0002 .054" rgba=".05 .06 .07 1"/>
        <geom name="lock_led" type="box" pos="0 {2 * hy + 0.0006} {LED_Z}" size=".012 .0006 .0035" rgba="{' '.join(map(str, LED_IDLE))}"/>
        <geom name="lock_brand" type="box" pos="0 {2 * hy + 0.0003} -.072" size=".018 .0003 .004" rgba=".55 .56 .58 1"/>
        <geom name="lock_handle_rose" type="cylinder" pos="0 .012 -.21" quat=".7071068 .7071068 0 0" size=".026 .012" rgba=".70 .68 .64 1"/>
        <geom name="lock_handle_lever" type="box" pos=".055 .034 -.21" size=".065 .012 .011" rgba=".74 .72 .68 1"/>
{keys}      </body>
    </body>
'''
    # 이웃집 문
    nb = ""
    for unit, side, x in NEIGHBORS:
        if side == "near":
            nb += f'    <body name="door_{unit}" pos="{x} 0 0" childclass="decor">\n{door_geoms("d" + unit, unit, 1)}{neighbor_lock("d" + unit, 1)}    </body>\n'
        else:
            nb += f'    <body name="door_{unit}" pos="{x} 3.6 0" childclass="decor">\n{door_geoms("d" + unit, unit, -1)}{neighbor_lock("d" + unit, -1)}    </body>\n'
    # 장애물: 택배(상자 + 테이프 띠 + 송장) / 사람(원기둥 + 머리 + 어깨)
    obst = ""
    for i, (kind, size, rgba) in enumerate(OBSTACLES):
        s = [float(v) for v in size.split()]
        h = s[-1]
        if kind == "parcel":
            extra = (f'      <geom name="obs_{i}_tape" type="box" size="{s[0] + .001} .03 {s[2] + .001}" rgba=".78 .70 .52 1" class="decor"/>\n'
                     f'      <geom name="obs_{i}_label" type="box" pos="{s[0] * .3} {-s[1] - .001} {s[2] * .4}" size=".06 .001 .04" rgba=".96 .96 .94 1" class="decor"/>\n')
            g = f'      <geom name="obs_{i}_geom" class="wall" type="box" size="{size}" rgba="{rgba}"/>\n'
        else:
            r = s[0]
            extra = (f'      <geom name="obs_{i}_head" type="sphere" pos="0 0 {h + .11}" size=".10" rgba=".86 .70 .58 1" class="decor"/>\n'
                     f'      <geom name="obs_{i}_hair" type="sphere" pos="0 .01 {h + .14}" size=".095" rgba=".12 .10 .09 1" class="decor"/>\n'
                     f'      <geom name="obs_{i}_shoulder" type="capsule" fromto="{-r - .02} 0 {h - .12} {r + .02} 0 {h - .12}" size=".06" rgba="{rgba}" class="decor"/>\n'
                     f'      <geom name="obs_{i}_legs" type="cylinder" pos="0 0 {-h + .40}" size="{r * .92} .40" rgba=".18 .18 .22 1" class="decor"/>\n')
            g = f'      <geom name="obs_{i}_geom" class="wall" type="cylinder" size="{size}" rgba="{rgba}"/>\n'
        obst += f'    <body name="obs_{i}" pos="{PARK[0] + 2 * i} {PARK[1]} {h}">\n{g}{extra}    </body>\n'
    # 복도 꾸밈
    decor = ""
    for i, x in enumerate([0.1 + 0.6 * k for k in range(13)]):
        decor += f'    <geom name="tile_seam_x_{i}" type="box" pos="{x:.2f} 1.8 .0015" size=".004 1.8 .0015" rgba=".60 .58 .54 1" class="decor"/>\n'
    for i, y in enumerate([0.6 * k for k in range(1, 6)]):
        decor += f'    <geom name="tile_seam_y_{i}" type="box" pos="3.5 {y:.2f} .0015" size="4.0 .004 .0015" rgba=".60 .58 .54 1" class="decor"/>\n'
    for i, x in enumerate((1.0, 3.2, 5.4)):
        decor += (f'    <geom name="ceil_light_{i}" type="box" pos="{x} 1.8 2.535" size=".30 .30 .01" material="glow_light" '
                  f'class="decor" group="3"/>\n'
                  f'    <light name="hall_{i}" pos="{x} 1.8 2.45" dir="0 0 -1" diffuse=".42 .41 .38" specular=".1 .1 .1" '
                  f'attenuation="1 .05 0" castshadow="true"/>\n')
    hall = f'''    <light name="window_light" pos="7.3 1.8 1.8" dir="-1 0 -.3" diffuse=".25 .27 .30" castshadow="false"/>
    <light name="ambient_fill" pos="3.5 1.8 4" dir="0 0 -1" diffuse=".18 .18 .18" castshadow="false" directional="true"/>
    <geom name="wall_panel" class="wall" type="box" pos="3.5 -.05 1.29" size="4.0 .05 1.29" material="wall_paint"/>
    <geom name="wall_far" class="wall" type="box" pos="3.5 3.65 1.29" size="4.0 .05 1.29" material="wall_paint"/>
    <geom name="wall_left" class="wall" type="box" pos="-.55 1.8 1.29" size=".05 1.9 1.29" material="wall_paint"/>
    <geom name="wall_right" class="wall" type="box" pos="7.55 1.8 1.29" size=".05 1.9 1.29" material="wall_paint"/>
    <geom name="ceiling" type="box" pos="3.5 1.8 2.58" size="4.05 1.85 .04" rgba=".93 .92 .89 1" class="decor" group="3"/>
{_trim_xml(DOOR_NOMINAL_X)}{elevator_xml()}    <geom name="window" type="box" pos="7.497 1.8 1.55" size=".003 .8 .55" material="glow_window" class="decor"/>
    <geom name="window_frame_h" type="box" pos="7.494 1.8 1.55" size=".004 .82 .02" rgba=".85 .85 .85 1" class="decor"/>
    <geom name="window_frame_v" type="box" pos="7.494 1.8 1.55" size=".004 .02 .57" rgba=".85 .85 .85 1" class="decor"/>
    <geom name="fire_cabinet" type="box" pos="4.5 3.58 1.15" size=".30 .02 .38" rgba=".78 .12 .10 1" class="decor"/>
    <geom name="fire_sign" type="box" pos="4.5 3.559 1.38" euler="0 0 3.1415927" size=".12 .001 .05" material="fire_sign" class="decor"/>
    <geom name="exit_sign" type="box" pos="7.44 1.8 2.25" size=".01 .16 .06" material="glow_exit" class="decor"/>
{decor}{home}{nb}{obst}'''
    src = src.replace('  </worldbody>', hall + '  </worldbody>', 1)
    # 6) 재질·텍스처
    mats = "".join(f'    <texture name="key_{KEY_NAME[k]}" type="2d" file="key_{KEY_NAME[k]}.png"/>\n'
                   f'    <material name="key_{KEY_NAME[k]}" texture="key_{KEY_NAME[k]}" emission=".15"/>\n' for k in KEYS)
    mats += "".join(f'    <texture name="unit_{u}" type="2d" file="unit_{u}.png"/>\n'
                    f'    <material name="unit_{u}" texture="unit_{u}"/>\n' for u in [UNIT] + [n[0] for n in NEIGHBORS])
    mats += ('    <texture name="fire_sign" type="2d" file="fire.png"/>\n    <material name="fire_sign" texture="fire_sign"/>\n'
             '    <texture name="floor_sign" type="2d" file="floor_12f.png"/>\n    <material name="floor_sign" texture="floor_sign"/>\n'
             '    <texture name="elev_ind" type="2d" file="elev_ind.png"/>\n    <material name="elev_ind" texture="elev_ind" emission=".6"/>\n'
             '    <material name="steel" rgba=".72 .73 .75 1" specular=".9" shininess=".9"/>\n'
             '    <material name="steel_dark" rgba=".55 .56 .58 1" specular=".7" shininess=".7"/>\n'
             '    <material name="call_lit" rgba="1 .62 .25 1" emission=".7"/>\n'
             '    <texture name="floor_tile" type="2d" builtin="checker" rgb1=".74 .72 .67" rgb2=".70 .68 .63" width="512" height="512"/>\n'
             '    <material name="floor_tile" texture="floor_tile" texrepeat="12 6" reflectance=".02"/>\n'
             '    <material name="wall_paint" rgba=".92 .90 .85 1"/>\n'
             '    <material name="glow_light" rgba="1 .98 .92 1" emission="1"/>\n'
             '    <material name="glow_window" rgba=".70 .82 .95 1" emission=".6"/>\n'
             '    <material name="glow_exit" rgba=".10 .70 .30 1" emission=".8"/>\n')
    src = src.replace('  </asset>', mats + '  </asset>', 1)
    # 7) 액추에이터 (팔 7개 뒤에 붙임) + 센서
    src = src.replace('  </actuator>', '''    <velocity name="base_vx" joint="base_x" kv="3000" ctrlrange="-.6 .6" forcerange="-2500 2500"/>
    <velocity name="base_vy" joint="base_y" kv="3000" ctrlrange="-.6 .6" forcerange="-2500 2500"/>
    <velocity name="base_wz" joint="base_yaw" kv="400" ctrlrange="-1.2 1.2" forcerange="-600 600"/>
  </actuator>''', 1)
    sens = "".join(f'    <rangefinder name="lidar_{k:02d}" site="lidar_{k:02d}"/>\n' for k in range(N_LIDAR))
    sens += "".join(f'    <jointpos name="key_{KEY_NAME[k]}_pos" joint="key_{KEY_NAME[k]}_slide"/>\n' for k in KEYS)
    sens += '    <touch name="touch_tip" site="touch_tip"/>\n'
    # 키와 하우징은 겹쳐 있음(키가 하우징 안으로 들어감). 정적 몸체라 부모-자식 충돌 제외가 안 걸려 직접 제외
    excl = "".join(f'    <exclude body1="doorlock" body2="key_{KEY_NAME[k]}"/>\n' for k in KEYS)
    src = src.replace('  <equality>', f'  <contact>\n{excl}  </contact>\n  <equality>', 1)
    src = src.replace('</mujoco>', f'  <sensor>\n{sens}  </sensor>\n</mujoco>')
    src = src.replace('Educational low-poly assembly', 'kw-vip scene_v4 (models/make_scene_v4.py): mobile base + apartment corridor + door lock keypad.\n  Educational low-poly assembly', 1)
    return src


if __name__ == "__main__":
    make_textures()
    DST.write_text(build())
    print("written", DST)
