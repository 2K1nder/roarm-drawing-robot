#!/usr/bin/env python3
"""
run.py — всё в одном: поиск порта, калибровка Z (по 3 точкам, сохраняется в файл),
рисование картинки. Заменяет test_port.py + calibrate_z.py + draw_contours.py.
roarm_dobot.py остаётся рядом и не меняется.

Примеры:
  python run.py photo.jpeg              # нарисовать (калибровка берётся из calibration.json)
  python run.py photo.jpeg --preview    # только картинка-превью, робот не нужен
  python run.py photo.jpeg --dry        # прогон над бумагой, ручка не касается
  python run.py --calibrate             # только калибровка
  python run.py photo.jpeg --calibrate  # перекалибровать и сразу рисовать
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CALIB_FILE = os.path.join(BASE_DIR, "calibration.json")
PREVIEW_FILE = os.path.join(BASE_DIR, "preview.png")
DEFAULT_IMAGE = os.path.join(BASE_DIR, "photo.jpg")

# Три точки калибровки Z (мм): углы рабочей области, не лежат на одной прямой
CALIB_POINTS = [(150, -50), (250, -50), (150, 50)]

# Рабочая область руки (мм) — как было в is_in_workspace()
X_MIN, X_MAX = 100, 250
Y_MIN, Y_MAX = -100, 100

DRY_OFFSET = 15      # на сколько мм выше бумаги идёт сухой прогон
INTERNAL_PX = 400    # длинная сторона картинки при обработке (пикселей)

KEYMAP = {'ц': 'w', 'ы': 's', 'у': 'e', 'в': 'd', 'с': 'c', 'щ': 'o', 'з': 'p', 'й': 'q',
          'к': 'r', 'а': 'f'}

# Шаги калибровки (мм)
STEP_FINE = 1     # r / f — точно, у самой бумаги
STEP_MID = 5      # w / s
STEP_BIG = 20     # e / d

# Захват: угол 3.14 = закрыт (предел), 1.08 = открыт
PEN_CLOSED, PEN_OPEN = 3.14, 1.08
PEN_STEP = 0.2    # c / o — шаг угла захвата
GRIP_START = 300  # сила сжатия при включении руки (1000 = максимум мотора)
GRIP_STEP = 100   # когда захват уже закрыт, c прибавляет силу
GRIP_MAX = 600    # выше не ставим, чтобы мотор захвата не перегрелся


def set_grip(device, force):
    device._send({"T": 107, "tor": force})
    time.sleep(0.1)


# ====================== порт ======================
def find_port():
    from serial.tools import list_ports
    found = []
    for p in list_ports.comports():
        text = f"{p.description or ''} {p.manufacturer or ''} {p.device}"
        if "CP210" in text or "UART" in text or "usbserial" in text:
            found.append(p.device)
    if len(found) > 1:
        print("Найдено несколько портов:", found, "— беру первый. Другой: --port ...")
    return found[0] if found else None


# ====================== картинка -> траектории ======================
def load_gray(path):
    data = np.fromfile(path, dtype=np.uint8)   # работает и с русскими буквами в пути
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Не удалось открыть изображение: {path}")
    return img


def smooth_resample(contour, scale, step_mm=2.0, win=7):
    """Сглаживает замкнутый контур и режет его на точки через равные step_mm."""
    pts = contour[:, 0, :].astype(float)
    if len(pts) < 8:
        return None
    pad = win // 2
    ext = np.vstack([pts[-pad:], pts, pts[:pad]])
    k = np.ones(win) / win
    sm = np.column_stack([np.convolve(ext[:, i], k, mode='valid') for i in range(2)])
    sm = np.vstack([sm, sm[:1]])                       # замыкаем
    seg = np.hypot(*np.diff(sm, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    total = cum[-1]
    n = max(8, int(total * scale / step_mm))
    t = np.linspace(0, total, n + 1)
    return np.column_stack([np.interp(t, cum, sm[:, 0]), np.interp(t, cum, sm[:, 1])])


def skeletonize(mask):
    """Утончает линии до 1 пикселя (алгоритм Чжана-Суня)."""
    im = np.pad((mask > 0).astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            n = [np.roll(im, s, (0, 1)) for s in
                 ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))]
            cnt = sum(n)
            trans = sum(((n[i] == 0) & (n[(i + 1) % 8] == 1)).astype(np.uint8) for i in range(8))
            p2, p4, p6, p8 = n[0], n[2], n[4], n[6]
            if step == 0:
                c = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                c = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            kill = (im == 1) & (cnt >= 2) & (cnt <= 6) & (trans == 1) & c
            if kill.any():
                im[kill] = 0
                changed = True
        if not changed:
            return im[1:-1, 1:-1]


def trace_skeleton(sk):
    """Линии в 1 пиксель -> цепочки точек (x, y). На развилках идём как можно прямее."""
    left = {(int(x), int(y)) for y, x in zip(*np.nonzero(sk))}
    nb = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    full = set(left)

    def around(p, pool):
        return [(p[0] + dx, p[1] + dy) for dx, dy in nb if (p[0] + dx, p[1] + dy) in pool]

    def walk(p):
        line = [p]
        while True:
            opts = around(line[-1], left)
            if not opts:
                return line
            back = line[max(0, len(line) - 6)]
            vx, vy = line[-1][0] - back[0], line[-1][1] - back[1]

            def score(q):
                dx, dy = q[0] - line[-1][0], q[1] - line[-1][1]
                return (vx * dx + vy * dy) / math.hypot(dx, dy) - 0.01 * math.hypot(dx, dy)
            q = max(opts, key=score)
            left.discard(q)
            line.append(q)

    out = []
    ends = sorted(p for p in left if len(around(p, full)) == 1)
    while left:
        start = next((p for p in ends if p in left), None)
        if start is None:
            start = min(left)
        left.discard(start)
        a = walk(start)
        b = walk(start)                                # вторая сторона, если начали с середины
        line = b[:0:-1] + a
        # присоединяем концы к соседней, уже пройденной линии, чтобы не было щелей
        used = full - left - set(line)
        for end in (0, -1):
            near = around(line[end], used)
            if near and len(line) > 2:
                line.insert(0, near[0]) if end == 0 else line.append(near[0])
        if len(line) > 8 and max(abs(line[0][0] - line[-1][0]), abs(line[0][1] - line[-1][1])) <= 1:
            line.append(line[0])                       # замкнутая линия
        out.append(np.array(line, float))
    return out


def smooth_open(pts, scale, step_mm, win=7):
    """Сглаживает незамкнутую линию, концы остаются на месте."""
    if len(pts) < 3:
        return None
    pad = win // 2
    ext = np.vstack([2 * pts[0] - pts[1:pad + 1][::-1], pts, 2 * pts[-1] - pts[-pad - 1:-1][::-1]]) \
        if len(pts) > pad else pts
    sm = pts
    if len(ext) > len(pts):
        k = np.ones(win) / win
        sm = np.column_stack([np.convolve(ext[:, i], k, mode='valid') for i in range(2)])
    cum = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(sm, axis=0).T))])
    n = max(1, math.ceil(cum[-1] * scale / step_mm))
    t = np.linspace(0, cum[-1], n + 1)
    return np.column_stack([np.interp(t, cum, sm[:, 0]), np.interp(t, cum, sm[:, 1])])


def split_thin_thick(ink, max_px):
    """Делит рисунок на тонкие линии и крупные закрашенные области."""
    d = cv2.distanceTransform(cv2.copyMakeBorder(ink, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0),
                              cv2.DIST_L2, 5)[1:-1, 1:-1]
    rad = max_px / 2
    core = (d > rad).astype(np.uint8)
    size = 2 * int(math.ceil(rad)) + 3
    thick = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    thick = cv2.bitwise_and(thick * 255, ink)
    return cv2.bitwise_and(ink, cv2.bitwise_not(thick)), thick


def order_paths(paths, start):
    """Рисуем ближайшую линию следующей. Замкнутую — с ближайшей точки, открытую — с ближайшего конца."""
    rem, opened = [], []
    for p in paths:
        (rem if np.hypot(*(p[0] - p[-1])) < 1e-6 else opened).append(p)
    rem = [p[:-1] for p in rem]                        # убираем дубль замыкающей точки
    out, cur = [], np.array(start, float)
    while rem or opened:
        best = None
        for j, p in enumerate(rem):
            d = np.hypot(*(p - cur).T)
            i = int(d.argmin())
            if best is None or d[i] < best[0]:
                best = (d[i], j, i)
        b_open = None
        for j, p in enumerate(opened):
            for rev in (False, True):
                d = np.hypot(*(p[-1 if rev else 0] - cur))
                if b_open is None or d < b_open[0]:
                    b_open = (d, j, rev)
        if best is None or (b_open is not None and b_open[0] < best[0]):
            _, j, rev = b_open
            p = opened.pop(j)
            p = p[::-1] if rev else p
            out.append(p)
            cur = p[-1]
            continue
        _, j, i = best
        p = np.roll(rem.pop(j), -i, axis=0)
        p = np.vstack([p, p[:1]])
        out.append(p)
        cur = p[0]
    return out


def build_paths(image_path, size_mm, xc, yc, rotate, mirror, step_mm, min_area,
                outline=False, line_mm=4.0):
    img = load_gray(image_path)
    if rotate == 90:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif rotate == 180:
        img = cv2.rotate(img, cv2.ROTATE_180)
    elif rotate == 270:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if mirror:
        img = cv2.flip(img, 1)

    h0, w0 = img.shape
    k = INTERNAL_PX / max(h0, w0)                      # сохраняем пропорции
    img = cv2.resize(img, (max(1, round(w0 * k)), max(1, round(h0 * k))),
                     interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    h, w = binary.shape
    scale = size_mm / max(h, w)                        # мм на пиксель
    ink = cv2.bitwise_not(binary)
    raw = []
    if not outline:                                    # тонкие линии — один раз, по середине
        thin, ink = split_thin_thick(ink, line_mm / scale)
        for line in trace_skeleton(skeletonize(thin)):
            if np.hypot(*np.diff(line, axis=0).T).sum() * scale < 2.0:
                continue                               # мелкий мусор короче 2 мм
            if np.array_equal(line[0], line[-1]):
                raw.append(smooth_resample(line[:-1][:, None, :], scale, step_mm))
            else:
                raw.append(smooth_open(line, scale, step_mm))
    contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    paths = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        raw.append(smooth_resample(c, scale, step_mm))
    for pts in raw:
        if pts is None:
            continue
        # Пиксели -> мм. Картинка «верхом» вперёд (от основания руки), если смотреть из-за руки.
        x = xc + (h / 2 - pts[:, 1]) * scale
        y = yc - (pts[:, 0] - w / 2) * scale
        paths.append(np.column_stack([x, y]))

    if not paths:
        raise ValueError("Контуры не найдены. Проверь картинку или уменьши --min-area.")
    return order_paths(paths, (xc, yc))


def check_bounds(paths):
    a = np.vstack(paths)
    bad = (a[:, 0] < X_MIN - 1) | (a[:, 0] > X_MAX + 1) | (a[:, 1] < Y_MIN - 1) | (a[:, 1] > Y_MAX + 1)
    if bad.any():
        raise ValueError(
            f"Рисунок выходит за рабочую область: x {a[:,0].min():.0f}..{a[:,0].max():.0f}, "
            f"y {a[:,1].min():.0f}..{a[:,1].max():.0f}. Допустимо x {X_MIN}..{X_MAX}, y {Y_MIN}..{Y_MAX}. "
            f"Уменьши --size или сдвинь --xc/--yc.")


def save_preview(paths, filename):
    """Вид сверху из-за спины руки: рука внизу, вперёд = вверх, влево = +Y."""
    k = 4
    W, H = (Y_MAX - Y_MIN) * k, (X_MAX + 10 - X_MIN) * k
    canvas = np.full((H, W, 3), 255, np.uint8)
    cv2.rectangle(canvas, (0, 0), (W - 1, H - 1), (200, 200, 200), 1)
    cv2.putText(canvas, "robot base", (W // 2 - 50, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    for p in paths:
        u = ((Y_MAX - p[:, 1]) * k).astype(np.int32)
        v = ((X_MAX + 10 - p[:, 0]) * k).astype(np.int32)
        cv2.polylines(canvas, [np.column_stack([u, v])], False, (0, 0, 200), 2)
        cv2.circle(canvas, (int(u[0]), int(v[0])), 3, (0, 150, 0), -1)   # старт контура
    cv2.imencode(".png", canvas)[1].tofile(filename)


# ====================== калибровка ======================
def fit_plane(p1, p2, p3):
    A = np.array([[x, y, 1] for x, y, _ in (p1, p2, p3)], float)
    zs = np.array([z for *_, z in (p1, p2, p3)], float)
    a, b, c = np.linalg.solve(A, zs)
    return lambda x, y: a * x + b * y + c


def load_calibration():
    if not os.path.isfile(CALIB_FILE):
        return None
    try:
        with open(CALIB_FILE, encoding="utf-8") as f:
            data = json.load(f)
        if len(data["points"]) == 3 and "pen_t" in data:
            return data
    except (ValueError, KeyError):
        pass
    print("⚠️ calibration.json повреждён — нужна новая калибровка.")
    return None


def calibrate(device):
    print("\n=== Калибровка высоты Z по 3 точкам ===")
    print("В каждой точке опусти ручку до лёгкого касания бумаги.")
    print(f"  [e] вниз {STEP_BIG} мм   [d] вверх {STEP_BIG} мм\n"
          f"  [w] вниз {STEP_MID} мм    [s] вверх {STEP_MID} мм\n"
          f"  [r] вниз {STEP_FINE} мм    [f] вверх {STEP_FINE} мм   (у самой бумаги)\n"
          "  [o] разжать захват   [c] сжать (когда закрыт — сжимает сильнее)\n"
          "  [p] показать позу   [q] точка готова\n"
          "Для пружинной ручки: опусти до касания, дальше пружина всё компенсирует.")
    points, z, grip = [], 0.0, GRIP_START
    set_grip(device, grip)
    for i, (x, y) in enumerate(CALIB_POINTS, 1):
        print(f"\n--- Точка {i}/{len(CALIB_POINTS)}: x={x}, y={y} ---")
        device.move_to(x, y, z + 20, 0)
        device.move_to(x, y, z, 0)
        while True:
            print(f"Z={z:.1f}  захват t={device.pen_t:.2f}  сила={grip}")
            key = input("Команда (e/d/w/s/r/f/c/o/p/q): ").lower().strip()
            key = KEYMAP.get(key, key)
            if key == 'q':
                break
            elif key == 'w':
                z -= STEP_MID
            elif key == 's':
                z += STEP_MID
            elif key == 'e':
                z -= STEP_BIG
            elif key == 'd':
                z += STEP_BIG
            elif key == 'r':
                z -= STEP_FINE
            elif key == 'f':
                z += STEP_FINE
            elif key == 'c':
                if device.pen_t < PEN_CLOSED:
                    device.pen_t = min(PEN_CLOSED, device.pen_t + PEN_STEP)
                elif grip < GRIP_MAX:
                    grip += GRIP_STEP
                    set_grip(device, grip)
                    print(f"Захват уже закрыт — сжимаю сильнее: {grip}")
                else:
                    print("Это максимум. Если ручка болтается, намотай на неё скотч или резинку.")
            elif key == 'o':
                device.pen_t = max(PEN_OPEN, device.pen_t - PEN_STEP)
                if grip != GRIP_START:
                    grip = GRIP_START
                    set_grip(device, grip)
            elif key == 'p':
                print("Поза (x, y, z, t):", device.pose())
                continue
            else:
                print("Неверная команда.")
                continue
            device.move_to(x, y, z, 0)
            time.sleep(0.3)
        points.append([x, y, z])
        z += 10                                        # следующую точку начинаем чуть выше
        device.move_to(x, y, z, 0)

    data = {"pen_t": round(device.pen_t, 2), "grip": grip, "points": points}
    with open(CALIB_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"\n✅ Калибровка сохранена: {CALIB_FILE}")
    return data


# ====================== рисование ======================
def draw(device, paths, z_at, lift, press, speed, dry):
    off = DRY_OFFSET if dry else 0.0

    def z_down(x, y):
        return z_at(x, y) - press + off

    def z_up(x, y):
        return z_at(x, y) + lift + off

    for n, path in enumerate(paths, 1):
        x, y = path[0]
        device.move_to(x, y, z_up(x, y), 0)
        device.move_to(x, y, z_down(x, y), 0)
        time.sleep(0.15)                               # даём ручке «сесть»
        prev = path[0]
        for x, y in path[1:]:
            d = math.dist(prev, (x, y))
            device.move_to(x, y, z_down(x, y), 0)
            time.sleep(max(0.0, d / speed - 0.02))     # скорость ~ speed мм/с
            prev = (x, y)
        time.sleep(0.1)
        x, y = path[-1]
        device.move_to(x, y, z_up(x, y), 0)
        print(f"  линия {n}/{len(paths)}")


# ====================== main ======================
def main():
    ap = argparse.ArgumentParser(description="Рисование картинки роботом RoArm одной командой")
    ap.add_argument("image", nargs="?", help="путь к картинке (по умолчанию photo.jpeg рядом со скриптом)")
    ap.add_argument("--port", help="COM9 / /dev/cu.usbserial-120 / 192.168.4.1 (по умолчанию ищется сам)")
    ap.add_argument("--calibrate", action="store_true", help="пройти калибровку заново")
    ap.add_argument("--preview", action="store_true", help="сохранить preview.png и выйти (робот не нужен)")
    ap.add_argument("--dry", action="store_true", help="сухой прогон над бумагой")
    ap.add_argument("--size", type=float, default=100, help="длинная сторона рисунка, мм (100)")
    ap.add_argument("--xc", type=float, default=200, help="центр рисунка по X, мм (200)")
    ap.add_argument("--yc", type=float, default=0, help="центр рисунка по Y, мм (0)")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0, help="повернуть картинку")
    ap.add_argument("--mirror", action="store_true", help="отзеркалить картинку по горизонтали")
    ap.add_argument("--speed", type=float, default=15, help="скорость рисования, мм/с (15)")
    ap.add_argument("--step", type=float, default=2.0, help="шаг точек, мм (2, максимум 4)")
    ap.add_argument("--lift", type=float, default=8, help="подъём ручки между линиями, мм (8)")
    ap.add_argument("--press", type=float, default=0, help="на сколько мм вдавить ниже касания (для пружины 2-3)")
    ap.add_argument("--min-area", type=float, default=80, help="отбрасывать контуры меньше N px² (80)")
    ap.add_argument("--outline", action="store_true", help="старый способ: обводить края каждой линии (двойной проход)")
    ap.add_argument("--line", type=float, default=4.0, help="линии тоньше N мм рисовать одним проходом (4)")
    args = ap.parse_args()
    args.step = min(args.step, 4.0)   # шаг > 5 мм включил бы медленный режим move_to

    # 1. Готовим траектории ДО подключения к роботу — ошибки видны сразу
    paths = None
    if args.image or not args.calibrate:
        image = args.image or DEFAULT_IMAGE
        if not os.path.isfile(image):
            print(f"❗ Файл не найден: {image}")
            sys.exit(1)
        try:
            paths = build_paths(image, args.size, args.xc, args.yc, args.rotate, args.mirror,
                                args.step, args.min_area, args.outline, args.line)
            check_bounds(paths)
        except ValueError as e:
            print("❗", e)
            sys.exit(1)
        length = sum(np.hypot(*np.diff(p, axis=0).T).sum() for p in paths)
        print(f"📷 {os.path.basename(image)}: {len(paths)} линий, {length:.0f} мм пути, "
              f"≈{length / args.speed / 60 + len(paths) * 0.1:.1f} мин")
        if args.preview:
            save_preview(paths, PREVIEW_FILE)
            print(f"🖼️ Превью: {PREVIEW_FILE} (вид сверху, рука внизу)")
            return

    # 2. Подключение
    port = args.port or find_port()
    if not port:
        print("❗ Порт CP210x не найден. Проверь кабель/драйвер или укажи --port.")
        sys.exit(1)
    print(f"🔌 Порт: {port}")

    from roarm_dobot import Dobot
    saved = None if args.calibrate else load_calibration()
    device = None
    try:
        device = Dobot(port=port, pen_t=saved["pen_t"] if saved else 3.14)
        time.sleep(1)

        # 3. Калибровка (если нет сохранённой или запрошена)
        if saved is None:
            calib = calibrate(device)
        else:
            calib = saved
            device.pen_t = calib["pen_t"]
            set_grip(device, min(GRIP_MAX, calib.get("grip", GRIP_START)))
            print(f"✅ Калибровка из файла: PEN_T={calib['pen_t']}, "
                  f"Z={[round(p[2], 1) for p in calib['points']]}")

        if paths is None:
            return

        zs = [p[2] for p in calib["points"]]
        if max(zs) - min(zs) > 15:
            print("⚠️ Z в трёх точках различается больше чем на 15 мм — проверь калибровку (бумага ровная?).")
        z_at = fit_plane(*calib["points"])

        # 4. Рисуем
        input("\nРучка зажата так же, как при калибровке, бумага приклеена? Enter — старт, Ctrl+C — отмена. ")
        device.move_to(args.xc, args.yc, z_at(args.xc, args.yc) + args.lift + 30, 0)
        print("🖌️ Рисую..." + (" (сухой прогон)" if args.dry else ""))
        draw(device, paths, z_at, args.lift, args.press, args.speed, args.dry)
        device.move_to(args.xc, args.yc, z_at(args.xc, args.yc) + args.lift + 30, 0)
        print("✅ Готово!")

    except KeyboardInterrupt:
        print("\n⛔ Остановлено вручную.")
    finally:
        if device:
            try:
                if device.last:
                    device.move_to(device.last[0], device.last[1], device.last[2] + 20, 0)  # ручку вверх
            except Exception:
                pass
            device.close()
            print("🔌 RoArm отключена.")


if __name__ == "__main__":
    main()