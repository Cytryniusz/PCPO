import cv2
import kornia as K
import kornia.feature as KF
import numpy as np
import torch
import os
import glob

# ============================================================
# Konfiguracja
# ============================================================
VIDEO_DIR = os.path.join(os.path.dirname(__file__), "superglue_output")
DURATION_SEC = 180          # ile sekund filmu przetwarzac
FRAME_SKIP = 5             # co ktora klatke analizowac (1=kazda, 5=co piata)
RESIZE_FACTOR = 8           # pomniejszenie obrazu (szybsze obliczenia)
TYP_OBRAZOW = 'outdoor'     # 'indoor' lub 'outdoor'
DISPLAY_TIME_MS = 0          # ile ms pokazywac kazda pare klatek
MAP_SIZE = 1000              # rozmiar mapki w pikselach

# ============================================================
# Sciezka do filmu
# ============================================================
VIDEO_PATH = os.path.join(VIDEO_DIR, "VID20260424140520.mp4")
if not os.path.exists(VIDEO_PATH):
    print(f"Nie znaleziono filmu: {VIDEO_PATH}")
    exit(1)
print(f"Uzywam filmu: {VIDEO_PATH}")

# ============================================================
# Inicjalizacja LoFTR
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
matcher = KF.LoFTR(pretrained=TYP_OBRAZOW).eval().to(device)
print(f"LoFTR zaladowany ({TYP_OBRAZOW}) na {device}")

# ============================================================
# Otwarcie filmu
# ============================================================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"Nie moge otworzyc filmu: {VIDEO_PATH}")
    exit(1)

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
max_frames = int(DURATION_SEC * fps)
frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"FPS: {fps:.1f} | Klatki: {total_frames} | Rozmiar: {frame_w}x{frame_h}")
print(f"Przetwarzam: {max_frames} klatek (pierwsze {DURATION_SEC}s)")

# ============================================================
# Macierz kamery K (przyblizona estymacja z rozmiaru klatki)
# Ogniskowa ~= szerokosc klatki, punkt glowny = srodek obrazu
# ============================================================
focal = frame_w  # przyblizona ogniskowa
K_mat = np.array([
    [focal, 0, frame_w / 2],
    [0, focal, frame_h / 2],
    [0, 0, 1]
], dtype=np.float64)

# K dla pomniejszonych obrazow (LoFTR pracuje na zmniejszonych)
K_small = K_mat.copy()
K_small[0, :] /= RESIZE_FACTOR
K_small[1, :] /= RESIZE_FACTOR

print(f"Macierz K (oryginalna):\n{K_mat}")

# Wczytaj pierwsza klatke jako kotwice
ret, prev_frame_bgr = cap.read()
if not ret:
    print("Nie mozna wczytac pierwszej klatki.")
    exit(1)

cv2.namedWindow('LoFTR Film Matching', cv2.WINDOW_NORMAL)
cv2.resizeWindow('LoFTR Film Matching', 1280, 480)

# ============================================================
# Trajektoria (pozycja kamery w 3D)
# ============================================================
# Pozycja pierwszej kamery: R=I, t=0 (poczatek ukladu)
R_global = np.eye(3)
t_global = np.zeros((3, 1))

# Lista pozycji kamery w ukladzie globalnym (x, y, z)
trajectory_3d = [np.array([0.0, 0.0, 0.0])]

frame_idx = 0

while frame_idx < max_frames:
    ret, curr_frame_bgr = cap.read()
    if not ret:
        print("Koniec filmu.")
        break

    frame_idx += 1

    # Pomijaj klatki wedlug FRAME_SKIP
    if frame_idx % FRAME_SKIP != 0:
        continue

    # Przygotowanie obrazow dla LoFTR
    prev_gray = cv2.cvtColor(prev_frame_bgr, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_frame_bgr, cv2.COLOR_BGR2GRAY)

    # Resize
    h, w = prev_gray.shape
    new_h, new_w = int(h / RESIZE_FACTOR), int(w / RESIZE_FACTOR)
    prev_resized = cv2.resize(prev_gray, (new_w, new_h))
    curr_resized = cv2.resize(curr_gray, (new_w, new_h))

    # Konwersja do tensorow
    timg1 = torch.from_numpy(prev_resized).float()[None, None] / 255.0
    timg2 = torch.from_numpy(curr_resized).float()[None, None] / 255.0
    timg1 = timg1.to(device)
    timg2 = timg2.to(device)

    # LoFTR matching
    input_dict = {"image0": timg1, "image1": timg2}
    with torch.inference_mode():
        correspondences = matcher(input_dict)

    mkpts0 = correspondences['keypoints0'].cpu().numpy()
    mkpts1 = correspondences['keypoints1'].cpu().numpy()
    conf = correspondences['confidence'].cpu().numpy()

    # Filtracja — tylko punkty z wysoka pewnoscia
    mask = conf > 0.5
    mkpts0_filt = mkpts0[mask]   # w skali zmniejszonej (dla Essential Matrix)
    mkpts1_filt = mkpts1[mask]

    # Przeskalowanie do oryginalnego rozmiaru (do rysowania)
    mkpts0_draw = (mkpts0_filt * RESIZE_FACTOR).astype(int)
    mkpts1_draw = (mkpts1_filt * RESIZE_FACTOR).astype(int)

    # ============================================================
    # Estymacja pozycji kamery: Essential Matrix + recoverPose
    # ============================================================
    if len(mkpts0_filt) > 10:
        # findEssentialMat na zmniejszonych punktach z K_small
        E, inliers_e = cv2.findEssentialMat(
            mkpts0_filt, mkpts1_filt, K_small,
            method=cv2.RANSAC, prob=0.999, threshold=1.0
        )

        if E is not None and E.shape == (3, 3):
            inliers_e = inliers_e.ravel().astype(bool)
            pts0_in = mkpts0_filt[inliers_e]
            pts1_in = mkpts1_filt[inliers_e]

            if len(pts0_in) > 5:
                # recoverPose daje R i t miedzy dwiema klatkami
                _, R_rel, t_rel, _ = cv2.recoverPose(E, pts0_in, pts1_in, K_small)

                # Akumulacja pozy w ukladzie globalnym:
                # R_global = R_rel @ R_global
                # t_global = R_rel @ t_global + t_rel
                t_global = R_rel @ t_global + t_rel
                R_global = R_rel @ R_global

                # Pozycja kamery w world frame: C = -R^T @ t
                cam_pos = (-R_global.T @ t_global).ravel()
                trajectory_3d.append(cam_pos.copy())
            else:
                trajectory_3d.append(trajectory_3d[-1].copy())
        else:
            trajectory_3d.append(trajectory_3d[-1].copy())
    else:
        trajectory_3d.append(trajectory_3d[-1].copy())

    # Wizualizacja — polaczenie dwoch klatek obok siebie
    prev_vis = prev_frame_bgr.copy()
    curr_vis = curr_frame_bgr.copy()
    combined = np.hstack((prev_vis, curr_vis))

    # Rysowanie linii dopasowan
    offset_x = prev_frame_bgr.shape[1]
    for i in range(len(mkpts0_draw)):
        pt1 = tuple(mkpts0_draw[i])
        pt2 = (mkpts1_draw[i][0] + offset_x, mkpts1_draw[i][1])

        color = (0, 255, 0)  # zielony
        cv2.line(combined, pt1, pt2, color, 1)
        cv2.circle(combined, pt1, 3, (255, 0, 0), -1)  # niebieski
        cv2.circle(combined, pt2, 3, (255, 0, 0), -1)

    # ============================================================
    # Rysowanie mapki trajektorii (prawy dolny rog)
    # Widok z gory: os X kamery -> prawo, os Z kamery -> do przodu
    # ============================================================
    minimap = np.zeros((MAP_SIZE, MAP_SIZE, 3), dtype=np.uint8)
    minimap[:] = (40, 40, 40)

    # Ramka i siatka
    cv2.rectangle(minimap, (0, 0), (MAP_SIZE - 1, MAP_SIZE - 1), (80, 80, 80), 2)
    # Lekka siatka
    grid_step = MAP_SIZE // 5
    for g in range(1, 5):
        cv2.line(minimap, (g * grid_step, 0), (g * grid_step, MAP_SIZE), (55, 55, 55), 1)
        cv2.line(minimap, (0, g * grid_step), (MAP_SIZE, g * grid_step), (55, 55, 55), 1)

    if len(trajectory_3d) > 1:
        traj = np.array(trajectory_3d)
        # Mapka z gory: X -> prawo, Z -> do przodu (w dol mapki)
        tx, tz = traj[:, 0], traj[:, 2]

        margin = 40
        range_x = max(abs(tx.max() - tx.min()), 0.1)
        range_z = max(abs(tz.max() - tz.min()), 0.1)
        scale = min((MAP_SIZE - 2 * margin) / range_x,
                     (MAP_SIZE - 2 * margin) / range_z)

        # Centrowanie
        cx = MAP_SIZE // 2 - int((tx.min() + tx.max()) / 2 * scale)
        cy = MAP_SIZE // 2 - int((tz.min() + tz.max()) / 2 * scale)

        # Rysowanie sciezki (grubsza linia + gradient koloru)
        for i in range(1, len(traj)):
            # Kolor zmienia sie od niebieskiego do cyjanu
            progress = i / max(len(traj) - 1, 1)
            line_color = (int(200 * progress), int(200), int(200 * (1 - progress)))
            p1 = (int(traj[i-1][0] * scale + cx), int(traj[i-1][2] * scale + cy))
            p2 = (int(traj[i][0] * scale + cx), int(traj[i][2] * scale + cy))
            cv2.line(minimap, p1, p2, line_color, 2)

        # Punkt startowy (zielony)
        start_pt = (int(traj[0][0] * scale + cx), int(traj[0][2] * scale + cy))
        cv2.circle(minimap, start_pt, 6, (0, 255, 0), -1)
        cv2.putText(minimap, "START", (start_pt[0] + 8, start_pt[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)

        # Punkt biezacy (czerwony z obwodka)
        curr_pt = (int(traj[-1][0] * scale + cx), int(traj[-1][2] * scale + cy))
        cv2.circle(minimap, curr_pt, 8, (0, 0, 255), -1)
        cv2.circle(minimap, curr_pt, 10, (255, 255, 255), 1)

    # Naklejenie mapki na combined (prawy dolny rog)
    ch, cw = combined.shape[:2]
    pad = 10
    y1 = ch - MAP_SIZE - pad
    y2 = ch - pad
    x1 = cw - MAP_SIZE - pad
    x2 = cw - pad

    # Zabezpieczenie przed wyjsciem poza obraz
    if y1 >= 0 and x1 >= 0:
        roi = combined[y1:y2, x1:x2]
        blended = cv2.addWeighted(roi, 0.25, minimap, 0.75, 0)
        combined[y1:y2, x1:x2] = blended

        # Etykieta mapki
        cv2.putText(combined, "CAMERA TRAJECTORY (top view)", (x1 + 10, y1 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

    # Info na ekranie
    time_sec = frame_idx / fps
    cam_pos_now = trajectory_3d[-1]
    info = (f"LoFTR | Frame {frame_idx}/{max_frames} | {time_sec:.1f}s | "
            f"Matches: {len(mkpts0_draw)} | "
            f"Pos: ({cam_pos_now[0]:.1f}, {cam_pos_now[1]:.1f}, {cam_pos_now[2]:.1f})")
    cv2.putText(combined, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow('LoFTR Film Matching', combined)

    key = cv2.waitKey(DISPLAY_TIME_MS if DISPLAY_TIME_MS > 0 else 1) & 0xFF
    if key == ord('q'):
        print("Przerwano przez uzytkownika (q)")
        break
    elif key == ord('n'):
        prev_frame_bgr = curr_frame_bgr.copy()
        print(f"Nowa kotwica: klatka {frame_idx}")

    # Domyslnie: kotwica przesuwa sie z kazdym krokiem
    prev_frame_bgr = curr_frame_bgr.copy()

cap.release()
cv2.destroyAllWindows()
print(f"Zakonczono. Laczna liczba pozycji: {len(trajectory_3d)}")
