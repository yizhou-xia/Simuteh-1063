"""geometri.py: normalisasi geometri dan penjajaran citra SIMUTEH (P10)."""
import json
import cv2
import numpy as np

PARAM_GEO = {
    "detektor": "SIFT",      # "SIFT" atau "ORB"
    "rasio_lowe": 0.75,      # uji rasio Lowe
    "ambang_ransac": 5.0,    # piksel
    "inlier_min": 15,        # syarat mutu: jumlah inlier minimum
    "rasio_inlier_min": 0.3, # syarat mutu: inlier / pasangan baik
    "ukuran_daun": (512, 256),
}


def sudut_daun(mask):
    """Sudut sumbu panjang daun (derajat) dari momen orde dua mask."""
    m = cv2.moments((mask > 0).astype(np.uint8), True)
    return 0.5 * np.degrees(np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"]))


def normalisasi_orientasi(img, mask, ukuran=None):
    """Memutar citra di pusat daun agar sumbu panjang daun mendatar, lalu memotong
    kotak pembatas dan mengubahnya ke ukuran tetap. Mengembalikan (citra, mask, sudut)."""
    ukuran = ukuran or PARAM_GEO["ukuran_daun"]
    m = cv2.moments((mask > 0).astype(np.uint8), True)
    pusat = (m["m10"] / m["m00"], m["m01"] / m["m00"])
    a = sudut_daun(mask)
    h, w = mask.shape
    M = cv2.getRotationMatrix2D(pusat, a, 1.0)
    img_r = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mask_r = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST)
    x, y, bw, bh = cv2.boundingRect((mask_r > 0).astype(np.uint8))
    potong = lambda z, f: cv2.resize(z[y:y + bh, x:x + bw], ukuran, interpolation=f)
    return potong(img_r, cv2.INTER_AREA), potong(mask_r, cv2.INTER_NEAREST), a


def urutkan_sudut(p):
    """Urutan kiri atas, kanan atas, kanan bawah, kiri bawah."""
    p = p.reshape(4, 2).astype(np.float32)
    s, d = p.sum(1), np.diff(p, axis=1).ravel()
    return np.float32([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]])


def cari_nampan(foto):
    """Empat sudut nampan terang di atas meja gelap: Otsu kanal V, kontur terbesar, approxPolyDP."""
    v = cv2.cvtColor(foto, cv2.COLOR_BGR2HSV)[:, :, 2]
    _, b = cv2.threshold(cv2.GaussianBlur(v, (7, 7), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    c = max(cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    a = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
    return urutkan_sudut(a) if len(a) == 4 else None


def luruskan_nampan(foto, sudut, ukuran=(640, 480)):
    w, h = ukuran
    H = cv2.getPerspectiveTransform(sudut, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return cv2.warpPerspective(foto, H, (w, h)), H


def jajarkan(img1, img2, p=None):
    """Mencari H yang memetakan img1 ke img2: titik kunci, uji rasio Lowe, RANSAC.
    Mengembalikan kamus berisi H, jumlah pasangan, inlier, rasio inlier, dan status layak."""
    p = {**PARAM_GEO, **(p or {})}
    g1, g2 = [cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) if i.ndim == 3 else i for i in (img1, img2)]
    if p["detektor"] == "ORB":
        det, norma = cv2.ORB_create(2000), cv2.NORM_HAMMING
    else:
        det, norma = cv2.SIFT_create(), cv2.NORM_L2
    k1, d1 = det.detectAndCompute(g1, None)
    k2, d2 = det.detectAndCompute(g2, None)
    hasil = {"H": None, "baik": 0, "inlier": 0, "rasio_inlier": 0.0, "layak": False,
             "kp1": k1, "kp2": k2, "pasangan": []}
    if d1 is None or d2 is None or len(k1) < 2 or len(k2) < 2:
        return hasil
    pasang = cv2.BFMatcher(norma).knnMatch(d1, d2, k=2)
    baik = [m for m, n in (q for q in pasang if len(q) == 2) if m.distance < p["rasio_lowe"] * n.distance]
    hasil.update(baik=len(baik), pasangan=baik)
    if len(baik) < 4:
        return hasil
    p1 = np.float32([k1[m.queryIdx].pt for m in baik])
    p2 = np.float32([k2[m.trainIdx].pt for m in baik])
    H, mk = cv2.findHomography(p1, p2, cv2.RANSAC, p["ambang_ransac"])
    if H is None:
        return hasil
    inlier = int(mk.sum())
    hasil.update(H=H, inlier=inlier, rasio_inlier=inlier / len(baik), mask_inlier=mk.ravel().astype(bool),
                 layak=inlier >= p["inlier_min"] and inlier / len(baik) >= p["rasio_inlier_min"])
    return hasil


def galat_reproyeksi(H, H_benar, w, h, n=9):
    """Rata-rata jarak (piksel) titik kisi yang dipetakan H dan H sebenarnya."""
    xs, ys = np.meshgrid(np.linspace(0, w, n), np.linspace(0, h, n))
    P = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])
    a, b = H_benar @ P, H @ P
    return float(np.sqrt(((a[:2] / a[2] - b[:2] / b[2]) ** 2).sum(0)).mean())


def simpan_param(p, path="../hasil/param_geometri.json"):
    with open(path, "w") as f:
        json.dump({**PARAM_GEO, **p}, f, indent=2)
