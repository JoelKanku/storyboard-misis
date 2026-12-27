import os
import re
import glob
import itertools
import numpy as np
import pandas as pd
import cv2
from insightface.app import FaceAnalysis


def compute_cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    return float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))


def compute_shoulder_delta_e(img_bgr_1: np.ndarray, img_bgr_2: np.ndarray, bbox1, bbox2) -> float:
    """Calcule la différence de couleur Delta E (CIE Lab) entre les zones des épaules."""
    def extract_shoulder_lab(img_bgr, bbox):
        h, w, _ = img_bgr.shape
        x1, y1, x2, y2 = map(int, bbox)
        face_w = x2 - x1
        face_h = y2 - y1
        sy1 = min(h - 1, y2 + int(0.15 * face_h))
        sy2 = min(h, y2 + int(0.65 * face_h))
        lx1 = max(0, x1 - int(0.8 * face_w))
        lx2 = max(lx1 + 1, x1)
        rx1 = min(w - 1, x2)
        rx2 = min(w, x2 + int(0.8 * face_w))

        if sy2 <= sy1:
            return None
        left_patch = img_bgr[sy1:sy2, lx1:lx2]
        right_patch = img_bgr[sy1:sy2, rx1:rx2]
        patches = [p for p in (left_patch, right_patch) if p.size > 0]
        if not patches:
            return None
        lab_means = [
            cv2.cvtColor(p.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB).reshape(-1, 3).mean(axis=0)
            for p in patches
        ]
        return np.mean(lab_means, axis=0)

    lab1 = extract_shoulder_lab(img_bgr_1, bbox1)
    lab2 = extract_shoulder_lab(img_bgr_2, bbox2)
    if lab1 is None or lab2 is None:
        return np.nan
    return float(np.linalg.norm(lab1 - lab2))


SHOTS = {1: "wide", 2: "medium", 3: "close", 4: "medium", 5: "close", 6: "medium"}


def largest_face(app: FaceAnalysis, img):
    faces = app.get(img)
    if not faces:
        return None
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def evaluate_configuration(app, ref_emb, ctrl_emb, image_paths, tau=0.4, with_delta_e=False):
    found = {}  # (cadre, graine) -> (image, visage)
    for path in sorted(image_paths):
        m = re.search(r"frame(\d+)_seed(\d+)", os.path.basename(path))
        img = cv2.imread(path)
        if m is None or img is None:
            raise ValueError(f"Fichier illisible ou mal nommé : {path}")
        face = largest_face(app, img)
        if face is not None:
            found[(int(m[1]), int(m[2]))] = (img, face)

    n_total = len(image_paths)
    embs = [f.normed_embedding for _, f in found.values()]
    sim_refs = [compute_cosine_similarity(e, ref_emb) for e in embs]
    sim_ctrls = [compute_cosine_similarity(e, ctrl_emb) for e in embs]
    pairs = [compute_cosine_similarity(a, b) for a, b in itertools.combinations(embs, 2)]

    result = {
        "detected": f"{len(found)}/{n_total}",
        "S_ref": np.mean(sim_refs) if embs else np.nan,
        "S_ref_ctrl": np.mean(sim_ctrls) if embs else np.nan,
        "S_pair": np.mean(pairs) if pairs else np.nan,
        "R_tau": f"{sum(s >= tau for s in sim_refs)}/{n_total}",  # équation (5) : référence
    }

    # Hauteur du visage par type de plan (tableau III)
    for shot in ("wide", "medium", "close"):
        ratios = [(f.bbox[3] - f.bbox[1]) / img.shape[0] * 100
                  for (n, _), (img, f) in found.items() if SHOTS[n] == shot]
        result[f"face_{shot}_pct"] = np.mean(ratios) if ratios else np.nan

    # Delta E : toutes les paires de cadres, à graine égale
    if with_delta_e:
        des = [compute_shoulder_delta_e(found[a][0], found[b][0], found[a][1].bbox, found[b][1].bbox)
               for a, b in itertools.combinations(sorted(found), 2) if a[1] == b[1]]
        des = [d for d in des if not np.isnan(d)]
        result["delta_E"] = np.mean(des) if des else np.nan
    return result


if __name__ == "__main__":
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))

    ref_img = cv2.imread("../data/reference_visage_recadre.png")
    ctrl_img = cv2.imread("../data/control_visage.png")
    if ref_img is None:
        raise SystemExit("Photo de référence introuvable")
    ref_emb = largest_face(app, ref_img).normed_embedding
    if ctrl_img is None:
        print("Attention : photo de contrôle absente, S_ref_ctrl ne sera pas calculé")
        ctrl_emb = np.full_like(ref_emb, np.nan)
    else:
        ctrl_emb = largest_face(app, ctrl_img).normed_embedding

    results = {}
    for cfg in ["A", "B_06", "B_08", "C", "C2"]:
        imgs = glob.glob(f"../data/frames_{cfg}/*.png")
        if not imgs:
            print(f"Configuration {cfg} : aucune image")
            continue
        results[cfg] = evaluate_configuration(app, ref_emb, ctrl_emb, imgs,
                                              with_delta_e=cfg in ("C", "C2"))

    df = pd.DataFrame.from_dict(results, orient="index").round(3)
    print(df.to_string())
    df.to_csv("../data/metrics_summary.csv")
