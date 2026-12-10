#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
specnorm2_mk_auto.py
--------------------
PyQt5 + Matplotlib tabanlı, her ideal sentetik ve her ham tayf için ayrı
continuum/tepe noktaları ve soğurma çizgisi/bölgesi seçimine dayalı etkileşimli
tayf süreklilik normalizasyonu ve sentetik tayf eşleştirme aracı.

Temel Özellikler:
1. İdeal Sentetikler & Ham Tayflar İçin Bağımsız Seçim (Birleştirmesiz):
  - 0. pencerede ham tayf klasörü, sentetik ızgara klasörü ve ideal/referans
     sentetik klasörü (veya çoklu dosya) yüklenir.
  - 1. pencerede her ideal sentetik için ayrı ayrı continuum/yerel tepe
     noktaları (Mod 1 - tek tık) ve soğurma çizgileri/bölgeleri (Mod 2 - A1-A2-A3)
     işaretlenir. Dip dibe çizgiler veya yakın noktalar kesinlikle birleştirilmez;
     her çizgi ve alan kendine özgü korunur.
  - 2. pencerede RV1 ölçüm çizgileri (Mod 1), aktif ham tayfa özgü soğurma
     bölgeleri (Mod 2) ve aktif ham tayfa özgü göreli continuum / yerel tepe
     noktaları (Mod 3 - tek tık) birleştirme yapılmadan seçilir.
2. 3. Pencerede İdeal Sentetikler Arası Denkleştirme & Alan Ortalaması:
  - Farklı ideal sentetiklerde işaretlenen tepe/süreklilik noktaları birebir
     eşleştirilerek denkleştirilir (aynı sentetikteki noktalar birleştirilmez).
  - Farklı ideal sentetiklerde işaretlenen aynı soğurma çizgilerinin [w1, w2]
     alanları birebir eşleştirilerek ortalaması alınır; dip dibe çizgiler ayrı
     tutulur ve aktif ham tayfın seçimleriyle karşılaştırılır.
3. 4. Pencere İterasyon Modları & İlerleme Çubuğu:
  - Aktif ham tayfın ve denkleştirilen ideal sentetik noktalarının/bölgelerinin
     hedeflenmesiyle asıl sentetik klasörü üzerinden 3 parametreli optimizasyon,
  - Ekrandaki mevcut 3'lü değer (Yarıçap, Köprü Gücü, Düğüm Adımı) sabit
     tutularak tüm sentetiklerin iterasyonla taranması ve sıralanması,
  - Aktif çift için 3 parametre optimizasyonu.
4. Otomatik & Manuel Oturum Kaydı (.json), Çoklu Monitör Uyumu, Serbest Pencere
   Boyutlandırma, Sürüklenebilir Grafik Bölmesi ve Klavye/Fare Kısayolları.
"""

import os
import re
import sys
import glob
import json
import time
import numpy as np

from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from PyQt5.QtCore import Qt, QEvent, QRect, QSize, QPoint
from PyQt5.QtGui import QFont, QCursor
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QLayout,
    QSizePolicy,
    QPushButton,
    QLabel,
    QLineEdit,
    QFileDialog,
    QMessageBox,
    QStackedWidget,
    QFrame,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QAbstractItemView,
    QDoubleSpinBox,
    QSpinBox,
    QTextEdit,
    QProgressBar,
)

import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure


C_KMS = 299792.458
UPPER_ALLOWANCE = 0.001
SYN_ALIGN_TOL_NM = 0.05


# ==============================================================================
# YARDIMCI I/O VE TAYF İŞLEME FONKSİYONLARI
# ==============================================================================

def natural_sort_key(path_str):
    base = os.path.basename(path_str)
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", base)]


def load_two_or_three_col_spectrum(filepath):
    """
    2 veya 3 sütunlu (wave, flux[, err]) ASCII tayf dosyasını okur.
    Başlık veya yorum satırlarını otomatik atlar.
    """
    waves = []
    fluxes = []
    errs = []
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("!"):
                continue
            parts = s.replace(",", " ").split()
            if len(parts) < 2:
                continue
            try:
                w = float(parts[0])
                fl = float(parts[1])
                er = float(parts[2]) if len(parts) >= 3 else np.nan
                if np.isfinite(w) and np.isfinite(fl):
                    waves.append(w)
                    fluxes.append(fl)
                    errs.append(er)
            except ValueError:
                continue

    if len(waves) < 10:
        raise ValueError(f"Geçerli tayf verisi okunamadı: {filepath}")

    w_arr = np.asarray(waves, dtype=float)
    f_arr = np.asarray(fluxes, dtype=float)
    e_arr = np.asarray(errs, dtype=float)

    order = np.argsort(w_arr)
    w_arr = w_arr[order]
    f_arr = f_arr[order]
    e_arr = e_arr[order]

    uniq = np.concatenate(([True], np.diff(w_arr) > 1e-9))
    return w_arr[uniq], f_arr[uniq], e_arr[uniq]


def shift_wavelength_by_rv(wave_rest, rv_kms):
    """Durgun dalga boyunu RV (km/s) ile gözlenen dalga boyuna kaydırır."""
    return wave_rest * (1.0 + float(rv_kms) / C_KMS)


def rest_wavelength_from_obs(wave_obs, rv_kms):
    """Gözlenen dalga boyunu RV (km/s) ile durgun dalga boyuna geri çeker."""
    denom = max(1.0 + float(rv_kms) / C_KMS, 1e-6)
    return wave_obs / denom


def interpolate_synthetic_to_grid(w_obs, w_syn_rest, f_syn, rv_kms):
    """Sentetik tayfı RV1 ile kaydırıp gözlenen dalga boyu ızgarasına enterpole eder."""
    w_syn_shifted = shift_wavelength_by_rv(w_syn_rest, rv_kms)
    f_interp = np.interp(w_obs, w_syn_shifted, f_syn, left=1.0, right=1.0)
    return np.clip(f_interp, 0.01, 1.05)


def measure_line_centroid_bisector(w_sub, f_sub):
    """
    A1-A2-A3 aralığında yerel süreklilik normalize edip çekirdek ağırlıklı merkez (centroid)
    ve maksimum soğurma derinliğini hesaplar.
    """
    if len(w_sub) < 5:
        idx = int(np.argmin(f_sub))
        return float(w_sub[idx]), 0.0

    k_edge = max(2, min(4, len(w_sub) // 6))
    w_edges = np.concatenate([w_sub[:k_edge], w_sub[-k_edge:]])
    f_edges = np.concatenate([f_sub[:k_edge], f_sub[-k_edge:]])
    if len(w_edges) >= 2 and (w_edges[-1] - w_edges[0]) > 1e-7:
        sl, ic = np.polyfit(w_edges, f_edges, 1)
        cont = sl * w_sub + ic
    else:
        cont = np.full_like(w_sub, float(np.max(f_sub)))

    cont = np.maximum(cont, 1e-9)
    norm_local = f_sub / cont
    depth = np.maximum(0.0, 1.0 - norm_local)
    max_depth = float(np.max(depth))
    if max_depth <= 1e-5:
        idx = int(np.argmin(f_sub))
        return float(w_sub[idx]), 0.0

    core_mask = depth >= (0.45 * max_depth)
    if np.sum(core_mask) >= 3:
        weights = (depth[core_mask]) ** 2
        w_cent = float(np.sum(w_sub[core_mask] * weights) / np.sum(weights))
    else:
        idx = int(np.argmin(norm_local))
        w_cent = float(w_sub[idx])

    return w_cent, max_depth


def normalize_intervals_list(intervals):
    """
    Aralıkları birleştirmeden yalnızca (min(w1, w2), max(w1, w2)) biçiminde
    sıralı olarak düzenler. Dip dibe aralıklar kesinlikle ayrı korunur.
    """
    if not intervals:
        return []
    cleaned = [(float(min(a, b)), float(max(a, b))) for a, b in intervals]
    cleaned.sort(key=lambda iv: (iv[0], iv[1]))
    return cleaned


def intervals_to_mask(w_arr, intervals):
    """Verilen [w1, w2] aralık listesini boolean maskeye dönüştürür."""
    mask = np.zeros_like(w_arr, dtype=bool)
    for w1, w2 in intervals:
        mask |= (w_arr >= w1) & (w_arr <= w2)
    return mask


def consolidate_ideal_synthetics_annotations(
    ideal_synthetics,
    point_tol_nm=SYN_ALIGN_TOL_NM,
    line_center_tol_nm=SYN_ALIGN_TOL_NM,
):
    """
    3. pencerede ve devamındaki uyum hesabında kullanılmak üzere:
    - Her ideal sentetikte ayrı ayrı seçilmiş tepe / süreklilik noktalarını,
      farklı ideal sentetikler arasında birebir (1'e 1) eşleştirerek denkleştirir.
      Aynı ideal sentetik içindeki yakın noktalar asla birleştirilmez.
    - Her ideal sentetikte ayrı ayrı seçilmiş soğurma çizgilerini ve [w1, w2]
      alanlarını, farklı ideal sentetikler arasında çizgi merkezine göre birebir
      eşleştirerek alan ortalamasını alır. Dip dibe çizgiler kesinlikle ayrı tutulur.
    """
    consolidated_pts = []
    consolidated_lines = []

    if not ideal_synthetics:
        return consolidated_pts, consolidated_lines

    for syn in ideal_synthetics:
        syn_name = syn.get("name", "")

        # 1. İdeal sentetik continuum / tepe noktalarını sentetikler arası denkleştir
        used_pt_indices = set()
        for pt in syn.get("cont_points", []):
            w_val = float(pt["w_rest"])
            best_idx = None
            best_dist = point_tol_nm + 1.0
            for idx, c_pt in enumerate(consolidated_pts):
                if idx in used_pt_indices:
                    continue
                d = abs(w_val - c_pt["w_rest"])
                if d <= point_tol_nm and d < best_dist:
                    best_dist = d
                    best_idx = idx

            if best_idx is not None:
                used_pt_indices.add(best_idx)
                entry = consolidated_pts[best_idx]
                entry["sum_w"] += w_val
                entry["count"] += 1
                entry["w_rest"] = entry["sum_w"] / entry["count"]
                if syn_name and syn_name not in entry["sources"]:
                    entry["sources"].append(syn_name)
            else:
                consolidated_pts.append({
                    "w_rest": w_val,
                    "sum_w": w_val,
                    "count": 1,
                    "sources": [syn_name] if syn_name else [],
                })
                used_pt_indices.add(len(consolidated_pts) - 1)

        # 2. İdeal sentetik soğurma çizgilerini ve alanlarını sentetikler arası ortala
        used_line_indices = set()
        for ln in syn.get("abs_lines", []):
            w1 = float(min(ln["w1"], ln["w2"]))
            w2 = float(max(ln["w1"], ln["w2"]))
            wc = float(ln.get("w_center", 0.5 * (w1 + w2)))
            dp = float(ln.get("depth", 0.1))

            best_idx = None
            best_dist = line_center_tol_nm + 1.0
            for idx, c_ln in enumerate(consolidated_lines):
                if idx in used_line_indices:
                    continue
                d = abs(wc - c_ln["w_center"])
                if d <= line_center_tol_nm and d < best_dist:
                    best_dist = d
                    best_idx = idx

            if best_idx is not None:
                used_line_indices.add(best_idx)
                entry = consolidated_lines[best_idx]
                entry["sum_w1"] += w1
                entry["sum_w2"] += w2
                entry["sum_wc"] += wc
                entry["count"] += 1
                entry["w1"] = entry["sum_w1"] / entry["count"]
                entry["w2"] = entry["sum_w2"] / entry["count"]
                entry["w_center"] = entry["sum_wc"] / entry["count"]
                entry["depth"] = max(entry["depth"], dp)
                if syn_name and syn_name not in entry["sources"]:
                    entry["sources"].append(syn_name)
            else:
                consolidated_lines.append({
                    "w1": w1,
                    "w2": w2,
                    "w_center": wc,
                    "depth": dp,
                    "sum_w1": w1,
                    "sum_w2": w2,
                    "sum_wc": wc,
                    "count": 1,
                    "sources": [syn_name] if syn_name else [],
                })
                used_line_indices.add(len(consolidated_lines) - 1)

    consolidated_pts.sort(key=lambda d: d["w_rest"])
    consolidated_lines.sort(key=lambda d: (d["w_center"], d["w1"]))
    return consolidated_pts, consolidated_lines


# ==============================================================================
# KULLANICI ONAYLI CONTINUUM / TEPE NOKTALARI & KANAT OMUZU HİZALAMA ÇEKİRDEĞİ
# ==============================================================================

def resolve_continuum_or_peak_point_on_raw(
    w_arr,
    f_arr,
    t_syn,
    w_pt_obs,
    source_tag="syn",
    raw_absorption_intervals=None,
    upper_allowance=UPPER_ALLOWANCE,
):
    """
    Kullanıcının sentetik tayf ve/veya ham tayf üzerinde continuum veya iki soğurma
    arası yerel tepe noktası olarak işaretlediği konumu ham veri üzerinde çözümler.
    """
    wmin, wmax = float(w_arr[0]), float(w_arr[-1])
    if w_pt_obs < wmin or w_pt_obs > wmax:
        return None

    denom = np.maximum(t_syn + upper_allowance, 0.45)

    matched_interval = None
    if raw_absorption_intervals:
        for a1, a2 in raw_absorption_intervals:
            if (a1 - 0.015) <= w_pt_obs <= (a2 + 0.015):
                matched_interval = (float(a1), float(a2))
                break

    m_nb = (np.abs(w_arr - w_pt_obs) >= 0.12) & (np.abs(w_arr - w_pt_obs) <= 1.20)
    if np.sum(m_nb) >= 5:
        c_nb_ref = float(np.percentile(f_arr[m_nb] / denom[m_nb], 85))
    else:
        idx_near = int(np.argmin(np.abs(w_arr - w_pt_obs)))
        c_nb_ref = float(f_arr[idx_near] / denom[idx_near])

    m_peak = np.abs(w_arr - w_pt_obs) <= 0.025
    if not np.any(m_peak):
        idx_near = int(np.argmin(np.abs(w_arr - w_pt_obs)))
        m_peak = np.zeros_like(w_arr, dtype=bool)
        m_peak[idx_near] = True

    w_sub_p = w_arr[m_peak]
    c_sub_p = f_arr[m_peak] / denom[m_peak]
    c_at_pt = float(np.percentile(c_sub_p, 75)) if len(c_sub_p) >= 3 else float(np.max(c_sub_p))
    best_local_idx = int(np.argmin(np.abs(c_sub_p - c_at_pt)))
    w_refined = float(w_sub_p[best_local_idx])

    has_raw_abs = False
    if matched_interval is not None:
        has_raw_abs = True
    elif source_tag == "syn" and (c_at_pt < 0.955 * max(c_nb_ref, 1e-9)):
        has_raw_abs = True

    if not has_raw_abs:
        weight = 1.0 if source_tag == "common" else 0.85
        return {
            "mode": "direct_continuum",
            "source": source_tag,
            "w_obs": w_refined,
            "anchors": [(w_refined, c_at_pt, weight)],
            "exclude_interval": None,
        }

    if matched_interval is not None:
        w_abs1, w_abs2 = matched_interval
    else:
        rel = (f_arr / denom) / max(c_nb_ref, 1e-9)
        m_l_scan = (w_arr >= max(wmin, w_pt_obs - 1.5)) & (w_arr < (w_pt_obs - 0.03))
        if np.any(m_l_scan):
            wl_s = w_arr[m_l_scan]
            rl_s = rel[m_l_scan]
            above_l = np.where(rl_s >= 0.985)[0]
            w_abs1 = float(wl_s[above_l[-1]]) if len(above_l) > 0 else float(wl_s[0])
        else:
            w_abs1 = max(wmin, w_pt_obs - 0.15)

        m_r_scan = (w_arr > (w_pt_obs + 0.03)) & (w_arr <= min(wmax, w_pt_obs + 1.5))
        if np.any(m_r_scan):
            wr_s = w_arr[m_r_scan]
            rr_s = rel[m_r_scan]
            above_r = np.where(rr_s >= 0.985)[0]
            w_abs2 = float(wr_s[above_r[0]]) if len(above_r) > 0 else float(wr_s[-1])
        else:
            w_abs2 = min(wmax, w_pt_obs + 0.15)

    if w_abs2 <= w_abs1 + 0.02:
        w_abs1 = max(wmin, w_pt_obs - 0.12)
        w_abs2 = min(wmax, w_pt_obs + 0.12)

    anchors = []
    cl_anc = None
    cr_anc = None
    wl_anc = None
    wr_anc = None

    m_sh_l = (w_arr >= max(wmin, w_abs1 - 0.24)) & (w_arr <= w_abs1 + 0.01)
    if np.sum(m_sh_l) >= 1:
        wl_anc = float(np.median(w_arr[m_sh_l]))
        cl_anc = float(np.median(f_arr[m_sh_l] / denom[m_sh_l]))
        anchors.append((wl_anc, cl_anc, 0.80))

    m_sh_r = (w_arr >= w_abs2 - 0.01) & (w_arr <= min(wmax, w_abs2 + 0.24))
    if np.sum(m_sh_r) >= 1:
        wr_anc = float(np.median(w_arr[m_sh_r]))
        cr_anc = float(np.median(f_arr[m_sh_r] / denom[m_sh_r]))
        anchors.append((wr_anc, cr_anc, 0.80))

    if cl_anc is not None and cr_anc is not None and (wr_anc > wl_anc + 1e-6):
        t_frac = (w_pt_obs - wl_anc) / (wr_anc - wl_anc)
        c_mid = (1.0 - t_frac) * cl_anc + t_frac * cr_anc
        anchors.append((float(w_pt_obs), float(c_mid), 0.75))

    return {
        "mode": "wing_entry_aligned",
        "source": source_tag,
        "w_obs": float(w_pt_obs),
        "anchors": anchors,
        "exclude_interval": (float(w_abs1), float(w_abs2)),
    }


def extract_wing_shoulder_anchors(
    w_arr,
    f_arr,
    t_syn,
    line_intervals,
    all_excluded_mask,
    upper_allowance=UPPER_ALLOWANCE,
):
    """
    Kullanıcının tanımladığı her bir soğurma çizgisi/bölgesi sınırının hemen
    dışındaki sol kanat başı (w1) ve sağ kanat sonu (w2) continuum omuzlarından
    ayrı ayrı spline çapa noktaları üretir. Dip dibe iki çizgi arasındaki tepe/omuz
    bölgesi korunur.
    """
    if not line_intervals:
        return []

    wmin, wmax = float(w_arr[0]), float(w_arr[-1])
    denom = np.maximum(t_syn + upper_allowance, 0.45)
    sorted_iv = normalize_intervals_list(line_intervals)
    shoulder_anchors = []

    for idx, (w1, w2) in enumerate(sorted_iv):
        prev_w2 = sorted_iv[idx - 1][1] if idx > 0 else wmin
        next_w1 = sorted_iv[idx + 1][0] if (idx + 1) < len(sorted_iv) else wmax

        # Sol omuz: varsa bir önceki komşu çizginin bitişini aşmadan hemen w1 öncesi
        l_bound = max(wmin, prev_w2, w1 - 0.25)
        m_l = (w_arr >= l_bound) & (w_arr <= (w1 + 0.005)) & (~all_excluded_mask)
        if np.sum(m_l) >= 1:
            xl = float(np.median(w_arr[m_l]))
            cl = float(np.median(f_arr[m_l] / denom[m_l]))
            shoulder_anchors.append((xl, cl))
        else:
            # Dip dibe çizgiler arasında çok dar bir tepe varsa tam ara noktayı örnekle
            w_mid_l = 0.5 * (max(prev_w2, w1 - 0.05) + w1) if prev_w2 <= w1 else w1
            idx_near_l = int(np.argmin(np.abs(w_arr - w_mid_l)))
            shoulder_anchors.append((float(w_arr[idx_near_l]), float(f_arr[idx_near_l] / denom[idx_near_l])))

        # Sağ omuz: varsa bir sonraki komşu çizginin başlangıcını aşmadan hemen w2 sonrası
        r_bound = min(wmax, next_w1, w2 + 0.25)
        m_r = (w_arr >= (w2 - 0.005)) & (w_arr <= r_bound) & (~all_excluded_mask)
        if np.sum(m_r) >= 1:
            xr = float(np.median(w_arr[m_r]))
            cr = float(np.median(f_arr[m_r] / denom[m_r]))
            shoulder_anchors.append((xr, cr))
        else:
            w_mid_r = 0.5 * (w2 + min(next_w1, w2 + 0.05)) if next_w1 >= w2 else w2
            idx_near_r = int(np.argmin(np.abs(w_arr - w_mid_r)))
            shoulder_anchors.append((float(w_arr[idx_near_r]), float(f_arr[idx_near_r] / denom[idx_near_r])))

    return shoulder_anchors


def damp_anchor_spikes_and_dips(priority_anchors, max_rel_jump=0.014, window_nm=1.4):
    """
    Continuum / tepe noktalarında tekil gürültü kaynaklı ani pik veya çukur
    oluşumunu engeller; kontrollü Y-ekseni esnekliğine izin verir.
    """
    if len(priority_anchors) < 3:
        return priority_anchors

    pts = sorted(priority_anchors, key=lambda item: item[0])
    xs = np.array([p[0] for p in pts], dtype=float)
    cs = np.array([p[1] for p in pts], dtype=float)
    ws = np.array([p[2] for p in pts], dtype=float)

    cs_damped = cs.copy()
    for i in range(len(pts)):
        nb = (np.abs(xs - xs[i]) <= window_nm) & (np.arange(len(pts)) != i)
        if np.sum(nb) >= 2:
            sl, ic = np.polyfit(xs[nb], cs[nb], 1)
            c_trend = float(sl * xs[i] + ic)
        elif np.sum(nb) == 1:
            c_trend = float(cs[nb][0])
        else:
            continue

        allowed_delta = max_rel_jump * max(abs(c_trend), 1e-6)
        diff = cs[i] - c_trend
        if abs(diff) > allowed_delta:
            flex_scale = 1.25 if ws[i] >= 0.95 else 0.85
            cs_damped[i] = c_trend + np.sign(diff) * allowed_delta * flex_scale

    return [(float(xs[i]), float(cs_damped[i]), float(ws[i])) for i in range(len(pts))]


def prepare_continuum_base_state(
    w_arr,
    f_arr,
    t_syn_interp,
    all_user_line_intervals=None,
    raw_only_intervals=None,
    syn_only_intervals=None,
    continuum_point_specs=None,
    upper_allowance=UPPER_ALLOWANCE,
):
    """
    Verilen (spec, syn) çifti için kullanıcı onaylı continuum/tepe noktalarını ve
    her bir soğurma bölgesinin kendine özgü kanat omuzlarını birleştirme yapmadan çözümler.
    """
    w_arr = np.asarray(w_arr, dtype=float)
    f_arr = np.asarray(f_arr, dtype=float)
    t_syn = np.asarray(t_syn_interp, dtype=float)

    wmin, wmax = float(w_arr[0]), float(w_arr[-1])
    dw = max(float(np.median(np.diff(w_arr))), 1e-6)
    denom = np.maximum(t_syn + upper_allowance, 0.45)

    resolved_cont_pts = []
    extra_exclude = []
    raw_priority_anchors = []

    if continuum_point_specs:
        for w_pt, src_tag in continuum_point_specs:
            res = resolve_continuum_or_peak_point_on_raw(
                w_arr,
                f_arr,
                t_syn,
                float(w_pt),
                source_tag=src_tag,
                raw_absorption_intervals=raw_only_intervals,
                upper_allowance=upper_allowance,
            )
            if res is not None:
                resolved_cont_pts.append(res)
                if res["exclude_interval"] is not None:
                    extra_exclude.append(res["exclude_interval"])
                raw_priority_anchors.extend(res["anchors"])

    priority_anchors = damp_anchor_spikes_and_dips(raw_priority_anchors, max_rel_jump=0.014, window_nm=1.4)

    # Dip dibe aralıkları birleştirmeden bireysel [w1, w2] listesi olarak koru
    individual_abs_intervals = normalize_intervals_list(
        list(all_user_line_intervals or [])
        + list(raw_only_intervals or [])
        + list(syn_only_intervals or [])
        + extra_exclude
    )
    abs_mask = (
        intervals_to_mask(w_arr, individual_abs_intervals)
        if individual_abs_intervals
        else np.zeros_like(w_arr, dtype=bool)
    )
    valid_mask = ~abs_mask

    shoulder_anchors = extract_wing_shoulder_anchors(
        w_arr,
        f_arr,
        t_syn,
        individual_abs_intervals,
        abs_mask,
        upper_allowance=upper_allowance,
    )

    anchor_x = []
    anchor_c = []

    # Yalnızca PCHIP için tam çakışan X koordinatlarını (> 0.005 nm) ayıkla; yakın omuzları koru
    for sx, sc in shoulder_anchors:
        if anchor_x:
            keep = np.abs(np.asarray(anchor_x) - sx) > 0.005
            anchor_x = list(np.asarray(anchor_x)[keep])
            anchor_c = list(np.asarray(anchor_c)[keep])
        anchor_x.append(float(sx))
        anchor_c.append(float(sc))

    for px_val, pc_val, _ in priority_anchors:
        if anchor_x:
            keep = np.abs(np.asarray(anchor_x) - px_val) > 0.005
            anchor_x = list(np.asarray(anchor_x)[keep])
            anchor_c = list(np.asarray(anchor_c)[keep])
        anchor_x.append(float(px_val))
        anchor_c.append(float(pc_val))

    if len(anchor_x) < 2:
        fallback_mask = valid_mask if np.sum(valid_mask) >= 6 else np.ones_like(w_arr, dtype=bool)
        centers = np.linspace(wmin, wmax, 12)
        for xc in centers:
            in_win = (np.abs(w_arr - xc) <= 0.35) & fallback_mask
            if np.sum(in_win) >= 1:
                anchor_x.append(float(np.median(w_arr[in_win])))
                anchor_c.append(float(np.percentile(f_arr[in_win] / denom[in_win], 85)))

    if len(anchor_x) < 2:
        med_f = float(np.percentile(f_arr, 90))
        c_base = np.full_like(w_arr, med_f)
        ax_arr = np.linspace(wmin, wmax, 12)
        ac_arr = np.full(12, med_f)
    else:
        ax_arr = np.asarray(anchor_x, dtype=float)
        ac_arr = np.asarray(anchor_c, dtype=float)
        order = np.argsort(ax_arr)
        ax_arr = ax_arr[order]
        ac_arr = ac_arr[order]
        uniq = np.concatenate(([True], np.diff(ax_arr) > 1e-6))
        ax_arr = ax_arr[uniq]
        ac_arr = ac_arr[uniq]

        if len(ax_arr) >= 3:
            c_curve = PchipInterpolator(ax_arr, ac_arr, extrapolate=False)(w_arr)
        else:
            c_curve = np.interp(w_arr, ax_arr, ac_arr)

        global_sl = (ac_arr[-1] - ac_arr[0]) / max(ax_arr[-1] - ax_arr[0], 1.0)
        if wmin < ax_arr[0]:
            m_left = ax_arr <= (ax_arr[0] + 4.0)
            if np.sum(m_left) >= 2:
                sl, _ = np.polyfit(ax_arr[m_left], ac_arr[m_left], 1)
                sl = float(np.clip(sl, -abs(global_sl) * 1.5, abs(global_sl) * 1.5))
                c_curve[w_arr < ax_arr[0]] = ac_arr[0] + sl * (w_arr[w_arr < ax_arr[0]] - ax_arr[0])
            else:
                c_curve[w_arr < ax_arr[0]] = ac_arr[0]

        if wmax > ax_arr[-1]:
            m_right = ax_arr >= (ax_arr[-1] - 4.0)
            if np.sum(m_right) >= 2:
                sl, _ = np.polyfit(ax_arr[m_right], ac_arr[m_right], 1)
                sl = float(np.clip(sl, -abs(global_sl) * 1.5, abs(global_sl) * 1.5))
                c_curve[w_arr > ax_arr[-1]] = ac_arr[-1] + sl * (w_arr[w_arr > ax_arr[-1]] - ax_arr[-1])
            else:
                c_curve[w_arr > ax_arr[-1]] = ac_arr[-1]

        c_base = gaussian_filter1d(c_curve, sigma=max(0.20 / dw, 1.0), mode="nearest")

    return {
        "w_arr": w_arr,
        "f_arr": f_arr,
        "t_syn": t_syn,
        "c_base": c_base,
        "ax_arr": ax_arr,
        "ac_arr": ac_arr,
        "valid_mask": valid_mask,
        "individual_abs_intervals": individual_abs_intervals,
        "resolved_cont_pts": resolved_cont_pts,
        "priority_anchors": priority_anchors,
        "shoulder_anchors": shoulder_anchors,
    }


def apply_flex_parameters_to_base(
    base_state,
    point_flex_radius_nm=0.20,
    bridge_flex_strength=0.85,
):
    """
    Hazırlanan temel süreklilik eğrisine (c_base) seçilen köprü esnetme gücü ve
    nokta bazlı esnetme yarıçapını uygular.
    """
    w_arr = base_state["w_arr"]
    c_out = base_state["c_base"].copy()
    ax_arr = base_state["ax_arr"]
    ac_arr = base_state["ac_arr"]
    individual_abs = base_state["individual_abs_intervals"]
    priority_anchors = base_state["priority_anchors"]

    if bridge_flex_strength > 0.0 and individual_abs:
        c_out = flex_continuum_over_gaps(
            w_arr,
            c_out,
            ax_arr,
            ac_arr,
            absorption_intervals=individual_abs,
            flex_strength=bridge_flex_strength,
        )

    if priority_anchors:
        sigma_pt = max(float(point_flex_radius_nm), 0.04)
        for px_val, pc_val, w_weight in priority_anchors:
            cur_val = float(np.interp(px_val, w_arr, c_out))
            delta_c = (pc_val - cur_val) * min(1.0, 0.85 * float(w_weight))
            gauss_pull = delta_c * np.exp(-0.5 * ((w_arr - px_val) / sigma_pt) ** 2)
            c_out = c_out + gauss_pull

    return c_out


def flex_continuum_over_gaps(
    w_arr,
    c_curve,
    anchor_x,
    anchor_c,
    absorption_intervals=None,
    flex_strength=0.85,
):
    """
    Her bir soğurma bölgesini (dip dibe aralıkları birleştirmeden) kendi sol ve sağ
    kanat omuzlarından köprü esnetmesiyle geçer; iki çizgi arasındaki tepe korunur.
    """
    c_out = c_curve.copy()
    gap_spans = []

    if absorption_intervals:
        for w1, w2 in absorption_intervals:
            a, b = float(min(w1, w2)), float(max(w1, w2))
            if (b - a) >= 0.05:
                gap_spans.append((a, b))

    gap_spans.sort(key=lambda iv: (iv[0], iv[1]))
    eff_strength = float(np.clip(flex_strength, 0.0, 1.50))
    power_exp = 1.15 if eff_strength <= 1.0 else max(0.55, 1.15 - 0.90 * (eff_strength - 1.0))
    alpha_cap = min(1.0, eff_strength)

    for g1, g2 in gap_spans:
        width = g2 - g1
        pad = min(max(1.2, 0.75 * width), 3.6)
        m_anchor = (
            ((anchor_x >= (g1 - pad)) & (anchor_x <= (g1 + 0.01)))
            | ((anchor_x >= (g2 - 0.01)) & (anchor_x <= (g2 + pad)))
        )
        if np.sum(m_anchor) < 2:
            continue

        x_mid = 0.5 * (g1 + g2)
        deg = 2 if (width >= 1.5 and np.sum(m_anchor) >= 6) else 1
        coeffs = np.polyfit(anchor_x[m_anchor] - x_mid, anchor_c[m_anchor], deg)
        bridge_vals = np.polyval(coeffs, w_arr - x_mid)

        in_gap = (w_arr >= g1) & (w_arr <= g2)
        if not np.any(in_gap):
            continue

        phase = (w_arr[in_gap] - g1) / max(width, 1e-6)
        win = np.sin(np.pi * np.clip(phase, 0.0, 1.0)) ** power_exp
        alpha = alpha_cap * win
        c_out[in_gap] = (1.0 - alpha) * c_out[in_gap] + alpha * bridge_vals[in_gap]

    dw = max(float(np.median(np.diff(w_arr))), 1e-6)
    return gaussian_filter1d(c_out, sigma=max(0.16 / dw, 1.0), mode="nearest")


def build_spline_knots_from_continuum(
    w_arr,
    c_curve,
    priority_x=None,
    shoulder_x=None,
    knot_spacing_nm=0.50,
):
    """
    Esnetilmiş süreklilik eğrisi üzerinden seçilen düğüm adımına (0.1 - 1.0 nm)
    göre kontrol noktaları üretir; özel noktaları ve kanat omuzlarını korur.
    """
    wmin, wmax = float(w_arr[0]), float(w_arr[-1])
    step = float(np.clip(knot_spacing_nm, 0.10, 1.00))
    n_knots = max(16, int(round((wmax - wmin) / step)) + 1)
    kx = np.linspace(wmin, wmax, n_knots)

    min_sep = max(0.025, 0.40 * step)
    special_xs = []
    if priority_x:
        special_xs.extend(float(x) for x in priority_x if wmin <= x <= wmax)
    if shoulder_x:
        special_xs.extend(float(x) for x in shoulder_x if wmin <= x <= wmax)

    if special_xs:
        for sx in special_xs:
            kx = kx[np.abs(kx - sx) > min_sep]
            kx = np.append(kx, sx)
        kx = np.sort(kx)
        uniq = np.concatenate(([True], np.diff(kx) > 0.008))
        kx = kx[uniq]

    ky = np.interp(kx, w_arr, c_curve)
    return kx, ky


def evaluate_spline_continuum(w_arr, knot_x, knot_y):
    """
    Kontrol noktalarından şekil-korumalı PCHIP süreklilik eğrisini hesaplar.
    """
    if len(knot_x) < 2:
        val = float(knot_y[0]) if len(knot_y) == 1 else 1.0
        return np.full_like(w_arr, val)

    order = np.argsort(knot_x)
    kx = np.asarray(knot_x, dtype=float)[order]
    ky = np.asarray(knot_y, dtype=float)[order]
    uniq = np.concatenate(([True], np.diff(kx) > 1e-6))
    kx = kx[uniq]
    ky = ky[uniq]

    if len(kx) >= 3:
        return PchipInterpolator(kx, ky, extrapolate=True)(w_arr)
    return np.interp(w_arr, kx, ky)


# ==============================================================================
# ESNEK AKIŞ YERLEŞİMİ (FARKLI EKRAN GENİŞLİKLERİNDE OTOMATİK SATIR KAYDIRMA)
# ==============================================================================

class FlowLayout(QLayout):
    """Pencere daraldığında buton ve kontrolleri otomatik alt satıra kaydıran esnek yerleşim."""

    def __init__(self, parent=None, margin=0, spacing=4):
        super().__init__(parent)
        self.setContentsMargins(margin, margin, margin, margin)
        self.setSpacing(spacing)
        self._items = []

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, index):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index):
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientations(Qt.Orientation(0))

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        size += QSize(m.left() + m.right(), m.top() + m.bottom())
        return size

    def _do_layout(self, rect, test_only):
        m = self.contentsMargins()
        eff = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x = eff.x()
        y = eff.y()
        line_height = 0
        sp = self.spacing()

        for item in self._items:
            w = item.sizeHint().width()
            h = item.sizeHint().height()
            next_x = x + w + sp
            if next_x - sp > eff.right() and line_height > 0:
                x = eff.x()
                y += line_height + sp
                next_x = x + w + sp
                line_height = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), item.sizeHint()))
            x = next_x
            line_height = max(line_height, h)

        return y + line_height - rect.y() + m.bottom()


# ==============================================================================
# ANA UYGULAMA PENCERESİ
# ==============================================================================

class SpecNormAutoWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("specnorm2_mk_auto — Ayrı Seçimli Continuum/Tepe, Bölge Hizalaması & Sentetik Uyum")
        self._init_responsive_geometry()

        # Veri durumları
        self.raw_dir = ""
        self.syn_dir = ""
        self.ideal_syn_path = ""
        self.ideal_synthetics = []          # Her biri kendi cont_points ve abs_lines listesini taşır
        self.target_name = ""
        self.spectra = []                   # Her biri kendi raw_cont_points ve raw_lines listesini taşır
        self.synthetics = []                # 4. panelde eşleştirilecek asıl sentetik ızgarası

        self.active_spec_idx = 0
        self.active_syn_idx = 0
        self.active_ideal_syn_idx = 0

        # Oturum kayıt yolu
        self.session_file_path = ""
        self._suppress_autosave = False

        # RV1 ölçüm çizgileri ve 3. pencere katalog satırları
        self.rv_lines = []
        self.reliable_line_catalog = []

        # Etkileşimli tıklama / sürükleme / zoom / iptal durumları
        self.p1_mode = "cont_pt"             # "cont_pt" (tek tık) | "syn_abs" (A1-A2-A3)
        self.p1_clicks = []
        self.p2_clicks = []
        self.p2_mode = "rv"                  # "rv" | "user_abs" | "raw_cont_pt"
        self.dragging_knot_idx = None
        self.dragging_lock_x = False
        self._cancel_batch_fit = False

        # Zoom koruma takipçileri
        self._p1_last_syn_idx = None
        self._p2_last_spec_idx = None
        self._p4_last_spec_idx = None
        self._p6_last_spec_idx = None

        # Alt eksen y-sınır kontrolü
        self.ax2_ylim_bottom = 0.80
        self.ax2_ylim_top = 1.02

        self._apply_dark_theme()
        self._build_ui()

        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

    # --------------------------------------------------------------------------
    # ÇOKLU MONİTÖR UYUMU, SERBEST BOYUTLANDIRMA & GRAFİK BÖLME AYARI
    # --------------------------------------------------------------------------
    def _init_responsive_geometry(self):
        """Aktif monitörün kullanılabilir alanına göre başlangıç boyutunu ayarlar."""
        self._screen_hooked = False
        self.setMinimumSize(640, 460)
        screen = QApplication.screenAt(QCursor.pos()) or QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            w = max(640, int(avail.width() * 0.90))
            h = max(460, int(avail.height() * 0.90))
            self.resize(w, h)
            self.move(
                avail.x() + (avail.width() - w) // 2,
                avail.y() + (avail.height() - h) // 2,
            )
        else:
            self.resize(1280, 800)

    def showEvent(self, event):
        super().showEvent(event)
        if not getattr(self, "_screen_hooked", False) and self.windowHandle() is not None:
            self.windowHandle().screenChanged.connect(self._on_screen_changed)
            self._screen_hooked = True

    def _on_screen_changed(self, screen):
        """Pencere farklı çözünürlüklü bir monitöre taşındığında taşmayı önler."""
        if screen is None or self.isMaximized() or self.isFullScreen():
            return
        avail = screen.availableGeometry()
        cur = self.frameGeometry()
        new_w = min(cur.width(), int(avail.width() * 0.96))
        new_h = min(cur.height(), int(avail.height() * 0.96))
        new_x = max(avail.x(), min(cur.x(), avail.right() - new_w))
        new_y = max(avail.y(), min(cur.y(), avail.bottom() - new_h))
        self.resize(new_w, new_h)
        self.move(new_x, new_y)

    def fit_to_current_monitor(self):
        """Pencereyi o an bulunduğu monitörün kullanılabilir alanına tam sığdırır."""
        if self.isFullScreen():
            self.showNormal()
        screen = (
            (self.windowHandle().screen() if self.windowHandle() else None)
            or QApplication.screenAt(self.frameGeometry().center())
            or QApplication.primaryScreen()
        )
        if screen is None:
            return
        avail = screen.availableGeometry()
        w = int(avail.width() * 0.95)
        h = int(avail.height() * 0.95)
        self.resize(w, h)
        self.move(
            avail.x() + (avail.width() - w) // 2,
            avail.y() + (avail.height() - h) // 2,
        )

    def toggle_fullscreen_mode(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _attach_adjustable_split(self, canvas, fig, gs, ax_top, ax_bot):
        """Üst ve alt grafik arasındaki boşluğu fareyle sürükleyerek oranlamayı sağlar."""
        drag_state = {"active": False}

        def _is_on_divider(event):
            if event.inaxes is not None or event.y is None:
                return False
            _, y_fig = fig.transFigure.inverted().transform((event.x, event.y))
            top_y0 = ax_top.get_position().y0
            bot_y1 = ax_bot.get_position().y1
            return (bot_y1 - 0.025) <= y_fig <= (top_y0 + 0.025)

        def on_press(event):
            if event.button == 1 and _is_on_divider(event):
                drag_state["active"] = True

        def on_motion(event):
            if drag_state["active"] and event.y is not None:
                _, y_fig = fig.transFigure.inverted().transform((event.x, event.y))
                top_y1 = ax_top.get_position().y1
                bot_y0 = ax_bot.get_position().y0
                total_h = max(top_y1 - bot_y0, 0.1)
                ratio = float(np.clip((top_y1 - y_fig) / total_h, 0.20, 0.85))
                gs.set_height_ratios([ratio, 1.0 - ratio])
                gs.update()
                fig.canvas.draw_idle()
                return

            if _is_on_divider(event):
                canvas.setCursor(Qt.SizeVerCursor)
            elif not drag_state["active"]:
                canvas.unsetCursor()

        def on_release(event):
            drag_state["active"] = False

        canvas.mpl_connect("button_press_event", on_press)
        canvas.mpl_connect("motion_notify_event", on_motion)
        canvas.mpl_connect("button_release_event", on_release)

    def _apply_dark_theme(self):
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #241919;
                color: #f0e6e6;
                font-family: 'DejaVu Sans', 'Segoe UI', sans-serif;
                font-size: 11px;
            }
            QPushButton {
                background-color: #3a2828;
                color: #f5ebeb;
                border: 1px solid #634747;
                border-radius: 4px;
                padding: 5px 10px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #4f3636;
                border-color: #8c6464;
            }
            QPushButton:checked {
                background-color: #2c6e49;
                border: 1px solid #52b788;
                color: #ffffff;
            }
            QLineEdit, QDoubleSpinBox {
                background-color: #1c1313;
                color: #ffffff;
                border: 1px solid #5e4343;
                border-radius: 3px;
                padding: 4px 6px;
            }
            QProgressBar {
                background-color: #1c1313;
                color: #ffffff;
                border: 1px solid #5e4343;
                border-radius: 4px;
                text-align: center;
                font-weight: bold;
                min-height: 20px;
            }
            QProgressBar::chunk {
                background-color: #2c6e49;
                border-radius: 3px;
            }
            QTableWidget {
                background-color: #1c1313;
                alternate-background-color: #261a1a;
                color: #f0e6e6;
                gridline-color: #473232;
                border: 1px solid #5e4343;
            }
            QHeaderView::section {
                background-color: #362424;
                color: #f5ebeb;
                padding: 4px;
                border: 1px solid #5e4343;
                font-weight: bold;
            }
            QFrame#CardFrame {
                background-color: #2d1f1f;
                border: 1px solid #573d3d;
                border-radius: 6px;
            }
        """)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(6, 6, 6, 6)
        main_layout.setSpacing(5)

        # Üst adım butonları (0..6) — Dar ekranlarda otomatik alt satıra akar
        nav_bar = FlowLayout(spacing=4)
        self.step_buttons = []
        step_titles = [
            "0. Veri Yükleme",
            "1. İdeal Sentetik Continuum/Tepe & Çizgi",
            "2. RV1 / Ham Çizgi & Continuum/Tepe",
            "3. Güvenilir Çizgiler & Noktalar",
            "4. Oto Esnek Fit / Uyum",
            "5. Sınıflama, Log, Seçim",
            "6. Norm Spline & Kaydet",
        ]
        for idx, title in enumerate(step_titles):
            btn = QPushButton(title)
            btn.setCheckable(True)
            btn.clicked.connect(lambda checked, i=idx: self.switch_page(i))
            nav_bar.addWidget(btn)
            self.step_buttons.append(btn)
        main_layout.addLayout(nav_bar)

        self.stack = QStackedWidget()
        main_layout.addWidget(self.stack, stretch=1)

        self._build_page_0_load()
        self._build_page_1_syn_lines()
        self._build_page_2_rv_and_raw_lines()
        self._build_page_3_reliable_lines()
        self._build_page_4_auto_fit()
        self._build_page_5_ranking_log()
        self._build_page_6_norm_save()

        # Alt durum, kalıcı Kaydet, ekran uyumu ve hızlı gezinme şeridi
        bottom_bar = QHBoxLayout()
        self.btn_prev_spec_global = QPushButton("◀ Önceki Ham Tayf")
        self.btn_prev_spec_global.clicked.connect(self.prev_spectrum)

        self.btn_save_session_global = QPushButton("💾 Oturumu Kaydet (.json)")
        self.btn_save_session_global.setStyleSheet("background-color: #2b5984;")
        self.btn_save_session_global.clicked.connect(self._save_session_json)

        self.lbl_global_status = QLabel("Hazır — Veri yüklemek için 0. Veri Yükleme sekmesini kullanın.")
        self.lbl_global_status.setAlignment(Qt.AlignCenter)
        self.lbl_global_status.setMinimumWidth(120)
        self.lbl_global_status.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        btn_fit_screen = QPushButton("⛶ Ekrana Sığdır")
        btn_fit_screen.clicked.connect(self.fit_to_current_monitor)

        btn_fullscreen = QPushButton("Tam Ekran (F11)")
        btn_fullscreen.clicked.connect(self.toggle_fullscreen_mode)

        self.btn_next_spec_global = QPushButton("Sonraki Ham Tayf ▶")
        self.btn_next_spec_global.clicked.connect(self.next_spectrum)

        bottom_bar.addWidget(self.btn_prev_spec_global)
        bottom_bar.addWidget(self.btn_save_session_global)
        bottom_bar.addWidget(self.lbl_global_status, stretch=1)
        bottom_bar.addWidget(btn_fit_screen)
        bottom_bar.addWidget(btn_fullscreen)
        bottom_bar.addWidget(self.btn_next_spec_global)
        main_layout.addLayout(bottom_bar)

        self.switch_page(0)

    # --------------------------------------------------------------------------
    # GLOBAL KLAVYE OLAY FİLTRESİ (HOME, N, W, F11 KESİN ÇALIŞMA GARANTİSİ)
    # --------------------------------------------------------------------------
    def eventFilter(self, obj, event):
        if event.type() == QEvent.KeyPress and self.isActiveWindow():
            focus_w = QApplication.focusWidget()
            is_text_input = isinstance(focus_w, (QLineEdit, QDoubleSpinBox, QSpinBox, QTextEdit))
            key = event.key()
            if key == Qt.Key_F11:
                self.toggle_fullscreen_mode()
                return True
            if key == Qt.Key_Home and not is_text_input:
                self._reset_current_view()
                return True
            if not is_text_input and self.stack.currentIndex() == 6:
                if key == Qt.Key_N:
                    self._regenerate_p6_knots_from_current_settings()
                    return True
                if key == Qt.Key_W:
                    self._save_active_normalized_spectrum()
                    return True
        return super().eventFilter(obj, event)

    # --------------------------------------------------------------------------
    # FARE TEKERLEĞİ PAN & ZOOM KISAYOLLARI + SAĞ TIK & HOME
    # --------------------------------------------------------------------------
    def _attach_zoom_shortcuts(self, canvas, toolbar, axes_list):
        def custom_toolbar_home(*args, **kwargs):
            self._reset_current_view()

        toolbar.home = custom_toolbar_home

        def on_scroll(event):
            if event.inaxes not in axes_list or event.xdata is None or event.ydata is None:
                return

            raw_key = (event.key or "").lower()
            mods_tokens = {tok.strip() for tok in raw_key.split("+") if tok.strip()}
            qt_mods = QApplication.keyboardModifiers()

            has_ctrl = bool(qt_mods & Qt.ControlModifier) or ("ctrl" in mods_tokens) or ("control" in mods_tokens)
            has_shift = bool(qt_mods & Qt.ShiftModifier) or ("shift" in mods_tokens)
            has_win_opt = (
                bool(qt_mods & (Qt.MetaModifier | Qt.AltModifier))
                or any(tok in mods_tokens for tok in ("super", "meta", "win", "alt", "opt"))
            )

            step_val = getattr(event, "step", 0)
            if step_val == 0:
                step_val = 1 if event.button == "up" else (-1 if event.button == "down" else 0)
            if step_val == 0:
                return

            ax = event.inaxes
            changed = False
            if has_ctrl and has_shift:
                scale = 0.85 if step_val > 0 else 1.18
                y0, y1 = ax.get_ylim()
                yc = float(event.ydata)
                ax.set_ylim(yc - (yc - y0) * scale, yc + (y1 - yc) * scale)
                changed = True
            elif has_ctrl and has_win_opt:
                scale = 0.85 if step_val > 0 else 1.18
                x0, x1 = ax.get_xlim()
                xc = float(event.xdata)
                ax.set_xlim(xc - (xc - x0) * scale, xc + (x1 - xc) * scale)
                changed = True
            elif has_shift and not has_ctrl:
                y0, y1 = ax.get_ylim()
                span = y1 - y0
                delta_y = 0.15 * span * (1.0 if step_val > 0 else -1.0)
                ax.set_ylim(y0 + delta_y, y1 + delta_y)
                changed = True
            elif not has_ctrl and not has_shift and not has_win_opt:
                x0, x1 = ax.get_xlim()
                span = x1 - x0
                delta_x = 0.15 * span * (1.0 if step_val > 0 else -1.0)
                ax.set_xlim(x0 + delta_x, x1 + delta_x)
                changed = True

            if changed:
                try:
                    toolbar.push_current()
                except Exception:
                    pass
                canvas.draw_idle()

        def on_mpl_key(event):
            k = (event.key or "").lower()
            if k == "home":
                self._reset_current_view()
            elif k == "n" and self.stack.currentIndex() == 6:
                self._regenerate_p6_knots_from_current_settings()
            elif k == "w" and self.stack.currentIndex() == 6:
                self._save_active_normalized_spectrum()

        canvas.mpl_connect("scroll_event", on_scroll)
        canvas.mpl_connect("key_press_event", on_mpl_key)

    # --------------------------------------------------------------------------
    # KULLANICI TANIMLI ÇİZGİ / BÖLGE VE CONTINUUM / TEPE NOKTASI SINIFLANDIRMA
    # (BİRLEŞTİRMESİZ — HER ÇİZGİ VE ALAN KENDİNE ÖZGÜ)
    # --------------------------------------------------------------------------
    def classify_user_lines_for_pair(self, spec_dict, rv1_kms):
        """
        3. pencerede ideal sentetikler arası alan ortalaması alınan soğurma çizgileri
        ile aktif ham tayf üzerinde ayrı olarak seçilen soğurma bölgelerini birebir
        karşılaştırır. Dip dibe iki çizgi veya alan ASLA birleştirilmez.
        """
        center_match_tol = 0.06
        _, consolidated_syn_lines = consolidate_ideal_synthetics_annotations(self.ideal_synthetics)

        syn_obs_items = []
        for u_syn in consolidated_syn_lines:
            w1_o = float(shift_wavelength_by_rv(u_syn["w1"], rv1_kms))
            w2_o = float(shift_wavelength_by_rv(u_syn["w2"], rv1_kms))
            wc_o = float(shift_wavelength_by_rv(u_syn["w_center"], rv1_kms))
            syn_obs_items.append((min(w1_o, w2_o), max(w1_o, w2_o), wc_o))

        raw_obs_items = []
        for u_raw in spec_dict.get("raw_lines", []):
            w1_o = float(shift_wavelength_by_rv(u_raw["w1_rest"], rv1_kms))
            w2_o = float(shift_wavelength_by_rv(u_raw["w2_rest"], rv1_kms))
            wc_o = float(shift_wavelength_by_rv(u_raw["w_rest"], rv1_kms))
            raw_obs_items.append((min(w1_o, w2_o), max(w1_o, w2_o), wc_o))

        used_raw = set()
        common_reliable = []
        syn_only = []
        raw_only = []

        for sw1, sw2, swc in syn_obs_items:
            best_j = None
            best_dist = center_match_tol + 1.0
            for j, (rw1, rw2, rwc) in enumerate(raw_obs_items):
                if j in used_raw:
                    continue
                d = abs(swc - rwc)
                if d <= center_match_tol and d < best_dist:
                    best_dist = d
                    best_j = j

            if best_j is not None:
                used_raw.add(best_j)
                rw1, rw2, _ = raw_obs_items[best_j]
                common_reliable.append((min(sw1, rw1), max(sw2, rw2)))
            else:
                syn_only.append((sw1, sw2))

        for j, (rw1, rw2, _) in enumerate(raw_obs_items):
            if j not in used_raw:
                raw_only.append((rw1, rw2))

        common_reliable = normalize_intervals_list(common_reliable)
        raw_only = normalize_intervals_list(raw_only)
        syn_only = normalize_intervals_list(syn_only)
        all_user_lines = normalize_intervals_list(common_reliable + raw_only + syn_only)

        return common_reliable, raw_only, syn_only, all_user_lines

    def classify_continuum_peak_points(self, spec_dict, rv1_kms):
        """
        3. pencerede ideal sentetikler arası denkleştirilen tepe/continuum noktaları
        ile aktif ham tayf üzerinde ayrı seçilen göreli continuum/tepe noktalarını
        birebir (1'e 1) karşılaştırır.
        """
        match_tol = 0.06
        consolidated_syn_pts, _ = consolidate_ideal_synthetics_annotations(self.ideal_synthetics)

        syn_obs = [float(shift_wavelength_by_rv(pt["w_rest"], rv1_kms)) for pt in consolidated_syn_pts]
        raw_obs = [float(shift_wavelength_by_rv(pt["w_rest"], rv1_kms)) for pt in spec_dict.get("raw_cont_points", [])]

        used_raw = set()
        common_pts = []
        syn_only_pts = []
        raw_only_pts = []

        for sw in syn_obs:
            best_j = None
            best_d = match_tol + 1.0
            for j, rw in enumerate(raw_obs):
                if j in used_raw:
                    continue
                d = abs(sw - rw)
                if d <= match_tol and d < best_d:
                    best_d = d
                    best_j = j
            if best_j is not None:
                used_raw.add(best_j)
                w_avg = 0.5 * (sw + raw_obs[best_j])
                common_pts.append((w_avg, sw, raw_obs[best_j]))
            else:
                syn_only_pts.append(sw)

        for j, rw in enumerate(raw_obs):
            if j not in used_raw:
                raw_only_pts.append(rw)

        combined_specs = (
            [(c[0], "common") for c in common_pts]
            + [(w, "syn") for w in syn_only_pts]
            + [(w, "raw") for w in raw_only_pts]
        )
        combined_specs.sort(key=lambda item: item[0])
        return common_pts, syn_only_pts, raw_only_pts, combined_specs

    def get_active_syn_cont_points_obs(self, spec_dict, rv1_kms):
        _, _, _, combined_specs = self.classify_continuum_peak_points(spec_dict, rv1_kms)
        return [w for w, _ in combined_specs]

    # --------------------------------------------------------------------------
    # SAYFA 0: VERİ YÜKLEME (İDEAL SENTETİK KLASÖRÜ/DOSYALARI & JSON OTURUM)
    # --------------------------------------------------------------------------
    def _build_page_0_load(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setAlignment(Qt.AlignCenter)

        card = QFrame()
        card.setObjectName("CardFrame")
        card.setMaximumWidth(940)
        grid = QGridLayout(card)
        grid.setSpacing(12)
        grid.setContentsMargins(20, 20, 20, 20)

        title = QLabel("0. Veri Yükleme ve Hedef Yıldız Tanımlama")
        title.setFont(QFont("DejaVu Sans", 14, QFont.Bold))
        grid.addWidget(title, 0, 0, 1, 4)

        grid.addWidget(QLabel("Hedef Yıldız / Sistem Adı:"), 1, 0)
        self.ed_target_name = QLineEdit()
        self.ed_target_name.setPlaceholderText("Örn: V1208 Sco / TIC 303142114")
        grid.addWidget(self.ed_target_name, 1, 1, 1, 3)

        grid.addWidget(QLabel("Ham Tayf Klasörü (*_c.txt / .txt / .dat):"), 2, 0)
        self.ed_raw_dir = QLineEdit()
        btn_raw = QPushButton("Ham Klasör Seç...")
        btn_raw.clicked.connect(self._browse_raw_dir)
        grid.addWidget(self.ed_raw_dir, 2, 1, 1, 2)
        grid.addWidget(btn_raw, 2, 3)

        grid.addWidget(QLabel("Asıl Sentetik Izgara Klasörü (grid_*.txt / .dat):"), 3, 0)
        self.ed_syn_dir = QLineEdit()
        btn_syn = QPushButton("Sentetik Klasör Seç...")
        btn_syn.clicked.connect(self._browse_syn_dir)
        grid.addWidget(self.ed_syn_dir, 3, 1, 1, 2)
        grid.addWidget(btn_syn, 3, 3)

        grid.addWidget(QLabel("İdeal / Literatür Sentetik Klasörü veya Dosyaları (1. Panel & RV1):"), 4, 0)
        self.ed_ideal_syn_file = QLineEdit()
        self.ed_ideal_syn_file.setPlaceholderText(
            "İdeal sentetiklerin bulunduğu klasörü veya dosyaları seçin (Boşsa sentetik klasörü kullanılır)"
        )
        btn_ideal_dir = QPushButton("Klasör Seç...")
        btn_ideal_dir.clicked.connect(self._browse_ideal_syn_dir)
        btn_ideal_files = QPushButton("Dosya(lar) Seç...")
        btn_ideal_files.clicked.connect(self._browse_ideal_syn_files)
        grid.addWidget(self.ed_ideal_syn_file, 4, 1)
        grid.addWidget(btn_ideal_dir, 4, 2)
        grid.addWidget(btn_ideal_files, 4, 3)

        self.lbl_load_summary = QLabel("Klasörler seçildikten sonra 'Verileri Yükle ve İşleme Başla' butonuna basın.")
        self.lbl_load_summary.setWordWrap(True)
        grid.addWidget(self.lbl_load_summary, 5, 0, 1, 4)

        btn_load = QPushButton("Verileri Yükle ve İşleme Başla ▶")
        btn_load.setStyleSheet("background-color: #2c6e49; padding: 9px; font-size: 12px;")
        btn_load.clicked.connect(self._load_all_datasets)
        grid.addWidget(btn_load, 6, 0, 1, 2)

        btn_save_p0 = QPushButton("💾 Oturumu Kaydet (.json)")
        btn_save_p0.setStyleSheet("background-color: #3a5a40; padding: 9px;")
        btn_save_p0.clicked.connect(self._save_session_json)
        grid.addWidget(btn_save_p0, 6, 2)

        btn_load_session = QPushButton("📂 Kayıtlı Oturum Yükle (.json)")
        btn_load_session.setStyleSheet("background-color: #2b5984; padding: 9px;")
        btn_load_session.clicked.connect(self._load_session_json)
        grid.addWidget(btn_load_session, 6, 3)

        lay.addWidget(card)
        self.stack.addWidget(page)

    def _browse_raw_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Ham Tayf Klasörünü Seç", self.raw_dir or os.path.expanduser("~"))
        if d:
            self.ed_raw_dir.setText(d)
            if not self.ed_target_name.text().strip():
                self.ed_target_name.setText(os.path.basename(d))

    def _browse_syn_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Sentetik Tayf Klasörünü Seç", self.syn_dir or os.path.expanduser("~"))
        if d:
            self.ed_syn_dir.setText(d)

    def _browse_ideal_syn_dir(self):
        start_dir = self.ideal_syn_path or self.syn_dir or self.raw_dir or os.path.expanduser("~")
        if os.path.isfile(start_dir):
            start_dir = os.path.dirname(start_dir)
        d = QFileDialog.getExistingDirectory(self, "İdeal / Literatür Sentetik Klasörünü Seç", start_dir)
        if d:
            self.ed_ideal_syn_file.setText(d)

    def _browse_ideal_syn_files(self):
        start_dir = self.ideal_syn_path or self.syn_dir or self.raw_dir or os.path.expanduser("~")
        if os.path.isfile(start_dir):
            start_dir = os.path.dirname(start_dir)
        f_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "İdeal / Literatür Sentetik Tayf Dosyalarını Seç",
            start_dir,
            "Tayf Dosyaları (*.txt *.dat *.asc);;Tüm Dosyalar (*)",
        )
        if f_paths:
            self.ed_ideal_syn_file.setText("; ".join(sorted(f_paths, key=natural_sort_key)))

    def _collect_ideal_synthetic_paths(self, ideal_spec_str):
        """
        Kullanıcının girdiği klasör yolunu, tek dosyayı veya ';' ile ayrılmış çoklu
        dosya listesini okuyarak sıralı dosya listesi döndürür.
        """
        if not ideal_spec_str:
            return []
        paths = []
        tokens = [tok.strip() for tok in ideal_spec_str.split(";") if tok.strip()]
        for tok in tokens:
            if os.path.isdir(tok):
                for ext in ("*.txt", "*.dat", "*.asc"):
                    paths.extend(glob.glob(os.path.join(tok, ext)))
            elif os.path.isfile(tok):
                paths.append(tok)
        unique_paths = sorted(list(dict.fromkeys(paths)), key=natural_sort_key)
        return unique_paths

    def _load_all_datasets(self, preserve_annotations=False):
        raw_d = self.ed_raw_dir.text().strip()
        syn_d = self.ed_syn_dir.text().strip()
        ideal_p = self.ed_ideal_syn_file.text().strip()

        if not os.path.isdir(raw_d) or not os.path.isdir(syn_d):
            QMessageBox.warning(self, "Eksik Klasör", "Lütfen geçerli ham ve sentetik tayf klasörlerini seçin.")
            return

        raw_candidates = []
        for ext in ("*.txt", "*.dat", "*.asc"):
            raw_candidates.extend(glob.glob(os.path.join(raw_d, ext)))
        raw_candidates = sorted(
            [p for p in raw_candidates if not os.path.basename(p).endswith("_nspec.txt")],
            key=natural_sort_key,
        )

        syn_candidates = []
        for ext in ("*.txt", "*.dat", "*.asc"):
            syn_candidates.extend(glob.glob(os.path.join(syn_d, ext)))
        syn_candidates = sorted(syn_candidates, key=natural_sort_key)

        if not raw_candidates or not syn_candidates:
            QMessageBox.warning(self, "Dosya Bulunamadı", "Seçilen klasörlerde uygun tayf dosyası bulunamadı.")
            return

        self.spectra.clear()
        self.synthetics.clear()
        self.ideal_synthetics.clear()

        if not preserve_annotations:
            self.rv_lines.clear()
            self.reliable_line_catalog.clear()

        self._p1_last_syn_idx = None
        self._p2_last_spec_idx = None
        self._p4_last_spec_idx = None
        self._p6_last_spec_idx = None

        for p in raw_candidates:
            try:
                w, f, e = load_two_or_three_col_spectrum(p)
                self.spectra.append({
                    "path": p,
                    "name": os.path.basename(p),
                    "w": w,
                    "f": f,
                    "err": e,
                    "rv1": 0.0,
                    "rv1_measured": False,
                    "raw_cont_points": [],
                    "raw_lines": [],
                    "best_syn_idx": 0,
                    "best_pt_rad": 0.20,
                    "best_flex": 0.85,
                    "best_knot_step": 0.50,
                    "syn_scores": [],
                    "knots_x": None,
                    "knots_y": None,
                    "norm_saved": False,
                })
            except Exception as exc:
                print(f"[Uyarı] Ham dosya atlandı ({p}): {exc}")

        for p in syn_candidates:
            try:
                w, f, _ = load_two_or_three_col_spectrum(p)
                self.synthetics.append({
                    "path": p,
                    "name": os.path.basename(p),
                    "w": w,
                    "f": f,
                })
            except Exception as exc:
                print(f"[Uyarı] Sentetik dosya atlandı ({p}): {exc}")

        if not self.spectra or not self.synthetics:
            QMessageBox.critical(self, "Hata", "Tayf dosyaları yüklenemedi.")
            return

        ideal_paths = self._collect_ideal_synthetic_paths(ideal_p)
        for ip in ideal_paths:
            try:
                wi, fi, _ = load_two_or_three_col_spectrum(ip)
                self.ideal_synthetics.append({
                    "path": ip,
                    "name": os.path.basename(ip),
                    "w": wi,
                    "f": fi,
                    "cont_points": [],
                    "abs_lines": [],
                })
            except Exception as exc:
                print(f"[Uyarı] İdeal sentetik dosya atlandı ({ip}): {exc}")

        if not self.ideal_synthetics:
            self.ideal_synthetics = [
                {
                    "path": s["path"],
                    "name": s["name"],
                    "w": s["w"],
                    "f": s["f"],
                    "cont_points": [],
                    "abs_lines": [],
                }
                for s in self.synthetics
            ]
            self.ideal_syn_path = syn_d
        else:
            self.ideal_syn_path = ideal_p

        self.raw_dir = raw_d
        self.syn_dir = syn_d
        self.target_name = self.ed_target_name.text().strip() or os.path.basename(raw_d)
        self.active_spec_idx = 0
        self.active_syn_idx = 0
        self.active_ideal_syn_idx = 0

        self.lbl_load_summary.setText(
            f"Yüklendi: {len(self.spectra)} ham tayf | {len(self.synthetics)} asıl ızgara sentetiği | "
            f"{len(self.ideal_synthetics)} ideal sentetik (1. Panel)"
        )
        self._update_global_status()
        if not preserve_annotations:
            self.switch_page(1)

    def _get_reference_ideal_syn(self):
        if self.ideal_synthetics:
            idx = int(np.clip(self.active_ideal_syn_idx, 0, len(self.ideal_synthetics) - 1))
            return self.ideal_synthetics[idx]
        if self.synthetics:
            return self.synthetics[0]
        return None

    # --------------------------------------------------------------------------
    # OTURUM KAYDETME (MANUEL & OTOMATİK) VE YÜKLEME
    # --------------------------------------------------------------------------
    def _build_session_payload(self):
        syn_name_for_idx = (
            lambda idx: self.synthetics[idx]["name"]
            if (self.synthetics and 0 <= idx < len(self.synthetics))
            else ""
        )

        ideal_annotations = {}
        for isyn in self.ideal_synthetics:
            ideal_annotations[isyn["name"]] = {
                "cont_points": isyn.get("cont_points", []),
                "abs_lines": isyn.get("abs_lines", []),
            }

        spectra_analysis = {}
        for s in self.spectra:
            serialized_scores = []
            for entry in s.get("syn_scores", []):
                sc = float(entry[0])
                rc = float(entry[1])
                me = float(entry[2])
                sn = str(entry[4])
                br = float(entry[5]) if len(entry) >= 8 else float(s.get("best_pt_rad", 0.20))
                bf = float(entry[6]) if len(entry) >= 8 else float(s.get("best_flex", 0.85))
                bk = float(entry[7]) if len(entry) >= 8 else float(s.get("best_knot_step", 0.50))
                serialized_scores.append([sc, rc, me, sn, br, bf, bk])

            spectra_analysis[s["name"]] = {
                "rv1": float(s.get("rv1", 0.0)),
                "rv1_measured": bool(s.get("rv1_measured", False)),
                "raw_cont_points": s.get("raw_cont_points", []),
                "raw_lines": s.get("raw_lines", []),
                "best_syn_name": syn_name_for_idx(s.get("best_syn_idx", 0)),
                "best_pt_rad": float(s.get("best_pt_rad", 0.20)),
                "best_flex": float(s.get("best_flex", 0.85)),
                "best_knot_step": float(s.get("best_knot_step", 0.50)),
                "syn_scores": serialized_scores,
                "knots_x": [float(v) for v in s["knots_x"]] if s.get("knots_x") is not None else None,
                "knots_y": [float(v) for v in s["knots_y"]] if s.get("knots_y") is not None else None,
                "norm_saved": bool(s.get("norm_saved", False)),
            }

        return {
            "version": 3,
            "target_name": self.target_name,
            "raw_dir": self.raw_dir,
            "syn_dir": self.syn_dir,
            "ideal_syn_path": self.ideal_syn_path,
            "active_spec_idx": int(self.active_spec_idx),
            "active_syn_idx": int(self.active_syn_idx),
            "active_ideal_syn_idx": int(self.active_ideal_syn_idx),
            "ideal_synthetics_annotations": ideal_annotations,
            "rv_lines": self.rv_lines,
            "spectra_analysis": spectra_analysis,
        }

    def _auto_save_session(self, reason=""):
        if self._suppress_autosave or not self.raw_dir or not os.path.isdir(self.raw_dir):
            return
        try:
            payload = self._build_session_payload()
            safe_target = re.sub(r"[^\w\-.]+", "_", self.target_name or "target")
            auto_path = os.path.join(self.raw_dir, f"{safe_target}_autosave_session.json")
            with open(auto_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            if self.session_file_path and os.path.abspath(self.session_file_path) != os.path.abspath(auto_path):
                with open(self.session_file_path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2, ensure_ascii=False)
            self._update_global_status(extra_note=f"Otomatik kaydedildi{(' (' + reason + ')') if reason else ''}")
        except Exception as exc:
            print(f"[Uyarı] Otomatik oturum kaydı yazılamadı: {exc}")

    def _save_session_json(self):
        if not self.raw_dir:
            QMessageBox.warning(self, "Uyarı", "Önce veri yükleyin.")
            return
        safe_target = re.sub(r"[^\w\-.]+", "_", self.target_name or "target")
        default_path = self.session_file_path or os.path.join(self.raw_dir, f"{safe_target}_specnorm_session.json")
        out_path, _ = QFileDialog.getSaveFileName(self, "Oturum Dosyasını Kaydet", default_path, "JSON (*.json)")
        if not out_path:
            return
        self.session_file_path = out_path
        payload = self._build_session_payload()
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        self._auto_save_session("Manuel Kayıt")
        QMessageBox.information(self, "Kaydedildi", f"Tüm çizgiler, noktalar ve analiz sonuçları kaydedildi:\n{out_path}")

    def _load_session_json(self):
        in_path, _ = QFileDialog.getOpenFileName(
            self, "Oturum Dosyası Seç", self.raw_dir or os.path.expanduser("~"), "JSON (*.json)"
        )
        if not in_path:
            return
        try:
            with open(in_path, "r", encoding="utf-8") as f:
                payload = json.load(f)

            self._suppress_autosave = True
            self.session_file_path = in_path

            p_target = payload.get("target_name", "")
            p_raw = payload.get("raw_dir", "")
            p_syn = payload.get("syn_dir", "")
            p_ideal = payload.get("ideal_syn_path", "")

            if p_target:
                self.ed_target_name.setText(p_target)
            if p_raw:
                self.ed_raw_dir.setText(p_raw)
            if p_syn:
                self.ed_syn_dir.setText(p_syn)
            if p_ideal:
                self.ed_ideal_syn_file.setText(p_ideal)

            if os.path.isdir(self.ed_raw_dir.text().strip()) and os.path.isdir(self.ed_syn_dir.text().strip()):
                self._load_all_datasets(preserve_annotations=True)

            # v3 per-ideal-synthetic geri yükleme (+ v2 geriye dönük uyumluluk)
            ideal_ann_map = payload.get("ideal_synthetics_annotations", {})
            legacy_syn_pts = payload.get("user_syn_cont_points", [])
            legacy_syn_lines = payload.get("user_syn_lines", [])

            for isyn in self.ideal_synthetics:
                iname = isyn["name"]
                if iname in ideal_ann_map:
                    isyn["cont_points"] = list(ideal_ann_map[iname].get("cont_points", []))
                    isyn["abs_lines"] = list(ideal_ann_map[iname].get("abs_lines", []))
                else:
                    isyn["cont_points"] = [
                        dict(pt) for pt in legacy_syn_pts
                        if not pt.get("source_syn") or pt.get("source_syn") == iname
                    ]
                    isyn["abs_lines"] = [
                        dict(ln) for ln in legacy_syn_lines
                        if not ln.get("source_syn") or ln.get("source_syn") == iname
                    ]

            self.rv_lines = payload.get("rv_lines", [])

            syn_name_to_idx = {syn["name"]: i for i, syn in enumerate(self.synthetics)}
            analysis_map = payload.get("spectra_analysis", {})
            legacy_raw_pts = payload.get("user_raw_cont_points", [])
            legacy_raw_lines = payload.get("user_raw_lines", [])

            for s in self.spectra:
                sname = s["name"]
                if sname in analysis_map:
                    am = analysis_map[sname]
                    s["rv1"] = float(am.get("rv1", 0.0))
                    s["rv1_measured"] = bool(am.get("rv1_measured", False))
                    s["raw_cont_points"] = list(am.get("raw_cont_points", legacy_raw_pts))
                    s["raw_lines"] = list(am.get("raw_lines", legacy_raw_lines))
                    s["best_pt_rad"] = float(am.get("best_pt_rad", 0.20))
                    s["best_flex"] = float(am.get("best_flex", 0.85))
                    s["best_knot_step"] = float(am.get("best_knot_step", 0.50))
                    s["norm_saved"] = bool(am.get("norm_saved", False))
                    b_name = am.get("best_syn_name", "")
                    if b_name in syn_name_to_idx:
                        s["best_syn_idx"] = syn_name_to_idx[b_name]
                    if am.get("knots_x") is not None and am.get("knots_y") is not None:
                        s["knots_x"] = np.asarray(am["knots_x"], dtype=float)
                        s["knots_y"] = np.asarray(am["knots_y"], dtype=float)
                    restored_scores = []
                    for row in am.get("syn_scores", []):
                        if len(row) >= 7 and row[3] in syn_name_to_idx:
                            s_i = syn_name_to_idx[row[3]]
                            restored_scores.append((
                                float(row[0]),
                                float(row[1]),
                                float(row[2]),
                                s_i,
                                str(row[3]),
                                float(row[4]),
                                float(row[5]),
                                float(row[6]),
                            ))
                    s["syn_scores"] = restored_scores
                else:
                    s["raw_cont_points"] = [dict(pt) for pt in legacy_raw_pts]
                    s["raw_lines"] = [dict(ln) for ln in legacy_raw_lines]

            if self.spectra:
                self.active_spec_idx = int(np.clip(payload.get("active_spec_idx", 0), 0, len(self.spectra) - 1))
                self.active_syn_idx = self.spectra[self.active_spec_idx].get("best_syn_idx", 0)
            if self.ideal_synthetics:
                self.active_ideal_syn_idx = int(
                    np.clip(payload.get("active_ideal_syn_idx", 0), 0, len(self.ideal_synthetics) - 1)
                )

            self._suppress_autosave = False
            self._update_global_status(extra_note="Oturum yüklendi")
            self.switch_page(self.stack.currentIndex())
            QMessageBox.information(self, "Yüklendi", "Oturum çizgileri, noktaları ve analiz verileri başarıyla yüklendi.")
        except Exception as exc:
            self._suppress_autosave = False
            QMessageBox.critical(self, "Hata", f"Oturum yüklenemedi:\n{exc}")

    # --------------------------------------------------------------------------
    # SAYFA 1: HER İDEAL SENTETİK İÇİN AYRI CONTINUUM/TEPE & SOĞURMA BÖLGESİ SEÇİMİ
    # --------------------------------------------------------------------------
    def _build_page_1_syn_lines(self):
        page = QWidget()
        lay = QVBoxLayout(page)

        top_ctrl = FlowLayout(spacing=4)
        self.lbl_p1_syn_name = QLabel("İdeal Sentetik: -")
        btn_prev_s = QPushButton("◀ Önceki İdeal Sentetik")
        btn_next_s = QPushButton("Sonraki İdeal Sentetik ▶")

        self.btn_p1_mode_cont = QPushButton("Mod 1: Continuum / Tepe Noktası (Tek Tık)")
        self.btn_p1_mode_cont.setCheckable(True)
        self.btn_p1_mode_cont.setChecked(True)

        self.btn_p1_mode_abs = QPushButton("Mod 2: Soğurma Çizgisi / Bölgesi (A1-A2-A3)")
        self.btn_p1_mode_abs.setCheckable(True)

        btn_del_c_pt = QPushButton("Son Noktayı Sil")
        btn_clr_c_pt = QPushButton("Bu Sentetiğin Noktalarını Temizle")
        btn_del_s_line = QPushButton("Son Bölgeyi Sil")
        btn_clr_s_line = QPushButton("Bu Sentetiğin Bölgelerini Temizle")
        btn_to_p2 = QPushButton("2. RV1 / Ham Çizgi & Continuum/Tepeye Geç ▶")
        btn_to_p2.setStyleSheet("background-color: #2c6e49;")

        btn_prev_s.clicked.connect(lambda: self._step_p1_syn(-1))
        btn_next_s.clicked.connect(lambda: self._step_p1_syn(1))
        self.btn_p1_mode_cont.clicked.connect(lambda: self._set_p1_mode("cont_pt"))
        self.btn_p1_mode_abs.clicked.connect(lambda: self._set_p1_mode("syn_abs"))
        btn_del_c_pt.clicked.connect(self._delete_last_user_syn_cont_point)
        btn_clr_c_pt.clicked.connect(self._clear_user_syn_cont_points)
        btn_del_s_line.clicked.connect(self._delete_last_user_syn_line)
        btn_clr_s_line.clicked.connect(self._clear_user_syn_lines)
        btn_to_p2.clicked.connect(lambda: self.switch_page(2))

        top_ctrl.addWidget(btn_prev_s)
        top_ctrl.addWidget(self.lbl_p1_syn_name)
        top_ctrl.addWidget(btn_next_s)
        top_ctrl.addWidget(self.btn_p1_mode_cont)
        top_ctrl.addWidget(self.btn_p1_mode_abs)
        top_ctrl.addWidget(btn_del_c_pt)
        top_ctrl.addWidget(btn_clr_c_pt)
        top_ctrl.addWidget(btn_del_s_line)
        top_ctrl.addWidget(btn_clr_s_line)
        top_ctrl.addWidget(btn_to_p2)
        lay.addLayout(top_ctrl)

        info_lbl = QLabel(
            "Her ideal sentetik için ayrı ayrı Mod 1 (Tek Tık) ile continuum/tepe noktalarını, Mod 2 (A1-A2-A3) ile soğurma çizgilerini/bölgelerini seçin. "
            "Dip dibe çizgiler veya yakın noktalar birleştirilmez; her seçim kendi sınırlarıyla korunur ve 3. pencerede sentetikler arası denkleştirilir/ortalanır."
        )
        info_lbl.setWordWrap(True)
        lay.addWidget(info_lbl)

        self.fig_p1 = Figure(facecolor="#241919")
        self.canvas_p1 = FigureCanvas(self.fig_p1)
        self.toolbar_p1 = NavigationToolbar(self.canvas_p1, page)
        self.ax_p1 = self.fig_p1.add_subplot(111)
        self.canvas_p1.mpl_connect("button_press_event", self._on_p1_click)
        self._attach_zoom_shortcuts(self.canvas_p1, self.toolbar_p1, [self.ax_p1])

        lay.addWidget(self.toolbar_p1)
        lay.addWidget(self.canvas_p1, stretch=1)
        self.stack.addWidget(page)

    def _set_p1_mode(self, mode):
        self.p1_mode = mode
        self.p1_clicks.clear()
        self.btn_p1_mode_cont.setChecked(mode == "cont_pt")
        self.btn_p1_mode_abs.setChecked(mode == "syn_abs")
        self._redraw_p1(preserve_zoom=True)

    def _step_p1_syn(self, delta):
        if not self.ideal_synthetics:
            return
        self.active_ideal_syn_idx = (self.active_ideal_syn_idx + delta) % len(self.ideal_synthetics)
        self.p1_clicks.clear()
        self._redraw_p1(preserve_zoom=True)

    def _delete_last_user_syn_cont_point(self):
        syn = self._get_reference_ideal_syn()
        if syn is not None and syn.get("cont_points"):
            syn["cont_points"].pop()
            self._auto_save_session("Sentetik nokta silindi")
            self._redraw_p1(preserve_zoom=True)

    def _clear_user_syn_cont_points(self):
        syn = self._get_reference_ideal_syn()
        if syn is not None:
            syn["cont_points"].clear()
            self._auto_save_session("Sentetik noktalar temizlendi")
            self._redraw_p1(preserve_zoom=True)

    def _delete_last_user_syn_line(self):
        syn = self._get_reference_ideal_syn()
        if syn is not None and syn.get("abs_lines"):
            syn["abs_lines"].pop()
            self._auto_save_session("Sentetik bölge silindi")
            self._redraw_p1(preserve_zoom=True)

    def _clear_user_syn_lines(self):
        syn = self._get_reference_ideal_syn()
        if syn is not None:
            syn["abs_lines"].clear()
            self._auto_save_session("Sentetik bölgeler temizlendi")
            self._redraw_p1(preserve_zoom=True)

    def _on_p1_click(self, event):
        if event.inaxes != self.ax_p1 or self.toolbar_p1.mode != "":
            return
        if not self.ideal_synthetics or event.xdata is None:
            return

        syn = self.ideal_synthetics[self.active_ideal_syn_idx]
        syn_pts = syn.setdefault("cont_points", [])
        syn_lines = syn.setdefault("abs_lines", [])
        x_click = float(event.xdata)

        if event.button == 3:
            if self.p1_clicks:
                self.p1_clicks.clear()
                self._redraw_p1(preserve_zoom=True)
                return
            if syn_pts:
                dists = [abs(pt["w_rest"] - x_click) for pt in syn_pts]
                min_i = int(np.argmin(dists))
                x_span = max(float(self.ax_p1.get_xlim()[1] - self.ax_p1.get_xlim()[0]), 0.5)
                if dists[min_i] <= 0.025 * x_span:
                    syn_pts.pop(min_i)
                    self._auto_save_session("Sentetik nokta silindi")
                    self._redraw_p1(preserve_zoom=True)
                    return
            # En yakın merkezli bölgeyi sil (dip dibe bölgelerde doğru olanı seçmek için)
            matching_indices = [
                i for i, u in enumerate(syn_lines)
                if (u["w1"] - 0.015) <= x_click <= (u["w2"] + 0.015)
            ]
            if matching_indices:
                best_i = min(matching_indices, key=lambda idx_u: abs(syn_lines[idx_u]["w_center"] - x_click))
                syn_lines.pop(best_i)
                self._auto_save_session("Sentetik bölge silindi")
                self._redraw_p1(preserve_zoom=True)
                return
            return

        if event.button != 1:
            return

        if self.p1_mode == "cont_pt":
            m_loc = np.abs(syn["w"] - x_click) <= 0.015
            if np.any(m_loc):
                sub_w = syn["w"][m_loc]
                sub_f = syn["f"][m_loc]
                x_snapped = float(sub_w[int(np.argmax(sub_f))])
            else:
                x_snapped = x_click

            # Birleştirme yapmadan doğrudan bu ideal sentetiğe ekle
            syn_pts.append({
                "w_rest": x_snapped,
                "source_syn": syn["name"],
                "label": f"SynContPeak_{x_snapped:.3f}",
            })
            syn_pts.sort(key=lambda d: float(d["w_rest"]))
            self._auto_save_session("Sentetik continuum/tepe noktası")
            self._redraw_p1(preserve_zoom=True)
            return

        self.p1_clicks.append((x_click, float(event.ydata)))
        if len(self.p1_clicks) == 3:
            xs = sorted([p[0] for p in self.p1_clicks])
            w1, w_mid, w2 = xs[0], xs[1], xs[2]
            m = (syn["w"] >= w1) & (syn["w"] <= w2)
            if np.sum(m) >= 3:
                wc, depth = measure_line_centroid_bisector(syn["w"][m], syn["f"][m])
            else:
                wc, depth = w_mid, 0.1
            # Dip dibe çizgiler dahil birleştirme yapmadan doğrudan bu ideal sentetiğe ekle
            syn_lines.append({
                "w1": w1,
                "w2": w2,
                "w_center": wc,
                "depth": depth,
                "source_syn": syn["name"],
                "label": f"SynUsr_{wc:.3f}",
            })
            syn_lines.sort(key=lambda d: (float(d["w1"]), float(d["w2"])))
            self.p1_clicks.clear()
            self._auto_save_session("Sentetik soğurma bölgesi")
        self._redraw_p1(preserve_zoom=True)

    def _redraw_p1(self, preserve_zoom=True):
        if not self.ideal_synthetics:
            return
        idx = int(np.clip(self.active_ideal_syn_idx, 0, len(self.ideal_synthetics) - 1))
        self.active_ideal_syn_idx = idx
        syn = self.ideal_synthetics[idx]
        syn_pts = syn.get("cont_points", [])
        syn_lines = syn.get("abs_lines", [])

        tot_pts_all = sum(len(s.get("cont_points", [])) for s in self.ideal_synthetics)
        tot_lines_all = sum(len(s.get("abs_lines", [])) for s in self.ideal_synthetics)

        self.lbl_p1_syn_name.setText(
            f"İdeal Sentetik ({idx + 1}/{len(self.ideal_synthetics)}): {syn['name']}"
        )

        ax = self.ax_p1
        can_keep = preserve_zoom and len(ax.lines) > 0
        saved_xlim = ax.get_xlim() if can_keep else None
        saved_ylim = ax.get_ylim() if can_keep else None

        if saved_xlim is not None:
            wmin, wmax = float(syn["w"][0]), float(syn["w"][-1])
            if saved_xlim[1] < wmin or saved_xlim[0] > wmax:
                saved_xlim = None
                saved_ylim = None

        ax.clear()
        ax.set_facecolor("#1c1313")
        ax.plot(syn["w"], syn["f"], color="#52b788", lw=1.0, label=f"İdeal Sentetik: {syn['name']}")
        ax.axhline(1.0, color="#a8dadc", ls=":", lw=0.75, alpha=0.7)

        if syn_pts:
            cx = np.array([pt["w_rest"] for pt in syn_pts], dtype=float)
            cy = np.interp(cx, syn["w"], syn["f"])
            for xv in cx:
                ax.axvline(xv, color="#00f5d4", ls=":", lw=0.95, alpha=0.8)
            ax.scatter(
                cx,
                cy,
                marker="D",
                s=48,
                color="#00f5d4",
                edgecolor="#003566",
                zorder=7,
                label=f"Bu Sentetikteki Continuum / Tepe Noktaları ({len(cx)})",
            )

        for idx_u, u in enumerate(syn_lines):
            lbl_area = f"Bu Sentetikteki Soğurma Bölgeleri ({len(syn_lines)})" if idx_u == 0 else None
            ax.axvspan(u["w1"], u["w2"], color="#f4a261", alpha=0.22, label=lbl_area)
            ax.axvline(u["w1"], color="#f4a261", ls=":", lw=0.95, alpha=0.95)
            ax.axvline(u["w2"], color="#f4a261", ls=":", lw=0.95, alpha=0.95)
            ax.axvline(u["w_center"], color="#ffd166", ls="--", lw=1.15)

        if self.p1_clicks:
            px = [p[0] for p in self.p1_clicks]
            py = [p[1] for p in self.p1_clicks]
            ax.scatter(px, py, color="#ffbe0b", s=45, zorder=6, label="A1-A2-A3 Seçimi")

        mode_str = (
            "Mod 1: Continuum / Tepe Noktası (Tek Tık)"
            if self.p1_mode == "cont_pt"
            else "Mod 2: Soğurma Çizgisi/Bölgesi (A1-A2-A3)"
        )
        ax.set_title(
            f"{mode_str} | Bu Sentetik: Nokta={len(syn_pts)}, Bölge={len(syn_lines)} | "
            f"Tüm İdeal Sentetikler Toplamı: Nokta={tot_pts_all}, Bölge={tot_lines_all} (Birleştirmesiz)",
            color="#f0e6e6",
        )
        ax.set_xlabel("Dalga Boyu (nm)", color="#f0e6e6")
        ax.set_ylabel("Normalize Akı", color="#f0e6e6")
        ax.tick_params(colors="#d8caca")
        ax.legend(loc="lower right", facecolor="#2a1d1d", edgecolor="#5e4343", labelcolor="#f0e6e6")

        if saved_xlim is not None and saved_ylim is not None:
            ax.set_xlim(saved_xlim)
            ax.set_ylim(saved_ylim)
        else:
            ax.relim()
            ax.autoscale(enable=True, axis="both", tight=False)
            ax.margins(x=0.01, y=0.05)
            self.fig_p1.tight_layout()
            try:
                if hasattr(self.toolbar_p1, "_nav_stack"):
                    self.toolbar_p1._nav_stack.clear()
                self.toolbar_p1.push_current()
            except Exception:
                pass

        self._p1_last_syn_idx = idx
        self.canvas_p1.draw_idle()

    # --------------------------------------------------------------------------
    # SAYFA 2: RV1 VE HER HAM TAYF İÇİN AYRI SOĞURMA BÖLGESİ & CONTINUUM NOKTASI
    # --------------------------------------------------------------------------
    def _build_page_2_rv_and_raw_lines(self):
        page = QWidget()
        lay = QVBoxLayout(page)

        top_bar = FlowLayout(spacing=4)
        self.btn_p2_mode_rv = QPushButton("Mod 1: RV1 Çizgisi (A1-A2-A3)")
        self.btn_p2_mode_rv.setCheckable(True)
        self.btn_p2_mode_rv.setChecked(True)

        self.btn_p2_mode_raw = QPushButton("Mod 2: Ham Soğurma Bölgesi (A1-A2-A3)")
        self.btn_p2_mode_raw.setCheckable(True)

        self.btn_p2_mode_raw_cont = QPushButton("Mod 3: Ham Continuum / Tepe Noktası (Tek Tık)")
        self.btn_p2_mode_raw_cont.setCheckable(True)

        self.btn_p2_mode_rv.clicked.connect(lambda: self._set_p2_mode("rv"))
        self.btn_p2_mode_raw.clicked.connect(lambda: self._set_p2_mode("user_abs"))
        self.btn_p2_mode_raw_cont.clicked.connect(lambda: self._set_p2_mode("raw_cont_pt"))

        btn_prev_ideal_p2 = QPushButton("◀ İdeal Syn")
        btn_next_ideal_p2 = QPushButton("İdeal Syn ▶")
        btn_prev_ideal_p2.clicked.connect(lambda: self._step_p2_ideal_syn(-1))
        btn_next_ideal_p2.clicked.connect(lambda: self._step_p2_ideal_syn(1))

        btn_calc_rv_active = QPushButton("▶ RV1 Hesapla (Aktif)")
        btn_calc_rv_active.setStyleSheet("background-color: #2b5984;")
        btn_calc_rv_active.clicked.connect(self._compute_rv1_for_active_spectrum)

        btn_calc_rv_all = QPushButton("▶ RV1 Hesapla (Tümü)")
        btn_calc_rv_all.setStyleSheet("background-color: #2c6e49;")
        btn_calc_rv_all.clicked.connect(self._compute_rv1_for_all_spectra)

        btn_copy_raw_to_all = QPushButton("Aktif Ham Seçimleri Tümüne Kopyala")
        btn_copy_raw_to_all.clicked.connect(self._copy_active_raw_annotations_to_all)

        btn_del_rv = QPushButton("Son RV Sil")
        btn_del_rv.clicked.connect(self._delete_last_rv_line)

        btn_del_raw = QPushButton("Son Ham Bölge Sil")
        btn_del_raw.clicked.connect(self._delete_last_user_raw_line)

        btn_del_raw_cont = QPushButton("Son Ham Nokta Sil")
        btn_del_raw_cont.clicked.connect(self._delete_last_user_raw_cont_point)

        btn_clr_raw_cont = QPushButton("Ham Noktaları Temizle")
        btn_clr_raw_cont.clicked.connect(self._clear_user_raw_cont_points)

        btn_to_p3 = QPushButton("3. Güvenilir Nokta & Çizgilere Geç ▶")
        btn_to_p3.setStyleSheet("background-color: #3a5a40;")
        btn_to_p3.clicked.connect(lambda: self.switch_page(3))

        top_bar.addWidget(self.btn_p2_mode_rv)
        top_bar.addWidget(self.btn_p2_mode_raw)
        top_bar.addWidget(self.btn_p2_mode_raw_cont)
        top_bar.addWidget(btn_prev_ideal_p2)
        top_bar.addWidget(btn_next_ideal_p2)
        top_bar.addWidget(btn_copy_raw_to_all)
        top_bar.addWidget(btn_del_rv)
        top_bar.addWidget(btn_del_raw)
        top_bar.addWidget(btn_del_raw_cont)
        top_bar.addWidget(btn_clr_raw_cont)
        top_bar.addWidget(btn_calc_rv_active)
        top_bar.addWidget(btn_calc_rv_all)
        top_bar.addWidget(btn_to_p3)
        lay.addLayout(top_bar)

        self.fig_p2 = Figure(facecolor="#241919")
        self.canvas_p2 = FigureCanvas(self.fig_p2)
        self.toolbar_p2 = NavigationToolbar(self.canvas_p2, page)
        self.gs_p2 = self.fig_p2.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.14)
        self.ax_p2_raw = self.fig_p2.add_subplot(self.gs_p2[0, 0])
        self.ax_p2_syn = self.fig_p2.add_subplot(self.gs_p2[1, 0], sharex=self.ax_p2_raw)
        self.canvas_p2.mpl_connect("button_press_event", self._on_p2_click)
        self._attach_zoom_shortcuts(self.canvas_p2, self.toolbar_p2, [self.ax_p2_raw, self.ax_p2_syn])
        self._attach_adjustable_split(self.canvas_p2, self.fig_p2, self.gs_p2, self.ax_p2_raw, self.ax_p2_syn)

        lay.addWidget(self.toolbar_p2)
        lay.addWidget(self.canvas_p2, stretch=1)
        self.stack.addWidget(page)

    def _step_p2_ideal_syn(self, delta):
        if not self.ideal_synthetics:
            return
        self.active_ideal_syn_idx = (self.active_ideal_syn_idx + delta) % len(self.ideal_synthetics)
        self._redraw_p2(preserve_zoom=True)

    def _set_p2_mode(self, mode):
        self.p2_mode = mode
        self.p2_clicks.clear()
        self.btn_p2_mode_rv.setChecked(mode == "rv")
        self.btn_p2_mode_raw.setChecked(mode == "user_abs")
        self.btn_p2_mode_raw_cont.setChecked(mode == "raw_cont_pt")
        self._redraw_p2(preserve_zoom=True)

    def _copy_active_raw_annotations_to_all(self):
        if len(self.spectra) < 2:
            return
        src = self.spectra[self.active_spec_idx]
        src_pts = src.get("raw_cont_points", [])
        src_lines = src.get("raw_lines", [])
        for idx, sp in enumerate(self.spectra):
            if idx == self.active_spec_idx:
                continue
            sp["raw_cont_points"] = [dict(pt) for pt in src_pts]
            sp["raw_lines"] = [dict(ln) for ln in src_lines]
        self._auto_save_session("Ham seçimler tüm ham tayflara kopyalandı")
        QMessageBox.information(
            self,
            "Kopyalandı",
            f"'{src['name']}' tayfındaki {len(src_pts)} nokta ve {len(src_lines)} soğurma bölgesi diğer tüm ham tayflara kopyalandı.",
        )

    def _delete_last_rv_line(self):
        if self.rv_lines:
            self.rv_lines.pop()
            self._auto_save_session("RV1 çizgisi silindi")
            self._redraw_p2(preserve_zoom=True)

    def _delete_last_user_raw_line(self):
        if not self.spectra:
            return
        spec = self.spectra[self.active_spec_idx]
        if spec.get("raw_lines"):
            spec["raw_lines"].pop()
            self._auto_save_session("Ham bölge silindi")
            self._redraw_p2(preserve_zoom=True)

    def _delete_last_user_raw_cont_point(self):
        if not self.spectra:
            return
        spec = self.spectra[self.active_spec_idx]
        if spec.get("raw_cont_points"):
            spec["raw_cont_points"].pop()
            self._auto_save_session("Ham nokta silindi")
            self._redraw_p2(preserve_zoom=True)

    def _clear_user_raw_cont_points(self):
        if not self.spectra:
            return
        spec = self.spectra[self.active_spec_idx]
        spec["raw_cont_points"].clear()
        self._auto_save_session("Ham noktalar temizlendi")
        self._redraw_p2(preserve_zoom=True)

    def _on_p2_click(self, event):
        if event.inaxes != self.ax_p2_raw or self.toolbar_p2.mode != "":
            return
        syn = self._get_reference_ideal_syn()
        if not self.spectra or syn is None or event.xdata is None:
            return

        x_click = float(event.xdata)
        spec = self.spectra[self.active_spec_idx]
        raw_pts = spec.setdefault("raw_cont_points", [])
        raw_lines = spec.setdefault("raw_lines", [])
        rv_cur = float(spec.get("rv1", 0.0))

        if event.button == 3:
            if self.p2_clicks:
                self.p2_clicks.clear()
                self._redraw_p2(preserve_zoom=True)
                return
            if raw_pts:
                dists = [
                    abs(shift_wavelength_by_rv(pt["w_rest"], rv_cur) - x_click)
                    for pt in raw_pts
                ]
                min_i = int(np.argmin(dists))
                x_span = max(float(self.ax_p2_raw.get_xlim()[1] - self.ax_p2_raw.get_xlim()[0]), 0.5)
                if dists[min_i] <= 0.025 * x_span:
                    raw_pts.pop(min_i)
                    self._auto_save_session("Ham nokta silindi")
                    self._redraw_p2(preserve_zoom=True)
                    return

            matching_raw = []
            for i, ur in enumerate(raw_lines):
                w1_o = shift_wavelength_by_rv(ur["w1_rest"], rv_cur)
                w2_o = shift_wavelength_by_rv(ur["w2_rest"], rv_cur)
                wc_o = shift_wavelength_by_rv(ur["w_rest"], rv_cur)
                if (w1_o - 0.015) <= x_click <= (w2_o + 0.015):
                    matching_raw.append((abs(wc_o - x_click), i))
            if matching_raw:
                matching_raw.sort(key=lambda t: t[0])
                raw_lines.pop(matching_raw[0][1])
                self._auto_save_session("Ham bölge silindi")
                self._redraw_p2(preserve_zoom=True)
                return

            for i, rl in enumerate(self.rv_lines):
                w_p = shift_wavelength_by_rv(rl["w_rest"], rv_cur)
                hw = 0.5 * max(rl["w2_obs"] - rl["w1_obs"], 0.15)
                if (w_p - hw - 0.02) <= x_click <= (w_p + hw + 0.02):
                    self.rv_lines.pop(i)
                    self._auto_save_session("RV1 çizgisi silindi")
                    self._redraw_p2(preserve_zoom=True)
                    return
            return

        if event.button != 1:
            return

        if self.p2_mode == "raw_cont_pt":
            m_loc = np.abs(spec["w"] - x_click) <= 0.015
            if np.any(m_loc):
                sub_w = spec["w"][m_loc]
                sub_f = spec["f"][m_loc]
                target_f = float(np.percentile(sub_f, 75)) if len(sub_f) >= 3 else float(np.max(sub_f))
                x_snapped = float(sub_w[int(np.argmin(np.abs(sub_f - target_f)))])
            else:
                x_snapped = x_click

            w_rest_pt = rest_wavelength_from_obs(x_snapped, rv_cur)
            # Birleştirme yapmadan doğrudan aktif ham tayfa ekle
            raw_pts.append({
                "w_obs": x_snapped,
                "w_rest": w_rest_pt,
                "rv_ref": rv_cur,
                "rv_was_measured": bool(spec.get("rv1_measured", False)),
                "label": f"RawContPeak_{w_rest_pt:.3f}",
            })
            raw_pts.sort(key=lambda d: float(d["w_rest"]))
            self._auto_save_session("Ham continuum/tepe noktası")
            self._redraw_p2(preserve_zoom=True)
            return

        self.p2_clicks.append((x_click, float(event.ydata)))
        if len(self.p2_clicks) == 3:
            xs = sorted([p[0] for p in self.p2_clicks])
            w1, w_mid, w2 = xs[0], xs[1], xs[2]

            m_raw = (spec["w"] >= w1) & (spec["w"] <= w2)
            if np.sum(m_raw) >= 3:
                wc_obs, depth = measure_line_centroid_bisector(spec["w"][m_raw], spec["f"][m_raw])
            else:
                wc_obs, depth = w_mid, 0.1

            if self.p2_mode == "rv":
                dw_search = wc_obs * (450.0 / C_KMS)
                m_syn = (syn["w"] >= (wc_obs - dw_search)) & (syn["w"] <= (wc_obs + dw_search))
                if np.sum(m_syn) >= 3:
                    wc_rest, _ = measure_line_centroid_bisector(syn["w"][m_syn], syn["f"][m_syn])
                else:
                    wc_rest = wc_obs
                rv_est = C_KMS * (wc_obs - wc_rest) / max(wc_rest, 1e-6)
                self.rv_lines.append({
                    "w1_obs": w1,
                    "w2_obs": w2,
                    "w_obs": wc_obs,
                    "w_rest": wc_rest,
                    "rv_init": rv_est,
                })
                self._auto_save_session("RV1 çizgisi")
            else:
                w1_rest = rest_wavelength_from_obs(w1, rv_cur)
                w2_rest = rest_wavelength_from_obs(w2, rv_cur)
                w_rest = rest_wavelength_from_obs(wc_obs, rv_cur)
                # Dip dibe çizgiler dahil birleştirme yapmadan doğrudan aktif ham tayfa ekle
                raw_lines.append({
                    "w1_obs": w1,
                    "w2_obs": w2,
                    "w_cent_obs": wc_obs,
                    "w1_rest": w1_rest,
                    "w2_rest": w2_rest,
                    "w_rest": w_rest,
                    "rv_ref": rv_cur,
                    "rv_was_measured": bool(spec.get("rv1_measured", False)),
                    "depth": depth,
                    "label": f"RawUsr_{w_rest:.3f}",
                })
                raw_lines.sort(key=lambda d: (float(d["w1_rest"]), float(d["w2_rest"])))
                self._auto_save_session("Ham soğurma bölgesi")

            self.p2_clicks.clear()
        self._redraw_p2(preserve_zoom=True)

    def _measure_rv1_on_spec(self, spec):
        rvs = []
        for rl in self.rv_lines:
            w_pred = shift_wavelength_by_rv(rl["w_rest"], rl["rv_init"])
            half_span = max(0.35, 0.65 * (rl["w2_obs"] - rl["w1_obs"]))
            m = (spec["w"] >= (w_pred - half_span)) & (spec["w"] <= (w_pred + half_span))
            if np.sum(m) >= 4:
                wc_obs, _ = measure_line_centroid_bisector(spec["w"][m], spec["f"][m])
                rv_val = C_KMS * (wc_obs - rl["w_rest"]) / max(rl["w_rest"], 1e-6)
                rvs.append(rv_val)
        if rvs:
            new_rv = float(np.median(rvs))
            spec["rv1"] = new_rv
            spec["rv1_measured"] = True
            for ur in spec.get("raw_lines", []):
                if not ur.get("rv_was_measured", True):
                    ur["w1_rest"] = rest_wavelength_from_obs(ur["w1_obs"], new_rv)
                    ur["w2_rest"] = rest_wavelength_from_obs(ur["w2_obs"], new_rv)
                    ur["w_rest"] = rest_wavelength_from_obs(ur["w_cent_obs"], new_rv)
                    ur["rv_ref"] = new_rv
                    ur["rv_was_measured"] = True
            for rc in spec.get("raw_cont_points", []):
                if not rc.get("rv_was_measured", True):
                    rc["w_rest"] = rest_wavelength_from_obs(rc["w_obs"], new_rv)
                    rc["rv_ref"] = new_rv
                    rc["rv_was_measured"] = True

    def _compute_rv1_for_active_spectrum(self):
        if not self.spectra or not self.ideal_synthetics:
            return
        if not self.rv_lines:
            QMessageBox.information(self, "RV1 Bilgisi", "Önce ham tayf üzerinde en az 1 RV1 ölçüm çizgisi (A1-A2-A3) seçin.")
            return
        self._measure_rv1_on_spec(self.spectra[self.active_spec_idx])
        self._auto_save_session("RV1 aktif tayf")
        self._redraw_p2(preserve_zoom=True)

    def _compute_rv1_for_all_spectra(self):
        if not self.spectra or not self.ideal_synthetics:
            return
        if not self.rv_lines:
            QMessageBox.information(self, "RV1 Bilgisi", "Önce ham tayf üzerinde en az 1 RV1 ölçüm çizgisi (A1-A2-A3) seçin.")
            return
        for spec in self.spectra:
            self._measure_rv1_on_spec(spec)
        self._auto_save_session("RV1 tüm tayflar")
        self._redraw_p2(preserve_zoom=True)

    def _redraw_p2(self, preserve_zoom=True):
        syn = self._get_reference_ideal_syn()
        if not self.spectra or syn is None:
            return
        spec = self.spectra[self.active_spec_idx]
        rv1 = float(spec.get("rv1", 0.0))
        raw_pts = spec.get("raw_cont_points", [])
        raw_lines = spec.get("raw_lines", [])
        syn_pts = syn.get("cont_points", [])
        syn_lines = syn.get("abs_lines", [])

        can_keep = (
            preserve_zoom
            and (self._p2_last_spec_idx == self.active_spec_idx)
            and len(self.ax_p2_raw.lines) > 0
        )
        saved_xlim = self.ax_p2_raw.get_xlim() if can_keep else None
        saved_ylim_raw = self.ax_p2_raw.get_ylim() if can_keep else None
        saved_ylim_syn = self.ax_p2_syn.get_ylim() if can_keep else None

        self.ax_p2_raw.clear()
        self.ax_p2_syn.clear()
        self.ax_p2_raw.set_facecolor("#1c1313")
        self.ax_p2_syn.set_facecolor("#1c1313")

        self.ax_p2_raw.plot(spec["w"], spec["f"], color="#f5f0f0", lw=0.95, label=f"Ham Tayf: {spec['name']}")
        w_syn_sh = shift_wavelength_by_rv(syn["w"], rv1)
        self.ax_p2_syn.plot(
            w_syn_sh,
            syn["f"],
            color="#52b788",
            lw=0.95,
            label=f"İdeal Sentetik ({self.active_ideal_syn_idx + 1}/{len(self.ideal_synthetics)}): {syn['name']} (RV1={rv1:.2f} km/s)",
        )

        # Aktif ham tayfın kendi continuum/tepe noktaları
        if raw_pts:
            rx = np.array([shift_wavelength_by_rv(pt["w_rest"], rv1) for pt in raw_pts], dtype=float)
            ry = np.interp(rx, spec["w"], spec["f"])
            self.ax_p2_raw.scatter(
                rx, ry, marker="o", s=44, color="#00bbf9", edgecolor="#003566", zorder=7,
                label=f"Ham Continuum/Tepe ({len(raw_pts)})"
            )

        # Aktif ideal sentetiğin kendi continuum/tepe noktaları
        if syn_pts:
            sx = np.array([shift_wavelength_by_rv(pt["w_rest"], rv1) for pt in syn_pts], dtype=float)
            sy = np.interp(sx, w_syn_sh, syn["f"])
            self.ax_p2_syn.scatter(
                sx, sy, marker="D", s=44, color="#00f5d4", edgecolor="#003566", zorder=7,
                label=f"Bu Sentetiğin Continuum/Tepe Noktaları ({len(syn_pts)})"
            )

        # Aktif ideal sentetiğin kendi soğurma bölgeleri (birleştirmesiz)
        for idx_s, us in enumerate(syn_lines):
            sw1_o = shift_wavelength_by_rv(us["w1"], rv1)
            sw2_o = shift_wavelength_by_rv(us["w2"], rv1)
            swc_o = shift_wavelength_by_rv(us["w_center"], rv1)
            lbl_s = f"Bu Sentetiğin Soğurma Bölgeleri ({len(syn_lines)})" if idx_s == 0 else None
            self.ax_p2_syn.axvspan(sw1_o, sw2_o, color="#f4a261", alpha=0.20, label=lbl_s)
            self.ax_p2_syn.axvline(sw1_o, color="#f4a261", ls=":", lw=0.85, alpha=0.9)
            self.ax_p2_syn.axvline(sw2_o, color="#f4a261", ls=":", lw=0.85, alpha=0.9)
            self.ax_p2_syn.axvline(swc_o, color="#ffd166", ls="--", lw=1.0)

        # RV1 ölçüm çizgileri
        for idx_r, rl in enumerate(self.rv_lines):
            w_p = shift_wavelength_by_rv(rl["w_rest"], rv1)
            hw = 0.5 * max(rl["w2_obs"] - rl["w1_obs"], 0.12)
            lbl_rv = "RV1 Ölçüm Çizgisi" if idx_r == 0 else None
            self.ax_p2_raw.axvspan(w_p - hw, w_p + hw, color="#00bbf9", alpha=0.16, label=lbl_rv)
            self.ax_p2_raw.axvline(w_p, color="#00bbf9", ls="--", lw=1.05)
            self.ax_p2_syn.axvspan(w_p - hw, w_p + hw, color="#00bbf9", alpha=0.16)
            self.ax_p2_syn.axvline(w_p, color="#00bbf9", ls="--", lw=1.05)

        # Aktif ham tayfın kendi soğurma bölgeleri (birleştirmesiz)
        for idx_u, ur in enumerate(raw_lines):
            w1_o = shift_wavelength_by_rv(ur["w1_rest"], rv1)
            w2_o = shift_wavelength_by_rv(ur["w2_rest"], rv1)
            wc_o = shift_wavelength_by_rv(ur["w_rest"], rv1)
            lbl_raw = f"Ham Soğurma Bölgeleri ({len(raw_lines)})" if idx_u == 0 else None
            self.ax_p2_raw.axvspan(w1_o, w2_o, color="#f4a261", alpha=0.24, label=lbl_raw)
            self.ax_p2_raw.axvline(w1_o, color="#f4a261", ls=":", lw=0.9, alpha=0.95)
            self.ax_p2_raw.axvline(w2_o, color="#f4a261", ls=":", lw=0.9, alpha=0.95)
            self.ax_p2_raw.axvline(wc_o, color="#ffd166", ls="--", lw=1.15)

        if self.p2_clicks:
            px = [p[0] for p in self.p2_clicks]
            py = [p[1] for p in self.p2_clicks]
            self.ax_p2_raw.scatter(px, py, color="#ffbe0b", s=45, zorder=6)

        mode_map = {
            "rv": "Mod 1: RV1 Ölçüm Çizgisi",
            "user_abs": "Mod 2: Ham Soğurma Bölgesi (Bu Ham Tayf İçin)",
            "raw_cont_pt": "Mod 3: Ham Continuum / Tepe Noktası (Tek Tık)",
        }
        self.ax_p2_raw.set_title(
            f"{mode_map.get(self.p2_mode, '')} | RV1={rv1:.2f} km/s | "
            f"Bu Ham Tayf: Nokta={len(raw_pts)}, Bölge={len(raw_lines)} | "
            f"Aktif İdeal Syn: Nokta={len(syn_pts)}, Bölge={len(syn_lines)}",
            color="#f0e6e6",
        )
        self.ax_p2_raw.tick_params(colors="#d8caca")
        self.ax_p2_syn.tick_params(colors="#d8caca")
        self.ax_p2_syn.set_xlabel("Dalga Boyu (nm)", color="#f0e6e6")
        self.ax_p2_raw.legend(loc="lower right", facecolor="#2a1d1d", edgecolor="#5e4343", labelcolor="#f0e6e6", fontsize=8)
        self.ax_p2_syn.legend(loc="lower right", facecolor="#2a1d1d", edgecolor="#5e4343", labelcolor="#f0e6e6", fontsize=8)

        if saved_xlim is not None and saved_ylim_raw is not None and saved_ylim_syn is not None:
            self.ax_p2_raw.set_xlim(saved_xlim)
            self.ax_p2_raw.set_ylim(saved_ylim_raw)
            self.ax_p2_syn.set_ylim(saved_ylim_syn)
        else:
            self.ax_p2_raw.relim()
            self.ax_p2_raw.autoscale(enable=True, axis="both", tight=False)
            self.ax_p2_raw.margins(x=0.01, y=0.05)
            self.ax_p2_syn.relim()
            self.ax_p2_syn.autoscale(enable=True, axis="y", tight=False)
            self.ax_p2_syn.margins(y=0.05)
            self.fig_p2.tight_layout()
            try:
                if hasattr(self.toolbar_p2, "_nav_stack"):
                    self.toolbar_p2._nav_stack.clear()
                self.toolbar_p2.push_current()
            except Exception:
                pass

        self._p2_last_spec_idx = self.active_spec_idx
        self.canvas_p2.draw_idle()

    # --------------------------------------------------------------------------
    # SAYFA 3: İDEAL SENTETİKLER ARASI DENKLEŞTİRİLMİŞ NOKTALAR & ALAN ORTALAMALI ÇİZGİLER
    # --------------------------------------------------------------------------
    def _build_page_3_reliable_lines(self):
        page = QWidget()
        lay = QVBoxLayout(page)

        ctrl = FlowLayout(spacing=4)
        btn_detect = QPushButton("▶ Denkleştirilmiş Nokta ve Çizgi Kataloğunu Güncelle")
        btn_detect.setStyleSheet("background-color: #2b5984;")
        btn_detect.clicked.connect(self._scan_user_defined_catalog)

        btn_del_row = QPushButton("Seçili Satırı Sil")
        btn_del_row.clicked.connect(self._delete_selected_p3_row)

        self.lbl_p3_summary = QLabel(
            "3. Pencere: İdeal sentetiklerdeki tepe/continuum noktaları denkleştirilir; soğurma çizgilerinin alan ortalaması alınır (dip dibe çizgiler birleştirilmez)."
        )

        btn_to_p4 = QPushButton("4. Oto Esnek Fit / Uyuma Geç ▶")
        btn_to_p4.setStyleSheet("background-color: #2c6e49;")
        btn_to_p4.clicked.connect(lambda: self.switch_page(4))

        ctrl.addWidget(btn_detect)
        ctrl.addWidget(btn_del_row)
        ctrl.addWidget(self.lbl_p3_summary)
        ctrl.addWidget(btn_to_p4)
        lay.addLayout(ctrl)

        self.tbl_p3 = QTableWidget(0, 5)
        self.tbl_p3.setHorizontalHeaderLabels([
            "Kullanıcı Tanımlı Sınıf",
            "Durgun Dalga Boyu (nm)",
            "Gözlenen Konum / Ortalama Bölge (nm)",
            "İdeal Sentetik Katılımı / Kanat",
            "Spline Davranışı",
        ])
        self.tbl_p3.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_p3.setSelectionBehavior(QAbstractItemView.SelectRows)
        lay.addWidget(self.tbl_p3, stretch=1)
        self.stack.addWidget(page)

    def _scan_user_defined_catalog(self):
        self.reliable_line_catalog.clear()
        self._p3_row_refs = []

        if not self.spectra:
            self._refresh_p3_table()
            return

        spec = self.spectra[self.active_spec_idx]
        rv1 = float(spec.get("rv1", 0.0))
        n_ideal = max(len(self.ideal_synthetics), 1)

        consolidated_syn_pts, consolidated_syn_lines = consolidate_ideal_synthetics_annotations(self.ideal_synthetics)
        common_pts, syn_only_pts, raw_only_pts, _ = self.classify_continuum_peak_points(spec, rv1)
        common_iv, raw_only_iv, syn_only_iv, _ = self.classify_user_lines_for_pair(spec, rv1)

        def _find_pt_source_info(w_obs_val):
            w_r_target = rest_wavelength_from_obs(w_obs_val, rv1)
            if not consolidated_syn_pts:
                return f"1/{n_ideal} İdeal Syn"
            best_p = min(consolidated_syn_pts, key=lambda d: abs(d["w_rest"] - w_r_target))
            return f"{best_p['count']}/{n_ideal} İdeal Syn Denkleştirildi"

        def _find_line_source_info(w1_o, w2_o):
            wc_r_target = rest_wavelength_from_obs(0.5 * (w1_o + w2_o), rv1)
            if not consolidated_syn_lines:
                return f"{w1_o:.3f} - {w2_o:.3f} nm"
            best_l = min(consolidated_syn_lines, key=lambda d: abs(d["w_center"] - wc_r_target))
            return f"{best_l['count']}/{n_ideal} İdeal Syn Alan Ort. ({w1_o:.3f}–{w2_o:.3f})"

        for w_avg, w_syn_o, w_raw_o in common_pts:
            w_r = rest_wavelength_from_obs(w_avg, rv1)
            self.reliable_line_catalog.append((
                "Ortak Güvenilir Continuum / Tepe Noktası (Ham + Sentetik)",
                f"{w_r:.4f}",
                f"{w_avg:.4f} (Syn:{w_syn_o:.3f} / Ham:{w_raw_o:.3f})",
                _find_pt_source_info(w_syn_o),
                "En yüksek öncelik; çukur/pik sönümlemeli Y-esnek hizalama",
            ))
            self._p3_row_refs.append(("cont_common", w_avg))

        for w_s in syn_only_pts:
            w_r = rest_wavelength_from_obs(w_s, rv1)
            self.reliable_line_catalog.append((
                "İdeal Sentetik Continuum / Tepe Noktası (Denkleştirilmiş)",
                f"{w_r:.4f}",
                f"{w_s:.4f} (Nokta)",
                _find_pt_source_info(w_s),
                "Süreklilik çapa noktası (hamda çukur varsa kanat omuzu)",
            ))
            self._p3_row_refs.append(("cont_syn", w_s))

        for w_rw in raw_only_pts:
            w_r = rest_wavelength_from_obs(w_rw, rv1)
            self.reliable_line_catalog.append((
                f"Ham Göreli Continuum / Tepe Noktası ({spec['name']})",
                f"{w_r:.4f}",
                f"{w_rw:.4f} (Nokta)",
                "Aktif Ham Tayfa Özgü Tepe / Süreklilik Çapası",
                "Ham tayf yerel tepe / süreklilik hizalama çapası",
            ))
            self._p3_row_refs.append(("cont_raw", w_rw))

        for w1_o, w2_o in common_iv:
            w1_r = rest_wavelength_from_obs(w1_o, rv1)
            w2_r = rest_wavelength_from_obs(w2_o, rv1)
            wc_r = 0.5 * (w1_r + w2_r)
            self.reliable_line_catalog.append((
                "Ortak Güvenilir Çizgi/Bölge (Ham + Sentetik)",
                f"{wc_r:.4f}",
                f"[{w1_o:.3f}, {w2_o:.3f}]",
                _find_line_source_info(w1_o, w2_o),
                "Bölge içi hariç; bu çizginin kanat başı/sonu omuzları referans",
            ))
            self._p3_row_refs.append(("common", 0.5 * (w1_o + w2_o)))

        for w1_o, w2_o in raw_only_iv:
            w1_r = rest_wavelength_from_obs(w1_o, rv1)
            w2_r = rest_wavelength_from_obs(w2_o, rv1)
            wc_r = 0.5 * (w1_r + w2_r)
            self.reliable_line_catalog.append((
                f"Ham-Özel Soğurma Bölgesi ({spec['name']} / 2. Bileşen)",
                f"{wc_r:.4f}",
                f"[{w1_o:.3f}, {w2_o:.3f}]",
                f"Aktif Ham Tayf ({w1_o:.3f}–{w2_o:.3f} nm)",
                "Kanat başları continuum hizasından geçirilerek ham soğurma korunur",
            ))
            self._p3_row_refs.append(("raw_only", 0.5 * (w1_o + w2_o)))

        for w1_o, w2_o in syn_only_iv:
            w1_r = rest_wavelength_from_obs(w1_o, rv1)
            w2_r = rest_wavelength_from_obs(w2_o, rv1)
            wc_r = 0.5 * (w1_r + w2_r)
            self.reliable_line_catalog.append((
                "İdeal Sentetik-Özel Soğurma Bölgesi (Hamda Yok)",
                f"{wc_r:.4f}",
                f"[{w1_o:.3f}, {w2_o:.3f}]",
                _find_line_source_info(w1_o, w2_o),
                "Yapay çukur önlemek için spline continuum hizasında köprülenir",
            ))
            self._p3_row_refs.append(("syn_only", 0.5 * (w1_o + w2_o)))

        self.lbl_p3_summary.setText(
            f"Aktif Tayf: {spec['name']} | Toplam: {len(self.reliable_line_catalog)} öğe | "
            f"Ortak Nokta: {len(common_pts)} | Syn Nokta: {len(syn_only_pts)} | Ham Nokta: {len(raw_only_pts)} | "
            f"Ortak Çizgi: {len(common_iv)} | Ham-Özel: {len(raw_only_iv)} | Syn-Özel: {len(syn_only_iv)}"
        )
        self._refresh_p3_table()

    def _delete_selected_p3_row(self):
        items = self.tbl_p3.selectedItems()
        if not items or not hasattr(self, "_p3_row_refs") or not self.spectra:
            return
        row = items[0].row()
        if row < 0 or row >= len(self._p3_row_refs):
            return

        kind, target_w_obs = self._p3_row_refs[row]
        spec = self.spectra[self.active_spec_idx]
        rv1 = float(spec.get("rv1", 0.0))
        tol = 0.055

        if kind in ("cont_common", "cont_syn", "cont_raw"):
            if kind in ("cont_common", "cont_syn"):
                for isyn in self.ideal_synthetics:
                    isyn["cont_points"] = [
                        pt for pt in isyn.get("cont_points", [])
                        if abs(shift_wavelength_by_rv(pt["w_rest"], rv1) - target_w_obs) > tol
                    ]
            if kind in ("cont_common", "cont_raw"):
                spec["raw_cont_points"] = [
                    pt for pt in spec.get("raw_cont_points", [])
                    if abs(shift_wavelength_by_rv(pt["w_rest"], rv1) - target_w_obs) > tol
                ]
        else:
            if kind in ("common", "syn_only"):
                for isyn in self.ideal_synthetics:
                    isyn["abs_lines"] = [
                        u for u in isyn.get("abs_lines", [])
                        if abs(shift_wavelength_by_rv(u["w_center"], rv1) - target_w_obs) > tol
                    ]
            if kind in ("common", "raw_only"):
                spec["raw_lines"] = [
                    u for u in spec.get("raw_lines", [])
                    if abs(shift_wavelength_by_rv(u["w_rest"], rv1) - target_w_obs) > tol
                ]

        self._auto_save_session("Katalog öğesi silindi")
        self._scan_user_defined_catalog()

    def _refresh_p3_table(self):
        self.tbl_p3.setRowCount(len(self.reliable_line_catalog))
        for r_idx, r_data in enumerate(self.reliable_line_catalog):
            for c_idx, val in enumerate(r_data):
                self.tbl_p3.setItem(r_idx, c_idx, QTableWidgetItem(val))

    # --------------------------------------------------------------------------
    # SAYFA 4: OTO ESNEK FİT / SENTETİK UYUM & ASIL SENTETİK KLASÖRÜ İTERASYONU
    # --------------------------------------------------------------------------
    def _build_page_4_auto_fit(self):
        page = QWidget()
        lay = QVBoxLayout(page)

        # Üst kontrol barı
        top_ctrl = FlowLayout(spacing=4)
        btn_fit_all = QPushButton("▶ Tüm Sentetikleri Otomatik Test Et (3-Parametre İterasyon)")
        btn_fit_all.setStyleSheet("background-color: #2c6e49;")
        btn_fit_all.clicked.connect(self._run_auto_fit_all_synthetics)

        btn_fit_fixed_3 = QPushButton("▶ Tüm Sentetikleri Ekrandaki 3'lü Değerle Test Et")
        btn_fit_fixed_3.setStyleSheet("background-color: #1d6f72;")
        btn_fit_fixed_3.clicked.connect(self._run_fixed_three_params_all_synthetics)

        btn_opt_single = QPushButton("▶ Aktif Çifti Optimize Et")
        btn_opt_single.setStyleSheet("background-color: #3a5a40;")
        btn_opt_single.clicked.connect(self._optimize_p4_active_pair)

        btn_fit_cur = QPushButton("Mevcut Değerlerle Hesapla")
        btn_fit_cur.clicked.connect(self._recompute_p4_active)

        btn_prev_syn = QPushButton("◀ Önceki Sentetik")
        btn_next_syn = QPushButton("Sonraki Sentetik ▶")
        btn_prev_syn.clicked.connect(lambda: self._step_p4_syn(-1))
        btn_next_syn.clicked.connect(lambda: self._step_p4_syn(1))

        top_ctrl.addWidget(btn_fit_all)
        top_ctrl.addWidget(btn_fit_fixed_3)
        top_ctrl.addWidget(btn_opt_single)
        top_ctrl.addWidget(btn_fit_cur)
        top_ctrl.addWidget(btn_prev_syn)
        top_ctrl.addWidget(btn_next_syn)

        btn_to_p5 = QPushButton("5. Pencereye Geç (Sınıflama Log) ▶")
        btn_to_p5.setStyleSheet("background-color: #2b5984;")
        btn_to_p5.clicked.connect(lambda: self.switch_page(5))
        top_ctrl.addWidget(btn_to_p5)
        lay.addLayout(top_ctrl)

        # Parametre & canlı diagnostic çubuğu
        param_bar = FlowLayout(spacing=6)
        param_bar.addWidget(QLabel("Nokta Bazlı Esnetme Yarıçapı (nm):"))
        self.spin_pt_flex_rad = QDoubleSpinBox()
        self.spin_pt_flex_rad.setRange(0.05, 2.00)
        self.spin_pt_flex_rad.setSingleStep(0.05)
        self.spin_pt_flex_rad.setValue(0.20)
        self.spin_pt_flex_rad.valueChanged.connect(self._recompute_p4_active)
        param_bar.addWidget(self.spin_pt_flex_rad)

        param_bar.addWidget(QLabel("Çok Noktalı Köprü Esnetme Gücü:"))
        self.spin_flex = QDoubleSpinBox()
        self.spin_flex.setRange(0.00, 1.50)
        self.spin_flex.setSingleStep(0.05)
        self.spin_flex.setValue(0.85)
        self.spin_flex.valueChanged.connect(self._recompute_p4_active)
        param_bar.addWidget(self.spin_flex)

        param_bar.addWidget(QLabel("Düğüm Adımı (nm):"))
        self.spin_knot_step = QDoubleSpinBox()
        self.spin_knot_step.setRange(0.10, 1.00)
        self.spin_knot_step.setSingleStep(0.10)
        self.spin_knot_step.setValue(0.50)
        self.spin_knot_step.valueChanged.connect(self._recompute_p4_active)
        param_bar.addWidget(self.spin_knot_step)

        self.lbl_p4_metrics = QLabel(
            "Ortak & Tek Taraflı Continuum/Tepe Noktaları + Bireysel Bölge Omuzları | PCHIP"
        )
        param_bar.addWidget(self.lbl_p4_metrics)
        lay.addLayout(param_bar)

        # Grafik alanı + sağda alt eksen y-sınır kontrolleri
        plot_row = QHBoxLayout()
        plot_col = QVBoxLayout()
        self.fig_p4 = Figure(facecolor="#241919")
        self.canvas_p4 = FigureCanvas(self.fig_p4)
        self.toolbar_p4 = NavigationToolbar(self.canvas_p4, page)
        self.gs_p4 = self.fig_p4.add_gridspec(2, 1, height_ratios=[2.0, 1.0], hspace=0.14)
        self.ax_p4_top = self.fig_p4.add_subplot(self.gs_p4[0, 0])
        self.ax_p4_bot = self.fig_p4.add_subplot(self.gs_p4[1, 0], sharex=self.ax_p4_top)
        self._attach_zoom_shortcuts(self.canvas_p4, self.toolbar_p4, [self.ax_p4_top, self.ax_p4_bot])
        self._attach_adjustable_split(self.canvas_p4, self.fig_p4, self.gs_p4, self.ax_p4_top, self.ax_p4_bot)

        plot_col.addWidget(self.toolbar_p4)
        plot_col.addWidget(self.canvas_p4, stretch=1)

        prog_row = QHBoxLayout()
        self.pbar_p4 = QProgressBar()
        self.pbar_p4.setRange(0, 100)
        self.pbar_p4.setValue(0)
        self.pbar_p4.setFormat("Hazır — İterasyon bekliyor (%p%)")

        self.btn_stop_p4 = QPushButton("Durdur")
        self.btn_stop_p4.setStyleSheet("background-color: #8c2d2d; padding: 3px 10px;")
        self.btn_stop_p4.setEnabled(False)
        self.btn_stop_p4.clicked.connect(self._request_cancel_batch)

        prog_row.addWidget(self.pbar_p4, stretch=1)
        prog_row.addWidget(self.btn_stop_p4)
        plot_col.addLayout(prog_row)

        plot_row.addLayout(plot_col, stretch=1)

        ylim_box = QVBoxLayout()
        ylim_box.addStretch(2)
        btn_y_up = QPushButton("▲")
        btn_y_up.setFixedWidth(36)
        self.ed_y_step = QLineEdit("0.05")
        self.ed_y_step.setFixedWidth(36)
        self.ed_y_step.setAlignment(Qt.AlignCenter)
        btn_y_dn = QPushButton("▼")
        btn_y_dn.setFixedWidth(36)
        btn_y_up.clicked.connect(lambda: self._adjust_ax2_ylim(1))
        btn_y_dn.clicked.connect(lambda: self._adjust_ax2_ylim(-1))
        ylim_box.addWidget(btn_y_up)
        ylim_box.addWidget(self.ed_y_step)
        ylim_box.addWidget(btn_y_dn)
        ylim_box.addStretch(1)
        plot_row.addLayout(ylim_box)

        lay.addLayout(plot_row, stretch=1)
        self.stack.addWidget(page)

    def _request_cancel_batch(self):
        self._cancel_batch_fit = True
        self.btn_stop_p4.setEnabled(False)

    def _set_p4_spinbox_values(self, pt_rad, flex_str, knot_step):
        self.spin_pt_flex_rad.blockSignals(True)
        self.spin_flex.blockSignals(True)
        self.spin_knot_step.blockSignals(True)
        self.spin_pt_flex_rad.setValue(float(pt_rad))
        self.spin_flex.setValue(float(flex_str))
        self.spin_knot_step.setValue(float(knot_step))
        self.spin_pt_flex_rad.blockSignals(False)
        self.spin_flex.blockSignals(False)
        self.spin_knot_step.blockSignals(False)

    def _adjust_ax2_ylim(self, direction):
        try:
            step = float(self.ed_y_step.text().strip())
        except ValueError:
            step = 0.05
        self.ax2_ylim_bottom = float(np.clip(self.ax2_ylim_bottom + direction * step, 0.0, 0.99))
        if self.stack.currentIndex() == 4:
            self._redraw_p4(preserve_zoom=True)
        elif self.stack.currentIndex() == 6:
            self._redraw_p6(preserve_zoom=True)

    def _step_p4_syn(self, delta):
        if not self.synthetics:
            return
        self.active_syn_idx = (self.active_syn_idx + delta) % len(self.synthetics)
        if self.spectra:
            spec = self.spectra[self.active_spec_idx]
            spec["best_syn_idx"] = self.active_syn_idx
        self._recompute_p4_active()

    def _score_normalized_fit(
        self,
        w_arr,
        t_syn,
        c_spline,
        norm_flux,
        valid_mask,
        common_iv,
        resolved_pts,
        shoulder_anchors,
    ):
        """
        Sentetik-ham uyum skorunu hesaplar (düşük skor = daha iyi uyum).
        """
        diff = norm_flux - (t_syn + UPPER_ALLOWANCE)
        rms_cont = (
            float(np.sqrt(np.mean(diff[valid_mask] ** 2)))
            if np.any(valid_mask)
            else float(np.sqrt(np.mean(diff ** 2)))
        )

        anc_sq_errs = []
        for rp in resolved_pts:
            w_mult = 1.6 if rp.get("source") == "common" else 1.0
            for aw, _, _ in rp["anchors"]:
                m_a = np.abs(w_arr - aw) <= 0.035
                if np.any(m_a):
                    err_val = float(np.median(norm_flux[m_a] - (t_syn[m_a] + UPPER_ALLOWANCE)))
                    anc_sq_errs.append(w_mult * (err_val ** 2))

        for sx, _ in shoulder_anchors:
            m_s = np.abs(w_arr - sx) <= 0.035
            if np.any(m_s):
                err_val = float(np.median(norm_flux[m_s] - (t_syn[m_s] + UPPER_ALLOWANCE)))
                anc_sq_errs.append(0.8 * (err_val ** 2))

        rms_anc = float(np.sqrt(np.mean(anc_sq_errs))) if anc_sq_errs else rms_cont

        wing_mask = np.zeros_like(w_arr, dtype=bool)
        for w1, w2 in common_iv:
            wing_mask |= (w_arr >= (w1 - 0.12)) & (w_arr <= (w2 + 0.12))

        if np.sum(wing_mask) >= 10:
            d_norm = np.maximum(0.0, 1.0 - norm_flux[wing_mask])
            d_syn = np.maximum(0.0, 1.0 - t_syn[wing_mask])
            n1 = float(np.linalg.norm(d_norm))
            n2 = float(np.linalg.norm(d_syn))
            if n1 > 1e-8 and n2 > 1e-8:
                cos_sim = float(np.dot(d_norm, d_syn) / (n1 * n2))
                cos_err = max(0.0, 1.0 - cos_sim)
                depth_err = float(np.sqrt(np.mean((d_norm - d_syn) ** 2)))
                morph_err = 0.50 * cos_err + 0.50 * depth_err
            else:
                morph_err = 0.5
        else:
            morph_err = float(np.sqrt(np.mean((norm_flux - t_syn) ** 2)))

        med_c = max(float(np.median(c_spline)), 1e-6)
        d2_c = np.diff(c_spline / med_c, n=2)
        roughness_pen = float(np.sqrt(np.mean(d2_c ** 2))) * 15.0 if len(d2_c) > 0 else 0.0

        total_score = 0.35 * rms_cont + 0.35 * rms_anc + 0.25 * morph_err + 0.05 * roughness_pen
        return total_score, rms_cont, morph_err

    def _optimize_three_params_for_pair(self, spec, syn):
        """
        Verilen (spec, syn) çifti için 3 parametreyi iterasyonla optimize eder.
        """
        rv1 = float(spec.get("rv1", 0.0))
        w_arr = spec["w"]
        f_arr = spec["f"]
        t_syn = interpolate_synthetic_to_grid(w_arr, syn["w"], syn["f"], rv1)

        common_iv, raw_only_iv, syn_only_iv, all_user_lines = self.classify_user_lines_for_pair(spec, rv1)
        _, _, _, combined_cont_specs = self.classify_continuum_peak_points(spec, rv1)

        base_state = prepare_continuum_base_state(
            w_arr,
            f_arr,
            t_syn,
            all_user_line_intervals=all_user_lines,
            raw_only_intervals=raw_only_iv,
            syn_only_intervals=syn_only_iv,
            continuum_point_specs=combined_cont_specs,
            upper_allowance=UPPER_ALLOWANCE,
        )

        pri_xs = [aw for rp in base_state["resolved_cont_pts"] for aw, _, _ in rp["anchors"]]
        sh_xs = [sx for sx, _ in base_state["shoulder_anchors"]]
        valid_mask = base_state["valid_mask"]
        resolved_pts = base_state["resolved_cont_pts"]
        shoulder_anchors = base_state["shoulder_anchors"]

        knot_grid = [round(0.10 * i, 2) for i in range(1, 11)]
        rad_coarse = [0.05, 0.20, 0.40, 0.65, 0.95, 1.30, 1.65, 2.00]
        flex_coarse = [0.00, 0.30, 0.60, 0.90, 1.20, 1.50]

        best_tuple = (float("inf"), 0.0, 0.0, 0.20, 0.85, 0.50)

        for flx in flex_coarse:
            c_bridged = (
                flex_continuum_over_gaps(
                    w_arr,
                    base_state["c_base"],
                    base_state["ax_arr"],
                    base_state["ac_arr"],
                    absorption_intervals=base_state["individual_abs_intervals"],
                    flex_strength=flx,
                )
                if (flx > 0.0 and base_state["individual_abs_intervals"])
                else base_state["c_base"]
            )
            for rad in rad_coarse:
                if base_state["priority_anchors"]:
                    c_cur = c_bridged.copy()
                    sigma_pt = max(float(rad), 0.04)
                    for px_val, pc_val, w_weight in base_state["priority_anchors"]:
                        cur_val = float(np.interp(px_val, w_arr, c_cur))
                        delta_c = (pc_val - cur_val) * min(1.0, 0.85 * float(w_weight))
                        c_cur = c_cur + delta_c * np.exp(-0.5 * ((w_arr - px_val) / sigma_pt) ** 2)
                else:
                    c_cur = c_bridged

                for k_st in knot_grid:
                    kx, ky = build_spline_knots_from_continuum(
                        w_arr, c_cur, priority_x=pri_xs, shoulder_x=sh_xs, knot_spacing_nm=k_st
                    )
                    c_spl = evaluate_spline_continuum(w_arr, kx, ky)
                    norm_fl = f_arr / np.maximum(c_spl, 1e-12)
                    sc, r_cnt, m_err = self._score_normalized_fit(
                        w_arr, t_syn, c_spl, norm_fl, valid_mask, common_iv, resolved_pts, shoulder_anchors
                    )
                    if sc < best_tuple[0]:
                        best_tuple = (sc, r_cnt, m_err, rad, flx, k_st)

        _, _, _, b_rad, b_flx, b_kst = best_tuple
        rad_fine = sorted({
            round(float(np.clip(b_rad + d, 0.05, 2.00)), 2)
            for d in (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15)
        })
        flex_fine = sorted({
            round(float(np.clip(b_flx + d, 0.00, 1.50)), 2)
            for d in (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15)
        })
        kst_fine = sorted({
            round(float(np.clip(b_kst + d, 0.10, 1.00)), 2)
            for d in (-0.10, 0.0, 0.10)
        })

        for flx in flex_fine:
            c_bridged = (
                flex_continuum_over_gaps(
                    w_arr,
                    base_state["c_base"],
                    base_state["ax_arr"],
                    base_state["ac_arr"],
                    absorption_intervals=base_state["individual_abs_intervals"],
                    flex_strength=flx,
                )
                if (flx > 0.0 and base_state["individual_abs_intervals"])
                else base_state["c_base"]
            )
            for rad in rad_fine:
                if base_state["priority_anchors"]:
                    c_cur = c_bridged.copy()
                    sigma_pt = max(float(rad), 0.04)
                    for px_val, pc_val, w_weight in base_state["priority_anchors"]:
                        cur_val = float(np.interp(px_val, w_arr, c_cur))
                        delta_c = (pc_val - cur_val) * min(1.0, 0.85 * float(w_weight))
                        c_cur = c_cur + delta_c * np.exp(-0.5 * ((w_arr - px_val) / sigma_pt) ** 2)
                else:
                    c_cur = c_bridged

                for k_st in kst_fine:
                    kx, ky = build_spline_knots_from_continuum(
                        w_arr, c_cur, priority_x=pri_xs, shoulder_x=sh_xs, knot_spacing_nm=k_st
                    )
                    c_spl = evaluate_spline_continuum(w_arr, kx, ky)
                    norm_fl = f_arr / np.maximum(c_spl, 1e-12)
                    sc, r_cnt, m_err = self._score_normalized_fit(
                        w_arr, t_syn, c_spl, norm_fl, valid_mask, common_iv, resolved_pts, shoulder_anchors
                    )
                    if sc < best_tuple[0]:
                        best_tuple = (sc, r_cnt, m_err, rad, flx, k_st)

        return best_tuple

    def _fit_single_pair(self, spec, syn, override_params=None):
        rv1 = float(spec.get("rv1", 0.0))
        if override_params is not None:
            pt_rad, flex_str, knot_step = override_params
        else:
            knot_step = float(self.spin_knot_step.value()) if hasattr(self, "spin_knot_step") else 0.50
            pt_rad = float(self.spin_pt_flex_rad.value()) if hasattr(self, "spin_pt_flex_rad") else 0.20
            flex_str = float(self.spin_flex.value()) if hasattr(self, "spin_flex") else 0.85

        t_syn = interpolate_synthetic_to_grid(spec["w"], syn["w"], syn["f"], rv1)
        common_iv, raw_only_iv, syn_only_iv, all_user_lines = self.classify_user_lines_for_pair(spec, rv1)
        _, _, _, combined_cont_specs = self.classify_continuum_peak_points(spec, rv1)

        base_state = prepare_continuum_base_state(
            spec["w"],
            spec["f"],
            t_syn,
            all_user_line_intervals=all_user_lines,
            raw_only_intervals=raw_only_iv,
            syn_only_intervals=syn_only_iv,
            continuum_point_specs=combined_cont_specs,
            upper_allowance=UPPER_ALLOWANCE,
        )
        c_curve = apply_flex_parameters_to_base(
            base_state,
            point_flex_radius_nm=pt_rad,
            bridge_flex_strength=flex_str,
        )

        resolved_pts = base_state["resolved_cont_pts"]
        shoulder_anchors = base_state["shoulder_anchors"]
        valid_mask = base_state["valid_mask"]

        pri_xs = [aw for rp in resolved_pts for aw, _, _ in rp["anchors"]]
        sh_xs = [sx for sx, _ in shoulder_anchors]
        kx, ky = build_spline_knots_from_continuum(
            spec["w"],
            c_curve,
            priority_x=pri_xs,
            shoulder_x=sh_xs,
            knot_spacing_nm=knot_step,
        )
        c_spline = evaluate_spline_continuum(spec["w"], kx, ky)
        norm_flux = spec["f"] / np.maximum(c_spline, 1e-12)
        return (
            t_syn,
            c_spline,
            norm_flux,
            kx,
            ky,
            valid_mask,
            common_iv,
            raw_only_iv,
            syn_only_iv,
            resolved_pts,
            shoulder_anchors,
        )

    def _optimize_p4_active_pair(self):
        if not self.spectra or not self.synthetics:
            return
        spec = self.spectra[self.active_spec_idx]
        syn = self.synthetics[self.active_syn_idx]
        self.pbar_p4.setRange(0, 100)
        self.pbar_p4.setValue(15)
        self.pbar_p4.setFormat(f"Aktif çift için 3 parametre optimize ediliyor: {syn['name']}...")
        QApplication.processEvents()

        sc, _, _, b_rad, b_flx, b_kst = self._optimize_three_params_for_pair(spec, syn)
        spec["best_pt_rad"] = b_rad
        spec["best_flex"] = b_flx
        spec["best_knot_step"] = b_kst
        self._set_p4_spinbox_values(b_rad, b_flx, b_kst)

        _, _, _, kx, ky, _, _, _, _, _, _ = self._fit_single_pair(spec, syn, override_params=(b_rad, b_flx, b_kst))
        spec["knots_x"] = kx
        spec["knots_y"] = ky

        self.pbar_p4.setValue(100)
        self.pbar_p4.setFormat(
            f"Tamamlandı (%100) | Skor={sc:.6f} | Yarıçap={b_rad:.2f} nm, Köprü={b_flx:.2f}, Düğüm={b_kst:.2f} nm"
        )
        self._auto_save_session("Aktif çift optimizasyonu")
        self._redraw_p4(preserve_zoom=True)

    def _run_fixed_three_params_all_synthetics(self):
        """
        Ekrandaki 3 spinbox değerini (Yarıçap, Köprü Esnetme Gücü, Düğüm Adımı)
        sabit tutarak asıl sentetik klasöründeki tüm sentetikleri iterasyonla test eder ve sıralar.
        """
        if not self.spectra or not self.synthetics:
            return

        fixed_rad = float(self.spin_pt_flex_rad.value())
        fixed_flex = float(self.spin_flex.value())
        fixed_step = float(self.spin_knot_step.value())
        fixed_params = (fixed_rad, fixed_flex, fixed_step)

        total_specs = len(self.spectra)
        total_syn = len(self.synthetics)
        grand_total = max(total_specs * total_syn, 1)

        self._cancel_batch_fit = False
        self.btn_stop_p4.setEnabled(True)
        self.pbar_p4.setRange(0, grand_total)
        self.pbar_p4.setValue(0)
        t_start = time.time()

        done_count = 0
        for sp_i, spec in enumerate(self.spectra):
            scores = []
            for s_idx, syn in enumerate(self.synthetics):
                if self._cancel_batch_fit:
                    break

                (
                    t_syn,
                    c_spline,
                    norm_flux,
                    _,
                    _,
                    valid_mask,
                    common_iv,
                    _,
                    _,
                    resolved_pts,
                    shoulder_anchors,
                ) = self._fit_single_pair(spec, syn, override_params=fixed_params)

                total_score, rms_cont, morph_err = self._score_normalized_fit(
                    spec["w"],
                    t_syn,
                    c_spline,
                    norm_flux,
                    valid_mask,
                    common_iv,
                    resolved_pts,
                    shoulder_anchors,
                )
                scores.append((total_score, rms_cont, morph_err, s_idx, syn["name"], fixed_rad, fixed_flex, fixed_step))

                done_count += 1
                if (done_count % 5 == 0) or (done_count == grand_total):
                    elapsed = max(time.time() - t_start, 1e-3)
                    rate = done_count / elapsed
                    rem_sec = int(round((grand_total - done_count) / max(rate, 1e-6)))
                    cur_best_name = min(scores, key=lambda x: x[0])[4]
                    self.pbar_p4.setValue(done_count)
                    self.pbar_p4.setFormat(
                        f"Sabit 3'lü ({fixed_rad:.2f}/{fixed_flex:.2f}/{fixed_step:.2f}) | "
                        f"Tayf {sp_i + 1}/{total_specs} | Sentetik {s_idx + 1}/{total_syn} (%p%) | "
                        f"En İyi: {cur_best_name} | Kalan: ~{rem_sec} sn"
                    )
                    QApplication.processEvents()

            if scores:
                scores.sort(key=lambda x: x[0])
                spec["syn_scores"] = scores
                best_entry = scores[0]
                best_idx = best_entry[3]
                spec["best_syn_idx"] = best_idx
                spec["best_pt_rad"] = fixed_rad
                spec["best_flex"] = fixed_flex
                spec["best_knot_step"] = fixed_step

                best_syn = self.synthetics[best_idx]
                _, _, _, kx, ky, _, _, _, _, _, _ = self._fit_single_pair(
                    spec,
                    best_syn,
                    override_params=fixed_params,
                )
                spec["knots_x"] = kx
                spec["knots_y"] = ky

            if self._cancel_batch_fit:
                break

        self.btn_stop_p4.setEnabled(False)
        active_spec = self.spectra[self.active_spec_idx]
        self.active_syn_idx = active_spec["best_syn_idx"]
        self._set_p4_spinbox_values(fixed_rad, fixed_flex, fixed_step)

        if self._cancel_batch_fit:
            self.pbar_p4.setFormat(f"Kullanıcı tarafından durduruldu ({done_count}/{grand_total})")
        else:
            self.pbar_p4.setValue(grand_total)
            self.pbar_p4.setFormat(
                f"Tamamlandı (%100) | Sabit 3'lü [{fixed_rad:.2f}, {fixed_flex:.2f}, {fixed_step:.2f}] | "
                f"En İyi Sentetik: {self.synthetics[self.active_syn_idx]['name']}"
            )

        self._auto_save_session("Sabit 3'lü sentetik taraması")
        if self.stack.currentIndex() == 4:
            self._redraw_p4(preserve_zoom=True)
        elif self.stack.currentIndex() == 5:
            self._refresh_p5_table()

    def _run_auto_fit_all_synthetics(self):
        if not self.spectra or not self.synthetics:
            return

        total_specs = len(self.spectra)
        total_syn = len(self.synthetics)
        grand_total = max(total_specs * total_syn, 1)

        self._cancel_batch_fit = False
        self.btn_stop_p4.setEnabled(True)
        self.pbar_p4.setRange(0, grand_total)
        self.pbar_p4.setValue(0)
        t_start = time.time()

        done_count = 0
        for sp_i, spec in enumerate(self.spectra):
            scores = []
            for s_idx, syn in enumerate(self.synthetics):
                if self._cancel_batch_fit:
                    break

                total_score, rms_cont, morph_err, b_rad, b_flx, b_kst = self._optimize_three_params_for_pair(spec, syn)
                scores.append((total_score, rms_cont, morph_err, s_idx, syn["name"], b_rad, b_flx, b_kst))

                done_count += 1
                elapsed = max(time.time() - t_start, 1e-3)
                rate = done_count / elapsed
                rem_sec = int(round((grand_total - done_count) / max(rate, 1e-6)))
                cur_best_name = min(scores, key=lambda x: x[0])[4]

                self.pbar_p4.setValue(done_count)
                self.pbar_p4.setFormat(
                    f"Tayf {sp_i + 1}/{total_specs} | Sentetik {s_idx + 1}/{total_syn} (%p%) | "
                    f"En İyi: {cur_best_name} | Kalan: ~{rem_sec} sn"
                )
                self.lbl_global_status.setText(
                    f"Analiz: Tayf {sp_i + 1}/{total_specs} — Sentetik {s_idx + 1}/{total_syn} (3-Parametre İterasyon)"
                )
                QApplication.processEvents()

            if scores:
                scores.sort(key=lambda x: x[0])
                spec["syn_scores"] = scores
                best_entry = scores[0]
                best_idx = best_entry[3]
                spec["best_syn_idx"] = best_idx
                spec["best_pt_rad"] = best_entry[5]
                spec["best_flex"] = best_entry[6]
                spec["best_knot_step"] = best_entry[7]

                best_syn = self.synthetics[best_idx]
                _, _, _, kx, ky, _, _, _, _, _, _ = self._fit_single_pair(
                    spec,
                    best_syn,
                    override_params=(best_entry[5], best_entry[6], best_entry[7]),
                )
                spec["knots_x"] = kx
                spec["knots_y"] = ky

            if self._cancel_batch_fit:
                break

        self.btn_stop_p4.setEnabled(False)
        active_spec = self.spectra[self.active_spec_idx]
        self.active_syn_idx = active_spec["best_syn_idx"]
        self._set_p4_spinbox_values(
            active_spec.get("best_pt_rad", 0.20),
            active_spec.get("best_flex", 0.85),
            active_spec.get("best_knot_step", 0.50),
        )

        if self._cancel_batch_fit:
            self.pbar_p4.setFormat(f"Kullanıcı tarafından durduruldu ({done_count}/{grand_total})")
        else:
            self.pbar_p4.setValue(grand_total)
            self.pbar_p4.setFormat(
                f"Tamamlandı (%100) | En İyi Sentetik: {self.synthetics[self.active_syn_idx]['name']} "
                f"[Yarıçap={active_spec.get('best_pt_rad', 0.20):.2f}, "
                f"Köprü={active_spec.get('best_flex', 0.85):.2f}, "
                f"Düğüm={active_spec.get('best_knot_step', 0.50):.2f} nm]"
            )

        self._auto_save_session("3-Parametre sentetik analizi")
        if self.stack.currentIndex() == 4:
            self._redraw_p4(preserve_zoom=True)
        elif self.stack.currentIndex() == 5:
            self._refresh_p5_table()

    def _recompute_p4_active(self):
        if not self.spectra or not self.synthetics:
            return
        spec = self.spectra[self.active_spec_idx]
        syn = self.synthetics[self.active_syn_idx]
        spec["best_pt_rad"] = float(self.spin_pt_flex_rad.value())
        spec["best_flex"] = float(self.spin_flex.value())
        spec["best_knot_step"] = float(self.spin_knot_step.value())
        _, _, _, kx, ky, _, _, _, _, _, _ = self._fit_single_pair(spec, syn)
        spec["knots_x"] = kx
        spec["knots_y"] = ky
        self._redraw_p4(preserve_zoom=True)

    def _redraw_p4(self, preserve_zoom=True):
        if not self.spectra or not self.synthetics:
            return
        spec = self.spectra[self.active_spec_idx]
        syn = self.synthetics[self.active_syn_idx]
        (
            t_syn,
            c_spline,
            norm_flux,
            kx,
            ky,
            valid_mask,
            common_iv,
            raw_only_iv,
            syn_only_iv,
            resolved_pts,
            shoulder_anchors,
        ) = self._fit_single_pair(spec, syn)

        ax1 = self.ax_p4_top
        ax2 = self.ax_p4_bot

        can_keep = preserve_zoom and (self._p4_last_spec_idx == self.active_spec_idx) and len(ax1.lines) > 0
        saved_xlim = ax1.get_xlim() if can_keep else None
        saved_ylim_top = ax1.get_ylim() if can_keep else None

        ax1.clear()
        ax2.clear()
        ax1.set_facecolor("#1c1313")
        ax2.set_facecolor("#1c1313")

        ax1.plot(spec["w"], spec["f"], color="#f5f0f0", lw=0.9, label="Ham Tayf")
        ax1.plot(spec["w"], c_spline, color="#e63946", lw=1.4, label="Süreklilik Spline (Esnek PCHIP)")
        ax1.scatter(kx, ky, color="#ff4d6d", s=16, zorder=5, label=f"Spline Düğümleri ({len(kx)})")

        common_x, common_y = [], []
        single_x, single_y = [], []
        wing_x, wing_y = [], []
        for rp in resolved_pts:
            if rp["mode"] == "direct_continuum":
                if rp.get("source") == "common":
                    for aw, ac, _ in rp["anchors"]:
                        common_x.append(aw)
                        common_y.append(ac * (1.0 + UPPER_ALLOWANCE))
                else:
                    for aw, ac, _ in rp["anchors"]:
                        single_x.append(aw)
                        single_y.append(ac * (1.0 + UPPER_ALLOWANCE))
            else:
                for aw, _, _ in rp["anchors"]:
                    wing_x.append(aw)
                    wing_y.append(float(np.interp(aw, spec["w"], c_spline)))

        for sx, _ in shoulder_anchors:
            wing_x.append(sx)
            wing_y.append(float(np.interp(sx, spec["w"], c_spline)))

        if common_x:
            ax1.scatter(common_x, common_y, marker="D", s=50, color="#00f5d4", edgecolor="#ffffff", lw=1.0, zorder=8, label="Ortak Continuum/Tepe (Ham+Syn)")
        if single_x:
            ax1.scatter(single_x, single_y, marker="D", s=40, color="#00bbf9", edgecolor="#003566", zorder=7, label="Tek Taraflı Continuum/Tepe")
        if wing_x:
            ax1.scatter(wing_x, wing_y, marker="^", s=40, color="#ff9f1c", edgecolor="#3d2600", zorder=6, label="Bölge Kanat Başı/Sonu Omuzları")

        for idx_c, (cw1, cw2) in enumerate(common_iv):
            lbl_cm = "Ortak Güvenilir Bölge (Kullanıcı)" if idx_c == 0 else None
            ax2.axvspan(cw1, cw2, color="#52b788", alpha=0.12, label=lbl_cm)

        for idx_r, (rw1, rw2) in enumerate(raw_only_iv):
            lbl_ro = "Ham-Özel Bölge (2. Bileşen Korundu)" if idx_r == 0 else None
            ax2.axvspan(rw1, rw2, color="#f4a261", alpha=0.18, label=lbl_ro)

        for idx_s, (sw1, sw2) in enumerate(syn_only_iv):
            lbl_so = "Sentetik-Özel Bölge (Continuum Köprülü)" if idx_s == 0 else None
            ax2.axvspan(sw1, sw2, color="#9d4edd", alpha=0.14, label=lbl_so)

        ax2.plot(spec["w"], t_syn, color="#52b788", lw=0.95, label="Sentetik Tayf")
        ax2.plot(spec["w"], norm_flux, color="#f5f0f0", lw=0.85, label="Normalize Ham Tayf")
        if common_x:
            ax2.scatter(common_x, np.interp(common_x, spec["w"], norm_flux), marker="D", s=38, color="#00f5d4", edgecolor="#ffffff", lw=0.8, zorder=8)
        if single_x:
            ax2.scatter(single_x, np.interp(single_x, spec["w"], norm_flux), marker="D", s=30, color="#00bbf9", zorder=7)

        ax2.axhline(1.0, color="#a8dadc", ls=":", lw=0.75)
        ax2.set_ylim(self.ax2_ylim_bottom, self.ax2_ylim_top)

        all_med = float(np.median(norm_flux[valid_mask] - t_syn[valid_mask])) if np.any(valid_mask) else np.nan

        ax1.set_title(
            f"{self.target_name} | {spec['name']} | RV1={spec['rv1']:.2f} km/s | Sentetik: {syn['name']}",
            color="#f0e6e6",
            fontsize=10,
        )
        self.lbl_p4_metrics.setText(
            f"Medyan(Norm - Syn) = {all_med:+.5f} | Ortak Nokta: {len(common_x)} | Tek Nokta: {len(single_x)} | "
            f"Ortak Bölge: {len(common_iv)} | Ham-Özel: {len(raw_only_iv)} | Syn-Özel: {len(syn_only_iv)}"
        )

        ax1.tick_params(colors="#d8caca")
        ax2.tick_params(colors="#d8caca")
        ax2.set_xlabel("Dalga Boyu (nm)", color="#f0e6e6")
        ax1.legend(loc="upper right", facecolor="#2a1d1d", edgecolor="#5e4343", labelcolor="#f0e6e6", fontsize=8, ncol=2)
        ax2.legend(loc="lower right", facecolor="#2a1d1d", edgecolor="#5e4343", labelcolor="#f0e6e6", fontsize=8, ncol=2)

        if saved_xlim is not None and saved_ylim_top is not None:
            ax1.set_xlim(saved_xlim)
            ax1.set_ylim(saved_ylim_top)
        else:
            ax1.relim()
            ax1.autoscale(enable=True, axis="both", tight=False)
            ax1.margins(x=0.01, y=0.05)
            self.fig_p4.subplots_adjust(left=0.055, right=0.985, top=0.93, bottom=0.08)
            try:
                if hasattr(self.toolbar_p4, "_nav_stack"):
                    self.toolbar_p4._nav_stack.clear()
                self.toolbar_p4.push_current()
            except Exception:
                pass

        self._p4_last_spec_idx = self.active_spec_idx
        self.canvas_p4.draw_idle()

    # --------------------------------------------------------------------------
    # SAYFA 5: SINIFLAMA, LOG VE EN İYİ SENTETİK SEÇİMİ
    # --------------------------------------------------------------------------
    def _build_page_5_ranking_log(self):
        page = QWidget()
        lay = QVBoxLayout(page)

        top = FlowLayout(spacing=4)
        btn_run_p5 = QPushButton("▶ Tüm Sentetikleri Analiz Et & Sırala")
        btn_run_p5.setStyleSheet("background-color: #2b5984;")
        btn_run_p5.clicked.connect(self._run_auto_fit_all_synthetics)

        btn_export_log = QPushButton("Sıralama Logunu Kaydet (.txt)")
        btn_export_log.clicked.connect(self._export_p5_ranking_log)

        self.lbl_p5_info = QLabel("Aktif tayf için sentetik eşleşme sıralaması:")
        self.ed_p5_selected_syn = QLineEdit()
        self.ed_p5_selected_syn.setMinimumWidth(240)
        self.ed_p5_selected_syn.setPlaceholderText("Seçili en iyi sentetik dosya adı...")
        btn_apply_syn = QPushButton("Seçili Sentetiği Uygula ve 6. Normalize Penceresine Geç ▶")
        btn_apply_syn.setStyleSheet("background-color: #2c6e49;")
        btn_apply_syn.clicked.connect(self._apply_p5_selection_and_go_p6)

        top.addWidget(btn_run_p5)
        top.addWidget(btn_export_log)
        top.addWidget(self.lbl_p5_info)
        top.addWidget(self.ed_p5_selected_syn)
        top.addWidget(btn_apply_syn)
        lay.addLayout(top)

        self.tbl_p5 = QTableWidget(0, 5)
        self.tbl_p5.setHorizontalHeaderLabels([
            "Sıra",
            "Sentetik Dosya Adı",
            "Continuum & Tepe RMS",
            "Kanat Morfoloji + Toplam Skor",
            "Kullanılan 3 Parametre (Yarıçap / Köprü / Düğüm)",
        ])
        self.tbl_p5.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_p5.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_p5.itemSelectionChanged.connect(self._on_p5_row_selected)
        lay.addWidget(self.tbl_p5, stretch=1)
        self.stack.addWidget(page)

    def _refresh_p5_table(self):
        if not self.spectra or not self.synthetics:
            return
        spec = self.spectra[self.active_spec_idx]

        if not spec.get("syn_scores"):
            self.tbl_p5.setRowCount(0)
            cur_syn = self.synthetics[spec["best_syn_idx"]]
            self.ed_p5_selected_syn.setText(cur_syn["name"])
            self.lbl_p5_info.setText(
                f"Tayf: {spec['name']} (RV1 = {spec['rv1']:.2f} km/s) — Henüz analiz çalıştırılmadı; 4. veya 5. pencereden analizi başlatın."
            )
            return

        scores = spec["syn_scores"]
        self.tbl_p5.setRowCount(len(scores))
        for rank, entry in enumerate(scores, start=1):
            score, rms_cont, morph_err, s_idx, s_name = entry[:5]
            b_rad = entry[5] if len(entry) >= 8 else spec.get("best_pt_rad", 0.20)
            b_flx = entry[6] if len(entry) >= 8 else spec.get("best_flex", 0.85)
            b_kst = entry[7] if len(entry) >= 8 else spec.get("best_knot_step", 0.50)

            self.tbl_p5.setItem(rank - 1, 0, QTableWidgetItem(str(rank)))
            item_name = QTableWidgetItem(s_name)
            item_name.setData(Qt.UserRole, (s_idx, b_rad, b_flx, b_kst))
            self.tbl_p5.setItem(rank - 1, 1, item_name)
            self.tbl_p5.setItem(rank - 1, 2, QTableWidgetItem(f"{rms_cont:.6f}"))
            self.tbl_p5.setItem(rank - 1, 3, QTableWidgetItem(f"{score:.6f} (Kanat:{morph_err:.4f})"))
            self.tbl_p5.setItem(rank - 1, 4, QTableWidgetItem(f"{b_rad:.2f} nm / {b_flx:.2f} / {b_kst:.2f} nm"))

        best_syn = self.synthetics[spec["best_syn_idx"]]
        self.ed_p5_selected_syn.setText(best_syn["name"])
        self.lbl_p5_info.setText(f"Tayf: {spec['name']} (RV1 = {spec['rv1']:.2f} km/s)")

    def _export_p5_ranking_log(self):
        if not self.spectra:
            return
        spec = self.spectra[self.active_spec_idx]
        scores = spec.get("syn_scores", [])
        if not scores:
            QMessageBox.information(self, "Log Bilgisi", "Önce sentetik analizini çalıştırın.")
            return
        out_dir = os.path.join(self.raw_dir, "normalized_spec")
        os.makedirs(out_dir, exist_ok=True)
        base_no_ext = os.path.splitext(spec["name"])[0]
        log_path = os.path.join(out_dir, f"{base_no_ext}_syn_ranking_log.txt")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"# Target: {self.target_name} | Spectrum: {spec['name']} | RV1: {spec['rv1']:.4f} km/s\n")
            f.write("# Rank\tSynthetic_File\tContinuum_RMS\tWing_Morph_Err\tTotal_Score\tPt_Flex_Rad_nm\tBridge_Flex\tKnot_Step_nm\n")
            for rank, entry in enumerate(scores, start=1):
                score, rms_cont, morph_err, _, s_name = entry[:5]
                b_rad = entry[5] if len(entry) >= 8 else spec.get("best_pt_rad", 0.20)
                b_flx = entry[6] if len(entry) >= 8 else spec.get("best_flex", 0.85)
                b_kst = entry[7] if len(entry) >= 8 else spec.get("best_knot_step", 0.50)
                f.write(
                    f"{rank}\t{s_name}\t{rms_cont:.6f}\t{morph_err:.6f}\t{score:.6f}\t"
                    f"{b_rad:.2f}\t{b_flx:.2f}\t{b_kst:.2f}\n"
                )
        QMessageBox.information(self, "Log Kaydedildi", f"Sentetik sıralama logu kaydedildi:\n{log_path}")

    def _on_p5_row_selected(self):
        items = self.tbl_p5.selectedItems()
        if not items:
            return
        row = items[0].row()
        name_item = self.tbl_p5.item(row, 1)
        if name_item:
            self.ed_p5_selected_syn.setText(name_item.text())
            data = name_item.data(Qt.UserRole)
            if data is not None:
                s_idx, b_rad, b_flx, b_kst = data
                spec = self.spectra[self.active_spec_idx]
                spec["best_syn_idx"] = int(s_idx)
                spec["best_pt_rad"] = float(b_rad)
                spec["best_flex"] = float(b_flx)
                spec["best_knot_step"] = float(b_kst)
                self.active_syn_idx = int(s_idx)
                self._set_p4_spinbox_values(b_rad, b_flx, b_kst)
                self._auto_save_session("Sentetik seçimi")

    def _apply_p5_selection_and_go_p6(self):
        typed_name = self.ed_p5_selected_syn.text().strip()
        spec = self.spectra[self.active_spec_idx]
        for idx, syn in enumerate(self.synthetics):
            if syn["name"] == typed_name:
                spec["best_syn_idx"] = idx
                self.active_syn_idx = idx
                for entry in spec.get("syn_scores", []):
                    if entry[3] == idx and len(entry) >= 8:
                        spec["best_pt_rad"] = entry[5]
                        spec["best_flex"] = entry[6]
                        spec["best_knot_step"] = entry[7]
                        self._set_p4_spinbox_values(entry[5], entry[6], entry[7])
                        break
                break
        self._regenerate_p6_knots_from_current_settings()
        self.switch_page(6)

    # --------------------------------------------------------------------------
    # SAYFA 6: NORM SPLINE DÜZENLEME (N: NORMALİZE, W: KAYDET, ZOOM KORUMA)
    # --------------------------------------------------------------------------
    def _build_page_6_norm_save(self):
        page = QWidget()
        lay = QVBoxLayout(page)

        top = FlowLayout(spacing=4)
        btn_regen = QPushButton("Norm Spline Noktalarını Yeniden Üret (n)")
        btn_regen.clicked.connect(self._regenerate_p6_knots_from_current_settings)

        btn_save = QPushButton("Normalize Tayfı Kaydet (w)")
        btn_save.setStyleSheet("background-color: #2c6e49;")
        btn_save.clicked.connect(self._save_active_normalized_spectrum)

        btn_save_all = QPushButton("Tüm Tayfları Toplu Kaydet")
        btn_save_all.setStyleSheet("background-color: #2b5984;")
        btn_save_all.clicked.connect(self._save_all_normalized_spectra)

        top.addWidget(btn_regen)
        top.addWidget(btn_save)
        top.addWidget(btn_save_all)
        lay.addLayout(top)

        hint = QLabel(
            "Kısayollar: [n] Spline noktalarını yeniden üret | [w] Aktif normalize tayfı kaydet | "
            "Sol tık sürükle: düğüm taşı (Ctrl+Sol tık sürükle: X kilitli sadece dikey ayar) | Sağ tık: düğüm sil | "
            "Shift+Sol tık: düğüm ekle | Zoom korunur (Home sıfırlar)"
        )
        hint.setWordWrap(True)
        lay.addWidget(hint)

        plot_row = QHBoxLayout()
        plot_col = QVBoxLayout()
        self.fig_p6 = Figure(facecolor="#241919")
        self.canvas_p6 = FigureCanvas(self.fig_p6)
        self.toolbar_p6 = NavigationToolbar(self.canvas_p6, page)
        self.gs_p6 = self.fig_p6.add_gridspec(2, 1, height_ratios=[2.0, 1.0], hspace=0.14)
        self.ax_p6_top = self.fig_p6.add_subplot(self.gs_p6[0, 0])
        self.ax_p6_bot = self.fig_p6.add_subplot(self.gs_p6[1, 0], sharex=self.ax_p6_top)
        self._attach_zoom_shortcuts(self.canvas_p6, self.toolbar_p6, [self.ax_p6_top, self.ax_p6_bot])
        self._attach_adjustable_split(self.canvas_p6, self.fig_p6, self.gs_p6, self.ax_p6_top, self.ax_p6_bot)

        self.canvas_p6.mpl_connect("button_press_event", self._on_p6_press)
        self.canvas_p6.mpl_connect("motion_notify_event", self._on_p6_motion)
        self.canvas_p6.mpl_connect("button_release_event", self._on_p6_release)

        plot_col.addWidget(self.toolbar_p6)
        plot_col.addWidget(self.canvas_p6, stretch=1)
        plot_row.addLayout(plot_col, stretch=1)

        ylim_box = QVBoxLayout()
        ylim_box.addStretch(2)
        btn_y_up = QPushButton("▲")
        btn_y_up.setFixedWidth(36)
        lbl_y_step = QLabel("0.05")
        lbl_y_step.setFixedWidth(36)
        lbl_y_step.setAlignment(Qt.AlignCenter)
        btn_y_dn = QPushButton("▼")
        btn_y_dn.setFixedWidth(36)
        btn_y_up.clicked.connect(lambda: self._adjust_ax2_ylim(1))
        btn_y_dn.clicked.connect(lambda: self._adjust_ax2_ylim(-1))
        ylim_box.addWidget(btn_y_up)
        ylim_box.addWidget(lbl_y_step)
        ylim_box.addWidget(btn_y_dn)
        ylim_box.addStretch(1)
        plot_row.addLayout(ylim_box)

        lay.addLayout(plot_row, stretch=1)
        self.stack.addWidget(page)

    def _regenerate_p6_knots_from_current_settings(self):
        if not self.spectra or not self.synthetics:
            return
        spec = self.spectra[self.active_spec_idx]
        syn = self.synthetics[spec["best_syn_idx"]]
        params = (
            spec.get("best_pt_rad", float(self.spin_pt_flex_rad.value())),
            spec.get("best_flex", float(self.spin_flex.value())),
            spec.get("best_knot_step", float(self.spin_knot_step.value())),
        )
        _, _, _, kx, ky, _, _, _, _, _, _ = self._fit_single_pair(spec, syn, override_params=params)
        spec["knots_x"] = kx
        spec["knots_y"] = ky
        self._auto_save_session("Spline düğümleri yenilendi")
        self._redraw_p6(preserve_zoom=True)

    def _on_p6_press(self, event):
        if event.inaxes != self.ax_p6_top or self.toolbar_p6.mode != "":
            return
        if not self.spectra or event.xdata is None or event.ydata is None:
            return
        spec = self.spectra[self.active_spec_idx]
        if spec["knots_x"] is None:
            return

        kx = spec["knots_x"]
        ky = spec["knots_y"]
        x_span = max(float(self.ax_p6_top.get_xlim()[1] - self.ax_p6_top.get_xlim()[0]), 0.5)
        y_span = max(float(self.ax_p6_top.get_ylim()[1] - self.ax_p6_top.get_ylim()[0]), 0.1)
        dists = np.hypot((kx - event.xdata) / x_span, (ky - event.ydata) / y_span)
        nearest = int(np.argmin(dists))

        qt_mods = QApplication.keyboardModifiers()
        has_shift = bool(qt_mods & Qt.ShiftModifier) or (event.key == "shift")
        has_ctrl = bool(qt_mods & Qt.ControlModifier) or (event.key == "control")

        if event.button == 1:
            if has_shift:
                new_x = np.append(kx, float(event.xdata))
                new_y = np.append(ky, float(event.ydata))
                order = np.argsort(new_x)
                spec["knots_x"] = new_x[order]
                spec["knots_y"] = new_y[order]
                self._auto_save_session("Spline düğümü eklendi")
                self._redraw_p6(preserve_zoom=True)
            elif dists[nearest] <= 0.028:
                self.dragging_knot_idx = nearest
                self.dragging_lock_x = has_ctrl
        elif event.button == 3 and dists[nearest] <= 0.028 and len(kx) > 4:
            spec["knots_x"] = np.delete(kx, nearest)
            spec["knots_y"] = np.delete(ky, nearest)
            self._auto_save_session("Spline düğümü silindi")
            self._redraw_p6(preserve_zoom=True)

    def _on_p6_motion(self, event):
        if self.dragging_knot_idx is None or event.inaxes != self.ax_p6_top:
            return
        if event.xdata is None or event.ydata is None:
            return
        spec = self.spectra[self.active_spec_idx]
        idx = self.dragging_knot_idx
        kx = spec["knots_x"]
        ky = spec["knots_y"]
        if (not self.dragging_lock_x) and (0 < idx < len(kx) - 1):
            kx[idx] = float(np.clip(event.xdata, kx[idx - 1] + 0.02, kx[idx + 1] - 0.02))
        ky[idx] = float(event.ydata)
        self._redraw_p6(preserve_zoom=True)

    def _on_p6_release(self, event):
        if self.dragging_knot_idx is not None:
            self.dragging_knot_idx = None
            self.dragging_lock_x = False
            self._auto_save_session("Spline düğümü taşındı")

    def _redraw_p6(self, preserve_zoom=True):
        if not self.spectra or not self.synthetics:
            return
        spec = self.spectra[self.active_spec_idx]
        syn = self.synthetics[spec["best_syn_idx"]]
        if spec["knots_x"] is None:
            self._regenerate_p6_knots_from_current_settings()
            return

        kx = spec["knots_x"]
        ky = spec["knots_y"]
        c_spline = evaluate_spline_continuum(spec["w"], kx, ky)
        norm_flux = spec["f"] / np.maximum(c_spline, 1e-12)
        t_syn = interpolate_synthetic_to_grid(spec["w"], syn["w"], syn["f"], spec["rv1"])
        user_cont_obs = self.get_active_syn_cont_points_obs(spec, spec["rv1"])

        ax1 = self.ax_p6_top
        ax2 = self.ax_p6_bot

        can_keep = preserve_zoom and (self._p6_last_spec_idx == self.active_spec_idx) and len(ax1.lines) > 0
        saved_xlim = ax1.get_xlim() if can_keep else None
        saved_ylim_top = ax1.get_ylim() if can_keep else None

        ax1.clear()
        ax2.clear()
        ax1.set_facecolor("#1c1313")
        ax2.set_facecolor("#1c1313")

        ax1.plot(spec["w"], spec["f"], color="#f5f0f0", lw=0.9, label="Ham Tayf")
        ax1.plot(spec["w"], c_spline, color="#e63946", lw=1.4, label="Süreklilik Spline")
        ax1.scatter(kx, ky, color="#ffbe0b", edgecolor="#e63946", s=26, zorder=6, label="Spline Kontrol Noktaları")

        for u_w in user_cont_obs:
            ax1.axvline(u_w, color="#00f5d4", ls=":", lw=0.9, alpha=0.75)
            ax2.axvline(u_w, color="#00f5d4", ls=":", lw=0.9, alpha=0.75)

        ax2.plot(spec["w"], t_syn, color="#52b788", lw=0.95, label=f"Sentetik ({syn['name']})")
        ax2.plot(spec["w"], norm_flux, color="#f5f0f0", lw=0.85, label="Normalize Ham Tayf")
        ax2.axhline(1.0, color="#a8dadc", ls=":", lw=0.75)
        ax2.set_ylim(self.ax2_ylim_bottom, self.ax2_ylim_top)

        saved_tag = " [KAYDEDİLDİ]" if spec.get("norm_saved") else ""
        ax1.set_title(
            f"6. Norm Spline & Kayıt — {spec['name']} | RV1={spec['rv1']:.2f} km/s{saved_tag}",
            color="#f0e6e6",
        )
        ax1.tick_params(colors="#d8caca")
        ax2.tick_params(colors="#d8caca")
        ax2.set_xlabel("Dalga Boyu (nm)", color="#f0e6e6")
        ax1.legend(loc="upper right", facecolor="#2a1d1d", edgecolor="#5e4343", labelcolor="#f0e6e6", fontsize=8)
        ax2.legend(loc="lower right", facecolor="#2a1d1d", edgecolor="#5e4343", labelcolor="#f0e6e6", fontsize=8)

        if saved_xlim is not None and saved_ylim_top is not None:
            ax1.set_xlim(saved_xlim)
            ax1.set_ylim(saved_ylim_top)
        else:
            ax1.relim()
            ax1.autoscale(enable=True, axis="both", tight=False)
            ax1.margins(x=0.01, y=0.05)
            self.fig_p6.subplots_adjust(left=0.055, right=0.985, top=0.93, bottom=0.08)
            try:
                if hasattr(self.toolbar_p6, "_nav_stack"):
                    self.toolbar_p6._nav_stack.clear()
                self.toolbar_p6.push_current()
            except Exception:
                pass

        self._p6_last_spec_idx = self.active_spec_idx
        self.canvas_p6.draw_idle()

    def _save_active_normalized_spectrum(self):
        if not self.spectra or not self.synthetics:
            return
        spec = self.spectra[self.active_spec_idx]
        if spec["knots_x"] is None:
            self._regenerate_p6_knots_from_current_settings()

        c_spline = evaluate_spline_continuum(spec["w"], spec["knots_x"], spec["knots_y"])
        norm_flux = spec["f"] / np.maximum(c_spline, 1e-12)

        out_dir = os.path.join(self.raw_dir, "normalized_spec")
        os.makedirs(out_dir, exist_ok=True)
        base_no_ext = os.path.splitext(spec["name"])[0]
        out_path = os.path.join(out_dir, f"{base_no_ext}_nspec.txt")

        has_err = np.any(np.isfinite(spec["err"]))
        with open(out_path, "w", encoding="utf-8") as f:
            if has_err:
                f.write("waveobs\tflux\terr\n")
                norm_err = np.where(np.isfinite(spec["err"]), spec["err"] / np.maximum(c_spline, 1e-12), 0.01)
                for wv, fl, er in zip(spec["w"], norm_flux, norm_err):
                    f.write(f"{wv:.6f}\t{fl:.6f}\t{er:.6f}\n")
            else:
                f.write("waveobs\tflux\n")
                for wv, fl in zip(spec["w"], norm_flux):
                    f.write(f"{wv:.6f}\t{fl:.6f}\n")

        spec["norm_saved"] = True
        self._auto_save_session("Normalize tayf kaydedildi")
        self._redraw_p6(preserve_zoom=True)

    def _save_all_normalized_spectra(self):
        if not self.spectra:
            return
        orig_idx = self.active_spec_idx
        self._suppress_autosave = True
        for i in range(len(self.spectra)):
            self.active_spec_idx = i
            self._save_active_normalized_spectrum()
        self.active_spec_idx = orig_idx
        self._suppress_autosave = False
        self._auto_save_session("Tüm tayflar kaydedildi")
        self._redraw_p6(preserve_zoom=True)
        QMessageBox.information(
            self,
            "Toplu Kayıt Tamamlandı",
            f"{len(self.spectra)} tayf normalize edilerek '{os.path.join(self.raw_dir, 'normalized_spec')}' klasörüne kaydedildi.",
        )

    # --------------------------------------------------------------------------
    # SAYFA GEÇİŞLERİ, TAYF GEZİNME VE GÖRÜNÜM SIFIRLAMA
    # --------------------------------------------------------------------------
    def switch_page(self, idx):
        self.stack.setCurrentIndex(idx)
        for i, b in enumerate(self.step_buttons):
            b.setChecked(i == idx)

        if idx == 1:
            self._redraw_p1(preserve_zoom=True)
        elif idx == 2:
            self._redraw_p2(preserve_zoom=True)
        elif idx == 3:
            self._scan_user_defined_catalog()
        elif idx == 4:
            if self.spectra:
                sp = self.spectra[self.active_spec_idx]
                self._set_p4_spinbox_values(
                    sp.get("best_pt_rad", 0.20),
                    sp.get("best_flex", 0.85),
                    sp.get("best_knot_step", 0.50),
                )
            self._redraw_p4(preserve_zoom=True)
        elif idx == 5:
            self._refresh_p5_table()
        elif idx == 6:
            self._redraw_p6(preserve_zoom=True)

    def prev_spectrum(self):
        if not self.spectra:
            return
        self.active_spec_idx = (self.active_spec_idx - 1) % len(self.spectra)
        sp = self.spectra[self.active_spec_idx]
        self.active_syn_idx = sp["best_syn_idx"]
        self._set_p4_spinbox_values(
            sp.get("best_pt_rad", 0.20),
            sp.get("best_flex", 0.85),
            sp.get("best_knot_step", 0.50),
        )
        self.p2_clicks.clear()
        self._update_global_status()
        idx = self.stack.currentIndex()
        if idx == 2:
            self._redraw_p2(preserve_zoom=False)
        elif idx == 3:
            self._scan_user_defined_catalog()
        elif idx == 4:
            self._redraw_p4(preserve_zoom=False)
        elif idx == 6:
            self._redraw_p6(preserve_zoom=False)
        else:
            self.switch_page(idx)

    def next_spectrum(self):
        if not self.spectra:
            return
        self.active_spec_idx = (self.active_spec_idx + 1) % len(self.spectra)
        sp = self.spectra[self.active_spec_idx]
        self.active_syn_idx = sp["best_syn_idx"]
        self._set_p4_spinbox_values(
            sp.get("best_pt_rad", 0.20),
            sp.get("best_flex", 0.85),
            sp.get("best_knot_step", 0.50),
        )
        self.p2_clicks.clear()
        self._update_global_status()
        idx = self.stack.currentIndex()
        if idx == 2:
            self._redraw_p2(preserve_zoom=False)
        elif idx == 3:
            self._scan_user_defined_catalog()
        elif idx == 4:
            self._redraw_p4(preserve_zoom=False)
        elif idx == 6:
            self._redraw_p6(preserve_zoom=False)
        else:
            self.switch_page(idx)

    def _update_global_status(self, extra_note=""):
        if not self.spectra or not self.synthetics:
            return
        spec = self.spectra[self.active_spec_idx]
        syn = self.synthetics[spec["best_syn_idx"]]
        note_str = f" | [{extra_note}]" if extra_note else ""
        self.lbl_global_status.setText(
            f"Hedef: {self.target_name} | Tayf ({self.active_spec_idx + 1}/{len(self.spectra)}): {spec['name']} | "
            f"RV1: {spec['rv1']:.2f} km/s | Sentetik: {syn['name']}{note_str}"
        )

    def _reset_current_view(self):
        idx = self.stack.currentIndex()
        if idx == 1:
            self._redraw_p1(preserve_zoom=False)
        elif idx == 2:
            self._redraw_p2(preserve_zoom=False)
        elif idx == 4:
            self._redraw_p4(preserve_zoom=False)
        elif idx == 6:
            self._redraw_p6(preserve_zoom=False)


def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    if hasattr(Qt, "HighDpiScaleFactorRoundingPolicy"):
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
    app = QApplication(sys.argv)
    win = SpecNormAutoWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
