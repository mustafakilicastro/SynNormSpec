#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Spectroscopic Preprocessing & Normalization Pipeline (Standard iSpec Implementation)
Framework: iSpec (Two-Pass Dynamic Cosmic Rays & Telluric Masked Cleaning)
Features:
  - 100% Native iSpec functions (Matching standard example.py)
  - Telluric lines masking loaded from ispec_dir + "/input/regions/strong_lines/telluric_lines.txt"
  - Wavelength trimming flag (trim_wavelengths)
"""

import os
import sys
import logging
import numpy as np
import matplotlib.pyplot as plt

# --- iSpec Dizin Tanımlaması ---
ispec_dir = os.path.dirname(os.path.realpath(__file__)) + "/"
sys.path.insert(0, os.path.abspath(ispec_dir))
import ispec

LOG_LEVEL = "INFO"
logger = logging.getLogger()
logger.setLevel(logging.getLevelName(LOG_LEVEL))


def normalize_and_save_spectrum(
    spectrum_file,
    output_dir="norm",
    snr_value=51.1,
    window_size=301,
    variation_limit=0.05,
    trim_wavelengths=True,        # True: Belirtilen aralığa kırpar | False: Tüm tayfı kullanır
    min_wave_nm=390.0,            # UV uç sınırı (nm)
    max_wave_nm=870.0,            # IR uç sınırı (nm)
    cont_median_wave_range=0.50,  # Spline düğüm mesafesi
    cont_max_wave_range=2.0,      # Maksimum pencere genişliği (nm)
    use_strong_lines_mask=True,
    use_telluric_lines_mask=True, # strong_lines/telluric_lines.txt kullanımı
    initial_R=48000,              # FEROS çözünürlüğü (R=48000)
    strong_lines_file=None,
    telluric_lines_file=None,
    save_txt=True,
    save_fits=True,
    save_plots=True
):
    if strong_lines_file is None:
        strong_lines_file = ispec_dir + "/input/regions/strong_lines/absorption_lines.txt"

    if telluric_lines_file is None:
        telluric_lines_file = ispec_dir + "/input/regions/strong_lines/telluric_lines.txt"

    os.makedirs(output_dir, exist_ok=True)

    base_filename = os.path.basename(spectrum_file)
    file_stem, _ = os.path.splitext(base_filename)
    logging.info(f"ADIM 1: Tayf verisi yükleniyor ({base_filename})...")
    star_spectrum = ispec.read_spectrum(spectrum_file)

    # -------------------------------------------------------------------------
    # ÖN İŞLEME 1: Dalgaboyu Aralığı Kontrolü (Bayrak İle)
    # -------------------------------------------------------------------------
    if trim_wavelengths:
        logging.info(f"Tayf {min_wave_nm} nm - {max_wave_nm} nm aralığına kırpılıyor...")
        wave_mask = (star_spectrum['waveobs'] >= min_wave_nm) & (star_spectrum['waveobs'] <= max_wave_nm)
        star_spectrum = star_spectrum[wave_mask]
    else:
        min_wave_nm = float(np.min(star_spectrum['waveobs']))
        max_wave_nm = float(np.max(star_spectrum['waveobs']))
        logging.info(f"Kırpma yapılmıyor, tüm tayf aralığı kullanılıyor ({min_wave_nm:.2f} - {max_wave_nm:.2f} nm)...")

    if np.any(np.isnan(star_spectrum['err'])) or np.all(star_spectrum['err'] == 0):
        logging.info(f"Akı hataları SNR = {snr_value} parametresi ile türetiliyor.")
        star_spectrum['err'] = star_spectrum['flux'] / snr_value


    # -------------------------------------------------------------------------
    # ÖN İŞLEME 2: Strong Lines ve Tellürik Çizgilerin Maskelenmesi
    # -------------------------------------------------------------------------
    ignore_regions_list = []

    if use_strong_lines_mask and os.path.exists(strong_lines_file):
        strong_lines = ispec.read_line_regions(strong_lines_file)
        ignore_regions_list.append(strong_lines)
        logging.info("Geniş yutulma çizgileri continuum fitinden muaf tutuluyor.")

    if use_telluric_lines_mask and os.path.exists(telluric_lines_file):
        telluric_lines = ispec.read_line_regions(telluric_lines_file)
        ignore_regions_list.append(telluric_lines)
        logging.info(f"Tellürik çizgiler maskesi ({os.path.basename(telluric_lines_file)}) continuum fitinden muaf tutuluyor.")

    if len(ignore_regions_list) > 0:
        ignore_regions = np.hstack(ignore_regions_list)
    else:
        ignore_regions = None

    # -------------------------------------------------------------------------
    # ADIM 3A: Taslak Continuum Fit
    # -------------------------------------------------------------------------
    logging.info("ADIM 3A: Taslak continuum fit ediliyor...")
    initial_continuum_model = ispec.fit_continuum(
        star_spectrum,
        from_resolution=initial_R,
        ignore=ignore_regions,
        nknots=None,
        degree=2,
        median_wave_range=cont_median_wave_range,
        max_wave_range=cont_max_wave_range,
        model="Splines",
        order='median+max',
        automatic_strong_line_detection=True,
        strong_line_probability=0.5,
        use_errors_for_fitting=True
    )

    # -------------------------------------------------------------------------
    # ADIM 3B: Geçici Normalizasyon Üzerinden Hassas Kozmik Işın Temizliği
    # -------------------------------------------------------------------------
    logging.info("ADIM 3B: iSpec filtresi ile kozmik ışın sıçramaları filtreleniyor...")

    # 1. Tayfı geçici olarak 1.0 seviyesine normalize ediyoruz (Akı ölçeği bağımsızlığı sağlar)
    temp_norm_spectrum = ispec.normalize_spectrum(
        star_spectrum,
        initial_continuum_model,
        consider_continuum_errors=False
    )
    fixed_continuum_1 = ispec.fit_continuum(temp_norm_spectrum, fixed_value=1.0, model="Fixed value")

    # 2. Continuum = 1.0 seviyesinde %3 (0.03) üzerindeki tüm sıçramaları yakalıyoruz
    cosmics_filter = ispec.create_filter_cosmic_rays(
        temp_norm_spectrum,
        fixed_continuum_1,
        resampling_wave_step=0.001,
        window_size=window_size,
        variation_limit=variation_limit
    )

    clean_star_spectrum = star_spectrum[~cosmics_filter]

    # -------------------------------------------------------------------------
    # ADIM 3C: Temizlenmiş Tayf Üzerinde Nihai Continuum Fit
    # -------------------------------------------------------------------------
    logging.info("ADIM 3C: Temizlenmiş tayf üzerinde nihai continuum fit ediliyor...")
    final_continuum_model = ispec.fit_continuum(
        clean_star_spectrum,
        from_resolution=initial_R,
        ignore=ignore_regions,
        nknots=None,
        degree=2,
        median_wave_range=cont_median_wave_range,
        max_wave_range=cont_max_wave_range,
        model="Splines",
        order='median+max',
        automatic_strong_line_detection=True,
        strong_line_probability=0.5,
        use_errors_for_fitting=True
    )

    # -------------------------------------------------------------------------
    # ADIM 4: Nihai Normalizasyon
    # -------------------------------------------------------------------------
    logging.info("ADIM 4: Tayf nihai continuum modeline bölünerek normalize ediliyor...")
    normalized_spectrum = ispec.normalize_spectrum(
        clean_star_spectrum,
        final_continuum_model,
        consider_continuum_errors=False
    )

    # -------------------------------------------------------------------------
    # ADIM 5: Kaydetme ve Görselleştirme
    # -------------------------------------------------------------------------
    saved_files = []
    if save_txt:
        txt_output_path = os.path.join(output_dir, f"{file_stem}.txt")
        ispec.write_spectrum(normalized_spectrum, txt_output_path)
        saved_files.append(txt_output_path)

    if save_fits:
        fits_output_path = os.path.join(output_dir, f"{file_stem}.fits")
        ispec.write_spectrum(normalized_spectrum, fits_output_path)
        saved_files.append(fits_output_path)

    fig, axs = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    axs[0].plot(star_spectrum['waveobs'], star_spectrum['flux'], color='gray', lw=0.7, label='1. Ham Tayf')
    axs[0].set_ylabel('Akı')
    axs[0].set_title(f'Ham Tayf ({min_wave_nm:.1f}-{max_wave_nm:.1f} nm) - {base_filename}')
    #axs[0].legend(loc='upper right')
    axs[0].grid(True, alpha=0.3)

    axs[1].plot(clean_star_spectrum['waveobs'], clean_star_spectrum['flux'], color='black', lw=0.7, label='2. Kozmik Işınları Temizlenmiş Tayf')
    axs[1].plot(clean_star_spectrum['waveobs'], final_continuum_model(clean_star_spectrum['waveobs']), color='red', lw=1.2, linestyle='--', label='Nihai Spline Continuum Fit (Tellürik & Güçlü Çizgi Maskeli)')
    axs[1].set_ylabel('Akı')
    axs[1].set_title('Continuum Fit Eğrisi')
    #axs[1].legend(loc='upper right')
    axs[1].grid(True, alpha=0.3)

    axs[2].plot(normalized_spectrum['waveobs'], normalized_spectrum['flux'], color='blue', lw=0.7, label='3. Normalize Akı')
    axs[2].axhline(1.0, color='red', linestyle='--', label='Norm Level (1.0)')
    axs[2].set_xlabel('Dalgaboyu (nm)')
    axs[2].set_ylabel('Normalize Akı')
    axs[2].set_ylim(-0.1, 1.3)
    axs[2].set_title('Normalize Edilmiş Tayf')
    #axs[2].legend(loc='upper right')
    axs[2].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_plots:
        plot_save_path = os.path.join(output_dir, f"{file_stem}_norm_summary.png")
        plt.savefig(plot_save_path, dpi=300)
    plt.show()
    plt.close()

    return normalized_spectrum, saved_files


# =============================================================================
# ÇALIŞTIRMA BLOĞU
# =============================================================================
if __name__ == '__main__':
    input_spectrum_file = "/home/mustafa/Desktop/Eclipsing Binary/EPIC 204321014/DATA/SPEC/convert/iSpecFiles/58148.81345_3782.440_0.010_0.000_HARPS.txt"
    target_folder = "/home/mustafa/Desktop/Eclipsing Binary/EPIC 204321014/DATA/SPEC/norm_2"

    norm_spec, saved_paths = normalize_and_save_spectrum(
        spectrum_file=input_spectrum_file,
        output_dir=target_folder,
        snr_value=20.0,                # Header bilgisinden elde edilecek!
        window_size=5,               # Kozmik parçacıkların temizliği window size --manuel input
        variation_limit=0.05,          # Kozmik parçacıkların temizliği clear window size --manuel input
        trim_wavelengths=True,         # True: min-max nm arası kırpar | False: Tüm tayfı kullanır
        min_wave_nm=510.0,             # Kırpılacak verinin başlangıç wave_nm değeri
        max_wave_nm=520.0,             # Kırpılacak verinin başlangıç wave_nm değeri
        cont_median_wave_range=0.05,   # Continuum fit üzerinden median range
        cont_max_wave_range=5,       # Continuum fit üzerinden max range
        use_strong_lines_mask=True,    # Strong lines iSpec içerisiden alınıyor "absorption_lines.txt"
        use_telluric_lines_mask=True,  # Strong lines iSpec içerisiden alınıyor "telluric_lines.txt"
        initial_R=115000,               # Header bilgisinden elde edilecek!
        save_txt=False,                # Norm verisi .txt olarak kaydedilmesi
        save_fits=False,                # Norm verisi .fits olarak kaydedilmesi
        save_plots=False               # Norm verisi .png olarak kaydedilmesi
    )
