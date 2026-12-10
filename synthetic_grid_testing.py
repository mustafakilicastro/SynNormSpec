#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np
import ispec

# ==============================================================================
# 1. PARAMETRE ARALIKLARI VE ADIMLARI
# ==============================================================================
# Teff Aralığı (K)
teff_min, teff_max, teff_step = 4000, 6000, 250

# logg Aralığı (cgs)
logg_min, logg_max, logg_step = 3.5, 5.0, 0.5

# [Fe/H] (Metal Bolluğu) Aralığı
feh_min, feh_max, feh_step = -1.0, 0.5, 0.5

# Sabit Fiziksel Parametreler
vmic = 1.0  # Mikro-türbülans (km/s)
vsini = 2.0  # Rotasyonel genişleme v*sin(i) (km/s)
resolution = 115000  # R: HARPS=115000, FEROS=48000, UVES=80000-110000

# Dalga Boyu Aralığı (Nanometre - nm)
wave_start_nm = 380.0  # nm
wave_stop_nm = 680.0  # nm
wave_step = 0.0001  # Step (nm)

# Kayıt Dizini
output_dir = "./synthetic_templates_grid_nm"
os.makedirs(output_dir, exist_ok=True)

# ==============================================================================
# 2. iSPEC DİZİN VE VERİ SETLERİNİN YÜKLENMESİ (EXAMPLE.PY STANDARTLARI)
# ==============================================================================
ispec_dir = ispec._ispec_dir

# Radiative Transfer Code & Atmosphere Grid
model_code = "TURBOSPECTRUM"  # "TURBOSPECTRUM" veya "SPECTRUM"
atmosphere_grid = os.path.join(ispec_dir, "input/models/grid/marcs/")

# 1. Güneş Bollukları Tablosunun Yüklenmesi
solar_abundances_file = os.path.join(
    ispec_dir, "input/abundances/Grevesse.2007/solar_abundances.dat"
)
solar_abundances = ispec.read_solar_abundances(solar_abundances_file)

# 2. İzotop Oranları Tablosunun Yüklenmesi
isotopes_file = os.path.join(
    ispec_dir, "input/isotopes/Lodders.2003/isotopes.dat"
)
isotopes = ispec.read_isotope_ratios(isotopes_file)

# 3. Çizgi Listesinin (Linelist) Döngü Dışında Okunması ve Filtrelenmesi
linelist_file = os.path.join(ispec_dir, "input/linelists/vald/VALD.gsi")
print("Çizgi listesi (VALD) okunuyor ve dalga boyu aralığına göre filtreleniyor...")
linelist = ispec.read_linelist(
    linelist_file, wave_min=wave_start_nm, wave_max=wave_stop_nm
)

# 4. Dalga boyu tabanının oluşturulması (Döngü dışında 1 kez)
wave_base = ispec.determine_wavelength_range(
    start_wave=wave_start_nm, stop_wave=wave_stop_nm, step=wave_step
)

# ==============================================================================
# 3. İZGARA (GRID) DÖNGÜSÜ VE SENTEZLEME
# ==============================================================================
teff_array = np.arange(teff_min, teff_max + teff_step / 2.0, teff_step)
logg_array = np.arange(logg_min, logg_max + logg_step / 2.0, logg_step)
feh_array = np.arange(feh_min, feh_max + feh_step / 2.0, feh_step)

total_models = len(teff_array) * len(logg_array) * len(feh_array)
count = 0

print(
    f"Grid Üretimi Başlatılıyor: Toplam {total_models} şablon sentezlenecek ({wave_start_nm}-{wave_stop_nm} nm)...\n"
)

for teff in teff_array:
    for logg in logg_array:
        for feh in feh_array:
            count += 1
            teff_val = float(round(teff, 1))
            logg_val = float(round(logg, 2))
            feh_val = float(round(feh, 2))

            filename = f"template_T{int(teff_val)}_g{logg_val:.2f}_m{feh_val:.2f}_R{resolution}.txt"
            save_path = os.path.join(output_dir, filename)

            print(
                f"[{count}/{total_models}] Üretiliyor: Teff={teff_val:.0f} K | logg={logg_val:.2f} | [Fe/H]={feh_val:.2f} ..."
            )

            try:
                # Model atmosfer oku
                atmosphere = ispec.read_model_atmosphere_from_grid(
                    atmosphere_grid, teff=teff_val, logg=logg_val, mh=feh_val
                )

                # Sentetik tayfı sentezle (Önceden yüklenen linelist ve bolluklar ile)
                synth_spectrum = ispec.create_synthesis_spectrum(
                    wave_base,
                    atmosphere,
                    linelist,
                    teff=teff_val,
                    logg=logg_val,
                    mh=feh_val,
                    microturbulence=vmic,
                    macroturbulence=0.0,
                    vsini=vsini,
                    limbdark=0.6,
                    R=resolution,
                    code=model_code,
                    solar_abundances=solar_abundances,
                    isotopes=isotopes,
                )

                # ASCII tab formatında kaydet (nm - flux)
                twave_nm = synth_spectrum["wave"]
                tflux = synth_spectrum["flux"]

                data = np.column_stack((twave_nm, tflux))
                np.savetxt(
                    save_path,
                    data,
                    delimiter="\t",
                    fmt="%.6f\t%.5f",
                    header="wave_nm\tflux_norm",
                )

            except Exception as e:
                print(
                    f"   --> HATA: ({teff_val}, {logg_val}, {feh_val}) parametrelerinde model üretilemedi! Nedeni: {e}"
                )

print(
    f"\nİşlem tamamlandı! Üretilen tüm şablonlar '{output_dir}' dizinine nm biriminde kaydedildi."
)
