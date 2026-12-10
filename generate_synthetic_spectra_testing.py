#!/usr/bin/env python
import os
import sys
import itertools
import logging
import numpy as np

# --- iSpec dizini -------------------------------------------------------------
script_dir = os.path.dirname(os.path.realpath(__file__))
if os.path.exists(os.path.join(script_dir, "ispec")):
    ispec_dir = script_dir + "/"
else:
    ispec_dir = "/home/mustafa/iSpec/"  # iSpec kurulu dizininiz farklıysa güncelleyin

sys.path.insert(0, os.path.abspath(ispec_dir))
import ispec

# iSpec'in kendi bilgi mesajlarını bastırıp temiz terminal logu oluşturma
logging.getLogger().setLevel(logging.WARNING)
logger = logging.getLogger("synth_generator")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S"))
    logger.addHandler(_handler)

# ==============================================================================
# KULLANICI AYARLARI
# ==============================================================================
RUN_GRID = True          # Önce False ile tek tayf test edin; çalıştıktan sonra True yapın
INSTRUMENT = "GIRAFFE"    # Örn: "GIRAFFE", "HARPS", "FEROS", "UVES"

# Çıktı klasörleri
output_base_dir = os.path.join(script_dir, "synthetic_spectra_templates")
txt_output_dir = os.path.join(output_base_dir, "txt")
bin_output_dir = os.path.join(output_base_dir, "binary")
os.makedirs(txt_output_dir, exist_ok=True)
os.makedirs(bin_output_dir, exist_ok=True)

# RaveSpan ikili dosya adında Angstrom kullan (örn: 3800_0.05)
USE_ANGSTROM_IN_BINARY_NAME = True

# Sabit spektral ve fiziksel parametreler
code = "turbospectrum"
vsini = 10.0
alpha = 0.0
microturbulence_vel = 1.07
macroturbulence = 4.21
limb_darkening_coeff = 0.6

resolution = 6300
wave_base = 380.0   # nm (Hedef temiz başlangıç)
wave_top = 680.0    # nm (Hedef temiz bitiş)
wave_step = 0.005   # nm

# Parametre listeleri
if not RUN_GRID:
    teff_list = [5000.0]
    logg_list = [4.0]
    mh_list = [0.0]
else:
    teff_list = np.arange(10000.0, 15000.0 + 1.0, 250.0)
    logg_list = np.arange(3, 4 + 0.01, 0.25)
    mh_list = np.arange(-0.5, 1 + 0.01, 0.5)

# ==============================================================================
# ATMOSFER, ATOMİK ÇİZGİ LİSTESİ VE BOLLUK DOSYALARI
# ==============================================================================
model_dir = ispec_dir + "input/atmospheres/ATLAS9.Castelli/"
solar_abundances_file = ispec_dir + "input/abundances/Grevesse.2007/stdatom.dat"
atomic_linelist_file = ispec_dir + "input/linelists/transitions/VALD.300_1100nm/atomic_lines.tsv"
isotope_file = ispec_dir + "input/isotopes/SPECTRUM.lst"

logger.info("Model atmosferler (ATLAS9.Castelli), bolluklar ve VALD çizgi listesi yükleniyor...")
modeled_layers_pack = ispec.load_modeled_layers_pack(model_dir)
solar_abundances = ispec.read_solar_abundances(solar_abundances_file)
isotopes = ispec.read_isotope_data(isotope_file)

atomic_linelist = ispec.read_atomic_linelist(
    atomic_linelist_file,
    wave_base=wave_base - 2.0,
    wave_top=wave_top + 2.0,
)

# Sınır etkisini (1e-10) absorbe etmek için 1 adım geri (379.995) ve 1 adım ileri (680.005) ızgara
synth_wavelengths = np.round(
    np.arange(wave_base - wave_step, wave_top + 1.5 * wave_step, wave_step), 6
)


def fmt_num(val):
    """4.0 -> '4', 4.25 -> '4.25', 3800.0 -> '3800', -0.0 -> '0' formatında metin döndürür."""
    val = 0.0 if abs(val) < 1e-9 else round(float(val), 6)
    return f"{val:.10g}"


# ==============================================================================
# IZGARA KONTROLÜ VE ÖZET BİLGİ
# ==============================================================================
all_combinations = list(itertools.product(teff_list, logg_list, mh_list))
valid_targets = []
skipped_count = 0

for teff, logg, mh in all_combinations:
    teff = float(teff)
    logg = float(logg)
    mh = 0.0 if abs(mh) < 1e-9 else round(float(mh), 4)
    target = {"teff": teff, "logg": logg, "MH": mh, "alpha": alpha}
    if ispec.valid_atmosphere_target(modeled_layers_pack, target):
        valid_targets.append((teff, logg, mh, target))
    else:
        skipped_count += 1

total_valid = len(valid_targets)
logger.info("=" * 68)
logger.info(f"Sentez Kodu (Code)             : {code}")
logger.info(f"Model Atmosfer                : ATLAS9.Castelli")
logger.info(f"Alet (Instrument)             : {INSTRUMENT}")
logger.info(f"Hedef Temiz Dalga Boyu Aralığı: {wave_base} - {wave_top} nm (adım: {wave_step} nm)")
logger.info(f"Toplam parametre kombinasyonu : {len(all_combinations)}")
logger.info(f"Üretilecek geçerli tayf sayısı: {total_valid}")
logger.info(f"Izgara dışı atlanan sayı      : {skipped_count}")
logger.info("=" * 68)

# ==============================================================================
# SENTETİK TAYF ÜRETİM DÖNGÜSÜ
# ==============================================================================
for idx, (teff, logg, mh, target) in enumerate(valid_targets, start=1):
    object_name = f"{INSTRUMENT}-T{fmt_num(teff)}-g{fmt_num(logg)}-mh{fmt_num(mh)}-v{fmt_num(vsini)}"

    atmosphere_layers = ispec.interpolate_atmosphere_layers(
        modeled_layers_pack, target, code=code
    )

    synth_spectrum = ispec.create_spectrum_structure(synth_wavelengths)
    synth_spectrum["flux"] = ispec.generate_spectrum(
        synth_spectrum["waveobs"],
        atmosphere_layers,
        teff,
        logg,
        mh,
        alpha,
        atomic_linelist,
        isotopes,
        solar_abundances,
        fixed_abundances=None,
        microturbulence_vel=microturbulence_vel,
        macroturbulence=macroturbulence,
        vsini=vsini,
        limb_darkening_coeff=limb_darkening_coeff,
        R=resolution,
        regions=None,
        verbose=0,
        nlte_departure_coefficients=None,
        code=code,
    )

    # Eklenen 1 geri (379.995 nm) ve 1 ileri (680.005 nm) sınır pikselini kes -> tam 380.0-680.0 nm kalır
    synth_spectrum = synth_spectrum[1:-1]

    if len(synth_spectrum) == 0 or np.all(synth_spectrum["flux"] <= 1e-6):
        logger.warning(f"[{idx}/{total_valid}] HATA: {object_name} için geçerli akı bulunamadı, atlandı.")
        continue

    clean_w0 = float(synth_spectrum["waveobs"][0])
    clean_w1 = float(synth_spectrum["waveobs"][-1])

    if USE_ANGSTROM_IN_BINARY_NAME:
        w0_str = fmt_num(clean_w0 * 10.0)
        dw_str = fmt_num(wave_step * 10.0)
    else:
        w0_str = fmt_num(clean_w0)
        dw_str = fmt_num(wave_step)

    txt_filename = f"{object_name}.txt"
    bin_filename = f"{object_name}_{w0_str}_{dw_str}"

    txt_path = os.path.join(txt_output_dir, txt_filename)
    bin_path = os.path.join(bin_output_dir, bin_filename)

    # 1) .txt kaydet
    ispec.write_spectrum(synth_spectrum, txt_path)

    # 2) RaveSpan binary kaydet (1D float32 normalize akı dizisi, uzantısız)
    np.asarray(synth_spectrum["flux"], dtype=np.float32).tofile(bin_path)

    logger.info(
        f"[{idx}/{total_valid}] Üretildi ({fmt_num(clean_w0)}-{fmt_num(clean_w1)} nm) | "
        f"TXT: {txt_filename} | BIN: {bin_filename}"
    )

logger.info("Tüm işlemler tamamlandı.")
