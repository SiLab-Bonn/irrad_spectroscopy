# Imports
import os
import re
import yaml
import time
import datetime
import logging
import xml.etree.ElementTree as ET
import irrad_spectroscopy as isp
from irrad_spectroscopy.config import get_config
import numpy as np
from pathlib import Path
from collections import OrderedDict
from copy import deepcopy
from scipy.interpolate import interp1d

logger = logging.getLogger(__name__)


# Detector identification from the .Spe header ($SPEC_REM).  GammaVision writes
# DET# (the number configured in the acquisition PC) and DETDESC# (which
# contains the detector serial number).  The serial number is the reliable
# identifier: the DET# assignment is not unique across laptops.  The mappings
# are configuration-driven (see ``config.DEFAULT_CONFIG["detectors"]``).
def _detector_maps():
    serial_map = {}
    detnum_map = {}
    for name, info in get_config().get("detectors", {}).items():
        if isinstance(info, dict):
            serial = info.get("serial")
            detnum = info.get("detnum")
        else:
            serial, detnum = info, None
        if serial:
            serial_map[str(serial)] = name
        if detnum is not None:
            detnum_map[str(detnum)] = name
    return serial_map, detnum_map


def _detector_from_header(spe_path):
    """Read the detector from the .Spe header ($SPEC_REM DET#/DETDESC#)."""
    try:
        with open(spe_path, "rb") as f:
            lines = [
                f.readline().decode("ascii", errors="ignore").strip()
                for _ in range(50)
            ]
    except OSError:
        return None, None

    detnum = None
    serial = None
    for line in lines:
        if line.startswith("DET#"):
            detnum = line.split("#", 1)[1].strip()
        elif line.startswith("DETDESC#"):
            m = re.search(r"\bSN\s*[:#]?\s*(\d+)", line, re.IGNORECASE)
            if m:
                serial = m.group(1)
    serial_map, detnum_map = _detector_maps()
    detector = serial_map.get(serial)
    if detector is None and detnum is not None:
        detector = detnum_map.get(detnum)
    return detector, serial


def _detector_from_filename(spe_path):
    """Return the detector tag embedded in the filename, if any."""
    name = Path(spe_path).stem.upper()
    pattern = get_config().get("paths", {}).get(
        "detector_name_regex", r"(?:^|[_-])(D\d+)(?:[_-]|$)"
    )
    m = re.search(pattern, name, re.IGNORECASE)
    if not m:
        return None
    raw = m.group(1)
    for det_name in get_config().get("detectors", {}):
        if det_name.lower() == raw.lower():
            return det_name
    return raw.upper()


def detect_detector(spe_path):
    """Detect the detector, preferring the .Spe header serial number.

    The header ``$SPEC_REM`` ``DETDESC#`` serial is the authoritative hardware
    identifier.  If it maps to a configured detector, it wins over the filename
    tag; a filename/header conflict is logged.  The filename tag is used only
    when the header carries no usable detector identity.
    """
    filename_detector = _detector_from_filename(spe_path)
    header_detector, serial = _detector_from_header(spe_path)
    if header_detector is not None:
        if filename_detector and filename_detector != header_detector:
            logger.debug(
                "Detector mismatch for %s: filename says %s, header serial %s "
                "identifies %s; using %s",
                Path(spe_path).name,
                filename_detector,
                serial or "?",
                header_detector,
                header_detector,
            )
        return header_detector
    return filename_detector


def detector_mismatch(spe_path, chosen_detector=None):
    """Return a human-readable mismatch warning, or None.

    Checks filename vs header detector, and (when an explicit detector was
    requested) requested detector vs header detector.
    """
    filename_detector = _detector_from_filename(spe_path)
    header_detector, serial = _detector_from_header(spe_path)
    chosen = (
        chosen_detector
        if chosen_detector is not None
        else detect_detector(spe_path)
    )
    header_desc = (
        f"serial {serial}" if serial else "header"
    )
    if (
        filename_detector
        and header_detector
        and filename_detector != header_detector
        and (chosen_detector is None or chosen_detector == header_detector)
    ):
        return (
            f"Detector mismatch: filename says {filename_detector}, but .Spe "
            f"header ({header_desc}) identifies {header_detector}; using {chosen}."
        )
    if (
        chosen_detector is not None
        and header_detector
        and chosen_detector != header_detector
    ):
        return (
            f"Detector mismatch: requested detector {chosen_detector}, but .Spe "
            f"header ({header_desc}) identifies {header_detector}."
        )
    return None


def get_measurement_date(spe_path):
    """Extract measurement date from .Spe file header.

    Parameters
    ----------
    spe_path : str or Path
        Path to the .Spe file

    Returns
    -------
    datetime or None
        Measurement date, or None if not found
    """
    with open(spe_path, "rb") as f:
        for _ in range(50):
            line = f.readline().decode("ascii", errors="ignore").strip()
            if line.startswith("$DATE_MEA:"):
                date_str = f.readline().decode("ascii", errors="ignore").strip()
                try:
                    return datetime.datetime.strptime(date_str, "%m/%d/%Y %H:%M:%S")
                except ValueError:
                    return None
    return None


def _spe_live_time(spe_path):
    """Read the live time in seconds from a .Spe header, or None."""
    try:
        with open(spe_path, "rb") as f:
            for _ in range(50):
                line = f.readline().decode("ascii", errors="ignore").strip()
                if line.startswith("$MEAS_TIM:"):
                    parts = f.readline().decode("ascii", errors="ignore").split()
                    if parts:
                        try:
                            return float(parts[0])
                        except ValueError:
                            return None
                    return None
    except OSError:
        return None
    return None


def get_calibration_date(calibration_path):
    """Return the calibration date encoded in its parent folder, if known."""
    if calibration_path is None:
        return None
    for part in (Path(calibration_path).parent.name, Path(calibration_path).stem):
        match = re.search(r"Calib-(\d{6})", part)
        if match:
            try:
                return datetime.datetime.strptime(match.group(1), "%y%m%d")
            except ValueError:
                continue
    return None


def find_best_calibration(calib_dir, detector, measurement_date):
    """Find best calibration for a detector, closest to measurement date.

    Parameters
    ----------
    calib_dir : str or Path
        Path to calibration directory (e.g. 'Caliibrations/')
    detector : str
        Detector identifier (e.g. 'D1', 'D5')
    measurement_date : datetime
        Date of the measurement

    Returns
    -------
    tuple
        (gcal_path, geff_path) or (None, None) if not found
    """
    calib_dir = Path(calib_dir)
    if detector is None or not calib_dir.exists():
        return None, None

    detector_dir = calib_dir / detector
    if not detector_dir.exists():
        return None, None

    candidates = []

    for cal_dir in detector_dir.iterdir():
        if not cal_dir.is_dir():
            continue

        # Parse date from folder name (e.g. Calib-260123-D1_30cm)
        cal_date = get_calibration_date(cal_dir)
        if cal_date is None:
            continue

        # Find gcal and geff files in this directory
        gcal_files = list(cal_dir.glob("*.gcal"))
        geff_files = list(cal_dir.glob("*.geff"))
        if not gcal_files:
            continue

        gcal = gcal_files[0]
        geff = geff_files[0] if geff_files else None
        diff = abs((cal_date - measurement_date).days) if measurement_date else 0
        candidates.append((gcal, geff, diff))

    if not candidates:
        return None, None

    # Prefer calibrations with both files, then by closest date
    has_both = [(g, e, d) for g, e, d in candidates if e is not None]
    if has_both:
        best = min(has_both, key=lambda x: x[2])
    else:
        best = min(candidates, key=lambda x: x[2])

    return best[0], best[1]


def rough_calibration_from_peaks(counts, e_peak1=511.062, e_peak2=1460.8, search_win=20):
    """Do a rough linear energy calibration using two known peaks.

    Uses the annihilation peak (511 keV) and K-40 (1461 keV) to create
    a linear calibration E = a + b * ch.

    Parameters
    ----------
    counts : ndarray
        Count spectrum (raw or net)
    e_peak1 : float
        Energy of first calibration peak in keV (default: 511.062, annihilation)
    e_peak2 : float
        Energy of second calibration peak in keV (default: 1460.8, K-40)
    search_win : int
        Search window in channels around expected peak position

    Returns
    -------
    tuple
        (energy_cal function, [a, b, 0] coefficients, ch1, ch2) or None if failed
    """
    from scipy.signal import find_peaks as scipy_find_peaks

    n_ch = len(counts)

    # Initial guess: assume channel 0 = 0 keV, channel 16383 = 3000 keV
    ch_to_keV_approx = 3000.0 / n_ch

    # Find approximate channel positions
    ch1_est = int(e_peak1 / ch_to_keV_approx)
    ch2_est = int(e_peak2 / ch_to_keV_approx)

    # Search for peaks in windows around expected positions
    def find_peak_channel(ch_est, e_expected):
        lo = max(0, ch_est - search_win)
        hi = min(n_ch, ch_est + search_win)
        window = counts[lo:hi].astype(float)

        if window.max() < 10:
            return None, 0

        # Find local maximum
        ch_local = np.argmax(window)
        ch_peak = lo + ch_local

        # Refine with centroid
        y = window.astype(float)
        x = np.arange(lo, hi)
        total = y.sum()
        if total > 0:
            ch_peak = np.average(x, weights=y)

        return ch_peak, counts[int(ch_peak)]

    ch1, h1 = find_peak_channel(ch1_est, e_peak1)
    ch2, h2 = find_peak_channel(ch2_est, e_peak2)

    if ch1 is None or ch2 is None:
        return None

    # Linear fit: E = a + b * ch
    # e_peak1 = a + b * ch1
    # e_peak2 = a + b * ch2
    b = (e_peak2 - e_peak1) / (ch2 - ch1)
    a = e_peak1 - b * ch1

    def energy_cal(channels):
        c = np.asarray(channels, dtype=float)
        return a + b * c

    return energy_cal, [a, b, 0.0], ch1, ch2


def find_background_near(signal_path, search_roots=None, max_parent_levels=3,
                         prefer_earlier=True):
    """Find the background spectrum closest in time to a signal measurement.

    Looks for background folders (named ``Untergrund`` / ``background`` /
    ``Background``) next to or above the signal folder, e.g.::

        HZ-260113-02-PE/HZ-260113-02-PE_G_D1_30cm.Spe
        Untergrund/D1/Untergrund-2026-01-12_D1_270ks.Spe      <- picked
        Untergrund/D5/Untergrund_260112_D5_248ks.Spe

    Backgrounds of the signal's own detector are preferred (sub-folder or file
    name); among those, the one whose measurement date is closest to the
    signal's date wins. Measurement dates are read from the ``$DATE_MEA``
    header, with the file name as a fallback.

    Parameters
    ----------
    signal_path : str or Path
        Path to the signal .Spe file
    search_roots : sequence of str or Path, optional
        Extra directories to search (recursively). By default the parent
        directories of the signal folder (and the current working directory)
        are scanned for background folders.
    max_parent_levels : int
        How many parent directories above the signal folder to scan.
    prefer_earlier : bool
        If True and at least one matching background was measured before the
        signal, choose the closest earlier background instead of a later one.

    Returns
    -------
    tuple
        (background_path, delta_days, info) - ``background_path`` is None if
        nothing was found. ``delta_days`` is the signed difference
        (background - signal) in days, ``info`` a short description string.
    """
    signal_path = Path(signal_path).resolve()
    detector = detect_detector(signal_path)
    sig_date = get_measurement_date(signal_path)

    configured = get_config().get("paths", {}).get(
        "background_dirs", ["Untergrund", "background", "backgrounds", "hintergrund"]
    )
    bg_dir_names = {d.lower() for d in configured} | {
        "untergrund", "background", "backgrounds", "hintergrund"
    }

    # Base roots: the signal folder plus its ancestors, any explicitly given
    # roots (and their ancestors), and the current working directory.
    roots = [signal_path.parent]
    if search_roots is not None:
        roots[0:0] = [Path(r).resolve() for r in search_roots]
    roots.append(Path.cwd())

    expanded = []
    for root in roots:
        root = Path(root).resolve()
        chain = [root]
        for level in range(1, max_parent_levels + 1):
            try:
                chain.append(root.parents[level - 1])
            except IndexError:
                break
        for r in chain:
            if r not in expanded:
                expanded.append(r)

    candidates = []
    seen_dirs = set()
    for root in expanded:
        if not root.is_dir():
            continue
        bg_dirs = [d for d in root.iterdir()
                   if d.is_dir() and d.name.lower() in bg_dir_names]
        if root.name.lower() in bg_dir_names:
            bg_dirs.append(root)
        for bg_dir in bg_dirs:
            if bg_dir in seen_dirs:
                continue
            seen_dirs.add(bg_dir)
            if detector and (bg_dir / detector).is_dir():
                scan_dirs = [(bg_dir / detector, f"{bg_dir.name}/{detector}")]
            else:
                scan_dirs = [(bg_dir, bg_dir.name)]
            for scan_dir, label in scan_dirs:
                for pat in ("*.Spe", "*.spe"):
                    candidates.extend((f, label) for f in sorted(scan_dir.rglob(pat)))

    # de-duplicate and drop the signal itself
    unique = []
    seen = set()
    for c, label in candidates:
        rc = c.resolve()
        if rc == signal_path or rc in seen:
            continue
        seen.add(rc)
        unique.append((rc, label))

    if not unique:
        return None, None, "no background folder found"

    scored = []
    for cand, label in unique:
        cand_det = detect_detector(cand)
        det_match = bool(detector) and cand_det == detector
        cand_date = get_measurement_date(cand)
        if cand_date is None:
            cand_date = _date_from_filename(cand)
        if cand_date is None or sig_date is None:
            delta = None
            sort_key = (1e9, 0.0)
        else:
            delta = (cand_date - sig_date).total_seconds() / 86400.0
            key = abs(delta)
            if prefer_earlier and delta > 0:
                # tiny penalty for backgrounds measured after the signal
                key += 1e-6
            sort_key = (0.0, key)
        scored.append((0 if det_match else 1,) + sort_key + (delta, cand, label))

    scored.sort(key=lambda t: (t[0], t[1], t[2]))
    # Keep the best detector match (and known dates when available).
    best_det = min(s[0] for s in scored)
    pool = [s for s in scored if s[0] == best_det]
    dated = [s for s in pool if s[1] == 0.0]
    if dated:
        pool = dated
    # Prefer a background measured before the signal when one is available;
    # otherwise fall back to the closest later background.
    if prefer_earlier:
        earlier = [s for s in pool if s[3] is not None and s[3] <= 0]
        if earlier:
            pool = earlier
    pool.sort(key=lambda t: (t[1], t[2]))
    _, _, _, delta, best, label = pool[0]

    if delta is None:
        info = f"from {label}, date unknown"
    else:
        info = f"from {label}, {delta:+.1f} d relative to signal"
    if len(scored) > 1:
        n_same = sum(1 for s in scored if s[0] == 0)
        if detector and n_same:
            info += f", {n_same} {detector} background(s) available"

    return best, delta, info


def _date_from_filename(path):
    """Parse a measurement date from a .Spe file name (fallback).

    Understands ``2026-01-12``, ``260112`` and ``20260112`` patterns.
    """
    name = Path(path).name
    m = re.search(r"(20\d{2})[-_](\d{2})[-_](\d{2})", name)
    if m:
        try:
            return datetime.datetime(int(m.group(1)), int(m.group(2)),
                                     int(m.group(3)))
        except ValueError:
            pass
    m = re.search(r"(?<!\d)(2[0-9])([01][0-9])([0-3][0-9])(?!\d)", name)
    if m:
        try:
            return datetime.datetime(2000 + int(m.group(1)), int(m.group(2)),
                                     int(m.group(3)))
        except ValueError:
            pass
    return None


def find_spe_files(folder):
    """Find signal and background .Spe files in a folder.

    Parameters
    ----------
    folder : str or Path
        Folder to search

    Returns
    -------
    tuple
        (signal_path, background_path) - background may be None

    Raises
    ------
    FileNotFoundError
        If no .Spe files found in folder
    """
    folder = Path(folder)
    spe_files = sorted(folder.glob("*.spe")) + sorted(folder.glob("*.Spe"))

    if not spe_files:
        raise FileNotFoundError(f"No .Spe files found in {folder}")

    bg_keywords = [
        k.lower() for k in get_config().get("paths", {}).get(
            "background_keywords",
            ["untergrund", "bg", "background", "hintergrund"],
        )
    ]
    calib_keywords = [
        k.lower() for k in get_config().get("paths", {}).get(
            "calibration_keywords",
            ["calib", "calibration", "eich"],
        )
    ]
    signal_files = []
    background_files = []
    calibration_files = []

    for f in spe_files:
        name_lower = f.stem.lower()
        if any(kw in name_lower for kw in bg_keywords):
            background_files.append(f)
        elif any(kw in name_lower for kw in calib_keywords):
            calibration_files.append(f)
        else:
            signal_files.append(f)

    # Pick signal: exclude calibration/background files first, then prefer the
    # longest live time from the .Spe header (file size is only a fallback, as
    # a short calibration spectrum can be slightly larger than a long sample).
    candidates = signal_files or calibration_files or spe_files
    signal = max(
        candidates,
        key=lambda f: (
            _spe_live_time(f) if _spe_live_time(f) is not None else -1.0,
            f.stat().st_size,
        ),
    )

    # Pick background: prefer the one matching detector
    background = None
    if background_files:
        detector = detect_detector(signal)
        if detector:
            for bg in background_files:
                if detect_detector(bg) == detector:
                    background = bg
                    break
        if background is None:
            background = background_files[0]

    return signal, background


# try importing pandas
try:
    import pandas as pd
    _PANDAS_FLAG = False
except ImportError:
    _PANDAS_FLAG = True


# needed to dump OrderedDict into file, representer for OrderedDict (https://stackoverflow.com/a/8661021)
represent_dict_order = lambda self, data: self.represent_mapping('tag:yaml.org,2002:map', data.items())
yaml.add_representer(OrderedDict, represent_dict_order)


def get_measurement_time(spectrum_file):
    """
    Reads time of measurement from mcd file of same name as spectrum file.
    """

    # get mcd file of respective spectrum file
    mcd_file = '%s.%s' % (spectrum_file.split('.')[0], 'mcd')

    # file does not exist
    if not os.path.isfile(mcd_file):
        raise IOError('%s does not exist!' % mcd_file)

    # init variable
    t_res = None
    # open file and loop through lines
    with open(mcd_file, 'r') as f_open:
        for line in f_open:
            # "LIVETIME" is measured time
            if 'livetime' in line.lower():
                tmp = line.replace('LIVETIME: ', '')
                t_res = float(tmp)
                break

    # if nothing was found
    if t_res is None:
        raise ValueError('Could not read measurement time from file.')

    return t_res


def date_to_posix(year, month, day, hour=0, minute=0, second=0):
    """ Returns posix timestamp from date and optionally time"""
    return time.mktime(datetime.datetime(year, month, day, hour, minute, second).timetuple())


def get_isotope_info(table=isp.gamma_table, info='lines', iso_filter=None):
    """
    Method to return dict of isotope info from gamma table. Info can either be 'lines', 'probability', 'half_life',
    'decay_mode', 'name', 'A', or 'Z'. Keys of result dict are element symbols.

    Parameters
    ----------
    table : dict
        gamma table of isotopes with additional info. Default is isp.gamma_table
    info : str
        information which is needed. Default is 'lines' which corresponds to gamma energies. Can be either of the ones
        listed above
    iso_filter : str
        string of certain isotope whichs info you want to filter e.g. '65_Zn' or '65' or 'Zn'
    """

    if not isinstance(table, dict):
        raise TypeError('Gamma table must be dict.')
    if 'isotopes' not in table:
        raise ValueError('Gamma table must contain isotopes.')
    else:
        isotopes = table['isotopes']

        # init result dict and loop over different isotopes
        result = {}
        for symbol in isotopes:
            if info in isotopes[symbol]:
                if not isinstance(isotopes[symbol][info], dict):
                    result[symbol] = isotopes[symbol][info]
                else:
                    mass_nums = isotopes[symbol][info].keys()
                    result[symbol] = mass_nums if len(mass_nums) > 1 else mass_nums[0]

            else:
                mass_number = isotopes[symbol]['A']
                for A in mass_number:
                    identifier = '%s_%s' % (str(A), str(symbol))
                    if info in mass_number[A]:
                        if isinstance(mass_number[A][info], list):
                            for i, n in enumerate(mass_number[A][info]):
                                result[identifier + '_%i' % i] = n
                        else:
                            result[identifier] = mass_number[A][info]

        if not result:
            raise ValueError('Gamma table does not contain info %s.' % info)

        if iso_filter:
            sortout = [k for k in result if iso_filter not in k]
            for s in sortout:
                del result[s]

        return result


def source_to_dict(source, info='lines'):
    """
    Method to convert a source dict to a dict containing isotope keys and info.
    """

    reqs = ('A', 'symbol', info)
    if not all(req in source for req in reqs):
        raise ValueError('Missing reuqired data in source dict: %s' % ', '.join(req for req in reqs if req not in source))
    return dict(('%i_%s_%i' % (source['A'], source['symbol'], i) , l) for i, l in enumerate(source[info]))


def select_peaks(selection, peaks):
    """
    Convenience function to remove certain lines from peaks dictionary. Returns copy in order to avoid mutating.

    Parameters
    ----------

    selection : iterable of keys
        list or iterable of keys which are in peaks which should be selected
    peaks : dict
        return value of irrad_spectroscopy.spectroscopy.fit_spectrum

    Returns
    -------

    selected_peaks : dict
        copy of peaks with every key removed except for the ones contained in selection
    """

    # sanity checks
    check = [s in k for s in selection for k in peaks]
    if not any(check):
        raise ValueError('None of the selection criteria matches any peaks!')

    selected_peaks = deepcopy(peaks)

    # remove
    for k in peaks:
        if not any(s in k for s in selection):
            del selected_peaks[k]

    return selected_peaks


def create_gamma_table(outfile=None, e_min=1.0, e_max=20000.0, half_life=1.0, n_lines=10, prob_lim=1e-2):
    """
    Method that creates a table of gammas from radiactive isotopes from http://atom.kaeri.re.kr:8080/gamrays.html.
    The data is structured in OrderedDicts and dumped into a yaml. Pandas needs to be installed.

    Parameters
    ----------

    outfile: str
        path to output yaml or None; if None only return table dict
    e_min: float
        minimum energy in keV to include into the table file
    e_max: float
        maximum energy in keV to include into the table file
    half_life: float
        minimum half life in days the isotopes need to have
    n_lines:
        max number of prominent lines per isotope
    prob_lim: float
        minimum probability the individual lines have to have

    Returns
    -------

    res: dict
        result dict with gammas lines and info
    """

    # check wheter pandas is installed
    if _PANDAS_FLAG:
        logging.error('Pandas could not be imported. Please make sure it is installed!')
        return

    # result to be dumped in yaml
    res = OrderedDict()

    # half life factors for conversion to seconds
    hf_factors = {'D': 24. * 60**2, 'H': 60.**2, 'Y': 365. * 24. * 60**2., 'M': 60., 'S': 1.}

    # read gamma info from http://atom.kaeri.re.kr:8080/gamrays.html
    url = r'http://atom.kaeri.re.kr:8080/cgi-bin/readgam?xmin={}&xmax={}&h={}&i={}&l=100000'.format(e_min, e_max,
                                                                                                    half_life, n_lines)
    logging.info('Reading gamma table from {}...'.format(url))

    # read html table
    gamma_table = np.array(pd.read_html(url)[0])

    logging.info('Finished reading gamma table. Restructure...')

    # extract data from gamma_table
    energies = gamma_table[1:, 0]
    probabilities = gamma_table[1:, 1]
    meta = gamma_table[1:, 2]

    for i in range(gamma_table.shape[0] - 1):
        try:
            # make tmp variables
            tmp_e = float(energies[i].split('(')[0])
            tmp_prob = float(probabilities[i]) / 100.0
            tmp_iso = meta[i].split(' ')[0]
            tmp_decay = meta[i].split(' ')[1][1:]
            tmp_symb = tmp_iso.split('-')[0]
            tmp_A = int(tmp_iso.split('-')[1])
            tmp_hf = float(meta[i].split(' ')[2]) * hf_factors[meta[i].split(' ')[3][0]]

            # only take lines with emission probability above prob_lim
            if tmp_prob < prob_lim or ',' in tmp_symb:
                continue

        # isomeric transitions are not included
        except ValueError:
            continue

        # make entries
        if tmp_symb not in res:
            res[tmp_symb] = OrderedDict()
            res[tmp_symb]['name'] = isp.element_table['names'][tmp_symb]
            res[tmp_symb]['Z'] = isp.element_table['Z'][tmp_symb]
            res[tmp_symb]['A'] = OrderedDict()

        # make entries for mass numbers
        if tmp_A not in res[tmp_symb]['A']:
            res[tmp_symb]['A'][tmp_A] = OrderedDict()
            res[tmp_symb]['A'][tmp_A]['reaction'] = None
            res[tmp_symb]['A'][tmp_A]['cross_section'] = None
            res[tmp_symb]['A'][tmp_A]['half_life'] = tmp_hf
            res[tmp_symb]['A'][tmp_A]['decay_mode'] = tmp_decay

        # make lists for lines and emission probabilities
        if 'lines' not in res[tmp_symb]['A'][tmp_A]:
            res[tmp_symb]['A'][tmp_A]['lines'] = []
        if 'probability' not in res[tmp_symb]['A'][tmp_A]:
            res[tmp_symb]['A'][tmp_A]['probability'] = []

        # sort emission lines by probability
        tmp_prob_sort = list(reversed(sorted(res[tmp_symb]['A'][tmp_A]['probability'])))
        ind = 0
        for p_sort in tmp_prob_sort:
            if tmp_prob <= p_sort:
                ind += 1
            else:
                break

        # write to result
        res[tmp_symb]['A'][tmp_A]['probability'].insert(ind, tmp_prob)
        res[tmp_symb]['A'][tmp_A]['lines'].insert(ind, tmp_e)

    # sort by atomic number Z
    res_sort = OrderedDict()

    # add meta data
    meta_data = 'Automated gamma table created on {}. '.format(time.asctime())
    meta_data += 'Contains gammas with energies between {} keV and {} keV with half life greater than {} days.' \
                 'The {} most prominent lines with probabilities above {} % are included.'.format(e_min, e_max,
                                                                                                  half_life, n_lines,
                                                                                                  prob_lim * 100)
    res_sort['meta_data'] = meta_data
    res_sort['isotopes'] = OrderedDict()

    # loop over all existing Z
    for j in range(1, 118):
        # loop over symbols
        for sym in res:
            if res[sym]['Z'] == j:
                res_sort['isotopes'][sym] = res[sym]

    if outfile is not None:
        with open(outfile, 'w') as out:
            yaml.dump(res_sort, out, default_flow_style=False)

    return res_sort


def read_spe(spe_path):
    """Parse a GammaVision .Spe text file.

    Parameters
    ----------
    spe_path : str or Path
        Path to the .Spe file

    Returns
    -------
    channels : ndarray
        Channel numbers
    counts : ndarray
        Count values per channel
    live_time : float or None
        Live time in seconds
    real_time : float or None
        Real time in seconds
    """
    spe_path = Path(spe_path)
    live_time = None
    real_time = None

    with spe_path.open("r", encoding="utf-8", errors="ignore") as f:
        lines = [line.strip() for line in f if line.strip()]

    meas_tim_idx = None
    for idx, line in enumerate(lines):
        if line.upper() == "$MEAS_TIM:":
            meas_tim_idx = idx
            break

    if meas_tim_idx is not None and meas_tim_idx + 1 < len(lines):
        timing = lines[meas_tim_idx + 1].split()
        if len(timing) >= 1:
            try:
                live_time = float(timing[0])
            except ValueError:
                pass
        if len(timing) >= 2:
            try:
                real_time = float(timing[1])
            except ValueError:
                pass

    data_idx = None
    for idx, line in enumerate(lines):
        if line.upper() == "$DATA:":
            data_idx = idx + 1
            break

    if data_idx is None:
        raise ValueError("No $DATA: section found in %s" % spe_path)

    first_data = lines[data_idx].split()
    if len(first_data) == 2 and all(tok.isdigit() for tok in first_data):
        start_channel, end_channel = map(int, first_data)
        count_lines = lines[data_idx + 1:]
    else:
        start_channel = 0
        count_lines = lines[data_idx:]

    counts = []
    for line in count_lines:
        if line.startswith("$"):
            break
        counts.extend(int(tok) for tok in line.split())

    if len(counts) == 0:
        raise ValueError("No count data found in %s" % spe_path)

    channels = np.arange(start_channel, start_channel + len(counts))
    return channels, np.array(counts, dtype=int), live_time, real_time


def read_gcal(gcal_path):
    """Parse a GammaVision .gcal XML energy-calibration file.

    Parameters
    ----------
    gcal_path : str or Path
        Path to the .gcal file

    Returns
    -------
    energy_cal : callable
        Function that maps channels to energy (keV)
    coeffs : list of float
        Calibration coefficients [c0, c1, c2]
    """
    tree = ET.parse(gcal_path)
    root = tree.getroot()
    coeffs_el = root.find(".//ENERGY/COEFFICIENTS")
    if coeffs_el is None or coeffs_el.text is None:
        raise ValueError("No ENERGY/COEFFICIENTS found in %s" % gcal_path)
    coeffs = [float(x) for x in coeffs_el.text.split()]

    def energy_cal(channels):
        c = np.asarray(channels, dtype=float)
        return coeffs[0] + coeffs[1] * c + coeffs[2] * c**2

    return energy_cal, coeffs


def read_geff(geff_path):
    """Parse a GammaVision .geff efficiency-calibration file.

    Parameters
    ----------
    geff_path : str or Path
        Path to the .geff file

    Returns
    -------
    eff_func : callable
        Interpolation function mapping energy (keV) to efficiency
    energies : ndarray
        Calibration point energies
    efficiencies : ndarray
        Measured efficiencies at calibration points
    """
    tree = ET.parse(geff_path)
    root = tree.getroot()

    points = root.findall(".//POINT")
    energies = []
    efficiencies = []
    for pt in points:
        vals = pt.text.split()
        e = float(vals[0])
        # GammaVision POINT format:
        # energy, energy_uncertainty, efficiency, efficiency_uncertainty, ...
        eff = float(vals[2]) if len(vals) >= 3 else float(vals[1])
        energies.append(e)
        efficiencies.append(eff)

    energies = np.array(energies)
    efficiencies = np.array(efficiencies)

    eff_func = interp1d(
        energies,
        efficiencies,
        kind="linear",
        fill_value=(efficiencies[0], efficiencies[-1]),
        bounds_error=False,
    )
    return eff_func, energies, efficiencies


def download_strlschv_table(outfile=None):
    """Download and parse the StrlSchV Anlage 4 table from the official XML source.

    Downloads from https://www.gesetze-im-internet.de/strlschv_2018/xml.zip,
    extracts the XML, parses the Anlage 4 table (Freigrenzen, Freigabewerte,
    Oberflächenkontamination, HRQ), and writes a YAML file.

    Parameters
    ----------
    outfile : str or Path, optional
        Path to write the YAML table. If None, overwrites the bundled table
        at irrad_spectroscopy/tables/strlschv_anlage4.yaml.

    Returns
    -------
    dict
        The parsed table data with 'meta' and 'isotopes' keys.
    """
    import io
    import re
    import urllib.request
    import zipfile

    url = "https://www.gesetze-im-internet.de/strlschv_2018/xml.zip"
    logger.info("Downloading StrlSchV XML from %s ...", url)

    req = urllib.request.Request(url, headers={"User-Agent": "irrad_spectroscopy/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        zip_bytes = resp.read()

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        xml_names = [n for n in zf.namelist() if n.endswith(".xml")]
        if not xml_names:
            raise RuntimeError("No XML file found in zip archive")
        xml_bytes = zf.read(xml_names[0])

    root = ET.fromstring(xml_bytes)
    tables = root.findall(".//table")

    # Find the Anlage 4 table by looking for the Radionuklid column
    anlage4_table = None
    for tbl in tables:
        entries = tbl.findall(".//entry")
        for e in entries[:5]:
            if (e.text or "").strip() == "Radionuklid":
                anlage4_table = tbl
                break
        if anlage4_table is not None:
            break

    if anlage4_table is None:
        raise RuntimeError("Could not find Anlage 4 table in XML")

    rows = anlage4_table.findall(".//row")
    isotope_re = re.compile(r"^([A-Z][a-z]?)-(\d+)(m?)$")

    def parse_number(s):
        s = s.strip()
        if not s or s == "UL":
            return None
        s = s.replace(",", ".").replace(" E+", "e+").replace(" E-", "e-").replace(" E", "e")
        try:
            return float(s)
        except ValueError:
            return None

    def parse_half_life(val, unit):
        v = parse_number(val)
        if v is None:
            return None
        unit = unit.strip().lower()
        factors = {"s": 1, "m": 60, "h": 3600, "d": 86400, "a": 365.25 * 86400, "y": 365.25 * 86400}
        if unit in factors:
            return v * factors[unit]
        return v

    data = {}
    for ri, row in enumerate(rows[3:], start=3):
        entries = row.findall("entry")
        if len(entries) < 16:
            continue
        vals = [(e.text or "").strip() for e in entries]

        name = vals[0].rstrip("+")
        m = isotope_re.match(name)
        if not m:
            continue

        elem = m.group(1)
        A = int(m.group(2))
        isomer = m.group(3) or ""

        bq = parse_number(vals[1])
        bq_g = parse_number(vals[2])
        hrq = parse_number(vals[3])
        surface = parse_number(vals[4])
        hl_sec = parse_half_life(vals[14], vals[15])

        key = f"{elem}-{A}"
        if isomer:
            key += isomer

        if key not in data:
            data[key] = {
                "element": elem,
                "A": A,
                "isomer": isomer if isomer else None,
                "Bq": bq,
                "Bq_g": bq_g,
                "HRQ": hrq,
                "surface_Bq_cm2": surface,
                "half_life_s": hl_sec,
                "half_life_raw": f"{vals[14]} {vals[15]}".strip() if vals[14] else None,
            }

    output = {
        "meta": {
            "source": "Strahlenschutzverordnung (StrlSchV) Anlage 4",
            "url": url,
            "description": "Freigrenzen and Freigabewerte for radioactive isotopes",
            "columns": {
                "Bq": "Freigrenze total activity (Bq)",
                "Bq_g": "Freigrenze uneingeschränkte Freigabe, spezifische (Bq/g)",
                "HRQ": "Aktivität HRQ (highly radioactive source threshold)",
                "surface_Bq_cm2": "Oberflächenkontamination (Bq/cm²)",
                "half_life_s": "Half-life in seconds",
                "half_life_raw": "Half-life as raw value with unit",
            },
        },
        "isotopes": data,
    }

    # Default: overwrite bundled table
    if outfile is None:
        outfile = Path(__file__).parent / "tables" / "strlschv_anlage4.yaml"
    out = Path(outfile)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        yaml.dump(output, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    logger.info("Written %d isotopes to %s", len(data), out)
    return output


METADATA_FILENAME = "metadata.yaml"

_GXML_NUMBER = r"([0-9]*\.?[0-9]+(?:[Ee][+-]?\d+)?)"


def _gxml_metadata(gxml_path):
    """Extract sample/geometry metadata from a GammaVision .gxml file.

    Only values that are not already stored in the .Spe file are collected
    (sample mass, sample-to-detector distance, sample identity and material
    data).  Measurement dates, live times and the spectrum itself are not
    duplicated.
    """
    try:
        text = Path(gxml_path).read_text(errors="ignore")
    except OSError:
        return {}

    meta = {}
    blocks = re.findall(r"<SAMPLE>\s*(.*?)</SAMPLE>", text, re.S)
    for block in reversed(blocks):
        if "<MASS" not in block and "<ID" not in block:
            continue
        m = re.search(r"<MASS[^>]*>\s*" + _GXML_NUMBER, block)
        if m:
            try:
                value = float(m.group(1))
            except ValueError:
                value = None
            if value is not None and value > 0:
                meta["mass_g"] = value
        m = re.search(r"<ID>\s*([^<]*)</ID>", block)
        if m:
            sample_id = m.group(1).strip()
            if sample_id and "no sample description" not in sample_id.lower():
                meta["sample_id"] = sample_id
        m = re.search(r"<MATERIAL\b[^>]*\bNAME=\"([^\"]*)\"", block)
        if m and m.group(1).strip():
            meta["material"] = m.group(1).strip()
        m = re.search(r"<VOLUME[^>]*>\s*" + _GXML_NUMBER, block)
        if m:
            try:
                value = float(m.group(1))
            except ValueError:
                value = None
            if value is not None and value > 0:
                meta["volume_cm3"] = value
        m = re.search(r"<DENSITY>\s*" + _GXML_NUMBER, block)
        if m:
            try:
                value = float(m.group(1))
            except ValueError:
                value = None
            if value is not None and value > 0:
                meta["density_g_cm3"] = value
        if meta:
            break

    exps = re.findall(r"<EXPSETUP>\s*(.*?)</EXPSETUP>", text, re.S)
    for block in reversed(exps):
        m = re.search(r"<SAM2DET>\s*" + _GXML_NUMBER, block)
        if m:
            try:
                value = float(m.group(1))
            except ValueError:
                value = None
            if value is not None and value > 0:
                meta["distance_cm"] = value
                break
    return meta


def _mass_from_gxml(gxml_path):
    """Extract sample mass (g) from a GammaVision .gxml SAMPLE block."""
    meta = _gxml_metadata(gxml_path)
    return meta.get("mass_g")


def _write_metadata_yaml(path, metadata, source_name=None):
    """Write *metadata* to a metadata.yaml file with a short header."""
    lines = [
        "# Sample/measurement metadata for this folder.",
        "# Values here take precedence over GammaVision .gxml/.txt/.xlsx metadata.",
    ]
    if source_name:
        lines.append(f"# Generated from {source_name}; edit as needed.")
    body = yaml.safe_dump(
        metadata, default_flow_style=False, allow_unicode=True, sort_keys=False
    )
    Path(path).write_text("\n".join(lines) + "\n" + body, encoding="utf-8")


def _read_metadata_yaml(path):
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        logger.warning("Could not read %s: %s", path, exc)
        return {}
    return data if isinstance(data, dict) else {}


def _metadata_mass_g(metadata):
    for key in ("mass_g", "sample_mass_g", "mass"):
        if key not in metadata:
            continue
        try:
            value = float(metadata[key])
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return None


def _metadata_distance_cm(metadata):
    for key in ("distance_cm", "distance"):
        if key not in metadata:
            continue
        try:
            value = float(metadata[key])
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return None


def _find_matching_gxml(folder, stem):
    """Return candidate .gxml paths matching a spectrum stem, best first."""
    gxmls = [
        p for p in Path(folder).glob("*.gxml")
        if "peaksearch" not in p.name.lower()
    ]
    exact = [p for p in gxmls if p.stem == stem]
    if not exact:
        exact = [
            p for p in gxmls
            if stem.startswith(p.stem) or p.stem.startswith(stem)
        ]
    if not exact and len(gxmls) == 1:
        exact = gxmls
    return exact


def _metadata_for_stem(metadata, stem):
    """Return metadata for *stem*, expanding an optional ``spectra`` mapping."""
    if not isinstance(metadata, dict):
        return {}
    spectra = metadata.get("spectra")
    if not isinstance(spectra, dict):
        return metadata
    base = {k: v for k, v in metadata.items() if k != "spectra"}
    entry = spectra.get(stem)
    if isinstance(entry, dict):
        base.update(entry)
    return base


def _build_metadata_from_gxml(folder, spe_stem):
    """Create a metadata mapping from matching .gxml files in *folder*.

    For folders with a single .Spe the mapping is flat.  When several spectra
    share a folder, values are stored under ``spectra: {<spe_stem>: {...}}`` so
    each spectrum keeps its own mass/distance.
    """
    folder = Path(folder)
    spes = sorted(folder.glob("*.Spe"))
    sources = []
    if len(spes) <= 1:
        for gxml_path in _find_matching_gxml(folder, spe_stem):
            meta = _gxml_metadata(gxml_path)
            if meta:
                return meta, gxml_path.name
        return {}, None
    spectra = {}
    for spe in spes:
        for gxml_path in _find_matching_gxml(folder, spe.stem):
            meta = _gxml_metadata(gxml_path)
            if meta:
                spectra[spe.stem] = meta
                sources.append(gxml_path.name)
                break
    if not spectra:
        return {}, None
    source_name = ", ".join(sources) if len(sources) <= 3 else f"{len(sources)} .gxml files"
    return {"spectra": spectra}, source_name


def read_folder_metadata(spe_path):
    """Read folder metadata, creating metadata.yaml from .gxml if absent.

    Parameters
    ----------
    spe_path : str or Path
        Spectrum file in the measurement folder.

    Returns
    -------
    (dict, str or None)
        Metadata mapping for this spectrum and a source description.
        ``({}, None)`` if no metadata is available or metadata reading is
        disabled in config.
    """
    if not get_config().get("paths", {}).get("read_mass_from_metadata", True):
        return {}, None
    spe_path = Path(spe_path)
    folder = spe_path.parent
    meta_path = folder / METADATA_FILENAME
    source = None

    if not meta_path.exists():
        meta, source_name = _build_metadata_from_gxml(folder, spe_path.stem)
        if meta:
            _write_metadata_yaml(meta_path, meta, source_name)
            source = f"{METADATA_FILENAME} (created from {source_name})"
            return _metadata_for_stem(meta, spe_path.stem), source
    if meta_path.exists():
        meta = _metadata_for_stem(_read_metadata_yaml(meta_path), spe_path.stem)
        if meta:
            return meta, source or METADATA_FILENAME
    return {}, None


def _metadata_reference(meta, folder, keys):
    """Resolve the first present metadata reference, preserving explicit null."""
    for key in keys:
        if key not in meta:
            continue
        value = meta.get(key)
        if value is None or str(value).strip().lower() in ("none", "null", ""):
            return None, True
        path = Path(str(value)).expanduser()
        if not path.is_absolute():
            path = (Path(folder) / path).resolve()
        return path, True
    return None, False


def read_metadata_reference_paths(spe_path):
    """Read optional calibration/efficiency/background overrides from metadata.

    Returns ``(calibration_path, efficiency_path, background_path,
    background_defined)``. Relative paths are resolved against the folder
    containing ``metadata.yaml``. An explicit null or ``none`` for
    ``background_file`` disables background subtraction; an absent key keeps
    normal auto-selection.
    """
    meta, _ = read_folder_metadata(spe_path)
    if not meta:
        return None, None, None, False
    folder = Path(spe_path).parent
    calibration, _ = _metadata_reference(meta, folder, (
        "calibration_file", "calibration_gcal", "calibration_path", "gcal_file"
    ))
    efficiency, _ = _metadata_reference(meta, folder, (
        "efficiency_file", "calibration_geff", "efficiency_path", "geff_file"
    ))
    background, background_defined = _metadata_reference(meta, folder, (
        "background_file", "background_path", "background_spectrum"
    ))
    return calibration, efficiency, background, background_defined


def _mass_from_text_report(txt_path):
    """Extract 'Mass: <value> g' from a GammaVision text report."""
    try:
        lines = Path(txt_path).read_text(errors="ignore").splitlines()
    except OSError:
        return None
    for i, line in enumerate(lines):
        if line.strip().rstrip(":").lower() != "mass":
            continue
        for nxt in lines[i + 1 : i + 6]:
            s = nxt.strip()
            if not s:
                continue
            m = re.search(
                r"([0-9]*\.?[0-9]+(?:[Ee][+-]?\d+)?)\s*"
                r"(?:±\s*[0-9.]+(?:[Ee][+-]?\d+)?\s*)?(kg|g|mg)\b",
                s,
                re.I,
            )
            if not m:
                m = re.search(r"([0-9]*\.?[0-9]+(?:[Ee][+-]?\d+)?)", s)
                if not m:
                    continue
                value = float(m.group(1))
                unit = ""
            else:
                value = float(m.group(1))
                unit = (m.group(2) or "").lower()
            if unit == "kg":
                value *= 1000.0
            elif unit == "mg":
                value /= 1000.0
            if value > 0:
                return value
    return None


def _mass_from_xlsx(xlsx_path):
    """Extract the first numeric value under a 'Masse [g]' column from xlsx."""
    import zipfile

    def _local(tag):
        return tag.rsplit("}", 1)[-1]

    def _col_of(ref):
        return "".join(ch for ch in ref if ch.isalpha())

    try:
        with zipfile.ZipFile(xlsx_path) as zf:
            names = zf.namelist()
            shared = []
            if "xl/sharedStrings.xml" in names:
                root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                for si in root:
                    if _local(si.tag) != "si":
                        continue
                    shared.append(
                        "".join((t.text or "") for t in si.iter() if _local(t.tag) == "t")
                    )
            sheet_name = None
            for n in names:
                if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"):
                    sheet_name = n
                    break
            if sheet_name is None:
                return None
            root = ET.fromstring(zf.read(sheet_name))
    except (OSError, KeyError, ValueError, Exception):
        return None

    def cell_value(cell):
        ctype = cell.attrib.get("t", "")
        v = next((c for c in cell if _local(c.tag) == "v"), None)
        if ctype == "s" and v is not None and v.text:
            try:
                return shared[int(v.text)]
            except (ValueError, IndexError):
                return None
        if ctype == "inlineStr":
            return "".join(
                (t.text or "") for t in cell.iter() if _local(t.tag) == "t"
            )
        if v is not None and v.text:
            try:
                return float(v.text)
            except ValueError:
                return v.text
        return None

    rows = []
    for elem in root.iter():
        if _local(elem.tag) == "row":
            rows.append({_col_of(c.attrib.get("r", "")): cell_value(c) for c in elem})
    target_col = None
    header_row = -1
    for r_idx, row in enumerate(rows):
        for col, val in row.items():
            if isinstance(val, str) and "masse" in val.lower() and "g" in val.lower():
                target_col = col
                header_row = r_idx
                break
        if target_col:
            break
    if not target_col:
        return None
    for row in rows[header_row + 1 :]:
        val = row.get(target_col)
        if isinstance(val, (int, float)) and val > 0:
            return float(val)
    return None


def read_sample_mass(spe_path):
    """Try to read the sample mass in grams from metadata in the same folder.

    Checks, in order:
      1. a ``metadata.yaml`` in the measurement folder (created from a matching
         .gxml if it does not exist yet),
      2. a GammaVision .gxml matching the spectrum filename (``<SAMPLE><MASS>``),
      3. a GammaVision text report containing a ``Mass:`` entry,
      4. an Excel sheet with a ``Masse [g]`` column.

    Returns ``(mass_g, source_description)`` or ``(None, None)``.
    """
    if not get_config().get("paths", {}).get("read_mass_from_metadata", True):
        return None, None
    spe_path = Path(spe_path)
    folder = spe_path.parent

    # 1. metadata.yaml (created from gxml when missing)
    meta, source = read_folder_metadata(spe_path)
    mass = _metadata_mass_g(meta) if meta else None
    if mass is not None:
        return mass, source

    # 2. matching gxml
    for path in _find_matching_gxml(folder, spe_path.stem):
        mass = _mass_from_gxml(path)
        if mass is not None:
            return mass, f"GammaVision gxml ({path.name})"

    # 3. GammaVision text report
    txts = [p for p in folder.glob("*.txt") if p.name != "analysis_log.txt"]
    txts.sort(key=lambda p: 0 if "report" in p.name.lower() else 1)
    for path in txts:
        mass = _mass_from_text_report(path)
        if mass is not None:
            return mass, f"GammaVision report ({path.name})"

    # 4. Excel absorption correction sheet
    for path in folder.glob("*.xlsx"):
        mass = _mass_from_xlsx(path)
        if mass is not None:
            return mass, f"Excel sheet ({path.name})"

    return None, None


def read_sample_distance(spe_path):
    """Read the sample-to-detector distance (cm) from folder metadata.

    Uses metadata.yaml (creating it from the matching .gxml if missing) and
    falls back to the matching .gxml itself.

    Returns ``(distance_cm, source_description)`` or ``(None, None)``.
    """
    if not get_config().get("paths", {}).get("read_mass_from_metadata", True):
        return None, None
    spe_path = Path(spe_path)
    meta, source = read_folder_metadata(spe_path)
    distance = _metadata_distance_cm(meta) if meta else None
    if distance is not None:
        return distance, source
    for path in _find_matching_gxml(spe_path.parent, spe_path.stem):
        meta = _gxml_metadata(path)
        distance = _metadata_distance_cm(meta)
        if distance is not None:
            return distance, f"GammaVision gxml ({path.name})"
    return None, None
