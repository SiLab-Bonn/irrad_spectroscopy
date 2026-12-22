"""Plotting functions for gamma spectroscopy."""
import os
import numpy as np


def _rel(path):
    try:
        return os.path.relpath(str(path))
    except ValueError:
        return str(path)


def plot_signal_vs_background(
    energies,
    sig_counts,
    bg_scaled,
    net_counts,
    sig_live,
    bg_live,
    scale,
    output_path,
    show=False,
):
    """Plot signal, background, and net spectrum in 3 panels.

    Parameters
    ----------
    energies : ndarray
        Energy values (keV)
    sig_counts : ndarray
        Signal counts
    bg_scaled : ndarray
        Background counts (scaled)
    net_counts : ndarray
        Net counts (signal - background)
    sig_live : float
        Signal live time (seconds)
    bg_live : float
        Background live time (seconds)
    scale : float
        Background scale factor
    output_path : str or Path
        Output file path
    show : bool
        Show plot interactively
    """
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    pos = net_counts > 0
    net_min = max(net_counts[pos].min() * 0.5, 1) if pos.any() else 1

    axes[0].plot(
        energies, sig_counts, marker=".", markersize=1.5, lw=0,
        ls="none", color="C0",
    )
    axes[0].set_ylabel("Counts")
    axes[0].set_title(f"Signal measurement ({sig_live / 3600:.1f} h live time)")
    axes[0].set_yscale("log")
    sig_pos = sig_counts[sig_counts > 0]
    axes[0].set_ylim(bottom=max(sig_pos.min() * 0.5, 1) if len(sig_pos) > 0 else 1)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        energies, bg_scaled, marker=".", markersize=1.5, lw=0,
        ls="none", color="C1",
    )
    axes[1].set_ylabel("Counts")
    axes[1].set_title(f"Background ({bg_live / 3600:.1f} h live time, scaled by {scale:.4f})")
    axes[1].set_yscale("log")
    bg_pos = bg_scaled[bg_scaled > 0]
    axes[1].set_ylim(bottom=max(bg_pos.min() * 0.5, 1) if len(bg_pos) > 0 else 1)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(
        energies, net_counts, marker=".", markersize=1.5, lw=0,
        ls="none", color="C2",
    )
    axes[2].axhline(0, color="k", lw=0.5, ls="--")
    axes[2].set_ylabel("Net counts")
    axes[2].set_xlabel("Energy / keV")
    axes[2].set_title("Signal - Background")
    axes[2].set_yscale("log")
    axes[2].set_ylim(bottom=net_min)
    axes[2].grid(True, alpha=0.3)

    fig.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.08, hspace=0.35)
    plt.savefig(str(output_path))
    print(f"Signal vs Background plot saved to {_rel(output_path)}")
    if show:
        plt.show()
    else:
        plt.close()


def plot_combined(
    energies,
    sig_counts,
    bg_scaled,
    output_path,
    show=False,
    title="Signal + Background (scaled)",
    found_peaks=None,
    scale=1.0,
    activities=None,
):
    """Overlay signal and (scaled) background on a single log-y plot.

    Mirrors the interactive "Signal + Background" view of the HTML peak report:
    both spectra share the same (corrected) energy axis so common peaks line up.

    Parameters
    ----------
    energies : ndarray
        Corrected energy values (keV), shared by signal and background.
    sig_counts : ndarray
        Signal counts.
    bg_scaled : ndarray or None
        Scaled background counts (same length as ``energies``).
    output_path : str or Path
        Output PDF path.
    show : bool
        Show plot interactively.
    title : str
        Plot title.
    found_peaks : dict, optional
        Fitted peaks (as returned by ``fit_peaks``) used for annotations.
    activities : dict, optional
        Per-peak activity info; peaks with activity > mda_bq are marked.
    """
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(13, 7))

    sig = np.asarray(sig_counts, dtype=float)
    bg = None if bg_scaled is None else np.asarray(bg_scaled, dtype=float)

    # Replace non-positive values with NaN so they are ignored on a log axis.
    sig_plot = np.where(sig > 0, sig, np.nan)
    bg_plot = None if bg is None else np.where(bg > 0, bg, np.nan)

    ax.plot(energies, sig_plot, lw=0.5, color="C0", label="Signal", zorder=3)
    if bg_plot is not None:
        ax.plot(
            energies, bg_plot, lw=0.5, color="C1",
            label=f"Background (scaled x{scale:.4f})", zorder=2,
        )

    ax.set_yscale("log")
    if bg is not None:
        all_pos = np.concatenate([sig[sig > 0], bg[bg > 0]])
    else:
        all_pos = sig[sig > 0]
    if len(all_pos) > 0:
        ax.set_ylim(bottom=max(all_pos.min() * 0.5, 1), top=all_pos.max() * 3)

    ax.set_xlabel("Energy / keV")
    ax.set_ylabel("Counts")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    # Annotate prominent fitted peaks (mirrors the HTML combined view).
    if found_peaks:
        heights = []
        for pk in found_peaks.values():
            try:
                heights.append(float(pk["peak_fit"]["popt"][-1]))
            except (KeyError, TypeError, IndexError):
                continue
        max_h = max(heights) if heights else 0.0
        for name, pk in found_peaks.items():
            try:
                popt = pk["peak_fit"]["popt"]
                mu = float(popt[0])
                height = float(popt[-1])
            except (KeyError, TypeError, IndexError):
                continue
            if max_h > 0 and height < 0.05 * max_h:
                continue
            ax.axvline(mu, color="C2", lw=0.4, ls=":", alpha=0.6, zorder=1)
            ax.annotate(
                name.replace("_", "-"),
                xy=(mu, 0.98), xycoords=("data", "axes fraction"),
                rotation=90, fontsize=6, ha="center", va="top",
                color="C2",
            )
        if activities:
            marker_label_used = False
            for name, pk in found_peaks.items():
                act = activities.get(name) or {}
                mda = act.get("mda_bq")
                try:
                    if mda is None or float(act.get("activity", 0)) <= float(mda):
                        continue
                    mu = float(pk["peak_fit"]["popt"][0])
                    height = float(pk["peak_fit"]["popt"][-1])
                except (KeyError, TypeError, IndexError, ValueError):
                    continue
                # Use the signal level at the peak position as marker height.
                idx = int(np.argmin(np.abs(np.asarray(energies) - mu)))
                y_mark = max(float(sig[idx]), height, 1.0)
                ax.scatter(
                    [mu], [y_mark], s=42, marker="o",
                    facecolor="#00bcd4", edgecolor="white", linewidth=0.8,
                    zorder=7, label=None if marker_label_used else "Peaks above MDA",
                )
                marker_label_used = True

    ax.legend(loc="upper right")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.93, bottom=0.10)
    fig.savefig(str(output_path), dpi=120)
    print(f"Combined signal+background plot saved to {_rel(output_path)}")
    if show:
        plt.show()
    else:
        plt.close()


def plot_fitted(energies, net_counts, found_peaks, bkg, output_path, show=False, title=None,
                activities=None):
    """Plot fitted spectrum with peak fits.

    Parameters
    ----------
    energies : ndarray
        Energy values (keV)
    net_counts : ndarray
        Net counts
    found_peaks : dict
        Fitted peak data
    bkg : callable
        Background interpolation function
    output_path : str or Path
        Output file path
    show : bool
        Show plot interactively
    title : str, optional
        Plot title
    activities : dict, optional
        Per-peak activity info; peaks with activity > mda_bq are marked.
    """
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from irrad_spectroscopy.spectroscopy import gauss, lin

    fig, ax = plt.subplots(figsize=(14, 7))

    mask = net_counts > 0
    ax.plot(
        energies[mask], net_counts[mask],
        marker=".", markersize=1.5, lw=0, ls="none",
        color="steelblue", alpha=0.7, label="Net spectrum", zorder=2,
    )

    try:
        bkg_vals = bkg(energies)
    except ValueError:
        # interpolator bounds can differ from the energy axis by rounding
        _bkg_x = np.asarray(getattr(bkg, "x", energies), dtype=float)
        bkg_vals = bkg(np.clip(energies, _bkg_x.min(), _bkg_x.max()))
    ax.plot(
        energies, bkg_vals,
        color="goldenrod", lw=1.0, ls="--",
        label="Interpolated background", zorder=3,
    )

    colors = plt.cm.tab10(np.linspace(0, 1, min(len(found_peaks), 10)))
    color_cycle = [colors[i % len(colors)] for i in range(len(found_peaks))]
    marker_label_used = False

    for (name, pk), color in zip(
        sorted(found_peaks.items(), key=lambda x: x[1]["peak_fit"]["popt"][0]),
        color_cycle,
    ):
        popt = pk["peak_fit"]["popt"]
        mu, sigma, height = popt
        low_e, high_e = pk["peak_fit"]["int_lims"]
        bkg_type = pk["background"]["type"]
        bkg_popt = pk["background"]["popt"]

        x_fit = np.linspace(low_e, high_e, 200)
        gauss_vals = gauss(x_fit, mu, sigma, height)
        bkg_local = (
            lin(x_fit, *bkg_popt) if bkg_type == "local"
            else np.full_like(x_fit, bkg_popt[1])
        )
        total = gauss_vals + bkg_local

        ax.fill_between(x_fit, total, bkg_local, color=color, alpha=0.25, zorder=4)
        ax.plot(x_fit, total, color="red", lw=1.2, ls="--", zorder=5)
        ax.plot(x_fit, bkg_local, color="k", lw=0.8, ls=":", zorder=5)

        label_text = f"{name}\n{mu:.1f} keV"
        y_text = height + bkg_local[np.argmin(np.abs(x_fit - mu))]
        if activities:
            act = activities.get(name) or {}
            mda = act.get("mda_bq")
            try:
                if mda is not None and float(act.get("activity", 0)) > float(mda):
                    ax.scatter(
                        [mu], [max(y_text, 1.0)], s=42, marker="o",
                        facecolor="#00bcd4", edgecolor="white", linewidth=0.8,
                        zorder=7,
                        label=None if marker_label_used else "Peaks above MDA",
                    )
                    marker_label_used = True
            except (TypeError, ValueError):
                pass
        ax.annotate(
            label_text, xy=(mu, y_text), xytext=(0, 12),
            textcoords="offset points", fontsize=6, ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.8),
            arrowprops=dict(arrowstyle="->", color="gray", lw=0.5), zorder=6,
        )

    ax.set_xlabel("Energy / keV", fontsize=12)
    ax.set_ylabel("Counts", fontsize=12)
    ax.set_title(title or "Background-Subtracted Spectrum with Peak Fits", fontsize=13)
    ax.set_yscale("log")
    data_max = net_counts[mask].max() if mask.any() else 1
    ax.set_ylim(bottom=max(net_counts[mask].min() * 0.3, 1), top=data_max * 3)
    ax.set_xlim(left=max(energies[0], 0))
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, which="major", alpha=0.3)

    fig.subplots_adjust(left=0.07, right=0.98, top=0.93, bottom=0.10)
    plt.savefig(str(output_path), dpi=150)
    print(f"Fitted plot saved to {_rel(output_path)}")
    if show:
        plt.show()
    else:
        plt.close()


def plot_raw(energies, counts, output_path, show=False, title=None):
    """Plot raw spectrum.

    Parameters
    ----------
    energies : ndarray
        Energy values (keV)
    counts : ndarray
        Count values
    output_path : str or Path
        Output file path
    show : bool
        Show plot interactively
    title : str, optional
        Plot title
    """
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        energies, counts, marker=".", markersize=1.5, lw=0,
        ls="none", color="steelblue",
    )
    ax.set_xlabel("Energy / keV")
    ax.set_ylabel("Counts")
    ax.set_title(title or "Raw Spectrum")
    ax.set_yscale("log")
    ax.set_ylim(bottom=max(counts[counts > 0].min() * 0.5, 1))
    ax.grid(True, alpha=0.3)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.10)
    plt.savefig(str(output_path))
    print(f"Raw plot saved to {_rel(output_path)}")
    if show:
        plt.show()
    else:
        plt.close()


def plot_net(energies, net_counts, output_path, show=False, title=None):
    """Plot background-subtracted (net) spectrum.

    Parameters
    ----------
    energies : ndarray
        Energy values (keV)
    net_counts : ndarray
        Net counts
    output_path : str or Path
        Output file path
    show : bool
        Show plot interactively
    title : str, optional
        Plot title
    """
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6))
    pos = net_counts > 0
    ax.plot(
        energies[pos], net_counts[pos], marker=".", markersize=1.5,
        lw=0, ls="none", color="seagreen",
    )
    ax.set_xlabel("Energy / keV")
    ax.set_ylabel("Net counts")
    ax.set_title(title or "Background-Subtracted")
    ax.set_yscale("log")
    ax.set_ylim(bottom=max(net_counts[pos].min() * 0.5, 1) if pos.any() else 1)
    ax.grid(True, alpha=0.3)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.10)
    plt.savefig(str(output_path))
    print(f"Net plot saved to {_rel(output_path)}")
    if show:
        plt.show()
    else:
        plt.close()
