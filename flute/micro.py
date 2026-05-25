import vtk
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import rfft, rfftfreq
import glob
import os


DATA_DIR = "./flute_cl"
PATH_PATTERN = "test_*.vti"
MICROPHONE_COORD = (90.0, 430.0, 0.0)
DT = 4.25e-4
FS = int(1 / DT)


def extract_acoustics_vtk():
    search_path = os.path.join(DATA_DIR, PATH_PATTERN)
    file_list = sorted(glob.glob(search_path))

    if not file_list:
        print("problème dossier/fichier")
        return

    rho_values = []

    reader = vtk.vtkXMLImageDataReader()

    reader.SetFileName(file_list[0])
    reader.Update()
    output_data = reader.GetOutput()

    locator = vtk.vtkPointLocator()
    locator.SetDataSet(output_data)
    locator.BuildLocator()
    point_id = locator.FindClosestPoint(MICROPHONE_COORD)


    for f in file_list:
        reader.SetFileName(f)
        reader.Update()
        current_output = reader.GetOutput()

        rho_array = current_output.GetPointData().GetArray("p")
        if not rho_array:
            raise ValueError("problème rho")

        rho_val = rho_array.GetTuple1(point_id)
        rho_values.append(rho_val)

    signal = np.array(rho_values)

    signal_acoustique = signal - np.mean(signal)

    if np.max(np.abs(signal_acoustique)) > 0:
        signal_norm = signal_acoustique / np.max(np.abs(signal_acoustique))
    else:
        signal_norm = signal_acoustique


    start_idx = int(len(signal_norm) * 0.10)
    signal_stable = signal_norm[start_idx:]

    n = len(signal_stable)

    window = np.hanning(n)
    signal_windowed = signal_stable * window

    yf = rfft(signal_windowed) / n
    amplitude_lineaire = np.abs(yf)
    xf = rfftfreq(n, DT)

    idx_max = np.argmax(amplitude_lineaire)
    freq_fondamentale = xf[idx_max]

    time_axis = np.linspace(start_idx * DT, (start_idx + n) * DT, n)

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 1, 1)
    plt.plot(time_axis, signal_stable, color='teal', label="Signal analysé")
    plt.title("Signal Acoustique Temporel (Régime stabilisé)")
    plt.xlabel("Temps (s)")
    plt.ylabel("Amplitude")
    plt.grid(True)

    plt.subplot(2, 1, 2)
    plt.plot(xf, amplitude_lineaire, color='crimson', linewidth=1.5)

    plt.title(f"Spectre de Fréquences (Fondamentale : {freq_fondamentale:.2f} Hz)")
    plt.xlabel("Fréquence (Hz)")
    plt.ylabel("Amplitude (Linéaire)")

    plt.xlim(100, 4000)
    plt.grid(True)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    extract_acoustics_vtk()