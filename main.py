import numpy as np
from numpy.ma.core import argmax
from scipy.io import wavfile
from scipy.fft import rfft, irfft, rfftfreq
from scipy.signal import butter
import matplotlib.pyplot as plt

(fs, data) = wavfile.read("./sound files/phonocomplet.wav")
# (fs, data) = wavfile.read("./sound files/PCGBBenjamin.wav")
Ts = 1/fs
t = np.arange(0, Ts*len(data), Ts)

# plt.plot(t, data)
# plt.xlabel("Time (s)")
# plt.show()
print(f"Sampling rate : {fs} Hz")

data_fft = rfft(data)
data_fft_idx = rfftfreq(data.size, d=1/fs)

# plt.yscale("log")
# plt.plot(data_fft_idx, np.abs(data_fft))
# plt.show()


# * Première approche calcul de BPM
# On relève naïvement un seuil du pic qui se produit à chaque période et on les compte

def  peak_counting_base(data_in, t_sig, thr):
    is_peak = False
    peak_counter = 0
    i = 0
    while i < len(data_in):
        point = data_in[i]
        if point >= thr and not is_peak:
            is_peak = True
            peak_counter += 1
            i += round(0.150 * fs) # on skip 150 ms
        if point < thr and is_peak:
            is_peak = False
        i+=1

    return (peak_counter/t_sig[-1])*60

BPM = peak_counting_base(data, t, 15000)

# Tout aussi naïvement, on pourrait penser que la fréquence la plus haute de la FFT est celle qu'on recherche
idx_max_fft = argmax(data_fft)
freq_max_fft = data_fft_idx[idx_max_fft]

print(f"La mesure temporelle seuillée donne {round(BPM)} BPM.\nEt la mesure du max de la FFT donne {round(freq_max_fft)} BPM")

"""
La mesure temporelle seuillée donne 90 BPM.
Et la mesure du max de la FFT donne 84 BPM

Et en regardant à l'oeil sur le plot on dirait plutôt entre 60 et 70 BPM, un premier problème est qu'on a pas un
nombre entier de période sur ce fichier. Ensuite le bruit peut causer d'autres pics ou ajouter de l'énergie à 
des fréquences.
Par exemple ce genre de signal @cas_pic_compte_double.png va compter double alors qu'il s'agit d'une seule période.
Rétroactivement on peut affiner cette méthode en passant 150ms en avant après la détection d'un pic. 
~(ça n'a pas changé le résultat)~ bug dans la logique de skip, la valeur passe à 68..
_Une période entière en 150ms indiquerait un 400 BPM, ce qui n'est pas possible._

Malgré leur simplicité, ces méthodes ne devraient pas être impactés par l'irrégularité des battements.
"""

# ! Ces fonctions modifient l'array in-place !

def normalize(data_in):
    data_in = data_in / np.max(data_in)
    return data_in

# * Premières étapes de filtrage

# * Passe-bas et suppression DC

def sup_dc(data_fft_in):
    data_fft_in[:2] = 0
    return data_fft_in

def low_pass(data_fft_in, freq_idx, frequency=200, fsamp=fs):
    cutoff_idx = -1
    for j in range(len(freq_idx)):
        if freq_idx[j] >= frequency:
            cutoff_idx = j
            break
    if cutoff_idx == -1 : raise ValueError("Given frequency has to be lower than Nyquist frequency.")
    data_fft_in[cutoff_idx:] = 0
    return data_fft_in


# * Décimation
"""
scipy fourni la fonction decimate, mais le but du TP est d'éviter les fonctions pré-faites de bibliothèques. 
On va donc reproduire son comportement

Downsample the signal after applying an anti-aliasing filter.
By default, an order 8 Chebyshev type I filter is used.

Le filtre de Chebyshev n'est pas très simple (polynomes orthogonaux avec cos et sin... c'est couteux en calculs) 
et ne sera pas fait pour l'instant. 

Cependant les autres filtres seront appliqués avant décimation.
"""

def decimation(data_in, factor=2):
    idx = np.arange(0, len(data_in), factor)
    return data_in[idx]


# * Application

data_fft = sup_dc(data_fft)
data_fft = low_pass(data_fft, data_fft_idx, 200)

reconstitution = irfft(data_fft)

n = 3
Tdecimate = Ts*3
decimated = normalize(decimation(reconstitution, n))


tdecimate = np.arange(0, Tdecimate*len(decimated), Tdecimate)
# plt.plot(tdecimate, decimated)
# plt.xlabel("Time (s)")
# plt.show()
print(f"New sampling rate : {round(fs/n)} Hz")

# * Shannon Energy function

def se(data_in):
    data_out = []
    epsilon = 10**(-12) # pour éviter log(0)
    for elt in data_in:
        data_out.append(-(elt**2)*np.log((elt**2)+epsilon))
    return np.array(data_out)

# Ces coefficients sont constants, on pourrait donc les calculer "ici" et juste les hardcoder sur le microcontroller.
def butter_coeff():
    return butter(2, 20, fs=round(fs/n)) # fréquence de coupure 20 Hz (trouvé dans un papier)

def apply_butter(data_in, coeff):
    b0, b1, b2 = coeff[0]
    a0, a1, a2 = coeff[1]
    data_out = np.zeros(shape=data_in.shape)
    for j in range(len(data_in)):
        x0 = data_in[j]
        x1 = data_in[j-1] if j >= 1 else 0
        x2 = data_in[j-2] if j >= 2 else 0
        y1 = data_out[j - 1] if j >= 1 else 0
        y2 = data_out[j - 2] if j >= 2 else 0
        data_out[j] = (b0*x0 + b1*x1 + b2*x2
                       - a1*y1 - a2*y2) / a0
    return data_out

# ! Le zero-phase implique une backward pass ce qui n'est pas faisable en temps réel
def zero_phase(data_in, coeff):
    data_out = apply_butter(data_in, coeff)
    reverse = data_out.copy()[::-1]
    data_out = apply_butter(reverse, coeff)

    return data_out[::-1]


coeffs_filtre = butter_coeff()

data = se(decimated)
data = zero_phase(data, coeffs_filtre)

plt.plot(tdecimate, data)
plt.xlabel("Time (s)")
plt.show()

print(f"Compteur naïf après traitement : {round(peak_counting_base(data, tdecimate, 0.15))} BPM")

"""
Compteur naïf après traitement : 60 BPM

On est beaucoup plus près de ce qu'on peut compter à la main, mais ça dépend encore d'un seuil qu'on choisi bien en 
regardant ces données spécifiques. On pourrait réfléchir à le définir statistiquement par rapport à la moyenne mais
encore une fois il y aurait un choix de facteur à faire à un moment.

Quant à l'écart due à la possible période incompléte, il est au maximum de Tcardiaque - Ts. 
Soit une erreur de _refaire en latex mon calcul manuscrit_
"""

# petit problème avec la fonction d'erreur, on verra plus tard
# def f(x, nb_pic):
#     return (x - Ts)/((nb_pic+1)*x-Ts)
#
# def plot_erreur_relative():
#     x = np.arange(30, 150, 2)
#     plt.plot(x, f(x, ))

# plt.plot(rfftfreq(data.size, d=n/fs), np.abs(rfft(data)))
# plt.show()


def find_windows(data_in):
    low_quantile = np.quantile(data_in, 0.80)
    high_quantile = np.quantile(data_in, 0.85) # valeurs à ajuster

    is_window = False
    indexes = []
    for i in range(len(data_in)):
        elt = data_in[i]
        if elt < low_quantile and is_window:
            is_window = False
            end_idx = i
            indexes.append((start_idx, end_idx))
        elif elt > high_quantile and not is_window:
            is_window = True
            start_idx = i

    return indexes

windows = find_windows(data)

plt.plot(np.arange(0, 1, 0.05), [np.quantile(data, k) for k in np.arange(0, 1, 0.05)])
plt.show()

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(data, label="signal")
for i, (start, end) in enumerate(windows):
    ax.axvspan(start, end, color="tab:orange", alpha=0.3, label="intervalle" if i == 0 else None)

plt.show()

def noise_threshold(env, k=1.5):
    med = np.median(env)
    mad = np.median(np.abs(env - med))
    return med + k * 1.4826 * mad      # 1.4826 : MAD -> écart-type si gaussien

def find_windows_noise_floor(data_in):
    thr = noise_threshold(data_in)
    is_window = False
    indexes = []
    for i in range(len(data_in)):
        elt = data_in[i]
        if elt > thr and not is_window:
            is_window = True
            start_idx = i
        elif elt < thr and is_window:
            is_window = False
            end_idx = i
            indexes.append((start_idx, end_idx)) # TODO : handle starting in a window
    return indexes

windows = find_windows_noise_floor(data)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(data, label="signal")
for i, (start, end) in enumerate(windows):
    ax.axvspan(start, end, color="tab:orange", alpha=0.3, label="intervalle" if i == 0 else None)

plt.show()