#This is an adaptation of the first individual assignment. A voice signal is recorded, sampled, windowed, and Fourier transformed.
# The magnitude spectrum is plotted artistically via discrete colorful bars to create a space ship image of the voice signal. 
# Finally, as per the assignment, the Andromeda-Bohr-Pauli zone reflects all EM radiation, and therefore the final image
# is mirrored to create a reflection of the spaceship in the Andromeda-Bohr-Pauli zone.


from logging import root

import numpy as np
from scipy.ndimage import label
import sounddevice as sd
import matplotlib.pyplot as plt
from IPython.display import Audio
from scipy.io import wavfile
import time
import tkinter as tk
import scipy.signal as signal
import seaborn as sns
sns.set_style("white")


#useful constants
fs = 44100 
# As discussed in lecture, this frequency in Hz is high enough to cover the full spectrum of human hearing, 
# since the max frequency humans can hear is roughly 20kHz. 
# The Nyquist theorem states that the sampling frequency must be at least twice the maximum frequency of the signal to avoid aliasing,
#  so 44.1kHz is a common choice for audio applications.


#Resampling function designed during an earlier hands on exercise. Resamples the signal to a 
# new frequency f = fs_target/fs_orig using scipy.signal.resample_poly
# which first upsamples the signal, applies an LPF, and then downsamples again
def resample_to(x, fs_orig, fs_target):
    up = fs_target 
    down = fs_orig
    return signal.resample_poly(x, up, down)

#Standard moving average filter which will smoothen the incoming data, and thus also act as a low-pass filter
# As the order of the filter increases, the cutoff frequency of the LPF decreases and the filter is much more aggressive
def moving_average_lowpass_filter(data, order):
    impulse_response = np.zeros(order)
    for i in range(order):
        impulse_response[i] = 1/order

    #convolve input signal with the impulse response. The mode "same" is used to keep the signal length identical
    averagedSignal = np.convolve(data,impulse_response, mode = 'same')
    return averagedSignal

def recording_popup(root,label,duration):
    if duration >0:
        label.config(text=f"Recording . . .")
        duration -= 1
        root.after(1000,recording_popup,root,label, duration-1)
    else:
        root.destroy()

def plot_bars(ax,new_x,flipped_BarHeights,flipped_Colors, linewidth=18):
    for x2, height, color in zip(new_x, flipped_BarHeights, flipped_Colors):
        ax.plot([x2, x2], [-height, height], color=color, linewidth=linewidth)
    ax.axis("off")
    ax.set_xlim(-1, num_bars)
    ax.set_ylim(-1, 1)

def plot_stars(ax,num_bars,n=50,ylim = (-1, 1)):
    x_stars = np.random.uniform(-1, num_bars, n)
    y_stars = np.random.uniform(ylim[0], ylim[1], n)
    colors = np.random.choice(['white', 'lightgray', 'silver'], size=n)
    ax.scatter(x_stars, y_stars, color=colors, s=2,zorder=0)
#Recording the voice signal. Make a popup to let the user see when the recording is going on
def record_voice_signal(duration = 5):
    root = tk.Tk()
    root.title("Recording Voice Signal")
    root.geometry("300x100")
    
    label = tk.Label(root,font = ("Helvetica",12))
    label.pack(expand=True)

    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    recording_popup(root,label,duration)
    root.mainloop()
    sd.wait()
    recording = recording.flatten()
    wavfile.write("Spaceship_name.wav", fs, recording)
    return recording

def spaceship_image_from_voice_signal_pipeline(recording,num_bars=40, Mirror=False):
    #Before doing an FFT, use a Hann window to avoid spectral leakage. 
    # The Hann window is a type of window function that tapers the signal to zero at the edges.
    # By windowing the signal with a function that starts and ends at 0, we remove discontinuities at the edges and make the signal period in a sense, which then
    # prevents spectral leakage
    window = signal.windows.hann(len(recording))
    windowed_recording = recording * window

    fftValues= np.fft.fft(windowed_recording)
    recordingLength = len(windowed_recording)
    freq = np.fft.fftfreq(recordingLength, 1/fs)
    freq = np.fft.fftshift(freq)
    fftValues = np.fft.fftshift(fftValues)
    fftValues = np.abs(fftValues)/recordingLength
    fftValues = moving_average_lowpass_filter(fftValues,20)
    fftValues = 20*np.log10(np.abs(fftValues))
    #only keep positive frequencies
    fftValues = fftValues[freq>0]
    freq = freq[freq>0]

    smooth_fourier = moving_average_lowpass_filter(fftValues,25)
    hilbertTransform_smoothFourier = signal.hilbert(smooth_fourier)
    hilbertEnvelope_smoothFourier = np.abs(hilbertTransform_smoothFourier)
    smooth_fourier_envelope = hilbertEnvelope_smoothFourier[(freq>=0) & (freq<=4000)]

    #the bars are made via splitting the data into N buckets and taking the mean value of the data for that bucket.
    new_BucketLength = len(smooth_fourier_envelope)/num_bars
    new_BarHeights = np.zeros(num_bars)

    for bucketNumber in range(num_bars):
        new_BarHeights[bucketNumber] = np.mean(smooth_fourier_envelope[int(bucketNumber*new_BucketLength):int((bucketNumber+1)*new_BucketLength)])
    new_BarHeights = new_BarHeights/np.max(new_BarHeights) #normalize the bar heights to be between 0 and 1
    new_Colors = plt.cm.Blues(np.linspace(0, 1, num_bars)) 
    new_x = np.arange(num_bars)
    
    if Mirror:
        new_BarHeights = new_BarHeights[::-1]
        new_Colors = new_Colors[::-1]
    return new_x, new_BarHeights, new_Colors, num_bars

def spaceship_outline_modulation(bar_heights,num_bars, Mirror=False):
    position = np.linspace(0, 1, num_bars)
    spaceship_outline = np.where(position < 0.8, 1, np.sqrt((1-position)/0.2))
    if Mirror:
        spaceship_outline = spaceship_outline[::-1]
    bar_heights = bar_heights * (0.6 + 0.4 * spaceship_outline)
    return bar_heights

recording = record_voice_signal()
new_x, new_BarHeights, new_Colors, num_bars = spaceship_image_from_voice_signal_pipeline(recording,num_bars=40)


#To simulate the Andromeda-Bohr-Pauli zone, we mirror the spaceship image
# to create a reflection of the spaceship in the Andromeda-Bohr-Pauli zone. 
flipped_BarHeights = new_BarHeights[::-1]
flipped_Colors = new_Colors[::-1]


#To closer resemble a spaceship, we can modulate the bar heights with an outline of a spaceship. The first 80% of the ship remains the same, but the last 20%
# is tapered such that the shape ends at a point. A square root is used to give a more rounded shape. A higher exponent value could be used to give a sharper edge. 
# The outline is scaled such that the voice recording is still the main/dominant shaper of the spaceship.
new_BarHeights = spaceship_outline_modulation(new_BarHeights,num_bars, Mirror=False)
flipped_BarHeights = spaceship_outline_modulation(flipped_BarHeights,num_bars, Mirror=True)


fig, (ax1,ax2) = plt.subplots(2,1,figsize=(15, 6),facecolor = "black")
plot_bars(ax1,new_x,new_BarHeights,new_Colors, linewidth=18)
ax1.set_title("Spaceship Image of Voice Signal", color="white")
plot_bars(ax2,new_x,flipped_BarHeights,flipped_Colors, linewidth=18)
plot_stars(ax2,num_bars,n=150, ylim = (-1, 1))
ax2.set_title("Modulated Spaceship Image With Stars", color="white")
plt.tight_layout()
plt.show()


fig_final,ax_final = plt.subplots(1,1,figsize=(15, 3),facecolor = "black")
plot_bars(ax_final,new_x,flipped_BarHeights,flipped_Colors, linewidth=18)
plot_stars(ax_final,num_bars,n=150, ylim = (-1, 1))
ax_final.set_xlim(-1, num_bars)
ax_final.set_ylim(-1, 1)
plt.tight_layout()
plt.show()
