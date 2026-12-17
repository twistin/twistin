"""Genera la cabecera del perfil: el espectrograma de una nota de guitarra
dibujado como una matriz de puntos, con un parcial armónico por fila y el
tiempo en horizontal. Sale en dos versiones, para modo claro y modo oscuro.

Uso:
    python banner.py                     # nota sintética (Karplus-Strong)
    python banner.py mi_nota.wav 110 La2 # tu grabación, su fundamental en Hz y su nombre

Dependencias: numpy, cairocffi y, solo para grabaciones, soundfile y librosa.
"""
import sys
from pathlib import Path

import numpy as np
import cairocffi as cairo

SAMPLE_RATE = 22050
N_FFT = 4096        # más que el 1024 habitual: hace falta resolución para separar armónicos cada 110 Hz
HOP_LENGTH = 441    # 20 ms por columna
DURACION = 4.0      # segundos analizados desde el ataque
N_PARCIALES = 32
TOP_DB = 60.0       # rango dinámico representado

# Geometría de la imagen (en píxeles lógicos; el PNG sale al doble)
W, H, ESCALA = 1280, 320, 2
X0, X1 = 40, 1240
CELDA = 6
Y_H1 = 256          # fila del primer armónico; los demás van hacia arriba

TEMAS = {
    "dark": dict(fondo=(0, 0, 0), tinta=(0.95, 0.95, 0.95), gris=(0.45, 0.45, 0.45), acento=(1.0, 0.23, 0.19)),
    "light": dict(fondo=(1, 1, 1), tinta=(0.07, 0.07, 0.07), gris=(0.55, 0.55, 0.55), acento=(0.88, 0.13, 0.11)),
}


def cuerda_sintetica(f0=110.0, posicion=1 / 7, amortiguamiento=0.996, semilla=7):
    """Karplus-Strong: una ráfaga de ruido que recorre un bucle de retardo y se va suavizando.
    Pulsar en 1/7 de la cuerda atenúa los armónicos 7, 14, 21 y 28, como en una guitarra real."""
    rng = np.random.default_rng(semilla)
    N = int(round(SAMPLE_RATE / f0))
    ruido = rng.uniform(-1, 1, N)
    excitacion = ruido - np.roll(ruido, int(round(N * posicion)))
    n = int((DURACION + 0.5) * SAMPLE_RATE)
    y = np.zeros(n)
    y[:N] = excitacion
    for i in range(N + 1, n):
        y[i] = amortiguamiento * 0.5 * (y[i - N] + y[i - N - 1])
    return y / np.abs(y).max()


def cargar_grabacion(ruta):
    import soundfile as sf
    import librosa
    y, sr = sf.read(ruta, always_2d=True)       # [T, C]
    y = y.mean(axis=1)                          # mono: [T]
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
    ataque = int(np.argmax(np.abs(y) > 0.5 * np.abs(y).max()))
    inicio = max(0, ataque - int(0.005 * SAMPLE_RATE))
    return y[inicio:] / np.abs(y).max()


def matriz_parciales(y, f0):
    """Devuelve [N_PARCIALES, columnas] con valores de 0 a 1 (escala en dB de TOP_DB de rango)."""
    columnas = int(DURACION * SAMPLE_RATE / HOP_LENGTH)
    y = np.pad(y, (0, N_FFT + columnas * HOP_LENGTH))
    ventana = np.hanning(N_FFT)
    tramas = np.stack([y[j * HOP_LENGTH: j * HOP_LENGTH + N_FFT] * ventana for j in range(columnas)])
    mag = np.abs(np.fft.rfft(tramas, axis=1))   # [columnas, N_FFT // 2 + 1]
    freqs = np.fft.rfftfreq(N_FFT, 1 / SAMPLE_RATE)
    M = np.zeros((N_PARCIALES, columnas))
    for k in range(1, N_PARCIALES + 1):
        banda = np.abs(freqs - k * f0) < 0.25 * f0
        M[k - 1] = mag[:, banda].max(axis=1)
    db = 20 * np.log10(M / M.max() + 1e-12)
    return np.clip(1 + db / TOP_DB, 0, 1)


def texto(ctx, x, y, s, familia, tam, color, peso=cairo.FONT_WEIGHT_NORMAL, derecha=False, espaciado=0.0):
    ctx.select_font_face(familia, cairo.FONT_SLANT_NORMAL, peso)
    ctx.set_font_size(tam)
    ctx.set_source_rgb(*color)
    ancho = sum(ctx.text_extents(c)[4] + espaciado for c in s) - espaciado
    x = x - ancho if derecha else x
    for c in s:
        ctx.move_to(x, y)
        ctx.show_text(c)
        x += ctx.text_extents(c)[4] + espaciado


def dibujar(M, salida, tema, rotulo_izq, rotulo_der):
    t = TEMAS[tema]
    sup = cairo.ImageSurface(cairo.FORMAT_RGB24, W * ESCALA, H * ESCALA)
    ctx = cairo.Context(sup)
    ctx.scale(ESCALA, ESCALA)
    ctx.set_source_rgb(*t["fondo"])
    ctx.paint()

    filas, columnas = M.shape
    cx = lambda j: X0 + j * CELDA + CELDA / 2
    cy = lambda k: Y_H1 - k * CELDA

    # Retícula: un punto mínimo en cada celda
    ctx.set_source_rgba(*t["gris"], 0.35)
    for k in range(filas):
        for j in range(columnas):
            ctx.new_sub_path()
            ctx.arc(cx(j), cy(k), 0.45, 0, 2 * np.pi)
    ctx.fill()

    # Datos: el radio de cada punto es la amplitud del parcial en ese instante
    for k in range(filas):
        ctx.set_source_rgb(*(t["acento"] if k == 0 else t["tinta"]))
        for j in range(columnas):
            v = M[k, j]
            if v > 0.02:
                ctx.new_sub_path()
                ctx.arc(cx(j), cy(k), 0.3 + 2.3 * v ** 1.6, 0, 2 * np.pi)
        ctx.fill()

    mono, sans = "DejaVu Sans Mono", "Inter"
    texto(ctx, X1 + 8, cy(0) + 3.5, "h1", mono, 9, t["acento"])
    texto(ctx, X1 + 8, cy(filas - 1) + 3.5, f"h{filas}", mono, 9, t["gris"])

    # Eje de tiempo
    ctx.set_source_rgb(*t["gris"])
    ctx.set_line_width(0.75)
    ctx.move_to(X0, 272)
    ctx.line_to(X1, 272)
    ctx.stroke()
    for i in range(int(DURACION * 4) + 1):
        x = X0 + i * (X1 - X0) / (DURACION * 4)
        ctx.move_to(x, 272)
        ctx.line_to(x, 272 + (5 if i % 4 == 0 else 2.5))
        ctx.stroke()
        if i % 4 == 0:
            s = f"{i // 4} s" if i == DURACION * 4 else str(i // 4)
            texto(ctx, x - 3, 290, s, mono, 9.5, t["gris"])

    # Rótulos
    texto(ctx, X0, 44, "TWISTIN", sans, 20, t["tinta"], cairo.FONT_WEIGHT_BOLD, espaciado=4)
    texto(ctx, X1, 44, "guitarra · código · sonido · ia", mono, 11, t["gris"], derecha=True)
    texto(ctx, X0, 310, rotulo_izq, mono, 10, t["gris"])
    texto(ctx, X1, 310, rotulo_der, mono, 10, t["gris"], derecha=True)

    sup.write_to_png(str(salida))


if __name__ == "__main__":
    aqui = Path(__file__).parent
    if len(sys.argv) > 1:
        ruta, f0 = sys.argv[1], float(sys.argv[2])
        nota = sys.argv[3] if len(sys.argv) > 3 else ""
        y, origen = cargar_grabacion(ruta), Path(ruta).name
    else:
        f0, nota = 110.0, "La2"
        y, origen = cuerda_sintetica(f0), "karplus-strong · pulsación en 1/7 de la cuerda"
    M = matriz_parciales(y, f0)
    izq = f"{nota} · {f0:.2f} Hz · {N_PARCIALES} parciales · sr {SAMPLE_RATE} · n_fft {N_FFT}".lstrip(" ·")
    for tema in TEMAS:
        dibujar(M, aqui / f"banner-{tema}.png", tema, izq, origen)
    print("Cabeceras generadas en", aqui)
