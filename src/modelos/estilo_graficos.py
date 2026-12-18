"""
Colores y estilo común de los gráficos de evaluación.
"""
import matplotlib.pyplot as plt
import seaborn as sns

# Configuración global para visualizaciones
PALETA_COLORES = {
    "principal": "#4e79a7",
    "secundario": "#f28e2c",
    "terciario": "#e15759",
    "cuaternario": "#76b7b2",
    "complementario": "#59a14f",
    "neutral": "#edc949",
    "acento": "#af7aa1",
    "gris": "#9c9c9c"
}


# Estilos para plots
ESTILO_PLOT = {
    "figsize": (10, 6),
    "dpi": 100,
    "fontsize": 10,
    "titulo_fontsize": 14,
    "etiqueta_fontsize": 12,
    "grid": True,
    "style": "whitegrid"
}


def configurar_estilo_plots():
    """
    Configura el estilo global para los plots.
    """
    sns.set(style=ESTILO_PLOT["style"])
    plt.rcParams.update({
        'font.size': ESTILO_PLOT["fontsize"],
        'axes.titlesize': ESTILO_PLOT["titulo_fontsize"],
        'axes.labelsize': ESTILO_PLOT["etiqueta_fontsize"],
        'xtick.labelsize': ESTILO_PLOT["fontsize"],
        'ytick.labelsize': ESTILO_PLOT["fontsize"],
        'legend.fontsize': ESTILO_PLOT["fontsize"],
        'figure.figsize': ESTILO_PLOT["figsize"],
        'figure.dpi': ESTILO_PLOT["dpi"]
    })
