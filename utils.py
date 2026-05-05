import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import seaborn as sns

def split_location_to_numeric(y_location):
    """Converteix location strings a números per usar com target."""
    if isinstance(y_location, pd.Series):
        locations = y_location.values
    else:
        locations = np.array(y_location)

    # Crear mapa de location a número
    unique_locations = np.unique(locations)
    location_to_num = {loc: idx for idx, loc in enumerate(unique_locations)}

    # Convertir
    y_numeric = np.array([location_to_num[loc] for loc in locations])

    return y_numeric, location_to_num

def numeric_to_row_col(numeric_value, n_rows=18, n_cols=23):
    fila = numeric_value // n_cols
    columna = numeric_value % n_cols
    return fila, columna

def location_to_coordinates(y_location):

    if isinstance(y_location, pd.Series):
        locations = y_location.values
    else:
        locations = np.array(y_location)

    X_coords = np.zeros(len(locations), dtype=float)
    Y_coords = np.zeros(len(locations), dtype=float)

    for i, loc in enumerate(locations):
        loc_str = str(loc).strip()
        column_letter = loc_str[0].upper()
        row_number = int(loc_str[1:])

        X_coords[i] = ord(column_letter) - ord('A')  # A=0, B=1, ..., W=22
        Y_coords[i] = row_number                       # 1, 2, 3, ..., 15

    return X_coords, Y_coords

def buildHeatMap(predictions, rows=18, columns=23, sigma=2):
    # Crear matriu 18x23 (files x columnes)
    heatmap = np.zeros((rows, columns))

    X_pred = predictions[:, 0]  # columna
    Y_pred = predictions[:, 1]  # fila

    # Contar prediccions per cada cel·la
    for x_pred, y_pred in zip(X_pred, Y_pred):
         for row in range(18):
            for col in range(23):
                # Distància euclidiana
                dist_sq = (col - x_pred)**2 + (row - y_pred)**2
                # Gaussiana
                gaussian_value = np.exp(-dist_sq / (2 * sigma**2))
                heatmap[row, col] += gaussian_value

    return heatmap

def plot_heatmap(heatmap, title="Heatmap", cmap='YlOrRd', figsize=(14, 8), fontsize_ticks=8):
    """
    Dibuixa un heatmap.

    Args:
        heatmap: Matriu numpy (18x23)
        title: Títol del gràfic
        cmap: Mapa de colors (default: 'YlOrRd')
        figsize: Mida de la figura (default: (14, 8))
        fontsize_ticks: Mida font dels eixos (default: 8)
    """
    plt.figure(figsize=figsize)
    column_labels = [chr(ord('A') + i) for i in range(23)]  # A a U
    sns.heatmap(
        heatmap,
        cmap=cmap,
        cbar_kws={'label': 'Intensitat'},
        annot=True,
        fmt='.2f',
        linewidths=0.5,
        linecolor='gray',
        xticklabels=column_labels,
        yticklabels=[str(i) for i in range(1,19)]
    )

    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Columna (A-W)', fontsize=12)
    plt.ylabel('Fila (0-17)', fontsize=12)

    plt.xticks(fontsize=fontsize_ticks)
    plt.yticks(fontsize=fontsize_ticks)

    plt.tight_layout()
    plt.show()

def plot_heatmap_with_background(heatmap, image_path,
                                  extent=(113, 750, 90, 590),
                                  title="Heatmap amb imatge de fons",
                                  cmap='YlOrRd', figsize=(14, 8)):

    # Carregar imatge
    img = mpimg.imread(image_path)

    fig, ax = plt.subplots(figsize=figsize)
    # Mostrar imatge de fons
    ax.imshow(img, extent=[0, 1, 0, 1], aspect='auto', zorder=1)
    # Calcular la posició del heatmap sobre la imatge
    # extent donat en píxels, convertir a coordenades normalitzades
    img_height, img_width = img.shape[:2]

    left = extent[0] / img_width
    right = extent[1] / img_width
    bottom = 1 - (extent[3] / img_height)  # Invertir Y
    top = 1 - (extent[2] / img_height)

    # Dibuixar heatmap amb transparència
    im = ax.imshow(heatmap, extent=[left, right, bottom, top],
                   cmap=cmap, alpha=0.6, zorder=2, aspect='auto')

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, label='Intensitat')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    plt.tight_layout()
    plt.show()