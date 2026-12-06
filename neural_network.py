import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder

import starter_code as sc

"""
Un Neural Network est un algorithme qui apprend automatiquement
des relations entre des données d'entrée et une sortie.

NN - GRU - Gated Recurrent Unit: simple mais Intéressant pour 
identifier des comportements qui se développent sur plusieurs heures
(pour la vitesse).

Parce que la longueur et la largeur ne sont pas des informations temporelles. Elles ne changent pas au cours de la trajectoire.

Il est donc plus logique de traiter :
    - Les mouvements avec un GRU.
    - Les dimensions avec un petit réseau classique.
    - Puis de fusionner les deux représentations.
C'est une architecture appelée Multi-Input Neural Network.
"""

# Chargement des fichiers CSV
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

sc.DATA_DIR = os.path.join(PROJECT_DIR, "Data")

(
    train_tracks,
    train_static,
    train_labels,
    test_tracks,
    test_static
) = sc.load_data(data_dir=sc.DATA_DIR)


# ==========================================
# PREPARATION DES TRAJECTOIRES
# ==========================================

def create_sequence(track):

    # Trier les observations dans l'ordre chronologique
    track = track.sort_values("t")

    # Récupérer les variables
    lat = track["lat"].to_numpy(dtype=np.float32)
    lon = track["lon"].to_numpy(dtype=np.float32)

    sog = track["sog"].to_numpy(dtype=np.float32)
    cog = track["cog"].to_numpy(dtype=np.float32)
    heading = track["heading"].to_numpy(dtype=np.float32)

    time = track["t"].to_numpy(dtype=np.float32)

    # 1. Positions GPS relatives
    lat0 = lat[0]
    lon0 = lon[0]

    north = (lat - lat0) * 111320
    east = ((lon - lon0) * 111320 * np.cos(np.radians(lat0)))

    # 2. Temps écoulé
    elapsed = (time - time[0]) / 60.0

    # 3. Encodage circulaire des angles
    # sin et cos car 359° et 1_ correspondent à 
    # des directions proches alors qu'il y a une différence numérique
    cog_rad = np.radians(cog)
    heading_rad = np.radians(heading)

    cog_sin = np.sin(cog_rad)
    cog_cos = np.cos(cog_rad)

    heading_sin = np.sin(heading_rad)
    heading_cos = np.cos(heading_rad)

    # 4. Indicateurs de valeurs manquantes
    sog_missing = np.isnan(sog).astype(np.float32)
    cog_missing = np.isnan(cog).astype(np.float32)
    heading_missing = np.isnan(heading).astype(np.float32)

    # 5. Remplacement des valeurs manquantes
    sog = np.nan_to_num(sog, nan=0.0)

    cog_sin = np.nan_to_num(cog_sin, nan=0.0)
    cog_cos = np.nan_to_num(cog_cos, nan=0.0)

    heading_sin = np.nan_to_num(heading_sin, nan=0.0)
    heading_cos = np.nan_to_num(heading_cos, nan=0.0)

    # 6. Construction de la séquence
    sequence = np.column_stack([

        north,
        east,
        sog,
        cog_sin,
        cog_cos,
        heading_sin,
        heading_cos,
        elapsed,

        sog_missing,
        cog_missing,
        heading_missing

    ])

    sequence = np.nan_to_num(sequence, nan=0.0, posinf=0.0, neginf=0.0)

    return sequence.astype(np.float32)


def build_sequences(tracks, track_ids):
    # Toutes les séquences ont des longueurs différentes.
    # Donc ceci permet de transformer toute trajectoire en matrice de 11 vraiables

    sequences = []

    # Regrouper les observations par trajectoire
    grouped_tracks = {
        track_id: group
        for track_id, group in tracks.groupby("track_id")
    }

    # Transformer chaque trajectoire
    for track_id in track_ids:

        track = grouped_tracks[track_id]

        sequence = create_sequence(track)

        sequences.append(sequence)

    return sequences

def build_static_features(static, track_ids):
    # Pour length et width

    # Récupérer longueur et largeur
    data = static.reindex(track_ids)[
        ["length", "width"]
    ].copy()

    # Identifier les valeurs manquantes
    missing = data.isna().astype(np.float32)

    return data, missing


# ==========================================
# DATASET PYTORCH
# ==========================================

class VesselDataset(Dataset):

    def __init__(self, sequences, static_features, labels=None):

        self.sequences = sequences

        self.static_features = torch.tensor(static_features, dtype=torch.float32)

        self.labels = None

        if labels is not None:

            self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):

        return len(self.sequences)

    def __getitem__(self, index):

        sequence = torch.tensor(self.sequences[index], dtype=torch.float32)

        static = self.static_features[index]

        if self.labels is None:

            return sequence, static

        return sequence, static, self.labels[index]


# ==========================================
# GESTION DES SEQUENCES DE LONGUEURS DIFFERENTES
# ==========================================

def collate_fn(batch):

    sequences = [item[0] for item in batch]

    static = torch.stack([item[1] for item in batch])

    lengths = torch.tensor([len(seq) for seq in sequences], dtype=torch.long)

    padded_sequences = pad_sequence(sequences, batch_first=True)

    if len(batch[0]) == 3:

        labels = torch.stack([item[2] for item in batch])

        return padded_sequences, lengths, static, labels

    return padded_sequences, lengths, static


# ==========================================
# PREPARATION DES LABELS
# ==========================================


def prepare_labels(train_labels):
    """
    Encode les labels textuels en entiers.
    """
    label_encoder = LabelEncoder()

    labels = label_encoder.fit_transform(
        train_labels["label"]
    )

    class_names = label_encoder.classes_

    print("\n========== CLASSES ==========")
    for i, name in enumerate(class_names):
        print(f"{i} : {name}")

    print("Nombre de classes :", len(class_names))

    return labels, label_encoder, class_names


def split_data(sequences, labels, train_labels):
    """
    Sépare les données en train et validation
    en gardant les navires distincts.
    """
    groups = train_labels["vessel_id"].to_numpy()

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_idx, val_idx = next(
        splitter.split(sequences, labels, groups)
    )

    train_vessels = set(groups[train_idx])
    val_vessels = set(groups[val_idx])

    common_vessels = train_vessels.intersection(val_vessels)

    print("\n========== DATA SPLIT ==========")
    print("Tracks entraînement :", len(train_idx))
    print("Tracks validation :", len(val_idx))
    print("Navires communs :", len(common_vessels))

    return train_idx, val_idx


def prepare_all_data(train_tracks, train_static, train_labels):
    """
    Prépare les séquences, les variables statiques,
    les labels et les indices train/validation.
    """

    # 1. Récupération des identifiants
    track_ids = train_labels.index.to_numpy()

    # 2. Construction des séquences
    sequences = build_sequences(
        train_tracks,
        track_ids
    )

    # 3. Préparation des variables statiques
    static_data, static_missing = build_static_features(
        train_static,
        track_ids
    )

    # 4. Préparation des labels
    labels, label_encoder, class_names = prepare_labels(
        train_labels
    )

    # 5. Séparation train / validation
    train_idx, val_idx = split_data(
        sequences,
        labels,
        train_labels
    )

    return (sequences, static_data, static_missing, labels, label_encoder, class_names, train_idx, val_idx)


#-----------------------------------------------------------------------------------------

if __name__ == "__main__":
    sequences, static_data, static_missing, labels, label_encoder, class_names, train_idx, val_idx = prepare_all_data(train_tracks, train_static, train_labels)