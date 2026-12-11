import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader, Subset
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report, f1_score
from sklearn.impute import SimpleImputer
from sklearn.utils.class_weight import compute_class_weight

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

        sequences.append(torch.tensor(sequence, dtype=torch.float32))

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
# GESTION DES SEQUENCES DE LONGUEURS DIFFERENTES
# ==========================================

def collate_fn(batch):
    # Séparer les données du batch
    sequences = [item[0] for item in batch]

    static = torch.stack([item[1] for item in batch])

    lengths = torch.tensor([len(seq) for seq in sequences], dtype=torch.long)

    padded_sequences = pad_sequence(sequences, batch_first=True, padding_value=0)

    if len(batch[0]) == 3:

        labels = torch.stack([item[2] for item in batch])
        labels = labels.long()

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

def impute_static_data(static_data, train_idx):
    """
    Remplace les valeurs manquantes par la médiane
    calculée uniquement sur les données d'entraînement.
    """

    imputer = SimpleImputer(strategy="median")

    columns = ["length", "width"]

    # Calcul des médianes sur le train uniquement
    imputer.fit(static_data.iloc[train_idx][columns])

    # Application aux données complètes
    static_data = static_data.copy()

    static_data[columns] = imputer.transform(
        static_data[columns]
    )

    return static_data, imputer


def normalize_data(sequences, static_data, train_idx, val_idx):
    """
    Normalise les trajectoires AIS et les données statiques.

    Les scalers sont ajustés uniquement sur les données
    d'entraînement pour éviter la fuite de données.
    """

    # 1. NORMALISATION DES TRAJECTOIRES AIS
    trajectory_scaler = StandardScaler()

    # Variables à normaliser :
    # north, east, sog et elapsed
    feature_indices = [0, 1, 2, 7]

    # Récupération des observations réelles du train
    train_observations = np.concatenate([sequences[i].numpy()[:, feature_indices] for i in train_idx], axis=0)

    # Ajustement sur les données d'entraînement
    trajectory_scaler.fit(train_observations)

    normalized_sequences = []

    for sequence in sequences:

        sequence = sequence.clone()

        # Normalisation des 4 variables sélectionnées
        sequence[:, feature_indices] = torch.tensor(trajectory_scaler.transform(sequence[:, feature_indices].numpy()), dtype=torch.float32)

        normalized_sequences.append(sequence)

    # 2. NORMALISATION DES DONNEES STATIQUES
    static_scaler = StandardScaler()

    # Ajustement uniquement sur les données train
    static_scaler.fit(static_data.iloc[train_idx][["length", "width"]])

    normalized_static = static_data.copy()

    normalized_static[["length", "width"]] = (static_scaler.transform(static_data[["length", "width"]]))

    return normalized_sequences, normalized_static, trajectory_scaler, static_scaler


# AJOUT DES INDICATEURS DE VALEURS MANQUANTES
def add_static_missing(static_data, static_missing):
    """
    Combine les dimensions des bateaux avec les
    indicateurs de valeurs manquantes.
    """

    static_features = pd.concat(
        [
            static_data[["length", "width"]],
            static_missing[["length", "width"]]
        ],
        axis=1
    )

    # Renommer les colonnes pour plus de clarté
    static_features.columns = [
        "length",
        "width",
        "length_missing",
        "width_missing"
    ] # crée un tableaud de 4 colonnes

    return static_features.astype(np.float32)

#-----------------------------------------------------------------------------------------
# ==========================================
# CONSTRUCTION DU MODELE
# ==========================================

class VesselRNN(nn.Module): # convention pyTorch : se baser sur nn.Module (voir projet pacman d'intro a l'ia, on avait fait ça (fichier architecture.py))
    
    def __init__(self, input_size=11, hidden_size=32, num_layers=1):#, output_size=10):
        
        super(VesselRNN, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        """ de GRU à BiGRU, juste changer le dersnier argument en TRUE"""
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True, bidirectional=True) #, dropout=0.2) # batch_first permet d'utiliser un truc de forme (batch_size, seq, features)
        # batch first permet d'utiliser un truc de forme (batch_size, seq, features)
        # input size = 11 par défaut : nombre de features dans une track sequence (voir fonction create_sequences)
        # hidden size: j'ai mis 32 mais on peut tester d'autres valeurs
        # num_layers = 1 : a investiguer
        # je suis pas sur mais je pense que on regarde le temps qui s'écoule donc dans un seul sens
        #  dropout=0.2, a tester, a priori c'est pour regler a quel point il retient l'info entre les elements du track

        self.static_net = nn.Sequential(
            nn.Linear(4, 16),  # multilayer perceptron avec 4 input (largeur et longueur + ceux manquants) et 16 paramètres cachés
            nn.ReLU()          # fonction d'activation
            )

        # Fusion des deux branches
        self.classifier = nn.Sequential(
            #nn.Linear(32 + 16, 32),        # GRU
            nn.Linear(64 + 16, 32),         # BiGRU
            nn.ReLU(),
            nn.Linear(32, 6) # 6 = nombre de classe de bateaux
        )

        
    def forward(self, x, lengths, static):
        # BRANCHE 1 : TRAJECTOIRE (=GRU)
        packed_sequences = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        
        packed_output, hidden = self.gru(packed_sequences)  # [0] donne output et [1] donne le hidden state

        # on donne les packed sequence donc le GRU sait ou s'arrête chaque séquence
        # il place le resultat, indépedant de la longueur de la track, dans hidden[-1]
        # (dans output il y a les 32 params A CHAQUE ETAPE donc ça fait taille 37 puisque c'est paddé)
        # (mais nous on veut juste les 32 paramètres à la fin, juste après le dernier track non nul, et ça se trouve dans hidden[-1])

        #result_gru = hidden[-1]    # GRU
        result_gru = torch.cat((hidden[-2], hidden[-1]), dim=1)     # BiGRU
        
        #output, output_lengths = pad_packed_sequence(packed_output, batch_first=True)

        # BRANCHE 2 : DIMENSIONS (=statique)
        result_static = self.static_net(static)

        # Fusion des deux branches
        combined = torch.cat((result_gru, result_static), dim=1) # torch.cat() concatène les deux vecteurs.
        # dim=1 signifie qu'on les assemble horizontalement, pour chaque bateau.
        # 32 (GRU) + 16 (statique) = 48-> correspond vecteurs dusionnés 
        # 64 (BiGRU) + 16 (statique) = 80-> correspond vecteurs dusionnés 
                    
        output = self.classifier(combined) # renvoie 6 sorties (type bateaux)
        
        return output

   


class VesselDataset(Dataset):
    """
    obectif : associer à chaque bateau sa trajectoire, ses dimensions et son label.
    """

    def __init__(self, sequences, static_data, labels=None):

        self.sequences = sequences
        self.static_data = torch.tensor(static_data.to_numpy(dtype=np.float32), dtype=torch.float32)

        if labels is not None:
            self.labels = torch.tensor(labels, dtype=torch.long)
        else:
            self.labels = None

    def __len__(self):
        # Nombre total de bateaux
        return len(self.sequences)

    def __getitem__(self, idx):

        # Trajectoire du bateau
        sequence = self.sequences[idx]

        # Dimensions du bateau
        static = self.static_data[idx]

        if self.labels is not None:
            label = self.labels[idx]
            return sequence, static, label

        return sequence, static



# principe de foncitonnement :
# 1. on pad les track d'entrée : ça ajoute des 0 sur les tracks qui sont plus courtes que la track de longueur
#    max, ce qui permet d'avoir un tensor pytorch de dimension uniforme (sinon on peut pas créer le tenseur)
# 2. on sépare en batch (à implementer)
# 3. on envoie un batch (=un certain nombre de track) dans forward, ce qui donne l'output du modele
# 4. dans le forward on utilse pack_padded_sequences, ça permet de dire au GRU d'ignorer les 0 dans le tenseur
# 5. on calcule la loss du batch
# 6. on utilise cette loss pour modifier les parametres

# ==========================================
# CONSTRUCTION DU DATALOAD
# ==========================================

def create_data_loaders(sequences, static_data, labels, train_idx, val_idx, batch_size=32):

    # Dataset complet
    dataset = VesselDataset(sequences, static_data, labels)

    # Séparation entraînement / validation
    train_dataset = Subset(dataset, train_idx)
    val_dataset = Subset(dataset, val_idx)

    # DataLoader entraînement
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    # DataLoader validation
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    return train_loader, val_loader

# ==========================================
# ENTRAINEMENT DU MODELE
# ==========================================


def train_model(train_loader, val_loader, labels, train_idx, num_epochs=20):
    """
    Objectif : faire apprendre au réseau à reconnaître 
                les types de bateaux à partir des trajectoires AIS  
                et des dimensions des bateaux.
    train_loader = contient les données d'entrainement
    val_loader = contient les données de validation
    num_epochs = nombre de fois que le modèle parcourt l'ensemble des données d'entrainement 
    """

    model = VesselRNN()
    
    # Fonction de perte : mesure l'erreur de classification.
    criterion = nn.CrossEntropyLoss()
        
    # Optimiseur : ajuste les poids du réseau pour réduire l'erreur.
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)    

    # Boucle d'entraînement
    for epoch in range(num_epochs):

        model.train()
        total_loss = 0

        for sequences, lengths, static, labels in train_loader:

            # 1. Réinitialiser les gradients
            optimizer.zero_grad()

            # 2. Prédictions
            outputs = model(sequences, lengths, static)

            # 3. Calcul de la perte
            loss = criterion(outputs, labels)

            # 4. Calcul des gradients
            loss.backward()

            # 5. Mise à jour des poids
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)
        
        model.eval()
        val_loss = 0
        correct = 0
        total = 0

        val_true = []
        val_preds = []

        # Boucle de validation
        with torch.no_grad():

            for sequences, lengths, static, labels in val_loader:

                outputs = model(sequences, lengths, static)

                loss = criterion(outputs, labels)
                val_loss += loss.item()

                predictions = outputs.argmax(dim=1)

                correct += (predictions == labels).sum().item()
                total += labels.size(0)

                val_true.extend(labels.cpu().numpy())
                val_preds.extend(predictions.cpu().numpy())

        average_val_loss = val_loss / len(val_loader)
        accuracy = correct / total

        # F1 = qualité et précision du modèle
        f1_macro = f1_score(val_true, val_preds, average="macro", zero_division=0)
        # intéressant pour vérifier que ton modèle reconnaît correctement les six types de bateaux.
        f1_weighted = f1_score(val_true, val_preds, average="weighted", zero_division=0)
        # ait une moyenne en tenant compte du nombre d'exemples dans chaque classe.
        
        print(
            f"Epoch [{epoch+1}/{num_epochs}] "
            f"- Train loss: {average_loss:.4f} "
            f"- Val loss: {average_val_loss:.4f} "
            f"- Val accuracy: {accuracy:.2%}"
            f"- F1 macro: {f1_macro:.4f} "
            f"- F1 weighted: {f1_weighted:.4f}"
        )

    return model

# ==========================================
# MATRICE DE CONFUSION  
# ==========================================

def get_predictions(model, val_loader):
    # permet d'obtenir les prédiction afin de construire la matrice de confusion

    model.eval()

    val_true = []
    val_preds = []

    with torch.no_grad():
        for sequences, lengths, static, labels in val_loader:

            outputs = model(sequences, lengths, static)
            predictions = outputs.argmax(dim=1)

            val_true.extend(labels.cpu().numpy())
            val_preds.extend(predictions.cpu().numpy())

    return val_true, val_preds

def matrice_confusion(val_true, val_preds, class_names):
    """
    Permet de déterminer quels sont les erreurs majoritaires
    entre les détermination des types de bateaux
    """
    n_classes = len(class_names)

    cm = confusion_matrix(val_true, val_preds, labels=np.arange(n_classes))
    
    confusion_df = pd.DataFrame(cm, index=class_names, columns=class_names)

    print("\n========== MATRICE DE CONFUSION ==========")
    print(confusion_df)

    return cm



# ==========================================
# MAIN  
# ==========================================

"""
        Élément	                        État actuel
-----------------------------------------------------
Chargement des données	                    Fait
Préparation des trajectoires	            Fait
Préparation des dimensions	                Fait
Encodage des labels	                        Fait
Séparation train/validation	                Fait
GRU	                                        Défini
Réseau pour longueur/largeur	            Défini 
Fusion des deux branches	                Fait
Couche de classification	                Fait
Fonction de perte	                        Fait
Optimisation des poids	                    Fait
Entraînement et validation	                Fait
construire ton VesselDataset                Fait
construireton DataLoader                    Fait
matrice de confusion                        Fait

Améliorer les modèle                        
    1. Normaliser les données               Fait
       (les variables 
       n'ont pas les mêmes échelles 
       -> vitesse, distance, temps...)
    2. Ajouter les données manquantes       Fait
       (mettre indicateurs de longueur
        et largeur manquante) 
    3. Modifier GRU                         Fait mais improvement pas ouf (très léger)
       (essayer GRU bidirectionnel
       = BiGRU)
    4 .Gérer déséquilibre de ckasse
       (utiliser poids si des catégories
        sont sous-représentées)

GRU lit chaque trajectoire dans un seul sens (début vers fin)
BiGRU lit la séquence dans les deux sens.
"""

if __name__ == "__main__":

    # 1. Préparation des données
    (
        sequences,
        static_data,
        static_missing,
        labels,
        label_encoder,
        class_names,
        train_idx,
        val_idx
    ) = prepare_all_data(
        train_tracks,
        train_static,
        train_labels
    )

    # 2. Imputation des valeurs manquantes et Normalisation
    static_data, imputer = impute_static_data(static_data, train_idx)
    sequences, static_data, trajectory_scaler, static_scaler = normalize_data(sequences, static_data, train_idx, val_idx)

    # 3. Ajout des indicateurs de valeurs manquantes
    static_data = add_static_missing(
        static_data,
        static_missing
    )

    # 4. Création des DataLoaders
    train_loader, val_loader = create_data_loaders(
        sequences,
        static_data,
        labels,
        train_idx,
        val_idx,
        batch_size=32
    )

    # 5. Vérification du premier batch
    sequences_batch, lengths, static_batch, labels_batch = next(iter(train_loader))

    # 6. Entraînement du modèle
    model = train_model(
        train_loader,
        val_loader,
        labels,
        train_idx,
        num_epochs=20
    )

    # 7. Matrice de confusion
    val_true, val_preds = get_predictions(model, val_loader)
    cm = matrice_confusion(val_true, val_preds, class_names)
