Text-Motion Retrieval (TMR)

Ce projet a été réalisé dans le cadre de la Semaine Challenge Data. L'objectif est de développer un système de recherche capable d'associer des descriptions textuelles à des mouvements humains correspondants (Text-Motion Retrieval). 


Équipe : Amar Lassal, Ayoub Tarek, Yanis Ghazi, Moussa Diarrassouba, Leon Zhu 


Architecture du ModèleLe modèle repose sur une architecture Dual Encodeur inspirée de CLIP pour aligner les représentations de texte et de mouvement dans un espace latent commun de dimension 512.

Encodeur de Texte : Utilise DistilBERT (transformeur pré-entraîné) pour transformer les caractères en tokens. Une couche linéaire avec activation GELU projette la sortie du premier token (CLS) vers l'espace de 512 dimensions.

Encodeur de Mouvement : Traite les données de mouvement (384 dimensions d'entrée) via un Transformer Encoder avec un encodage positionnel sinusoïdal pour préserver l'ordre des frames. La sortie finale est une moyenne pondérée projetée en 512 dimensions.

Fonction de Perte (CLIP Loss) : Une perte contrastive symétrique avec une température ($\tau$) apprise par le modèle pour maximiser la similarité entre les paires positives et l'éloigner des paires négatives. 


Configuration et EntraînementLe projet utilise une stratégie d'entraînement optimisée pour la stabilité et la performance :

Dégel Progressif : Le modèle BERT est gelé pendant les 10 premières époques pour stabiliser les autres couches avant d'être affiné.

Optimisation : Utilisation d'un Warmup LR pour le démarrage et de groupes d'optimiseurs avec un taux d'apprentissage réduit pour BERT.

Augmentation de Données : Application de bruit gaussien et de masquage temporel (Time Masking) pour améliorer la robustesse.

Hyperparamètres clés : Batch size de 128, dimension d'encastrement de 512, et un maximum de 40 époques avec Early Stopping.


Résultats (Métriques de Rappel)Les performances ont été évaluées sur un dataset de 18 054 échantillons:

Recall@1 : Précision top-1 rigoureuse.

Recall@5 : Forte pertinence dans le top-5.

Recall@10 : Alignement réussi pour plus de 3/4 des requêtes.

La convergence optimale a été atteinte à l'époque 31.



Installation et Utilisation

PrérequisLes bibliothèques suivantes sont nécessaires:torch (PyTorch)transformers (HuggingFace)numpy, pandas, matplotlib, tqdm

Structure des DonnéesLe code s'attend à trouver les données dans le répertoire /kaggle/input/tmr-text-motion-retrieval/data/data avec les sous-dossiers suivants:

motions/ : Fichiers de données de mouvement.

texts/ : Descriptions textuelles.

test/ : Données pour l'inférence.


Exécution

Ouvrez le notebook notebook_Gr_Akatsuki.ipynb.

Le script détecte automatiquement votre GPU (ex: Tesla P100 ou RTX 4050).

Exécutez les cellules séquentiellement pour l'entraînement ou l'inférence.

Le pipeline d'inférence génère automatiquement un fichier de soumission au format CSV avec les 10 meilleurs candidats pour chaque requête.
