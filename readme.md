# Classification de sons de Beatbox à l’aide des MFCC

Ce projet porte sur la reconnaissance automatique de sons de beatbox à partir d’enregistrements audio, en utilisant des descripteurs cepstraux (MFCC) et des méthodes d’apprentissage automatique.

Il s’agit d’un mini-projet réalisé dans le cadre d’un enseignement universitaire.

---

## Objectif du projet

L’objectif est de reconnaître **12 sons de beatbox différents** à partir de signaux audio.  
Les signaux sont représentés par des **coefficients MFCC (Mel Frequency Cepstral Coefficients)**, qui permettent de décrire efficacement le contenu fréquentiel des sons vocaux et percussifs.

Deux types d’approches sont comparés :
- apprentissage supervisé,
- apprentissage non supervisé.

---

## Jeu de données

- Descripteurs : **MFCC (13 coefficients par enregistrement)**
- Nombre de classes : **12 sons de beatbox**
- Chaque échantillon correspond à un fichier audio prétraité

Les MFCC utilisés sont des vecteurs moyens, ce qui permet de réduire la variabilité temporelle des signaux.

---

## Méthodes utilisées

### Apprentissage supervisé
- **SVM (Support Vector Machine)** avec noyau RBF
- Séparation des données en :
  - 80 % apprentissage
  - 20 % test
- Évaluation à l’aide de l’accuracy et de la matrice de confusion

### Apprentissage non supervisé
- **K-means**
- Le nombre de clusters est ajusté pour analyser son impact
- Une correspondance a posteriori est utilisée pour comparer les clusters aux labels réels

### Réduction de dimension
- **Analyse en Composantes Principales (ACP)**
- Étude de l’impact du nombre de composantes sur les performances de classification

---

## Résumé des résultats

- Le **SVM sans réduction de dimension** atteint jusqu’à **100 % de précision**, montrant une très bonne séparabilité des sons de beatbox avec les MFCC.
- L’**ACP n’améliore pas systématiquement** les performances lorsque la dimension initiale est déjà faible.
- Les performances de **K-means dépendent fortement du nombre de clusters**.
- Les méthodes non supervisées restent moins performantes que les méthodes supervisées pour ce type de tâche.

---

## Outils et bibliothèques

- Python
- NumPy
- SciPy
- Scikit-learn
- Matplotlib
- Seaborn

---

